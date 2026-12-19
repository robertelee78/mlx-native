//! Relative GQA and loop-state primitives. No graph policy or hidden mutable state.
//!
//! `R = lanes * stride` flat rows, lane-major with a contiguous valid prefix per
//! lane. Padding produces zeros and is never consumed. Dense projections and
//! residuals use F32 storage; producers round through BF16 **in** the kernels
//! at the indicated boundaries. The BF16 cache and four raw history rings belong
//! to one logical visit, never to its shared weight owner. Keep their backing
//! disjoint across visits, order external producers, and retain all resources
//! through command completion. Each dispatch includes its output barrier.
//!
//! The ordinary online-softmax kernels round before normalization; here the
//! *normalized* probabilities must cross BF16. The training convolution has
//! neither carry nor head coefficients. Neither is a compatible replacement.
//! Message projections do reuse the BF16-weight, unrounded F32 GEMV path.

use super::dense_gemv_bf16::{dense_gemv_bf16_f32, dense_gemv_bf16_f32_tiled4};
use super::dense_mm_bf16::DenseMmBf16F32Params;
use crate::device::metal_device_registry_id;
use crate::encoder::{CommandEncoder, KernelArg, MemRange};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use metal::MTLSize;

mod head;
pub mod ordered;
pub use head::{PackedHead, PackedInput, PackedOutput};

const Q: &str = "inkling_state_queries";
const KV: &str = "inkling_state_kv";
const ATTN: &str = "inkling_state_attention";
const ATTN_SHORT: &str = "inkling_state_attention_short";
const ATTN_FRESH: &str = "inkling_state_attention_fresh";
const ATTN_CHECK: &str = "inkling_state_attention_check";
const PROMPT_CHECK: &str = "inkling_state_prompt_check";
const WRITE: &str = "inkling_state_writer";
const COMMIT: &str = "inkling_state_commit";
const DEPTH: &str = "inkling_state_depth";
const NORM: &str = "inkling_state_norm";
const ROW_INPUT: &str = "inkling_state_row_input";
const HEAD: &str = "inkling_state_head";
const ROW_OUTPUT: &str = "inkling_state_row_output";
const PROJECT1: &str = "inkling_state_project1";
const PROJECT1_BF: &str = "inkling_state_project1_bf";
const PROJECT4: &str = "inkling_state_project4";
const PROJECT4_BF: &str = "inkling_state_project4_bf";
const PROJECT8: &str = "inkling_state_project8";
const PROJECT8_BF: &str = "inkling_state_project8_bf";
const PROJECT4X3: &str = "inkling_state_project4x3";
const PROJECT4X3_BF: &str = "inkling_state_project4x3_bf";
const PROJECT4X6: &str = "inkling_state_project4x6";
const PROJECT4X6_BF: &str = "inkling_state_project4x6_bf";
pub(crate) const KERNELS: &[&str] = &[
    Q,
    KV,
    ATTN,
    ATTN_SHORT,
    ATTN_FRESH,
    ATTN_CHECK,
    PROMPT_CHECK,
    WRITE,
    COMMIT,
    DEPTH,
    NORM,
    ROW_INPUT,
    ROW_OUTPUT,
    HEAD,
    head::KERNEL,
    head::INPUT,
    head::INPUT_BF,
    head::TILE,
    head::OUTPUT,
    head::OUTPUT_SHORT,
    head::OUTPUT_TILE,
    PROJECT1,
    PROJECT1_BF,
    PROJECT4,
    PROJECT4_BF,
    PROJECT8,
    PROJECT8_BF,
    PROJECT4X3,
    PROJECT4X3_BF,
    PROJECT4X6,
    PROJECT4X6_BF,
    ordered::SCORE,
    ordered::BLEND,
    ordered::gate::PAIR,
    ordered::gate::FINISH,
    ordered::gate::CHECK,
    ordered::gate::DOWN,
    ordered::gate::PACK,
    ordered::gate::CHAIN_SCORES,
    ordered::gate::CHAIN_MIX,
    ordered::gate::CHAIN_FOLD,
    ordered::gate::CHAIN_NORM,
];
pub(crate) const SOURCE: &str = include_str!("../shaders/inkling_state.metal");
const W: usize = 2304;
const K: usize = 1024;
const MAX_POSITION: u32 = 1 << 20;
const MAX_SPLITS: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attention {
    /// 1024 rows; absolute position modulo 1024.
    Local,
    /// Full history, addressed by absolute position.
    Global { capacity: u32 },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lane {
    /// Absolute position of the first incoming row, also the prior cursor.
    pub start: u32,
    /// Incoming rows available to verify. Zero masks this entire lane.
    pub valid: u32,
}
#[derive(Debug, Clone, Copy)]
pub struct Batch {
    p: Params,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    start: [u32; 4],
    valid: [u32; 4],
    stride: u32,
    rows: u32,
    capacity: u32,
    global: u32,
    splits: u32,
    stage: u32,
    count: u32,
    streams: u32,
}
/// Read-only during evaluation. Each history is BF16 `[lanes,4,width]`,
/// slot `absolute_position % 4`, holding **pre-convolution** projections.
/// Widths in order: 1024, 1024, 2304, 2304. KV planes: BF16 `[lanes,C,8,128]`.
pub struct VisitCache<'a> {
    pub keys: &'a MlxBuffer,
    pub values: &'a MlxBuffer,
    pub key_history: &'a MlxBuffer,
    pub value_history: &'a MlxBuffer,
    pub attention_history: &'a MlxBuffer,
    pub ffn_history: &'a MlxBuffer,
}
/// Unpadded prompt projections and the normalized planes used by attention.
/// Shapes follow [Batch::dispatch_qkv] and [Batch::dispatch_attention].
pub struct AttentionPlanes<'a> {
    pub q: &'a MlxBuffer,
    pub gate: &'a MlxBuffer,
    pub rel: &'a MlxBuffer,
    pub sink: &'a MlxBuffer,
    pub k: &'a MlxBuffer,
    pub v: &'a MlxBuffer,
    pub dynamic: Option<(&'a MlxBuffer, &'a MlxBuffer)>,
    /// Raw output projection before convolution, F32 `[R,2304]`.
    pub output: &'a MlxBuffer,
    pub gated: &'a MlxBuffer,
    pub query: &'a MlxBuffer,
    pub key: &'a MlxBuffer,
    pub value: &'a MlxBuffer,
    pub relative: &'a MlxBuffer,
}
/// Output convolution finish. At a boundary save the **incoming** partial
/// into a dedicated `[R,2304]` F32 block, not the new attention writer.
pub enum Finish<'a> {
    Attention,
    Boundary { save: &'a MlxBuffer },
    Ffn,
}
/// Rank-64 residual message gates, query order supplied by the caller.
/// S=3 for Q/K/V, S=1 for the MLP. Use separate views into the four mixes.
pub struct Messages<'a> {
    /// F32 `[S,R,2304]` depth mixes of the previous pass's message bank.
    pub mixed: &'a MlxBuffer,
    /// BF16 `[S,64,4608]`, input concatenation is normalized state then message.
    pub down: &'a MlxBuffer,
    /// BF16 `[S,4608,64]`, forget rows followed by gain rows.
    pub forget_gain: &'a MlxBuffer,
    /// Writable F32 `[S,R,4608]` and `[S,R,64]`. The concatenation storage
    /// is reused for the two unrounded projections, not retained as history.
    pub pair: &'a MlxBuffer,
    pub mid: &'a MlxBuffer,
}
fn error(s: &str) -> MlxError {
    MlxError::InvalidArgument(format!("inkling_state: {s}"))
}

// Metadata is checked on the CPU; no GPU contents are inspected or synchronized.
#[derive(Clone, Copy)]
struct Arg<'a> {
    buf: &'a MlxBuffer,
    range: MemRange,
    read: bool,
    write: bool,
}
impl Arg<'_> {
    // A later stage reads a previously validated scratch output.
    fn input(self) -> Self {
        Self {
            read: true,
            write: false,
            ..self
        }
    }

    fn aligned(self, bytes: usize) -> Result<Self> {
        if self.range.0 % bytes != 0 || self.buf.byte_offset() % bytes as u64 != 0 {
            return Err(error("misaligned vector buffer"));
        }
        Ok(self)
    }
}
fn arg<'a>(buf: &'a MlxBuffer, ty: DType, shape: &[usize], write: bool) -> Result<Arg<'a>> {
    let bytes = shape
        .iter()
        .try_fold(ty.size_of(), |x, &y| x.checked_mul(y))
        .ok_or_else(|| error("extent overflow"))?;
    let offset = usize::try_from(buf.byte_offset()).map_err(|_| error("offset overflow"))?;
    let base = buf.contents_ptr() as usize;
    if buf.dtype() != ty
        || buf.shape() != shape
        || buf.data_byte_len() != bytes
        || base == 0
        || base % ty.size_of() != 0
        || offset % ty.size_of() != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buf.byte_len())
        || write && (buf.is_file_backed() || !buf.is_cpu_writable())
    {
        return Err(error(&format!(
            "expected {} {ty} {shape:?} with exact aligned extent, got {} {:?}",
            if write { "writable" } else { "readable" },
            buf.dtype(),
            buf.shape()
        )));
    }
    let start = base
        .checked_add(offset)
        .ok_or_else(|| error("address overflow"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| error("end overflow"))?;
    Ok(Arg {
        buf,
        range: (start, end),
        read: !write,
        write,
    })
}
fn f<'a>(x: &'a MlxBuffer, s: &[usize]) -> Result<Arg<'a>> {
    arg(x, DType::F32, s, false)
}
fn b<'a>(x: &'a MlxBuffer, s: &[usize]) -> Result<Arg<'a>> {
    arg(x, DType::BF16, s, false)
}
fn out<'a>(x: &'a MlxBuffer, s: &[usize]) -> Result<Arg<'a>> {
    arg(x, DType::F32, s, true)
}
fn bout<'a>(x: &'a MlxBuffer, s: &[usize]) -> Result<Arg<'a>> {
    arg(x, DType::BF16, s, true)
}
fn check(e: &CommandEncoder, d: &MlxDevice, args: &[Arg<'_>]) -> Result<()> {
    check_more(e, d, args, &[])
}

// Check a further set of bindings against both itself and all prior stages.
fn check_more(
    e: &CommandEncoder,
    d: &MlxDevice,
    args: &[Arg<'_>],
    prior: &[Arg<'_>],
) -> Result<()> {
    let id = d.registry_id();
    if e.device_registry_id() != id {
        return Err(error("encoder device mismatch"));
    }
    for (i, a) in args.iter().enumerate() {
        if metal_device_registry_id(a.buf.metal_buffer().device()) != id {
            return Err(error("buffer device mismatch"));
        }
        for other in args[..i].iter().chain(prior) {
            if (a.write || other.write) && a.range.0 < other.range.1 && other.range.0 < a.range.1 {
                return Err(error("overlapping mutable ranges"));
            }
        }
    }
    Ok(())
}
fn capture(e: &mut CommandEncoder, args: &[Arg<'_>]) {
    if e.is_capturing() {
        e.set_pending_buffer_ranges(
            args.iter().filter(|a| a.read).map(|a| a.range).collect(),
            args.iter().filter(|a| a.write).map(|a| a.range).collect(),
        );
    }
}
fn pipeline<'a>(
    r: &'a mut KernelRegistry,
    d: &MlxDevice,
    name: &str,
    threads: u64,
    extra: u64,
) -> Result<&'a metal::ComputePipelineState> {
    let metal = d.metal_device();
    let p = r.get_pipeline(name, metal)?;
    if p.thread_execution_width() != 32
        || p.max_total_threads_per_threadgroup() < threads
        || p.static_threadgroup_memory_length().saturating_add(extra)
            > metal.max_threadgroup_memory_length()
    {
        return Err(error(
            "requires SIMD32 and sufficient threadgroup resources",
        ));
    }
    Ok(p)
}
fn encode(
    e: &mut CommandEncoder,
    pipe: &metal::ComputePipelineState,
    args: &[Arg<'_>],
    p: &impl bytemuck::Pod,
    grid: MTLSize,
    threads: u64,
) {
    encode_part(e, pipe, args, p, grid, threads);
    e.memory_barrier();
}

// No intra-stage barrier. The caller checks the entire group for aliases
// before scheduling it and issues one barrier after its last dispatch.
fn encode_part(
    e: &mut CommandEncoder,
    pipe: &metal::ComputePipelineState,
    args: &[Arg<'_>],
    p: &impl bytemuck::Pod,
    grid: MTLSize,
    threads: u64,
) {
    encode_sized::<13>(e, pipe, args, p, grid, threads);
}

fn encode_sized<const N: usize>(
    e: &mut CommandEncoder,
    pipe: &metal::ComputePipelineState,
    args: &[Arg<'_>],
    p: &impl bytemuck::Pod,
    grid: MTLSize,
    threads: u64,
) {
    let mut bindings: [_; N] = std::array::from_fn(|i| (i as u64, KernelArg::Bytes(&[])));
    bindings[0].1 = KernelArg::Bytes(bytemuck::bytes_of(p));
    for (slot, a) in bindings[1..].iter_mut().zip(args) {
        slot.1 = KernelArg::Buffer(a.buf)
    }
    capture(e, args);
    e.encode_threadgroups_with_args(
        pipe,
        &bindings[..=args.len()],
        grid,
        MTLSize::new(threads, 1, 1),
    );
}

/// Dispatch 1..=8 independent one-row ordered projections with one output
/// barrier. All inputs in a group must be the same type (BF16 or F32).
/// Each triple is input `[1,K]`, BF16 `[N,K]` and writable F32
/// `[1,N]` or `[1,heads,width]` with `heads * width == N`. Inputs may be
/// shared, but no output may overlap any other binding. Requires float4
/// and ushort4 alignment, `K` a multiple of 64 up to 4608, `N` up to 3072.
pub fn dispatch_row_group(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    ops: &[(&MlxBuffer, &MlxBuffer, &MlxBuffer)],
) -> Result<()> {
    let group = prepare_rows::<8>(ops)?;
    let group = &group[..ops.len()];
    check(e, d, group.as_flattened())?;
    project_rows(e, r, d, group)
}

fn prepare_rows<'a, const LEN: usize>(
    ops: &[(&'a MlxBuffer, &'a MlxBuffer, &'a MlxBuffer)],
) -> Result<[[Arg<'a>; 3]; LEN]> {
    fn row<'a>((x, w, y): (&'a MlxBuffer, &'a MlxBuffer, &'a MlxBuffer)) -> Result<[Arg<'a>; 3]> {
        let &[n, k] = w.shape() else {
            return Err(error("expected a rank-two row weight"));
        };
        let cols = match y.shape() {
            &[1, cols] => Some(cols),
            &[1, heads, width] => heads.checked_mul(width),
            _ => None,
        };
        if !(1..=3072).contains(&n) || !(1..=4608).contains(&k) || k % 64 != 0 || cols != Some(n) {
            return Err(error("invalid row projection dimensions"));
        }
        Ok([
            if x.dtype() == DType::BF16 {
                b(x, &[1, k])?.aligned(8)?
            } else {
                f(x, &[1, k])?.aligned(16)?
            },
            b(w, &[n, k])?.aligned(8)?,
            out(y, y.shape())?,
        ])
    }
    if !(1..=LEN).contains(&ops.len()) {
        return Err(error("invalid row group length"));
    }
    let mut group = [row(ops[0])?; LEN];
    for (args, &op) in group[1..].iter_mut().zip(&ops[1..]) {
        if op.0.dtype() != ops[0].0.dtype() {
            return Err(error("mixed row projection input types"));
        }
        *args = row(op)?;
    }
    Ok(group)
}

// Select one pipeline before the first write. Groups may mix K even
// though their input types must agree; those use the general dot.
fn project_rows(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    group: &[[Arg<'_>; 3]],
) -> Result<()> {
    let bf16 = group[0][0].buf.dtype() == DType::BF16;
    let k = if bf16 { W } else { 3072 };
    if group.iter().all(|args| args[0].buf.shape()[1] == k) {
        let name = if bf16 { ROW_INPUT } else { ROW_OUTPUT };
        let pipe = pipeline(r, d, name, 128, 0)?;
        for args in group {
            let n = args[1].buf.shape()[0];
            let grid = MTLSize::new(n.div_ceil(4) as u64, 1, 1);
            encode_part(e, pipe, args, &[1, n as u32, k as u32], grid, 128);
        }
    } else {
        let name = if bf16 { PROJECT1_BF } else { PROJECT1 };
        let pipe = pipeline(r, d, name, 256, 0)?;
        for args in group {
            project_part(e, pipe, args);
        }
    }
    e.memory_barrier();
    Ok(())
}

// Widen BF16 in registers. Keep the same 64 strided FMA chains and
// left fold as the ordered one-row Metal projection.
fn ordered_row<const K: usize>(x: &[f32], weights: &[u16], y: &mut [f32]) {
    let input: &[f32; K] = x.try_into().unwrap();
    assert_eq!(weights.len(), K * y.len());
    for (dst, w) in y.iter_mut().zip(weights.chunks_exact(K)) {
        let mut acc = [0.0f32; 64];
        for (a, b) in input.chunks_exact(64).zip(w.chunks_exact(64)) {
            for i in 0..64 {
                let v = f32::from_bits((b[i] as u32) << 16);
                acc[i] = a[i].mul_add(v, acc[i]);
            }
        }
        for n in [32, 16, 8, 4] {
            for i in 0..n {
                acc[i] += acc[i + n];
            }
        }
        *dst = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    }
}

/// One host-resident controller. Inputs are the two normalized streams;
/// weights must be immutable CPU-readable BF16, with all producers retired.
/// As in [`dispatch_ordered_projection`], no intermediate BF16 rounding.
/// The two outputs are pre-tanh, not normalized or residual-added.
pub fn controller_row(
    input: &[f32; 2 * W],
    down: &MlxBuffer,
    forget: &MlxBuffer,
    gain: &MlxBuffer,
    state: &mut [f32; W],
    gains: &mut [f32; W],
) -> Result<()> {
    fn words<'a>(weight: &'a MlxBuffer, shape: &[usize]) -> Result<&'a [u16]> {
        b(weight, shape)?;
        Ok(bytemuck::cast_slice(
            weight.as_logical_slice::<half::bf16>()?,
        ))
    }
    let down = words(down, &[64, 2 * W])?;
    let forget = words(forget, &[W, 64])?;
    let gain = words(gain, &[W, 64])?;
    let mut mid = [0.; 64];
    ordered_row::<{ 2 * W }>(input, down, &mut mid);
    ordered_row::<64>(&mid, forget, state);
    ordered_row::<64>(&mid, gain, gains);
    Ok(())
}

/// F32 or BF16 `[rows,K]` × BF16 `[N,K]`ᵀ to F32 `[rows,N]`. Same 64-strided FMA
/// and ordered reduction as the reference vector operation, with no BF16
/// rounding at the output. Each input row is independent and must be live.
/// BF16 inputs require BF16 weights, 8-byte aligned vector views, K a
/// multiple of 64 up to 4608, N <= 3072 and at most 16384 rows. Wide F32
/// vocabulary projections retain the original vector dot’s FMA semantics.
pub fn dispatch_ordered_projection(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    let (&[rows, k], &[n, _]) = (x.shape(), weight.shape()) else {
        return Err(error("expected rank-two projection matrices"));
    };
    let bf16 = x.dtype() == DType::BF16;
    // One SIMD shares a vocabulary column across the active lanes.
    // Keep the weight and grid offsets in the 32-bit domain.
    let head =
        (1..=4).contains(&rows) && k == W && !bf16 && (3073..=u32::MAX as usize / W).contains(&n);
    if weight.dtype() != DType::BF16
        || k % 64 != 0
        || k > 4608
        || (n > 3072 && !head)
        || rows > 4 * 4096
        || x.byte_offset() % (if bf16 { 8 } else { 16 }) != 0
        || weight.byte_offset() % 8 != 0
    {
        if bf16 {
            return Err(error("unsupported BF16 projection geometry"));
        }
        return super::deepseek41_projection::dispatch_deepseek41_projection(
            e, r, d, x, weight, output,
        );
    }
    if rows == 0 || n == 0 || k == 0 {
        return Err(error("empty projection"));
    }
    let args = [
        if bf16 {
            b(x, &[rows, k])?
        } else {
            f(x, &[rows, k])?
        },
        b(weight, &[n, k])?,
        out(output, &[rows, n])?,
    ];
    check(e, d, &args)?;
    if head {
        // The original wide projection also requires disjoint read views.
        let [a, b, _] = args;
        if a.range.0 < b.range.1 && b.range.0 < a.range.1 {
            return Err(error("overlapping projection inputs"));
        }
        let pipe = pipeline(r, d, HEAD, 256, 0)?;
        e.set_op_kind(crate::encoder::CapturedOpKind::Other);
        encode(
            e,
            pipe,
            &args,
            &[rows as u32, n as u32, W as u32],
            MTLSize::new(n.div_ceil(8) as u64, 1, 1),
            256,
        );
        return Ok(());
    }
    if rows == 1 {
        return project_rows(e, r, d, &[args]);
    }
    let (name, _, threads) = projection_grid(rows, n, k, bf16);
    project_part(e, pipeline(r, d, name, threads, 0)?, &args);
    e.memory_barrier();
    Ok(())
}

fn projection_grid(rows: usize, n: usize, k: usize, bf16: bool) -> (&'static str, [usize; 2], u64) {
    // Grid units are [rows, columns] per half SIMD. A full SIMD doing
    // 4x6 covers two such units. The short gate dot favors 4x3.
    if n < 128 || rows < 4 {
        (if bf16 { PROJECT1_BF } else { PROJECT1 }, [1, 1], 256)
    } else if rows >= 16 && k >= W {
        (if bf16 { PROJECT4X6_BF } else { PROJECT4X6 }, [4, 3], 128)
    } else if rows >= 16 {
        (if bf16 { PROJECT4X3_BF } else { PROJECT4X3 }, [4, 3], 128)
    } else if rows < 8 || matches!(rows % 8, 1..=4) {
        (if bf16 { PROJECT4_BF } else { PROJECT4 }, [4, 1], 128)
    } else {
        (if bf16 { PROJECT8_BF } else { PROJECT8 }, [8, 1], 128)
    }
}

fn project_part(e: &mut CommandEncoder, pipe: &metal::ComputePipelineState, args: &[Arg<'_>; 3]) {
    let rows = args[0].buf.shape()[0];
    let weight = args[1].buf.shape();
    let (n, k) = (weight[0], weight[1]);
    let (_, [tile, cols], threads) =
        projection_grid(rows, n, k, args[0].buf.dtype() == DType::BF16);
    let dims = [rows as u32, n as u32, k as u32];
    let grid = MTLSize::new(
        (n.div_ceil(cols) as u64 * 16).div_ceil(threads),
        rows.div_ceil(tile) as u64,
        1,
    );
    encode_part(e, pipe, args, &dims, grid, threads);
}

impl Batch {
    /// One to four lanes, at most 4096 rows per lane per chunk. Longer
    /// prefills chain commits. The full cursor range is admitted independently.
    pub fn new(mode: Attention, stride: u32, lanes: &[Lane]) -> Result<Self> {
        let (capacity, global) = match mode {
            Attention::Local => (1024, 0),
            Attention::Global { capacity } => (capacity, 1),
        };
        if !(1..=4).contains(&lanes.len())
            || !(1..=4096).contains(&stride)
            || !(1..=MAX_POSITION).contains(&capacity)
        {
            return Err(error("invalid lane count, stride or capacity"));
        }
        let rows = stride * lanes.len() as u32;
        let mut p = Params {
            start: [0; 4],
            valid: [0; 4],
            stride,
            rows,
            capacity,
            global,
            splits: 0,
            stage: 0,
            count: 0,
            streams: 0,
        };
        let mut max_end = 0;
        for (i, x) in lanes.iter().enumerate() {
            if x.valid > stride
                || x.start
                    .checked_add(x.valid)
                    .is_none_or(|end| end > if global == 1 { capacity } else { MAX_POSITION })
            {
                return Err(error("invalid lane cursor or tail"));
            }
            p.start[i] = x.start;
            p.valid[i] = x.valid;
            if x.valid > 0 {
                max_end = max_end.max(x.start + x.valid)
            }
        }
        if max_end == 0 {
            return Err(error("empty batch"));
        }
        if global == 1 && max_end > 1024 {
            p.splits = max_end.div_ceil(1024).min((MAX_SPLITS / rows).max(1))
        }
        Ok(Self { p })
    }
    /// One dense lane using the same global attention reduction as separate
    /// one-row calls. Stop before the next 1024-key boundary: all rows in
    /// the tile must have the same split count. Unlike `new`, the scratch
    /// budget is up to 64 partitions *per row*, not shared across the grid.
    pub fn serial_tile(mode: Attention, lane: Lane) -> Result<Self> {
        let mut batch = Self::new(mode, lane.valid, &[lane])?;
        if batch.p.splits != 0 {
            let block = lane.start / 1024;
            if (lane.start + lane.valid - 1) / 1024 != block {
                return Err(error("serial attention tile crosses a key block"));
            }
            batch.p.splits = (block + 1).min(MAX_SPLITS);
        }
        Ok(batch)
    }

    fn rows(&self) -> usize {
        self.p.rows as usize
    }
    fn lanes(&self) -> usize {
        (self.p.rows / self.p.stride) as usize
    }
    fn plane(&self) -> [usize; 4] {
        [self.lanes(), self.p.capacity as usize, 8, 128]
    }

    // Even an unbound state plane must not double as temporary output: the
    // caller may still reject the entire speculative suffix after this pass.
    fn cache_planes<'a>(&self, cache: &VisitCache<'a>) -> Result<[Arg<'a>; 6]> {
        let l = self.lanes();
        Ok([
            bout(cache.keys, &self.plane())?,
            bout(cache.values, &self.plane())?,
            bout(cache.key_history, &[l, 4, K])?,
            bout(cache.value_history, &[l, 4, K])?,
            bout(cache.attention_history, &[l, 4, W])?,
            bout(cache.ffn_history, &[l, 4, W])?,
        ])
    }

    fn preserve_cache(&self, cache: &VisitCache<'_>, outputs: &[Arg<'_>]) -> Result<()> {
        let planes = self.cache_planes(cache)?;
        for (i, a) in planes.iter().enumerate() {
            if planes[..i]
                .iter()
                .chain(outputs.iter().filter(|x| x.write))
                .any(|b| a.range.0 < b.range.1 && b.range.0 < a.range.1)
            {
                return Err(error("cache planes overlap each other or temporary output"));
            }
        }
        Ok(())
    }
    /// F32 `[R,24,splits,130]` (two softmax statistics and 128 PV partials).
    /// No scratch for a single tile. Parallelism is capped, not context-sized.
    pub fn attention_scratch_shape(&self) -> Option<[usize; 4]> {
        (self.p.splits > 0).then_some([self.rows(), 24, self.p.splits as usize, 130])
    }

    #[allow(clippy::too_many_arguments)]
    fn queries_args<'a>(
        &self,
        q: &'a MlxBuffer,
        rel: &'a MlxBuffer,
        qs: &'a MlxBuffer,
        rs: &'a MlxBuffer,
        query: &'a MlxBuffer,
        relative: &'a MlxBuffer,
    ) -> Result<[Arg<'a>; 6]> {
        let n = self.rows();
        let a = [n, 24, 128];
        let z = [n, 24, 16];
        Ok([
            f(q, &a)?,
            f(rel, &z)?,
            b(qs, &a[1..])?,
            b(rs, &z[1..])?,
            bout(query, &a)?,
            bout(relative, &z)?,
        ])
    }
    #[allow(clippy::too_many_arguments)]
    fn kv_args<'a>(
        &self,
        cache: &VisitCache<'a>,
        key: &'a MlxBuffer,
        value: &'a MlxBuffer,
        kt: &'a MlxBuffer,
        vt: &'a MlxBuffer,
        dynamic: Option<(&'a MlxBuffer, &'a MlxBuffer)>,
        keys: &'a MlxBuffer,
        values: &'a MlxBuffer,
    ) -> Result<[Arg<'a>; 10]> {
        let n = self.rows();
        let hist = [self.lanes(), 4, K];
        let raw = [n, K];
        let kv = [n, 8, 128];
        let (dk, dv) = match (self.p.global, dynamic) {
            (1, Some((k, v))) => (f(k, &[n, 8, 4])?, f(v, &[n, 8, 4])?),
            (0, None) => (f(key, &raw)?, f(value, &raw)?),
            _ => return Err(error("global KV alone requires both dynamic projections")),
        };
        Ok([
            f(key, &raw)?,
            f(value, &raw)?,
            b(cache.key_history, &hist)?,
            b(cache.value_history, &hist)?,
            b(kt, &[4, K])?,
            b(vt, &[4, K])?,
            dk,
            dv,
            bout(keys, &kv)?,
            bout(values, &kv)?,
        ])
    }
    /// Prepare the query and KV planes consumed by [Self::dispatch_attention]
    /// under one output barrier. Inputs follow [Self::dispatch_queries] and
    /// [Self::dispatch_kv]. Outputs must be disjoint from both sets of inputs,
    /// each other, and all six planes of the visit cache.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_qkv(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        q: &MlxBuffer,
        rel: &MlxBuffer,
        qs: &MlxBuffer,
        rs: &MlxBuffer,
        query: &MlxBuffer,
        relative: &MlxBuffer,
        cache: &VisitCache<'_>,
        key: &MlxBuffer,
        value: &MlxBuffer,
        kt: &MlxBuffer,
        vt: &MlxBuffer,
        dynamic: Option<(&MlxBuffer, &MlxBuffer)>,
        keys: &MlxBuffer,
        values: &MlxBuffer,
    ) -> Result<()> {
        let a = self.queries_args(q, rel, qs, rs, query, relative)?;
        let b = self.kv_args(cache, key, value, kt, vt, dynamic, keys, values)?;
        check(e, d, &a)?;
        check_more(e, d, &b, &a)?;
        self.preserve_cache(cache, &[a[4], a[5], b[8], b[9]])?;
        let qp = pipeline(r, d, Q, 32, 0)?.clone();
        let kp = pipeline(r, d, KV, 32, 0)?;
        let n = self.rows() as u64;
        encode_part(e, &qp, &a, &self.p, MTLSize::new(24, n, 1), 32);
        encode(e, kp, &b, &self.p, MTLSize::new(16, n, 1), 32);
        Ok(())
    }
    /// Projected F32 `[R,24,128]` and `[R,24,16]` → BF16 same shapes.
    /// BF16 per-head scales. Round projections, scale, L2 clip, round, then
    /// (global only) apply absolute-position log scaling and round again.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_queries(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        q: &MlxBuffer,
        rel: &MlxBuffer,
        qs: &MlxBuffer,
        rs: &MlxBuffer,
        query: &MlxBuffer,
        relative: &MlxBuffer,
    ) -> Result<()> {
        let n = self.rows();
        let args = self.queries_args(q, rel, qs, rs, query, relative)?;
        check(e, d, &args)?;
        encode(
            e,
            pipeline(r, d, Q, 32, 0)?,
            &args,
            &self.p,
            MTLSize::new(24, n as u64, 1),
            32,
        );
        Ok(())
    }
    /// Projected F32 `[R,1024]`, history BF16 `[lanes,4,1024]`, taps BF16
    /// `[4,1024]`. Global requires F32 projected coefficients `[R,8,4]` for
    /// both planes. Produces clipped K and unweighted RMS V, BF16 `[R,8,128]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_kv(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        cache: &VisitCache<'_>,
        key: &MlxBuffer,
        value: &MlxBuffer,
        kt: &MlxBuffer,
        vt: &MlxBuffer,
        dynamic: Option<(&MlxBuffer, &MlxBuffer)>,
        keys: &MlxBuffer,
        values: &MlxBuffer,
    ) -> Result<()> {
        let n = self.rows();
        let args = self.kv_args(cache, key, value, kt, vt, dynamic, keys, values)?;
        check(e, d, &args)?;
        self.preserve_cache(cache, &args[8..])?;
        encode(
            e,
            pipeline(r, d, KV, 32, 0)?,
            &args,
            &self.p,
            MTLSize::new(16, n as u64, 1),
            32,
        );
        Ok(())
    }
    /// Read prior KV and the causal prefix of the separate incoming planes;
    /// do not evict a wrapped entry needed by an earlier verify row. BF16
    /// Q/relative as above, profiles `[16,1024]` indexed backwards from the
    /// query, BF16 incoming `[R,8,128]`. F32 sink `[R,24]` and gate
    /// `[R,24,128]` projections cross BF16 before use. The gated result is
    /// widened BF16 in F32 `[R,24,128]`, ready for the dense output GEMV.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_attention(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        q: &MlxBuffer,
        rel: &MlxBuffer,
        table: &MlxBuffer,
        sink: &MlxBuffer,
        gate: &MlxBuffer,
        old_k: &MlxBuffer,
        old_v: &MlxBuffer,
        k: &MlxBuffer,
        v: &MlxBuffer,
        scratch: Option<&MlxBuffer>,
        output: &MlxBuffer,
    ) -> Result<()> {
        let n = self.rows();
        let query = [n, 24, 128];
        let kv = [n, 8, 128];
        let scratch = match (self.attention_scratch_shape(), scratch) {
            (Some(s), Some(x)) => out(x, &s)?,
            (None, None) => f(gate, &query)?,
            _ => return Err(error("incorrect attention scratch presence")),
        };
        let mut args = [
            b(q, &query)?,
            b(rel, &[n, 24, 16])?,
            b(table, &[16, K])?,
            f(sink, &[n, 24])?,
            f(gate, &query)?,
            b(old_k, &self.plane())?,
            b(old_v, &self.plane())?,
            b(k, &kv)?,
            b(v, &kv)?,
            scratch,
            out(output, &query)?,
        ];
        check(e, d, &args)?;
        // A nonempty one-row batch has one incoming key. A full first lane
        // covering all rows excludes padding, other lanes and (at zero) prior KV.
        let (name, threads) = if n == 1 && self.p.start[0] < 256 {
            (ATTN_SHORT, 256)
        } else if n <= 128 && self.p.start[0] == 0 && self.p.valid[0] == self.p.rows {
            (ATTN_FRESH, 128)
        } else {
            (ATTN, 256)
        };
        let pipe = pipeline(r, d, name, threads, 0)?;
        let mut p = self.p;
        for stage in 0..if p.splits == 0 { 1 } else { 3 } {
            p.stage = stage;
            if p.splits != 0 {
                // Statistics -> statistics + PV -> final gated output.
                args[9].read = stage != 0;
                args[9].write = stage != 2;
                args[10].write = stage == 2;
            }
            let parts = if stage == 2 { 1 } else { p.splits.max(1) };
            encode(
                e,
                pipe,
                &args,
                &p,
                MTLSize::new(24, n as u64, parts as u64),
                threads,
            )
        }
        Ok(())
    }
    /// OR bit zero into the caller's U32 `[1]` status for nonfinite normalized
    /// BF16, gated F32, or raw projections that overflow on BF16 rounding.
    /// Only fully active rows: padding can contain arbitrary bits. Initialize
    /// before the first check and read after the command completes.
    pub fn dispatch_attention_check(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: AttentionPlanes<'_>,
        status: &MlxBuffer,
    ) -> Result<()> {
        if self.p.valid[..self.lanes()]
            .iter()
            .any(|&n| n != self.p.stride)
        {
            return Err(error("attention check requires fully active rows"));
        }
        let n = self.rows();
        let q = [n, 24, 128];
        let kv = [n, 8, 128];
        let rel = [n, 24, 16];
        let k = f(x.k, &[n, K])?;
        let v = f(x.v, &[n, K])?;
        let (dk, dv) = match (self.p.global, x.dynamic) {
            (1, Some((dk, dv))) => (f(dk, &[n, 8, 4])?, f(dv, &[n, 8, 4])?),
            (0, None) => (k, v),
            _ => return Err(error("global KV alone requires both dynamic projections")),
        };
        let args = [
            f(x.q, &q)?,
            f(x.gate, &q)?,
            f(x.rel, &rel)?,
            f(x.sink, &[n, 24])?,
            k,
            v,
            dk,
            dv,
            f(x.output, &[n, W])?,
            f(x.gated, &q)?,
            b(x.query, &q)?,
            b(x.key, &kv)?,
            b(x.value, &kv)?,
            b(x.relative, &rel)?,
            Arg {
                read: true,
                ..arg(status, DType::U32, &[1], true)?
            },
        ];
        check(e, d, &args)?;
        let pipe = pipeline(r, d, ATTN_CHECK, 256, 0)?;
        encode_sized::<16>(
            e,
            pipe,
            &args,
            &[self.p.rows, self.p.global],
            MTLSize::new(12 * n as u64, 1, 1),
            256,
        );
        e.memory_barrier();
        Ok(())
    }
    /// OR bit one into a shared U32 status if the prompt residual, FFN mix,
    /// active depth queries or four message mixes contain nonfinite F32.
    /// One full lane. Residual and FFN: [rows,2304]. Depth: [3*rows,2304]
    /// with one or three active queries. Messages: [4*rows,2304]. Initialize
    /// status before the first writer; other bits are preserved.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_prompt_check(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        residual: &MlxBuffer,
        ffn: &MlxBuffer,
        depth: Option<(&MlxBuffer, usize)>,
        messages: Option<&MlxBuffer>,
        status: &MlxBuffer,
    ) -> Result<()> {
        if self.p.valid[0] != self.p.rows {
            return Err(error("prompt validation requires a single full lane"));
        }
        let n = self.rows();
        let residual = f(residual, &[n, W])?;
        let (depth, queries) = match depth {
            Some((x, count @ (1 | 3))) => (f(x, &[3 * n, W])?, count as u32),
            Some(_) => return Err(error("invalid active depth query count")),
            None => (residual, 0),
        };
        let args = [
            residual,
            f(ffn, &[n, W])?,
            depth,
            match messages {
                Some(x) => f(x, &[4 * n, W])?,
                None => residual,
            },
            Arg {
                read: true,
                ..arg(status, DType::U32, &[1], true)?
            },
        ];
        check(e, d, &args)?;
        let flags = queries | (u32::from(messages.is_some()) << 2);
        encode_sized::<6>(
            e,
            pipeline(r, d, PROMPT_CHECK, 256, 0)?,
            &args,
            &[(n * W) as u32, flags],
            MTLSize::new(9 * n as u64, 1, 1),
            256,
        );
        e.memory_barrier();
        Ok(())
    }
    /// F32 projected writer, incoming live stream, residual result `[R,2304]`.
    /// Static BF16 taps `[4,2304]`. Attention residuals stay F32; FFN rounds
    /// only after adding the BF16-convolved writer to the unrounded residual.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_writer(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        cache: &VisitCache<'_>,
        raw: &MlxBuffer,
        taps: &MlxBuffer,
        live: &MlxBuffer,
        finish: Finish<'_>,
        result: &MlxBuffer,
    ) -> Result<()> {
        let mut p = self.p;
        let shape = [self.rows(), W];
        let saved = match finish {
            Finish::Attention => f(live, &shape)?,
            Finish::Boundary { save } => {
                p.stage = 1;
                out(save, &shape)?
            }
            Finish::Ffn => {
                p.stage = 2;
                f(live, &shape)?
            }
        };
        let history = if p.stage == 2 {
            cache.ffn_history
        } else {
            cache.attention_history
        };
        let args = [
            f(raw, &shape)?,
            b(taps, &[4, W])?,
            b(history, &[self.lanes(), 4, W])?,
            f(live, &shape)?,
            saved,
            out(result, &shape)?,
        ];
        check(e, d, &args)?;
        self.preserve_cache(cache, &args[4..])?;
        encode(
            e,
            pipeline(r, d, WRITE, 256, 0)?,
            &args,
            &p,
            MTLSize::new(9, self.rows() as u64, 1),
            256,
        );
        Ok(())
    }
    fn commit_args<'a>(
        &self,
        cache: &VisitCache<'a>,
        keys: &'a MlxBuffer,
        values: &'a MlxBuffer,
        raw: [&'a MlxBuffer; 4],
    ) -> Result<[Arg<'a>; 12]> {
        let n = self.rows();
        let [k, v, kh, vh, ah, fh] = self.cache_planes(cache)?;
        Ok([
            b(keys, &[n, 8, 128])?,
            b(values, &[n, 8, 128])?,
            f(raw[0], &[n, K])?,
            f(raw[1], &[n, K])?,
            f(raw[2], &[n, W])?,
            f(raw[3], &[n, W])?,
            k,
            v,
            kh,
            vh,
            ah,
            fh,
        ])
    }

    /// Finish and publish one fully accepted row. Same inputs as an FFN
    /// writer followed by commit; advance the host only after success.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_ffn_commit(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        cache: &VisitCache<'_>,
        keys: &MlxBuffer,
        values: &MlxBuffer,
        raw: [&MlxBuffer; 4],
        taps: &MlxBuffer,
        live: &MlxBuffer,
        result: &MlxBuffer,
    ) -> Result<()> {
        if self.rows() != 1 {
            return Err(error("expected a single accepted FFN row"));
        }
        let commit = self.commit_args(cache, keys, values, raw)?;
        check(e, d, &commit)?;
        let extra = [b(taps, &[4, W])?, f(live, &[1, W])?, out(result, &[1, W])?];
        check_more(e, d, &extra, &commit)?;
        // The only shared mutable binding is FFN history. ink_conv reads
        // lags 1..=3 from it, never the current slot (lag zero comes from
        // raw). A multi-row commit could replace those lags before use.
        let [taps, live, result] = extra;
        let writer = [commit[5], taps, commit[11].input(), live, live, result];
        let wp = pipeline(r, d, WRITE, 256, 0)?.clone();
        let cp = pipeline(r, d, COMMIT, 256, 0)?;
        let grid = MTLSize::new(9, 1, 1);
        let mut p = self.p;
        p.stage = 2;
        encode_part(e, &wp, &writer, &p, grid, 256);
        encode(e, cp, &commit, &self.p, grid, 256);
        Ok(())
    }

    /// Publish only accepted prefixes. `raw` = K, V, attention and FFN
    /// pre-convolution F32 rows in that order. No whole-cache copies. Advance
    /// host cursors by `accepted` after successful command completion only.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_commit(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        cache: &VisitCache<'_>,
        keys: &MlxBuffer,
        values: &MlxBuffer,
        raw: [&MlxBuffer; 4],
        accepted: &[u32],
    ) -> Result<()> {
        let mut p = self.p;
        let n = self.rows();
        let l = self.lanes();
        if accepted.len() != l || accepted.iter().zip(p.valid).any(|(&a, v)| a > v) {
            return Err(error("accepted count exceeds lane prefix"));
        }
        p.valid[..l].copy_from_slice(accepted);
        let args = self.commit_args(cache, keys, values, raw)?;
        check(e, d, &args)?;
        encode(
            e,
            pipeline(r, d, COMMIT, 256, 0)?,
            &args,
            &p,
            MTLSize::new(9, n as u64, 1),
            256,
        );
        Ok(())
    }
    /// F32 normalized-key **and** normalized-value attention over a prefix
    /// `[blocks,R,2304]` (0..=4 blocks, `None` for zero) followed by live
    /// `[R,2304]`. Queries `[S,2304]`, output `[S,R,2304]`, S=1,3 or 4.
    /// Bypass for the initial visit. For messages pass just the later saved
    /// block and prior final live, not the restored prelude or first core input.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_depth(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        blocks: Option<&MlxBuffer>,
        live: &MlxBuffer,
        queries: &MlxBuffer,
        result: &MlxBuffer,
    ) -> Result<()> {
        let n = self.rows();
        let mut p = self.p;
        let [s @ (1 | 3 | 4), W] = *queries.shape() else {
            return Err(error("invalid depth queries"));
        };
        let bank = if let Some(x) = blocks {
            let [m @ 1..=4, _, W] = *x.shape() else {
                return Err(error("invalid completed blocks"));
            };
            p.count = m as u32;
            f(x, &[m, n, W])?
        } else {
            f(live, &[n, W])?
        };
        if s == 4 && p.count != 1 {
            return Err(error("messages require two bank entries"));
        }
        let args = [
            bank,
            f(live, &[n, W])?,
            f(queries, &[s, W])?,
            out(result, &[s, n, W])?,
        ];
        check(e, d, &args)?;
        encode(
            e,
            pipeline(r, d, DEPTH, 256, 0)?,
            &args,
            &p,
            MTLSize::new(s as u64, n as u64, 1),
            256,
        );
        Ok(())
    }
    /// Normalize depth streams for projections. F32 states `[A,R,2304]` and
    /// BF16 gamma `[A,2304]`, A=1 or 3. With messages, compute the rank-64
    /// gates entirely in F32 before learned RMS. A single local mix broadcasts
    /// across three distinct gates. Output F32 `[S,R,2304]` widened from BF16;
    /// without messages S=A. Use A=1 also for first/terminal and MLP streams.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_inputs(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        states: &MlxBuffer,
        gamma: &MlxBuffer,
        messages: Option<&Messages<'_>>,
        result: &MlxBuffer,
    ) -> Result<()> {
        let [a @ (1 | 3), _, W] = *states.shape() else {
            return Err(error("invalid depth streams"));
        };
        let n = self.rows();
        let mut p = self.p;
        p.count = a as u32;
        let state = f(states, &[a, n, W])?;
        let scale = b(gamma, &[a, W])?;
        let Some(m) = messages else {
            let args = [state, scale, state, state, out(result, &[a, n, W])?];
            check(e, d, &args)?;
            encode(
                e,
                pipeline(r, d, NORM, 256, 0)?,
                &args,
                &p,
                MTLSize::new(a as u64, n as u64, 1),
                256,
            );
            return Ok(());
        };
        let [s @ (1 | 3), _, W] = *m.mixed.shape() else {
            return Err(error("invalid message streams"));
        };
        if s < a {
            return Err(error("missing message gate"));
        }
        let msg = f(m.mixed, &[s, n, W])?;
        let down = b(m.down, &[s, 64, 2 * W])?;
        let up = b(m.forget_gain, &[s, 2 * W, 64])?;
        let pair = out(m.pair, &[s, n, 2 * W])?;
        let mid = out(m.mid, &[s, n, 64])?;
        let dst = out(result, &[s, n, W])?;
        check(e, d, &[state, scale, msg, down, up, pair, mid, dst])?;
        if [down, up].iter().any(|x| x.range.0 % 8 != 0)
            || [pair, mid].iter().any(|x| x.range.0 % 16 != 0)
        {
            return Err(error("unaligned message projection"));
        }
        let gemv = if n < 4 {
            dense_gemv_bf16_f32
        } else {
            dense_gemv_bf16_f32_tiled4
        };
        let (name, shared) = if n < 4 {
            ("hf2q_dense_gemv_bf16_f32_4", 256)
        } else {
            ("hf2q_dense_gemv_bf16_f32_r1_4", 1024)
        };
        pipeline(r, d, name, 128, shared)?;
        p.stage = 1;
        p.streams = s as u32;
        encode(
            e,
            pipeline(r, d, NORM, 256, 0)?,
            &[state, scale, msg, state, pair],
            &p,
            MTLSize::new((2 * s) as u64, n as u64, 1),
            256,
        );
        for (weight, input, output, k, cols) in
            [(down, pair, mid, 4608, 64), (up, mid, pair, 64, 4608)]
        {
            capture(
                e,
                &[
                    weight,
                    Arg {
                        read: true,
                        write: false,
                        ..input
                    },
                    output,
                ],
            );
            gemv(
                e,
                r,
                d,
                weight.buf,
                input.buf,
                output.buf,
                &DenseMmBf16F32Params {
                    m: n as u32,
                    n: cols,
                    k,
                    src0_batch: s as u32,
                    src1_batch: s as u32,
                },
            )?;
            e.memory_barrier();
        }
        p.stage = 2;
        encode(
            e,
            pipeline(r, d, NORM, 256, 0)?,
            &[
                state,
                scale,
                msg,
                Arg {
                    read: true,
                    write: false,
                    ..pair
                },
                dst,
            ],
            &p,
            MTLSize::new(s as u64, n as u64, 1),
            256,
        );
        Ok(())
    }
}
