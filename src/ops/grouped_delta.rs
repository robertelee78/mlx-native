//! Four-stream gated residuals, per-stream embedding gates and consecutive-head
//! delta rule. All tensors are contiguous, row-major, without a batch dimension.
//! BF16 mode rounds at the individual activation and projection boundaries;
//! F32 mode keeps them wide. No implicit prenorm, folded weights or state transpose.
//!
//! The caller owns all scratch and the two disjoint state generations. Encode a
//! barrier between dependent calls; retain all bindings until completion. A
//! failed preflight encodes nothing. No host reads of GPU-produced tensor data.

use crate::device::metal_device_registry_id;
use crate::{
    CommandEncoder, DType, KernelArg, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result,
};
use metal::{ComputePipelineState, MTLSize};

pub mod single;

/// Maximum physical window. Longer sequences carry the previous final state.
pub const MAX_ROWS: u32 = 256;
/// Full post-token F32 snapshots cost 2 MiB per physical row.
pub const MAX_CAPTURE_ROWS: u32 = 16;

/// One contiguous run of real rows in a physically padded window. `valid=0`
/// emits zeros and preserves history. Padding is never a state transition.
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub len: u32,
    pub first: u32,
    pub valid: u32,
}

impl Rows {
    pub fn full(len: u32) -> Self {
        Self {
            len,
            first: 0,
            valid: len,
        }
    }

    fn params(self, width: usize, flags: u32) -> Result<[u32; 5]> {
        if !(1..=MAX_ROWS).contains(&self.len)
            || self.first > self.len
            || self.valid > self.len - self.first
        {
            return Err(invalid("invalid window or padding"));
        }
        Ok([
            self.len,
            self.first,
            self.first + self.valid,
            width as u32,
            flags,
        ])
    }
}

#[derive(Clone, Copy)]
enum Op {
    Norm,
    Down,
    Read,
    Write,
    Ple,
    Conv,
    Gates,
    Scan,
    Gate,
}

pub(crate) const KERNELS: [[&str; 2]; 9] = [
    ["grouped_delta_norm_f32", "grouped_delta_norm_bf16"],
    ["grouped_delta_down_f32", "grouped_delta_down_bf16"],
    ["grouped_delta_read_f32", "grouped_delta_read_bf16"],
    ["grouped_delta_write_f32", "grouped_delta_write_bf16"],
    ["grouped_delta_ple_f32", "grouped_delta_ple_bf16"],
    ["grouped_delta_conv_f32", "grouped_delta_conv_bf16"],
    ["grouped_delta_gates_f32", "grouped_delta_gates_bf16"],
    ["grouped_delta_scan_f32", "grouped_delta_scan_bf16"],
    ["grouped_delta_gate_f32", "grouped_delta_gate_bf16"],
];
pub(crate) const RESIDUAL_ROWS: [&str; 8] = [
    "grouped_delta_down_rows_bf16",
    "grouped_delta_read_rows_bf16",
    "grouped_delta_write_norm_bf16",
    "grouped_delta_down_fixed_bf16",
    "grouped_delta_read_fixed_bf16",
    "grouped_delta_ple_add_bf16",
    "grouped_delta_scan_wide",
    "grouped_delta_scan_short",
];

fn invalid(reason: &'static str) -> MlxError {
    MlxError::InvalidArgument(format!("grouped_delta: {reason}"))
}

fn pipeline<'a>(
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    op: Op,
    dtype: DType,
) -> Result<&'a ComputePipelineState> {
    let name = KERNELS[op as usize][usize::from(dtype == DType::BF16)];
    named_pipeline(registry, device, name)
}

fn named_pipeline<'a>(
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    name: &'static str,
) -> Result<&'a ComputePipelineState> {
    let metal = device.metal_device();
    let p = registry.get_pipeline(name, metal)?;
    if p.thread_execution_width() != 32
        || p.max_total_threads_per_threadgroup() < 256
        || p.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(MlxError::Unavailable {
            feature: name,
            reason: "requires SIMD32 and 256-thread groups within device memory limits",
        });
    }
    Ok(p)
}

// N is fixed at each call. Compare actual windows, not Metal handles: aliases
// include overlapping slices as well as separate no-copy views of the same pages.
fn check<const N: usize>(
    encoder: &CommandEncoder,
    device: &MlxDevice,
    dtype: DType,
    tensors: [(&MlxBuffer, DType, &[usize], bool); N],
) -> Result<()> {
    if !matches!(dtype, DType::BF16 | DType::F32) {
        return Err(MlxError::UnsupportedDtype(format!(
            "grouped_delta: {dtype}"
        )));
    }
    let id = device.registry_id();
    if encoder.device_registry_id() != id {
        return Err(invalid("encoder device mismatch"));
    }
    let mut spans = [(0, 0, false); N];
    for (i, (b, ty, shape, write)) in tensors.into_iter().enumerate() {
        // Every expected dimension is a validated window or a fixed kernel dimension.
        let bytes = shape.iter().product::<usize>() * ty.size_of();
        let offset = b.byte_offset() as usize;
        let base = b.contents_ptr() as usize;
        if b.dtype() != ty {
            return Err(MlxError::UnsupportedDtype(format!(
                "grouped_delta binding {i}: expected {ty}, got {}",
                b.dtype()
            )));
        }
        if b.shape() != shape
            || b.data_byte_len() != bytes
            || offset.checked_add(bytes).is_none_or(|n| n > b.byte_len())
            || offset % 4 != 0
            || base == 0
            || base % 4 != 0
            || metal_device_registry_id(b.metal_buffer().device()) != id
            || (write && (!b.is_cpu_writable() || b.is_file_backed()))
        {
            return Err(MlxError::InvalidArgument(format!(
                "grouped_delta binding {i}: expected {shape:?}, aligned, device-local{}",
                if write {
                    " writable storage"
                } else {
                    " storage"
                }
            )));
        }
        let start = base
            .checked_add(offset)
            .ok_or_else(|| invalid("address overflow"))?;
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| invalid("extent overflow"))?;
        if spans[..i]
            .iter()
            .any(|&(a, z, w)| (w || write) && a < end && start < z)
        {
            return Err(invalid("overlapping write"));
        }
        spans[i] = (start, end, write);
    }
    Ok(())
}

fn launch(
    enc: &mut CommandEncoder,
    pipeline: &ComputePipelineState,
    params: &[u32; 5],
    bufs: &[&MlxBuffer],
    groups: usize,
    rows: usize,
) {
    launch_grid(enc, pipeline, params, bufs, groups, rows, 256);
}

fn launch_grid(
    enc: &mut CommandEncoder,
    pipeline: &ComputePipelineState,
    params: &[u32; 5],
    bufs: &[&MlxBuffer],
    groups: usize,
    rows: usize,
    threads: u64,
) {
    let mut args: [_; 10] =
        std::array::from_fn(|_| (0, KernelArg::Bytes(bytemuck::bytes_of(params))));
    for (i, b) in bufs.iter().enumerate() {
        args[i + 1] = ((i + 1) as u64, KernelArg::Buffer(b));
    }
    enc.encode_threadgroups_with_args(
        pipeline,
        &args[..=bufs.len()],
        MTLSize::new(groups as u64, rows as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
}

// The short profile is the independent checkpoint-scale arithmetic control.
fn profile(x: &MlxBuffer) -> Result<(usize, usize)> {
    match x.shape() {
        [_, 8192] => Ok((2048, 256)),
        [_, 64] => Ok((16, 4)),
        _ => Err(invalid("expected four streams of 2048 or 16")),
    }
}

/// Raw zero-centered `norm[4H]`, `down[R,4H]`, `up[4H,R]`. `H,R` are
/// 2048,256 or 16,4. `injection` pairs `weight[4,4H]` with `out[T,4]`;
/// omit it for the separately weighted final collapse.
#[derive(Clone, Copy)]
pub struct ResidualRead<'a> {
    pub input: &'a MlxBuffer,
    pub norm: &'a MlxBuffer,
    pub down: &'a MlxBuffer,
    pub up: &'a MlxBuffer,
    pub injection: Option<(&'a MlxBuffer, &'a MlxBuffer)>,
    /// Scratch `[T,4H]` and `[T,R]`. No expanded up-projection scratch.
    pub normalized: &'a MlxBuffer,
    pub low: &'a MlxBuffer,
    pub mixed: &'a MlxBuffer,
}
/// Optional inputs to the preceding residual write. When provided the
/// following read's input is a destination, not an initialized source.
#[derive(Clone, Copy)]
pub struct ResidualWrite<'a> {
    pub original: &'a MlxBuffer,
    pub injection: &'a MlxBuffer,
    pub branch: &'a MlxBuffer,
}

/// Read `[T,4H]` into `[T,H]` and optional injection coefficients. Leaves
/// the original unnormalized input intact for the subsequent branch write.
pub fn dispatch_residual_read(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: ResidualRead<'_>,
) -> Result<()> {
    residual_read(enc, reg, dev, rows, a, None, Reduction::Standard)
}

/// Share weight reads over groups of four BF16 rows. Active and padded
/// rows have the same ownership and scalar reduction as the untiled path.
pub fn dispatch_residual_read_rows(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: ResidualRead<'_>,
) -> Result<()> {
    residual_read(enc, reg, dev, rows, a, None, Reduction::Tiled)
}

/// Select fixed 2048-by-256 reductions without changing lane or storage order.
pub fn dispatch_residual_fixed(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: ResidualRead<'_>,
    preceding: Option<ResidualWrite<'_>>,
) -> Result<()> {
    residual_read(enc, reg, dev, rows, a, preceding, Reduction::Fixed)
}

enum Reduction {
    Standard,
    Tiled,
    Fixed,
}

fn residual_read(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: ResidualRead<'_>,
    preceding: Option<ResidualWrite<'_>>,
    reduction: Reduction,
) -> Result<()> {
    let (h, r) = profile(a.input)?;
    if preceding.is_some() && (h != 2048 || a.input.dtype() != DType::BF16) {
        return Err(invalid("combined residual requires BF16 width 2048"));
    }
    let t = rows.len as usize;
    let d = a.input.dtype();
    let p = rows.params(h, u32::from(a.injection.is_some()))?;
    let weight_shape = [4, 4 * h];
    let coeff_shape = [t, 4];
    let original_shape = [t, 4 * h];
    let branch_shape = [t, h];
    check(
        enc,
        dev,
        d,
        [
            (a.input, d, &[t, 4 * h], preceding.is_some()),
            (a.norm, d, &[4 * h], false),
            (a.down, d, &[r, 4 * h], false),
            (a.up, d, &[4 * h, r], false),
            (a.normalized, d, &[t, 4 * h], true),
            (a.low, d, &[t, r], true),
            (a.mixed, d, &[t, h], true),
            a.injection
                .map_or((a.norm, d, &[4 * h][..], false), |(w, _)| {
                    (w, d, &weight_shape[..], false)
                }),
            a.injection
                .map_or((a.norm, d, &[4 * h][..], false), |(_, o)| {
                    (o, d, &coeff_shape[..], true)
                }),
            preceding.map_or((a.norm, d, &[4 * h][..], false), |v| {
                (v.original, d, &original_shape[..], false)
            }),
            preceding.map_or((a.norm, d, &[4 * h][..], false), |v| {
                (v.injection, d, &coeff_shape[..], false)
            }),
            preceding.map_or((a.norm, d, &[4 * h][..], false), |v| {
                (v.branch, d, &branch_shape[..], false)
            }),
        ],
    )?;
    let norm = if preceding.is_some() {
        named_pipeline(reg, dev, "grouped_delta_write_norm_bf16")?
    } else {
        pipeline(reg, dev, Op::Norm, d)?
    }
    .clone();
    let full = d == DType::BF16 && h == 2048;
    let wide = full && t >= 4 && matches!(reduction, Reduction::Tiled);
    let fixed = full && matches!(reduction, Reduction::Fixed);
    let (down, down_rows) = if fixed {
        (named_pipeline(reg, dev, RESIDUAL_ROWS[3])?.clone(), t)
    } else if wide {
        (
            named_pipeline(reg, dev, RESIDUAL_ROWS[0])?.clone(),
            t.div_ceil(4),
        )
    } else {
        (pipeline(reg, dev, Op::Down, d)?.clone(), t)
    };
    let (read, read_rows) = if fixed {
        (named_pipeline(reg, dev, RESIDUAL_ROWS[4])?, t)
    } else if wide {
        (named_pipeline(reg, dev, RESIDUAL_ROWS[1])?, t.div_ceil(4))
    } else {
        (pipeline(reg, dev, Op::Read, d)?, t)
    };
    let (weight, inject) = a.injection.unwrap_or((a.norm, a.low));
    if let Some(w) = preceding {
        launch(
            enc,
            &norm,
            &p,
            &[
                w.original,
                w.injection,
                w.branch,
                a.input,
                a.norm,
                a.normalized,
            ],
            4,
            t,
        );
    } else {
        launch(enc, &norm, &p, &[a.input, a.norm, a.normalized], 4, t);
    }
    enc.memory_barrier();
    launch(
        enc,
        &down,
        &p,
        &[a.normalized, a.down, weight, a.low, inject],
        (r + 4 * p[4] as usize).div_ceil(8),
        down_rows,
    );
    enc.memory_barrier();
    launch(
        enc,
        read,
        &p,
        &[a.normalized, a.low, a.up, a.mixed],
        h / 8,
        read_rows,
    );
    Ok(())
}

/// `out[T,4H] = original + round(injection[T,4] * branch[T,H])`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_residual_write(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    original: &MlxBuffer,
    injection: &MlxBuffer,
    branch: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    let (h, _) = profile(original)?;
    let t = rows.len as usize;
    let d = original.dtype();
    let p = rows.params(h, 0)?;
    check(
        enc,
        dev,
        d,
        [
            (original, d, &[t, 4 * h], false),
            (injection, d, &[t, 4], false),
            (branch, d, &[t, h], false),
            (out, d, &[t, 4 * h], true),
        ],
    )?;
    launch(
        enc,
        pipeline(reg, dev, Op::Write, d)?,
        &p,
        &[original, injection, branch, out],
        (4 * h).div_ceil(256),
        t,
    );
    Ok(())
}

/// Projected key and original query `[T,4H]`, shared projected value `[T,H]`.
/// All three `[4H]` norm weights are zero-centered. Outputs are `[T,4H]`.
#[derive(Clone, Copy)]
pub struct PleGate<'a> {
    pub key: &'a MlxBuffer,
    pub query: &'a MlxBuffer,
    pub value: &'a MlxBuffer,
    pub norm_key: &'a MlxBuffer,
    pub norm_query: &'a MlxBuffer,
    pub norm_conv: &'a MlxBuffer,
    pub gated: &'a MlxBuffer,
    pub normalized: &'a MlxBuffer,
}

/// Signed-square-root sigmoid gate and normalized convolution inputs.
pub fn dispatch_ple_gate(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: PleGate<'_>,
) -> Result<()> {
    let (h, _) = profile(a.query)?;
    let t = rows.len as usize;
    let d = a.query.dtype();
    let p = rows.params(h, 0)?;
    check(
        enc,
        dev,
        d,
        [
            (a.key, d, &[t, 4 * h], false),
            (a.query, d, &[t, 4 * h], false),
            (a.value, d, &[t, h], false),
            (a.norm_key, d, &[4 * h], false),
            (a.norm_query, d, &[4 * h], false),
            (a.norm_conv, d, &[4 * h], false),
            (a.gated, d, &[t, 4 * h], true),
            (a.normalized, d, &[t, 4 * h], true),
        ],
    )?;
    launch(
        enc,
        pipeline(reg, dev, Op::Ple, d)?,
        &p,
        &[
            a.key,
            a.query,
            a.value,
            a.norm_key,
            a.norm_query,
            a.norm_conv,
            a.gated,
            a.normalized,
        ],
        4,
        t,
    );
    Ok(())
}

/// Four taps `[channels,4]` oldest first. `input` and `output` are `[T,channels]`.
/// With `ple_gated`, add the SiLU of a dilation-3 convolution to those gated
/// values (history `[channels,9]`). Otherwise apply ordinary QKV convolution
/// and SiLU (history `[8192,4]`, including the last consumed row). Histories
/// are channel-major oldest first, matching the external cache layout.
#[derive(Clone, Copy)]
pub struct CausalConv<'a> {
    pub input: &'a MlxBuffer,
    pub weight: &'a MlxBuffer,
    pub ple_gated: Option<&'a MlxBuffer>,
    pub history: &'a MlxBuffer,
    pub next_history: &'a MlxBuffer,
    pub output: &'a MlxBuffer,
}

pub fn dispatch_causal_conv(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: CausalConv<'_>,
) -> Result<()> {
    convolution(enc, reg, dev, rows, a, false)
}

/// Add the already-rounded PLE result into a live BF16 residual in place.
/// The preceding query read must finish first. Inactive rows are zeroed.
pub fn dispatch_ple_accumulate(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: CausalConv<'_>,
) -> Result<()> {
    if a.ple_gated.is_none() || a.input.dtype() != DType::BF16 {
        return Err(invalid("PLE residual needs BF16 gate"));
    }
    convolution(enc, reg, dev, rows, a, true)
}

fn convolution(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: CausalConv<'_>,
    accumulate: bool,
) -> Result<()> {
    let c = if a.ple_gated.is_some() {
        4 * profile(a.input)?.0
    } else {
        8192
    };
    let history = if a.ple_gated.is_some() { 9 } else { 4 };
    let t = rows.len as usize;
    let d = a.input.dtype();
    let p = rows.params(c, history as u32)?;
    let add = a.ple_gated.unwrap_or(a.input);
    check(
        enc,
        dev,
        d,
        [
            (a.input, d, &[t, c], false),
            (a.weight, d, &[c, 4], false),
            (add, d, &[t, c], false),
            (a.history, d, &[c, history], false),
            (a.next_history, d, &[c, history], true),
            (a.output, d, &[t, c], true),
        ],
    )?;
    launch(
        enc,
        if accumulate {
            named_pipeline(reg, dev, RESIDUAL_ROWS[5])?
        } else {
            pipeline(reg, dev, Op::Conv, d)?
        },
        &p,
        &[a.input, a.weight, add, a.history, a.next_history, a.output],
        c.div_ceil(256),
        t,
    );
    Ok(())
}

/// Unfolded model parameters `[32]`, projected logits `[T,32]` and F32
/// `[T,32]` outputs. Beta rounds to the logits dtype before widening.
#[derive(Clone, Copy)]
pub struct DeltaGates<'a> {
    pub a: &'a MlxBuffer,
    pub b: &'a MlxBuffer,
    pub a_log: &'a MlxBuffer,
    pub dt_bias: &'a MlxBuffer,
    pub log_decay: &'a MlxBuffer,
    pub beta: &'a MlxBuffer,
}

pub fn dispatch_delta_gates(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: DeltaGates<'_>,
) -> Result<()> {
    let t = rows.len as usize;
    let d = a.a.dtype();
    let p = rows.params(0, 0)?;
    check(
        enc,
        dev,
        d,
        [
            (a.a, d, &[t, 32], false),
            (a.b, d, &[t, 32], false),
            (a.a_log, d, &[32], false),
            (a.dt_bias, d, &[32], false),
            (a.log_decay, DType::F32, &[t, 32], true),
            (a.beta, DType::F32, &[t, 32], true),
        ],
    )?;
    launch(
        enc,
        pipeline(reg, dev, Op::Gates, d)?,
        &p,
        &[a.a, a.b, a.a_log, a.dt_bias, a.log_decay, a.beta],
        t.div_ceil(8),
        1,
    );
    Ok(())
}

/// Post-convolution Q,K,V, without normalization or explicit head expansion.
#[derive(Clone, Copy)]
pub enum Qkv<'a> {
    /// `[T,8192]` = Q2048 | K2048 | V4096.
    Packed(&'a MlxBuffer),
    /// `[T,16,128]`, `[T,16,128]`, `[T,32,128]`.
    Split(&'a MlxBuffer, &'a MlxBuffer, &'a MlxBuffer),
}

/// Negative log-domain decay and beta are F32 `[T,32]`. Both states are
/// F32 `[32,K=128,V=128]`. `output[T,32,128]` has the input activation type.
#[derive(Clone, Copy)]
pub struct DeltaScan<'a> {
    pub qkv: Qkv<'a>,
    pub log_decay: &'a MlxBuffer,
    pub beta: &'a MlxBuffer,
    pub initial: &'a MlxBuffer,
    pub state: &'a MlxBuffer,
    pub output: &'a MlxBuffer,
    /// Optional F32 `[T,32,128,128]` after each physical row (including unchanged padding).
    pub capture: Option<&'a MlxBuffer>,
}

/// One ordered scan for chunk, single-row decode and captured verification.
/// Value head `v` uses `v/2`; prediction is after decay, read is after update.
pub fn dispatch_delta_scan(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: DeltaScan<'_>,
) -> Result<()> {
    delta_scan(enc, reg, dev, rows, a, false)
}

/// Select the packed BF16 grid only for full windows with no tape. All
/// other inputs retain exact padding, capture and split-tensor semantics.
pub fn dispatch_delta_grid(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: DeltaScan<'_>,
) -> Result<()> {
    delta_scan(enc, reg, dev, rows, a, rows.len > 1)
}

fn delta_scan(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    rows: Rows,
    a: DeltaScan<'_>,
    specialize: bool,
) -> Result<()> {
    if a.capture.is_some() && rows.len > MAX_CAPTURE_ROWS {
        return Err(invalid("snapshot window exceeds bound"));
    }
    let t = rows.len as usize;
    let (q, k, v, packed) = match a.qkv {
        Qkv::Packed(x) => (x, x, x, true),
        Qkv::Split(q, k, v) => (q, k, v, false),
    };
    let d = q.dtype();
    let p = rows.params(0, u32::from(packed) | (u32::from(a.capture.is_some()) << 1))?;
    let packed_dims = [t, 8192];
    let q_dims = [t, 16, 128];
    let v_dims = [t, 32, 128];
    let snapshot_dims = [t, 32, 128, 128];
    let q_shape: &[usize] = if packed { &packed_dims } else { &q_dims };
    let v_shape: &[usize] = if packed { q_shape } else { &v_dims };
    let snapshot_shape: &[usize] = if a.capture.is_some() {
        &snapshot_dims
    } else {
        &[32, 128, 128]
    };
    let f = DType::F32;
    check(
        enc,
        dev,
        d,
        [
            (q, d, q_shape, false),
            (k, d, q_shape, false),
            (v, d, v_shape, false),
            (a.log_decay, f, &[t, 32], false),
            (a.beta, f, &[t, 32], false),
            (a.initial, f, &[32, 128, 128], false),
            (a.state, f, &[32, 128, 128], true),
            (a.output, d, &[t, 32, 128], true),
            (
                a.capture.unwrap_or(a.initial),
                f,
                snapshot_shape,
                a.capture.is_some(),
            ),
        ],
    )?;
    let (pipeline, simds) = if specialize
        && d == DType::BF16
        && packed
        && a.capture.is_none()
        && rows.valid == rows.len
    {
        let (id, n) = if t <= 4 { (7, 4) } else { (6, 2) };
        (named_pipeline(reg, dev, RESIDUAL_ROWS[id])?, n)
    } else {
        (pipeline(reg, dev, Op::Scan, d)?, 8)
    };
    launch_grid(
        enc,
        pipeline,
        &p,
        &[
            q,
            k,
            v,
            a.log_decay,
            a.beta,
            a.initial,
            a.state,
            a.output,
            a.capture.unwrap_or(a.state),
        ],
        32 / simds,
        32,
        (simds * 32) as u64,
    );
    Ok(())
}

/// One-centered `weight[128]`; normalize, round, multiply and round, then
/// apply F32 sigmoid(Z) and round. `x`, `z`, `out` are flattened head rows
/// `[N,128]` (a `[T,32,128]` scan output may be reshaped without copying).
pub fn dispatch_output_gate(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    dev: &MlxDevice,
    x: &MlxBuffer,
    z: &MlxBuffer,
    weight: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    let [n, 128] = *x.shape() else {
        return Err(invalid("expected [N,128]"));
    };
    if !(1..=MAX_ROWS as usize * 32).contains(&n) {
        return Err(invalid("head row count exceeds bound"));
    }
    let d = x.dtype();
    check(
        enc,
        dev,
        d,
        [
            (x, d, &[n, 128], false),
            (z, d, &[n, 128], false),
            (weight, d, &[128], false),
            (out, d, &[n, 128], true),
        ],
    )?;
    launch(
        enc,
        pipeline(reg, dev, Op::Gate, d)?,
        &[n as u32, 0, 0, 0, 0],
        &[x, z, weight, out],
        n.div_ceil(8),
        1,
    );
    Ok(())
}
