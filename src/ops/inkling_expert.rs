//! Packed expert inference primitives. No weight expansion, host readback, graph
//! policy or host activation packing. This is the per-token candidate arithmetic,
//! not a claim of training equivalence. The ordinary packed matmuls do not
//! consume separate activation planes or apply both F32 factors before the dot.
//!
//! Rows are lane-major. Invalid tails are zeroed without reading their inputs.
//! Routes are in **score** order; slotted tensors are flattened `[R*S,N]` in
//! increasing **logical expert id** order (S=1 or 8), independent of bank order.
//! All buffers are contiguous, caller-owned and retained through completion.
//! Order external producers before dispatch. Each public operation ends with a barrier.
//! Initialize `status: U32[1]` to zero before the chain and check it after
//! completion. Any nonzero value invalidates the entire chain: malformed active
//! codes, factors, routes, nonfinite arithmetic and BF16 overflow atomically OR
//! an error bit. No dispatch clears it. Metadata errors fail before encoding.

use super::inkling_activation as aq;
use crate::device::metal_device_registry_id;
use crate::encoder::{CommandEncoder, KernelArg, MemRange};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result};
use metal::MTLSize;

const ROUTER: &str = "inkling_expert_router";
const TOP8: &str = "inkling_expert_top8";
const NV_MV: &str = "inkling_expert_nvfp4_mv";
const NV_MM: &str = "inkling_expert_nvfp4_mm";
const MX_MV: &str = "inkling_expert_mxfp8_mv";
const MX_MM: &str = "inkling_expert_mxfp8_mm";
const NV_ORDERED_MV: &str = "inkling_expert_nvfp4_ordered_mv";
const NV_ROW8: &str = "inkling_expert_nvfp4_row8";
const PANEL_ROW8: &str = "inkling_expert_panel_row8";
const RECONSTRUCTED: &str = "inkling_expert_reconstructed";
const PANEL_ROWS8: &str = "inkling_expert_panel_rows8";
const PANEL_MIXED: &str = "inkling_expert_panel_mixed";
const PANEL_GROUPED: &str = "inkling_expert_panel_packed";
const TILE_MAP: &str = "inkling_expert_tensor_gather";
pub(crate) const TILE_DOT: &str = "inkling_expert_tensor_dot";
const NV_ORDERED_MM: &str = "inkling_expert_nvfp4_ordered_mm";
const MX_ROWS4: &str = "inkling_expert_mxfp8_rows4";
const MX_PANEL_ROWS: &str = "inkling_expert_mxfp8_panel_rows";
const MX_PANEL_GROUPED: &str = "inkling_expert_mxfp8_panel_grouped";
const MX_PANEL_PREPARED: &str = "inkling_expert_mxfp8_panel_prepared";
const MX_ORDERED_MV: &str = "inkling_expert_mxfp8_ordered_mv";
const MX_ORDERED_MM: &str = "inkling_expert_mxfp8_ordered_mm";
const NV_GATHER: &str = "inkling_expert_nvfp4_gather";
const MX_GATHER: &str = "inkling_expert_mxfp8_gather";
const MX_STAGE: &str = "inkling_expert_mxfp8_stage";
const MX_PREPARED: &str = "inkling_expert_mxfp8_prepared";
const MX_GROUPED: &str = "inkling_expert_mxfp8_grouped";
const NV_GROUPED: &str = "inkling_expert_nvfp4_grouped";
const SWIGLU: &str = "inkling_expert_swiglu";
const REDUCE: &str = "inkling_expert_reduce";
pub(crate) const KERNELS: &[&str] = &[
    ROUTER,
    TOP8,
    NV_MV,
    NV_MM,
    MX_MV,
    MX_MM,
    NV_ORDERED_MV,
    NV_ROW8,
    PANEL_ROW8,
    RECONSTRUCTED,
    PANEL_ROWS8,
    PANEL_MIXED,
    PANEL_GROUPED,
    TILE_MAP,
    NV_ORDERED_MM,
    MX_ROWS4,
    MX_PANEL_ROWS,
    MX_PANEL_GROUPED,
    MX_PANEL_PREPARED,
    MX_ORDERED_MV,
    MX_ORDERED_MM,
    NV_GATHER,
    NV_GROUPED,
    MX_GATHER,
    MX_STAGE,
    MX_GROUPED,
    MX_PREPARED,
    SWIGLU,
    REDUCE,
];
pub(crate) const SOURCE: &str = concat!(
    include_str!("../shaders/inkling_expert.h"),
    include_str!("../shaders/inkling_expert.metal")
);
pub(crate) const TENSOR_SOURCE: &str = concat!(
    include_str!("../shaders/inkling_expert.h"),
    include_str!("../shaders/inkling_expert_tensor.metal")
);

/// Activation codes are **not** GGUF rows. For A activation rows, NV uses
/// U8 `[A,K/2]` (low nibble even), U8 `[A,K/16]`, F32 `[A]` outer; MX uses
/// U8 `[A,K]`, U8 `[A,K/32]`, no outer. A=R for broadcast, R*S for W2.
#[derive(Clone, Copy)]
pub struct Activation<'a> {
    /// Packed codes, or F32 `[A,K]` values from the matching NVFP4 producer
    /// for one ordered top-eight W13Split or W2 panel projection.
    pub codes: &'a MlxBuffer,
    pub scales: &'a MlxBuffer,
    pub outer: Option<&'a MlxBuffer>,
}

/// Reusable storage for a fully active top-eight W13 or W2 projection.
/// One workspace can serve both projections in order, never concurrently.
#[derive(Clone, Copy)]
pub struct GroupedScratch<'a> {
    /// U32[MAP_WORDS] scratch for tile and sorted slot routing.
    pub map: &'a MlxBuffer,
    /// F32[R*8,1152] activation scratch, required for NV pairs. For MX,
    /// supply it to stage decoded rows once, or omit it to decode inline.
    pub pairs: Option<&'a MlxBuffer>,
}

impl GroupedScratch<'_> {
    pub const MAP_WORDS: usize = 1 + 1024 * 6;
}

/// Physical bank `U8[P,N,row_bytes]`, including the expert axis when P=1.
///
/// Ordered top-eight projections (including grouped dispatch) also accept
/// four-column NVFP4 or MXFP8 panels. Use contiguous, four-byte-aligned U8
/// `[P,W/4,B,4]` with byte strides `[W*B,4*B,4,1]`. The last axis holds
/// four consecutive output columns. NV uses wire byte order. Each MX block
/// stores its 32 codes first and its original exponent last.
///
/// * [`Projection::W2`]: W=2304, B=648 (NV) or 1188 (MX). Panel j holds columns 4j..4j+4.
/// * [`Projection::W13Split`]: both halves must be panels, W=1152, B=1296 (NV) or 2376 (MX).
///   For each physical expert concatenate the panels in `gate` then `up`
///   order. Global panel j holds `[gate(2j), up(2j), gate(2j+1), up(2j+1)]`.
///   Thus **both** buffers contain both projections. NV factors still belong
///   to the logical projections: use `gate.factors[p]` on even columns and
///   `up.factors[p]` on odd columns in either buffer. They may be shared.
///
/// Both halves and their factors use the same physical-to-logical expert
/// map. The caller supplies this ordering; dispatch does not inspect bytes.
#[derive(Clone, Copy)]
pub enum Packed<'a> {
    /// Wire 40, 36 bytes per 64 values. Factors are direct binary32
    /// `amax / denominator` in physical order, F32 `[P]`.
    Nvfp4 {
        weights: &'a MlxBuffer,
        factors: &'a MlxBuffer,
    },
    /// Wire 43, 33 bytes per 32 values, one exponent per row block.
    Mxfp8(&'a MlxBuffer),
}

#[derive(Clone, Copy)]
pub enum Projection<'a> {
    /// Whole-block K, K and N in 1..=2304. Broadcast over selected experts.
    Linear(Packed<'a>),
    /// K=2304, N=2304, gate and up in alternating physical rows.
    W13(Packed<'a>),
    /// Two K=2304, N=1152 banks. Output is still interleaved.
    W13Split { gate: Packed<'a>, up: Packed<'a> },
    /// K=1152, N=2304. One activation row per selected expert.
    W2(Packed<'a>),
}

#[derive(Clone, Copy)]
pub enum Routing<'a> {
    /// One logical expert for every active input row.
    Single(u32),
    /// Distinct logical ids U32 `[R,8]`, as produced by [`Batch::dispatch_top8`].
    Top8(&'a MlxBuffer),
}

#[derive(Debug, Clone, Copy)]
pub struct Batch {
    stride: u32,
    rows: u32,
    valid: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    valid: [u32; 4],
    stride: u32,
    rows: u32,
    k: u32,
    n: u32,
    slots: u32,
    experts: u32,
    split: u32,
    slotted: u32,
    single: u32,
    bank: [u8; 128],
}

fn invalid(s: &str) -> MlxError {
    MlxError::InvalidArgument(format!("inkling_expert: {s}"))
}

#[derive(Clone, Copy)]
struct Arg<'a> {
    buffer: &'a MlxBuffer,
    range: MemRange,
    write: bool,
}
fn arg<'a>(x: &'a MlxBuffer, ty: DType, shape: &[usize], write: bool) -> Result<Arg<'a>> {
    let bytes = shape
        .iter()
        .try_fold(ty.size_of(), |a, &b| a.checked_mul(b))
        .ok_or_else(|| invalid("extent overflow"))?;
    let offset = usize::try_from(x.byte_offset()).map_err(|_| invalid("offset overflow"))?;
    let base = x.contents_ptr() as usize;
    let start = base
        .checked_add(offset)
        .ok_or_else(|| invalid("address overflow"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| invalid("end overflow"))?;
    if x.dtype() != ty
        || x.shape() != shape
        || x.data_byte_len() != bytes
        || base == 0
        || start % ty.size_of() != 0
        || offset % ty.size_of() != 0
        || offset.checked_add(bytes).is_none_or(|n| n > x.byte_len())
        || write && (x.is_file_backed() || !x.is_cpu_writable())
    {
        return Err(invalid(&format!(
            "expected aligned {} {ty} {shape:?} with exact extent, got {} {:?}",
            if write { "writable" } else { "readable" },
            x.dtype(),
            x.shape()
        )));
    }
    Ok(Arg {
        buffer: x,
        range: (start, end),
        write,
    })
}
fn matrix(x: &MlxBuffer) -> Result<(usize, usize)> {
    match x.shape() {
        &[m, n @ 1..=2304] => Ok((m, n)),
        _ => Err(invalid("expected a matrix of width 1..=2304")),
    }
}

fn checked_pipeline<'a>(
    r: &'a mut KernelRegistry,
    d: &MlxDevice,
    name: &str,
) -> Result<&'a metal::ComputePipelineState> {
    let metal = d.metal_device();
    let pipeline = r.get_pipeline(name, metal)?;
    let min_threads = if matches!(name, NV_GATHER | MX_GATHER | MX_STAGE | TILE_MAP) {
        128
    } else {
        32
    };
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < min_threads
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(invalid(
            "requires SIMD32 and sufficient threadgroup resources",
        ));
    }
    Ok(pipeline)
}

// Slot zero is the parameter record, slot one the read-modify-write status.
// Absent read-only shader arguments get inline aligned bytes, never unrelated
// buffer views with a different required alignment or hidden dependencies.
#[allow(clippy::too_many_arguments)]
fn encode(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    name: &str,
    p: &Params,
    status: &MlxBuffer,
    args: &[Option<Arg<'_>>],
    grid: MTLSize,
) -> Result<()> {
    encode_part(e, r, d, name, p, status, args, grid)?;
    e.memory_barrier();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_part(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    name: &str,
    p: &Params,
    status: &MlxBuffer,
    args: &[Option<Arg<'_>>],
    grid: MTLSize,
) -> Result<()> {
    let status = arg(status, DType::U32, &[1], true)?;
    let device = d.registry_id();
    if e.device_registry_id() != device {
        return Err(invalid("encoder device mismatch"));
    }
    let mut bindings: [_; 13] = std::array::from_fn(|i| (i as u64, KernelArg::Bytes(&[0; 4])));
    bindings[0].1 = KernelArg::Bytes(bytemuck::bytes_of(p));
    bindings[1].1 = KernelArg::Buffer(status.buffer);
    let check_device = |a: &Arg<'_>| {
        if metal_device_registry_id(a.buffer.metal_buffer().device()) == device {
            Ok(())
        } else {
            Err(invalid("buffer device mismatch"))
        }
    };
    check_device(&status)?;
    for (i, a) in args.iter().enumerate() {
        let Some(a) = a else { continue };
        check_device(a)?;
        for b in std::iter::once(&status).chain(args[..i].iter().flatten()) {
            if (a.write || b.write) && a.range.0 < b.range.1 && b.range.0 < a.range.1 {
                return Err(invalid("overlapping mutable ranges"));
            }
        }
        bindings[i + 2].1 = KernelArg::Buffer(a.buffer);
    }
    let pipeline = checked_pipeline(r, d, name)?;
    if e.is_capturing() {
        let ranges = |write| {
            std::iter::once(status.range)
                .chain(
                    args.iter()
                        .flatten()
                        .filter(move |a| a.write == write)
                        .map(|a| a.range),
                )
                .collect()
        };
        e.set_pending_buffer_ranges(ranges(false), ranges(true));
    }
    // The row-wise top-eight path shares an activation across four
    // SIMD groups of eight columns. The gather needs one thread per expert.
    let mut grid = grid;
    let groups = if matches!(name, NV_GATHER | MX_GATHER | MX_STAGE | TILE_MAP) {
        4
    } else if matches!(name, MX_ROWS4 | MX_PANEL_ROWS) {
        grid.width /= 4;
        1
    } else if name == TILE_DOT {
        // W2 has half the input width and uses two SIMDs for repairs.
        let groups = if p.slotted != 0 { 2 } else { 4 };
        groups.min(pipeline.max_total_threads_per_threadgroup() / 32)
    } else if name == PANEL_GROUPED {
        // Width counts four-column panels.
        let groups = 8.min(pipeline.max_total_threads_per_threadgroup() / 32);
        grid.width = grid.width.div_ceil(groups);
        groups
    } else if matches!(name, NV_ROW8 | PANEL_ROW8 | PANEL_ROWS8 | RECONSTRUCTED) {
        let preferred = if name == RECONSTRUCTED { 2 } else { 4 };
        let groups = preferred.min(pipeline.max_total_threads_per_threadgroup() / 32);
        grid.width = grid.width.div_ceil(8 * groups);
        groups
    } else if matches!(name, NV_ORDERED_MV | NV_ORDERED_MM | PANEL_MIXED) {
        let n = grid
            .width
            .min(16)
            .min(pipeline.max_total_threads_per_threadgroup() / 32);
        grid.width = grid.width.div_ceil(n);
        n
    } else {
        1
    };
    e.encode_threadgroups_with_args(
        pipeline,
        &bindings[..args.len() + 2],
        grid,
        MTLSize::new(32 * groups, 1, 1),
    );
    Ok(())
}

impl<'a> Packed<'a> {
    fn planes(self, nv: bool, shape: &[usize]) -> Result<(Arg<'a>, Option<Arg<'a>>)> {
        let (data, factor) = match self {
            Self::Nvfp4 { weights, factors } if nv => {
                (weights, Some(arg(factors, DType::F32, &[shape[0]], false)?))
            }
            Self::Mxfp8(data) if !nv => (data, None),
            _ => return Err(invalid("inconsistent bank codecs")),
        };
        let weights = arg(data, DType::U8, shape, false)?;
        if shape.len() == 4 && (weights.range.0 % 4 != 0 || data.byte_offset() % 4 != 0) {
            return Err(invalid("expert panel requires four-byte alignment"));
        }
        Ok((weights, factor))
    }
}

impl Batch {
    /// One to four lanes with nonempty combined valid prefixes; stride is the
    /// padded row count per lane, 1..=4096. R=stride*valid.len().
    pub fn new(stride: u32, valid: &[u32]) -> Result<Self> {
        if !(1..=4).contains(&valid.len())
            || !(1..=4096).contains(&stride)
            || valid.iter().all(|&v| v == 0)
            || valid.iter().any(|&v| v > stride)
        {
            return Err(invalid("invalid lane count, stride or valid prefixes"));
        }
        let mut batch = Self {
            stride,
            rows: stride * valid.len() as u32,
            valid: [0; 4],
        };
        batch.valid[..valid.len()].copy_from_slice(valid);
        Ok(batch)
    }
    fn params(&self, k: usize, n: usize, slots: usize) -> Params {
        Params {
            valid: self.valid,
            stride: self.stride,
            rows: self.rows,
            k: k as u32,
            n: n as u32,
            slots: slots as u32,
            experts: 0,
            split: 0,
            slotted: 0,
            single: 0,
            bank: [u8::MAX; 128],
        }
    }

    /// BF16 `[R,K]` input and `[E,K]` router to **unrounded** F32 `[R,E]`
    /// logits, E=8..=128. Products and reductions are F32, not BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_router(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        input: &MlxBuffer,
        router: &MlxBuffer,
        logits: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        let (experts, k) = matrix(router)?;
        if !(8..=128).contains(&experts) {
            return Err(invalid("router requires 8..=128 experts"));
        }
        let rows = self.rows as usize;
        encode(
            e,
            r,
            d,
            ROUTER,
            &self.params(k, experts, 1),
            status,
            &[
                Some(arg(input, DType::BF16, &[rows, k], false)?),
                Some(arg(router, DType::BF16, &[experts, k], false)?),
                Some(arg(logits, DType::F32, &[rows, experts], true)?),
            ],
            MTLSize::new(experts as u64, self.rows as u64, 1),
        )
    }

    /// Stable top eight by sigmoid(logits) + correction (lower id wins ties).
    /// Logits F32 `[R,E]`, correction F32 `[E]`. Writes U32 ids and normalized
    /// **uncorrected** F32 weights times eight, both `[R,8]` in score order.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_top8(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        logits: &MlxBuffer,
        bias: &MlxBuffer,
        ids: &MlxBuffer,
        weights: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        let (p, args) = self.top8_args(logits, bias, ids, weights)?;
        encode(
            e,
            r,
            d,
            TOP8,
            &p,
            status,
            &args,
            MTLSize::new(self.rows as u64, 1, 1),
        )
    }

    /// Select routes as in [Self::dispatch_top8] and pack the BF16 [R,2304]
    /// expert input independently under one output barrier. All bindings are
    /// disjoint except the shared atomic error word. Order the router first.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_top8_and_pack(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        logits: &MlxBuffer,
        bias: &MlxBuffer,
        ids: &MlxBuffer,
        weights: &MlxBuffer,
        input: &MlxBuffer,
        planes: aq::Planes<'_>,
        status: &MlxBuffer,
    ) -> Result<()> {
        let (p, args) = self.top8_args(logits, bias, ids, weights)?;
        if input.shape() != [self.rows as usize, 2304] {
            return Err(invalid("expected [tokens,2304] expert input"));
        }
        let lanes = (self.rows / self.stride) as usize;
        let q = aq::Batch::new(self.stride, &self.valid[..lanes])?;
        let pack = q.prepare(
            e,
            d,
            input,
            planes,
            status,
            &args.map(|a| a.unwrap().range),
            false,
        )?;
        let pipeline = pack.pipeline(r, d)?.clone();
        encode_part(
            e,
            r,
            d,
            TOP8,
            &p,
            status,
            &args,
            MTLSize::new(self.rows as u64, 1, 1),
        )?;
        pack.encode(e, &pipeline);
        Ok(())
    }

    fn top8_args<'a>(
        &self,
        logits: &'a MlxBuffer,
        bias: &'a MlxBuffer,
        ids: &'a MlxBuffer,
        weights: &'a MlxBuffer,
    ) -> Result<(Params, [Option<Arg<'a>>; 4])> {
        let (_, experts) = matrix(logits)?;
        if !(8..=128).contains(&experts) {
            return Err(invalid("top8 requires 8..=128 experts"));
        }
        let rows = self.rows as usize;
        Ok((
            self.params(0, experts, 8),
            [
                Some(arg(logits, DType::F32, &[rows, experts], false)?),
                Some(arg(bias, DType::F32, &[experts], false)?),
                Some(arg(ids, DType::U32, &[rows, 8], true)?),
                Some(arg(weights, DType::F32, &[rows, 8], true)?),
            ],
        ))
    }

    /// Multiply encoded activations directly by packed rows. `expert_ids[p]`
    /// is physical bank row p's logical id (0..127); subsets and permutations
    /// are legal. Every selected id must be present. Writes BF16 `[R*S,N]`.
    /// One row uses matvec; longer batches use four-row tiles with masked tails.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_project(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        projection: Projection<'_>,
        expert_ids: &[u32],
        routing: Routing<'_>,
        activation: Activation<'_>,
        out: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        self.project(
            e, r, d, projection, expert_ids, routing, activation, out, status, false, None,
        )
    }

    /// Same packing, routing, masking and status as [`Self::dispatch_project`],
    /// with a fixed F32 dot order. Each successive chunk of up to 2048 inputs
    /// starts 64 zeroed accumulators. Accumulator `i` takes positions `i`,
    /// `i+64`, ... by FMA. Add corresponding halves down to four, then sum
    /// `((0+1)+2)+3`. Add chunk sums in order and round to BF16 only at output.
    ///
    /// To avoid flushing subnormals, round the product and then the addition
    /// separately in F32 for a subnormal accumulator, nonzero operands with
    /// a subnormal operand or biased exponent sum below 128, or a zero or
    /// subnormal FMA result from a nonzero accumulator.
    /// These steps may differ from a fully fused dot even after BF16 rounding.
    /// Requires SIMD32 and whole blocks (K divisible by 64 for NV or 32 for MX).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_ordered_project(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        projection: Projection<'_>,
        expert_ids: &[u32],
        routing: Routing<'_>,
        activation: Activation<'_>,
        out: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        self.project(
            e, r, d, projection, expert_ids, routing, activation, out, status, true, None,
        )
    }

    /// Same BF16 results and slot layout as [`Self::dispatch_ordered_project`].
    /// Long NV panel prompts on M5 may use strict tensor contractions
    /// with ordered recomputation at ambiguous rounding boundaries.
    /// Requires fully active W13/W2, top eight IDs and at most 128 rows.
    /// Retain all scratch buffers through completion like every output.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_grouped_project(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        projection: Projection<'_>,
        expert_ids: &[u32],
        ids: &MlxBuffer,
        activation: Activation<'_>,
        out: &MlxBuffer,
        status: &MlxBuffer,
        scratch: GroupedScratch<'_>,
    ) -> Result<()> {
        self.project(
            e,
            r,
            d,
            projection,
            expert_ids,
            Routing::Top8(ids),
            activation,
            out,
            status,
            true,
            Some(scratch),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        projection: Projection<'_>,
        expert_ids: &[u32],
        routing: Routing<'_>,
        activation: Activation<'_>,
        out: &MlxBuffer,
        status: &MlxBuffer,
        ordered: bool,
        grouped: Option<GroupedScratch<'_>>,
    ) -> Result<()> {
        let (bank, up) = match projection {
            Projection::Linear(x) | Projection::W13(x) | Projection::W2(x) => (x, None),
            Projection::W13Split { gate, up } => (gate, Some(up)),
        };
        let nv = matches!(bank, Packed::Nvfp4 { .. });
        let (_, width) = matrix(activation.codes)?;
        let direct = activation.codes.dtype() == DType::F32;
        let k = if nv && !direct { width * 2 } else { width };
        let (_, n) = matrix(out)?;
        let slotted = matches!(projection, Projection::W2(_));
        let expected = match projection {
            Projection::Linear(_) => k <= 2304,
            Projection::W2(_) => k == 1152 && n == 2304,
            _ => k == 2304 && n == 2304,
        };
        if !expected || k % if nv { 64 } else { 32 } != 0 || nv != activation.outer.is_some() {
            return Err(invalid(
                "invalid projection geometry, block width or outer factor presence",
            ));
        }
        let rows = self.rows as usize;
        let slots = if matches!(routing, Routing::Single(_)) {
            1
        } else {
            8
        };
        if !(slots..=128).contains(&expert_ids.len()) {
            return Err(invalid("invalid physical expert count"));
        }
        let mut p = self.params(k, n, slots);
        p.experts = expert_ids.len() as u32;
        p.slotted = u32::from(slotted);
        p.split = u32::from(up.is_some());
        for (i, &id) in expert_ids.iter().enumerate() {
            if id >= 128 || p.bank[id as usize] != u8::MAX {
                return Err(invalid("duplicate or invalid logical expert id"));
            }
            p.bank[id as usize] = i as u8;
        }
        let ids = match routing {
            Routing::Single(id) => {
                if id >= 128 || p.bank[id as usize] == u8::MAX {
                    return Err(invalid("single expert absent from bank"));
                }
                p.single = id;
                None
            }
            Routing::Top8(ids) => Some(arg(ids, DType::U32, &[rows, 8], false)?),
        };
        let a = if slotted { rows * slots } else { rows };
        let bytes = if nv { k / 64 * 36 } else { k / 32 * 33 };
        let panel = match bank {
            Packed::Nvfp4 { weights, .. } | Packed::Mxfp8(weights) => weights.shape().len() == 4,
        };
        let bank_width = if up.is_some() { n / 2 } else { n };
        let shape: &[usize] = if panel {
            if !ordered || slots != 8 || !(slotted || up.is_some()) {
                return Err(invalid(
                    "expert panels require ordered top-eight W13Split or W2",
                ));
            }
            &[expert_ids.len(), bank_width / 4, bytes, 4]
        } else {
            &[expert_ids.len(), bank_width, bytes]
        };
        let (w, factor) = bank.planes(nv, shape)?;
        let (w_up, factor_up) = if let Some(up) = up {
            let (w, f) = up.planes(nv, shape)?;
            (Some(w), f)
        } else {
            (None, None)
        };
        if direct && !(nv && panel && rows == 1 && grouped.is_none()) {
            return Err(invalid(
                "reconstructed input requires one live ordered NVFP4 panel projection",
            ));
        }
        let name = match (ordered, nv, rows == 1) {
            (true, true, true) if direct => RECONSTRUCTED,
            (true, false, _) if panel => MX_PANEL_ROWS,
            (true, true, true) if panel => PANEL_ROW8,
            // Packed joint decode and short prompt tails have no padded hits.
            // Never route masked rows through the unmasked row kernel.
            (true, true, false)
                if panel && rows <= 4 && self.valid.iter().sum::<u32>() == self.rows =>
            {
                PANEL_ROWS8
            }
            (true, true, false) if panel => PANEL_MIXED,
            (false, true, true) => NV_MV,
            (false, true, false) => NV_MM,
            (false, false, true) => MX_MV,
            (false, false, false) => MX_MM,
            (true, true, true) if slots == 8 && n % 8 == 0 => NV_ROW8,
            (true, true, true) => NV_ORDERED_MV,
            (true, true, false) => NV_ORDERED_MM,
            (true, false, _)
                if slots == 8
                    && (slotted || up.is_some())
                    && rows <= 4
                    && self.valid.iter().sum::<u32>() == self.rows =>
            {
                MX_ROWS4
            }
            (true, false, true) => MX_ORDERED_MV,
            (true, false, false) => MX_ORDERED_MM,
        };
        let ty = if direct { DType::F32 } else { DType::U8 };
        let mut args = [
            Some(arg(activation.codes, ty, &[a, width], false)?),
            Some(arg(
                activation.scales,
                DType::U8,
                &[a, k / if nv { 16 } else { 32 }],
                false,
            )?),
            activation
                .outer
                .map(|x| arg(x, DType::F32, &[a], false))
                .transpose()?,
            Some(w),
            factor,
            w_up,
            factor_up,
            ids,
            Some(arg(out, DType::BF16, &[rows * slots, n], true)?),
            None,
            None,
        ];
        if let Some(scratch) = grouped {
            if nv && scratch.pairs.is_none()
                || matches!(projection, Projection::Linear(_))
                || rows > 128
                || self.valid.iter().sum::<u32>() != self.rows
            {
                return Err(invalid(
                    "grouped W13/W2 needs matching scratch and 1..=128 fully active rows",
                ));
            }
            let mut map = arg(scratch.map, DType::U32, &[GroupedScratch::MAP_WORDS], true)?;
            let pairs = scratch
                .pairs
                .map(|x| arg(x, DType::F32, &[rows * 8, 1152], true))
                .transpose()?;
            args[9] = Some(map);
            args[10] = pairs;
            // Validate the whole chain for mutable aliases before the first dispatch.
            let (gather, grid) = if nv {
                (
                    NV_GATHER,
                    MTLSize::new(k.div_ceil(256) as u64, (1 + a) as u64, 1),
                )
            } else if pairs.is_some() {
                (
                    MX_STAGE,
                    MTLSize::new(k.div_ceil(128) as u64, (1 + a) as u64, 1),
                )
            } else {
                (MX_GATHER, MTLSize::new(1, 1, 1))
            };
            // A 16-hit tile pays for itself on long, fully live NV panels.
            // A half4 activation load needs more alignment than F32 scratch.
            if nv
                && panel
                && rows >= 96
                && pairs.is_some_and(|a| a.range.0 % 8 == 0)
                && d.metal_device().name().starts_with("Apple M5")
                && super::dense_mm_capability::tensor_pipeline_available(
                    super::dense_mm_capability::DenseMmBackend::Auto,
                    TILE_DOT,
                    r,
                    d,
                )?
            {
                checked_pipeline(r, d, TILE_DOT)?;
                encode(e, r, d, TILE_MAP, &p, status, &args, grid)?;
                map.write = false;
                args[9] = Some(map);
                if let Some(plane) = &mut args[10] {
                    plane.write = false;
                }
                let tiles = (rows * 8 + 15 * 128) / 16;
                return encode(
                    e,
                    r,
                    d,
                    TILE_DOT,
                    &p,
                    status,
                    &args,
                    MTLSize::new((n / 32) as u64, tiles as u64, 1),
                );
            }
            // Resolve the consumer before encoding any scratch writes. The
            // gather validates the same bindings with stricter write access.
            let consumer = match (nv, panel, pairs.is_some()) {
                (true, true, _) => PANEL_GROUPED,
                (true, false, _) => NV_GROUPED,
                (false, true, true) => MX_PANEL_PREPARED,
                (false, true, false) => MX_PANEL_GROUPED,
                (false, false, true) => MX_PREPARED,
                (false, false, false) => MX_GROUPED,
            };
            checked_pipeline(r, d, consumer)?;
            encode(e, r, d, gather, &p, status, &args, grid)?;
            map.write = false;
            args[9] = Some(map);
            if let Some(x) = &mut args[10] {
                x.write = false;
            }
            // Sum ceil(hits[e]/4) <= floor((8R + 3*128)/4), also <= 8R.
            let tiles = (rows * 8).min((rows * 8 + 3 * 128) / 4);
            return encode(
                e,
                r,
                d,
                consumer,
                &p,
                status,
                &args,
                MTLSize::new((n / 4) as u64, tiles as u64, 1),
            );
        }
        encode(
            e,
            r,
            d,
            name,
            &p,
            status,
            &args[..9],
            MTLSize::new(
                n as u64,
                if ordered { rows } else { rows.div_ceil(4) } as u64,
                slots as u64,
            ),
        )
    }

    /// Alternating BF16 gate/up `[R*S,2H]` to BF16 `[R*S,H]`. Both caps
    /// and the sigmoid of the original (uncapped) gate are evaluated in F32.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_swiglu(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        w13: &MlxBuffer,
        mid: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        let (m, h) = matrix(mid)?;
        let rows = self.rows as usize;
        if h > 1152 || (m != rows && m != rows * 8) {
            return Err(invalid("invalid intermediate width or slot count"));
        }
        encode(
            e,
            r,
            d,
            SWIGLU,
            &self.params(2 * h, h, m / rows),
            status,
            &[
                Some(arg(w13, DType::BF16, &[m, 2 * h], false)?),
                Some(arg(mid, DType::BF16, &[m, h], true)?),
            ],
            MTLSize::new(h.div_ceil(32) as u64, m as u64, 1),
        )
    }

    /// Score-order ids and weights `[R,8]`; id-order BF16 down `[R*8,N]`.
    /// Accumulate F32 products in increasing logical id order. Both the F32
    /// accumulator and its BF16 rounding are exposed as `[R,N]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_reduce(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        ids: &MlxBuffer,
        weights: &MlxBuffer,
        down: &MlxBuffer,
        accumulated: &MlxBuffer,
        result: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<()> {
        let rows = self.rows as usize;
        let (_, n) = matrix(result)?;
        encode(
            e,
            r,
            d,
            REDUCE,
            &self.params(0, n, 8),
            status,
            &[
                Some(arg(ids, DType::U32, &[rows, 8], false)?),
                Some(arg(weights, DType::F32, &[rows, 8], false)?),
                Some(arg(down, DType::BF16, &[rows * 8, n], false)?),
                Some(arg(accumulated, DType::F32, &[rows, n], true)?),
                Some(arg(result, DType::BF16, &[rows, n], true)?),
            ],
            MTLSize::new(n.div_ceil(32) as u64, self.rows as u64, 1),
        )
    }
}
