//! Served DeepSeek-V4.1 and DSpark routing, expert activation and reduction.
//!
//! These dispatches use the served arithmetic, not the diagnostic model's
//! softplus or SiLU. Callers order dependent dispatches and check the sticky
//! invalid word after draining. Writable arguments must be disjoint from all
//! other arguments, including across separately mapped views.

use super::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS;
use metal::{ComputePipelineState, MTLSize};

use super::deepseek41::{validate, DeepSeek41Shape};
use crate::encoder::{as_bytes, CommandEncoder, KernelArg, MemRange};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

mod arrival;
pub use arrival::dispatch_served_hc_decode_route;

const GATE_F32: &str = "deepseek41_served_route_gate_f32";
const GATE_BF16: &str = "deepseek41_served_route_gate_bf16";
const DECODE_GATE: &str = "deepseek41_served_route_decode_gate";
const SELECT: &str = "deepseek41_served_route_select";
const SELECT_SAFE: &str = "deepseek41_served_route_select_safe";
const SWIGLU: &str = "deepseek41_served_route_swiglu";
const SWIGLU_RAW: &str = "deepseek41_served_route_swiglu_raw";
const REDUCE: &str = "deepseek41_served_route_reduce";
const REDUCE_BF16: &str = "deepseek41_served_route_reduce_bf16";
pub const DEEPSEEK41_SERVED_ROUTE_KERNELS: [&str; 4] = [GATE_F32, GATE_BF16, SELECT, SWIGLU];
pub const DEEPSEEK41_SERVED_RAW_EXPERT_KERNELS: [&str; 2] = [SWIGLU_RAW, REDUCE];
pub static DEEPSEEK41_SERVED_ROUTE_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_route.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_SERVED_ROUTE_KERNELS
        .into_iter()
        .chain(DEEPSEEK41_SERVED_RAW_EXPERT_KERNELS)
        .chain([DECODE_GATE, REDUCE_BF16, SELECT_SAFE, arrival::ARRIVAL])
    {
        registry.register_source(name, DEEPSEEK41_SERVED_ROUTE_SHADER_SOURCE);
    }
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_served_route: {message}"))
}

fn check_rows(rows: usize) -> Result<()> {
    if rows == 0 || rows > u32::MAX as usize {
        return Err(error("expected a positive u32 row count"));
    }
    Ok(())
}

fn pipeline<'a>(
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    name: &str,
    threads: u64,
    inputs: &[MemRange],
    outputs: &[MemRange],
) -> Result<&'a ComputePipelineState> {
    for (i, &(start, end)) in outputs.iter().enumerate() {
        if inputs
            .iter()
            .chain(&outputs[..i])
            .any(|&(a, b)| start < b && a < end)
        {
            return Err(error("writable buffer overlaps another argument"));
        }
    }
    let metal = device.metal_device();
    let pass = registry.get_pipeline(name, metal)?;
    if pass.thread_execution_width() != 32
        || pass.max_total_threads_per_threadgroup() < threads
        || pass.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(error("unsupported threadgroup geometry"));
    }
    Ok(pass)
}

/// Produce unrounded F32 logits `[rows, experts]` for `1..=16` rows.
/// `x` is BF16-rounded F32 `[rows, hidden]`; the gate matrix is BF16 or F32
/// `[experts, hidden]`. Nonfinites propagate to the route dispatch. For wider
/// inputs supply the matrix projection's logits to that dispatch directly.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_gate(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    gate_weight: &MlxBuffer,
    logits: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    let decode = rows <= 6;
    gate(encoder, registry, device, x, gate_weight, logits, shape, rows, decode)
}

/// [`dispatch_deepseek41_served_gate`] for up to 12 rows of several agents.
/// Each gets the logits that it would get alone.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_joint_gate(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    gate_weight: &MlxBuffer,
    logits: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    if rows > DEEPSEEK41_SERVED_JOINT_ROWS {
        return Err(error("joint gate requires 1..=12 rows"));
    }
    gate(encoder, registry, device, x, gate_weight, logits, shape, rows, true)
}

#[allow(clippy::too_many_arguments)]
fn gate(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    gate_weight: &MlxBuffer,
    logits: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
    decode: bool,
) -> Result<()> {
    if !(1..=16).contains(&rows) {
        return Err(error("short gate requires 1..=16 rows"));
    }
    let decode = decode && matches!(shape, DeepSeek41Shape::Main) && gate_weight.dtype() == DType::BF16;
    let name = match gate_weight.dtype() {
        DType::F32 => GATE_F32,
        DType::BF16 if decode => DECODE_GATE,
        DType::BF16 => GATE_BF16,
        _ => return Err(error("gate matrix must be BF16 or F32")),
    };
    let (h, e) = (shape.hidden_dim(), shape.experts());
    let inputs = [
        validate(x, DType::F32, &[rows, h], false)?,
        validate(gate_weight, gate_weight.dtype(), &[e, h], false)?,
    ];
    let output = validate(logits, DType::F32, &[rows, e], true)?;
    let pass = pipeline(registry, device, name, 256, &inputs, &[output])?;
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(inputs.to_vec(), vec![output]);
    }
    let dims = [h as u32, e as u32];
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(gate_weight)),
            (3, KernelArg::Buffer(logits)),
        ],
        MTLSize::new((e / if decode { 4 } else { 8 }) as u64, rows as u64, 1),
        MTLSize::new(32, 8, 1),
    );
    Ok(())
}

/// Rank F32 logits `[rows, experts]` after sqrt-softplus plus F32 bias
/// `[experts]`. Emit I32 indices and F32 weights `[rows, top_k]` in descending
/// rank, lower ID first on a tie. Only the unbiased scores are normalized.
/// Nonfinite inputs produce `-1` IDs and zero weights for the affected token
/// and OR bit zero into caller-owned U32 `invalid_status` `[1]`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_route(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    bias: &MlxBuffer,
    out_indices: &MlxBuffer,
    out_weights: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    select(
        encoder,
        registry,
        device,
        logits,
        bias,
        out_indices,
        out_weights,
        invalid_status,
        shape,
        rows,
        None,
    )
}

/// Same selection, weights and raw signed IDs as [`dispatch_deepseek41_served_route`].
/// Also emit disjoint U32 `[rows,top_k]` expert IDs for immediate dispatch:
/// rejected rows retain raw -1 and sticky status but address expert zero.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_route_with_safe_ids(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    bias: &MlxBuffer,
    out_indices: &MlxBuffer,
    out_weights: &MlxBuffer,
    safe_ids: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    select(
        encoder,
        registry,
        device,
        logits,
        bias,
        out_indices,
        out_weights,
        invalid_status,
        shape,
        rows,
        Some(safe_ids),
    )
}

#[allow(clippy::too_many_arguments)]
fn select(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    bias: &MlxBuffer,
    out_indices: &MlxBuffer,
    out_weights: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
    safe_ids: Option<&MlxBuffer>,
) -> Result<()> {
    check_rows(rows)?;
    let (e, k) = (shape.experts(), shape.top_k());
    let inputs = [
        validate(logits, DType::F32, &[rows, e], false)?,
        validate(bias, DType::F32, &[e], false)?,
    ];
    let status = validate(invalid_status, DType::U32, &[1], true)?;
    let safe = safe_ids
        .map(|buf| validate(buf, DType::U32, &[rows, k], true))
        .transpose()?;
    let outputs = [
        validate(out_indices, DType::I32, &[rows, k], true)?,
        validate(out_weights, DType::F32, &[rows, k], true)?,
        status,
        safe.unwrap_or(status),
    ];
    let outputs = &outputs[..3 + usize::from(safe.is_some())];
    let threads = e.next_multiple_of(32) as u64;
    let kernel = if safe.is_some() { SELECT_SAFE } else { SELECT };
    let pass = pipeline(registry, device, kernel, threads, &inputs, outputs)?;
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![inputs[0], inputs[1], status], outputs.to_vec());
    }
    let dims = [e as u32, k as u32];
    let args = [
        (0, KernelArg::Bytes(as_bytes(&dims))),
        (1, KernelArg::Buffer(logits)),
        (2, KernelArg::Buffer(bias)),
        (3, KernelArg::Buffer(out_indices)),
        (4, KernelArg::Buffer(out_weights)),
        (5, KernelArg::Buffer(invalid_status)),
        (6, KernelArg::Buffer(safe_ids.unwrap_or(out_indices))),
    ];
    encoder.encode_threadgroups_with_args(
        pass,
        &args[..6 + usize::from(safe.is_some())],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(threads, 1, 1),
    );
    Ok(())
}

/// Apply asymmetric clamp-10 SwiGLU to BF16-rounded F32 gate and up matrices
/// `[rows, intermediate]`. Multiply by optional F32 `[rows]` route weights
/// (None for the shared expert), then round once to BF16 in F32 storage.
/// A nonfinite input or rounded output zeros its row and ORs bit zero into
/// the caller-owned U32 `invalid_status` `[1]`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_swiglu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    selected_weights: Option<&MlxBuffer>,
    output: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    swiglu(
        encoder,
        registry,
        device,
        gate,
        up,
        selected_weights,
        output,
        invalid_status,
        shape,
        rows,
        SWIGLU,
    )
}

/// Like [`dispatch_deepseek41_served_swiglu`], but read raw F32 projections
/// `[rows, intermediate]` and round each gate and up to BF16 before clamping.
/// A nonfinite after this conversion also rejects the whole activation row.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_swiglu_raw(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    selected_weights: Option<&MlxBuffer>,
    output: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    swiglu(
        encoder,
        registry,
        device,
        gate,
        up,
        selected_weights,
        output,
        invalid_status,
        shape,
        rows,
        SWIGLU_RAW,
    )
}

#[allow(clippy::too_many_arguments)]
fn swiglu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    selected_weights: Option<&MlxBuffer>,
    output: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
    kernel: &str,
) -> Result<()> {
    check_rows(rows)?;
    let width = shape.intermediate_dim();
    let layout = [rows, width];
    let g = validate(gate, DType::F32, &layout, false)?;
    let u = validate(up, DType::F32, &layout, false)?;
    let w = selected_weights
        .map(|b| validate(b, DType::F32, &[rows], false))
        .transpose()?;
    let status = validate(invalid_status, DType::U32, &[1], true)?;
    let outputs = [validate(output, DType::F32, &layout, true)?, status];
    let reads = [g, u, w.unwrap_or(g)];
    let inputs = &reads[..2 + usize::from(w.is_some())];
    let pass = pipeline(registry, device, kernel, 256, inputs, &outputs)?;
    if encoder.is_capturing() {
        let reads = inputs.iter().copied().chain([status]).collect();
        encoder.set_pending_buffer_ranges(reads, outputs.to_vec());
    }
    let dims = [width as u32, u32::from(w.is_some())];
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(gate)),
            (2, KernelArg::Buffer(up)),
            (3, KernelArg::Buffer(selected_weights.unwrap_or(gate))),
            (4, KernelArg::Buffer(output)),
            (5, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    Ok(())
}

/// Combine raw F32 or already rounded BF16 down projections
/// `[rows, top_k, hidden]` in router slot order. Weights must already have
/// been applied to the activations. Round each projection to BF16, sum
/// in F32, add BF16-rounded F32 `shared` last,
/// and round to BF16 in F32 `output`. Both matrices are `[rows, hidden]`.
/// Nonfinite inputs or rounded results zero the affected row and OR bit zero
/// into caller-owned U32 `invalid_status` `[1]`. Validate IDs upstream.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_reduce(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    routed: &MlxBuffer,
    shared: &MlxBuffer,
    output: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    rows: usize,
) -> Result<()> {
    check_rows(rows)?;
    let (h, k) = (shape.hidden_dim(), shape.top_k());
    let kernel = match routed.dtype() {
        DType::F32 => REDUCE,
        DType::BF16 => REDUCE_BF16,
        _ => return Err(error("expected F32 or BF16 routed products")),
    };
    let inputs = [
        validate(routed, routed.dtype(), &[rows, k, h], false)?,
        validate(shared, DType::F32, &[rows, h], false)?,
    ];
    let status = validate(invalid_status, DType::U32, &[1], true)?;
    let outputs = [validate(output, DType::F32, &[rows, h], true)?, status];
    let pass = pipeline(registry, device, kernel, 512, &inputs, &outputs)?;
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![inputs[0], inputs[1], status], outputs.to_vec());
    }
    let dims = [h as u32, k as u32];
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(routed)),
            (2, KernelArg::Buffer(shared)),
            (3, KernelArg::Buffer(output)),
            (4, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(512, 1, 1),
    );
    Ok(())
}
