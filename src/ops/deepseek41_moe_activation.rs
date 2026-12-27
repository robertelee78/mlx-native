//! DeepSeek-V4.1 asymmetric clamp-10 SwiGLU and ascending-expert reduction.
//! New closed-shape instantiations only; existing 0731 kernels are unchanged.

use metal::MTLSize;

use super::deepseek41::DeepSeek41Shape;
use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::encoder::{as_bytes, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::kernel_registry::KernelRegistry;

pub const DEEPSEEK41_MOE_SWIGLU_LIMIT: f32 = 10.0;
pub static DEEPSEEK41_MOE_ACTIVATION_SHADER_SOURCE: &str = concat!(
    "/*\n",
    include_str!("../../LICENSE-BOOST-sleef"),
    "*/\n",
    include_str!("../shaders/deepseek41_exp.h"),
    include_str!("../shaders/deepseek41_moe_activation.metal")
);
const THREADS: u64 = 256;

fn kernels(shape: DeepSeek41Shape) -> (&'static str, &'static str) {
    match shape {
        DeepSeek41Shape::Main(_) => (
            "deepseek41_moe_swiglu_main_f32",
            "deepseek41_moe_weighted_reduce_main_f32",
        ),
        DeepSeek41Shape::Dspark => (
            "deepseek41_moe_swiglu_dspark_f32",
            "deepseek41_moe_weighted_reduce_dspark_f32",
        ),
        DeepSeek41Shape::SyntheticMain => (
            "deepseek41_moe_swiglu_synthetic_main_f32",
            "deepseek41_moe_weighted_reduce_synthetic_main_f32",
        ),
        DeepSeek41Shape::SyntheticDspark => (
            "deepseek41_moe_swiglu_synthetic_dspark_f32",
            "deepseek41_moe_weighted_reduce_synthetic_dspark_f32",
        ),
    }
}

pub fn register(registry: &mut KernelRegistry) {
    for shape in [
        DeepSeek41Shape::MAIN,
        DeepSeek41Shape::Dspark,
        DeepSeek41Shape::SyntheticMain,
        DeepSeek41Shape::SyntheticDspark,
    ] {
        let (swiglu, reduce) = kernels(shape);
        registry.register_source(swiglu, DEEPSEEK41_MOE_ACTIVATION_SHADER_SOURCE);
        registry.register_source(reduce, DEEPSEEK41_MOE_ACTIVATION_SHADER_SOURCE);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ActivationParams {
    count: u32,
    use_weights: u32,
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_moe_activation: {message}"))
}

fn validate_count(count: usize) -> Result<()> {
    if count == 0 || count > u32::MAX as usize {
        return Err(invalid("count must be in 1..=u32::MAX"));
    }
    Ok(())
}

fn buffer(buf: &MlxBuffer, dtype: DType, shape: &[usize], writable: bool) -> Result<()> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_of(), |size, &dim| size.checked_mul(dim))
        .ok_or_else(|| invalid("shape byte count overflow"))?;
    if buf.dtype() != dtype
        || buf.shape() != shape
        || buf.data_byte_len() < bytes
        || buf.byte_offset() % dtype.size_of() as u64 != 0
        || (writable && !buf.is_cpu_writable())
    {
        return Err(invalid(
            "buffer dtype/shape/extent/alignment/writability mismatch",
        ));
    }
    Ok(())
}

fn range(buf: &MlxBuffer) -> (usize, usize) {
    let start = buf.contents_ptr() as usize + buf.byte_offset() as usize;
    (start, start + buf.data_byte_len())
}

fn validate_outputs(output: &MlxBuffer, status: &MlxBuffer, inputs: &[&MlxBuffer]) -> Result<()> {
    buffer(status, DType::U32, &[1], true)?;
    let a = range(status);
    let out = range(output);
    if a.0 < out.1 && out.0 < a.1 {
        return Err(invalid("invalid_status overlaps output"));
    }
    for input in inputs {
        let b = range(input);
        if (a.0 < b.1 && b.0 < a.1) || (out.0 < b.1 && b.0 < out.1) {
            return Err(invalid("output/status overlaps input"));
        }
    }
    Ok(())
}
/// Clamp up to [-10,10] and gate only above at 10, then apply F32 SiLU(gate)*up.
/// Inputs/output are `[rows, shape.intermediate_dim()]`. Optional F32 `[rows]`
/// weights multiply the activation before expert-down, as in the reference.
/// Nonfinite input/output zeros the entire row and atomically marks the sticky
/// caller-owned U32 `[1]` status. No dispatch clears that word. Output and
/// status must be distinct from all inputs and from each other.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_moe_swiglu(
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
    validate_count(rows)?;
    shape.checked_experts()?;
    let dims = [rows, shape.intermediate_dim()];
    buffer(gate, DType::F32, &dims, false)?;
    buffer(up, DType::F32, &dims, false)?;
    buffer(output, DType::F32, &dims, true)?;
    if let Some(weights) = selected_weights {
        buffer(weights, DType::F32, &[rows], false)?;
    }
    let weights_or_dummy = selected_weights.unwrap_or(gate);
    validate_outputs(output, invalid_status, &[gate, up, weights_or_dummy])?;
    let params = ActivationParams {
        count: rows as u32,
        use_weights: selected_weights.is_some() as u32,
    };
    let pipeline = registry.get_pipeline(kernels(shape).0, device.metal_device())?;
    if encoder.is_capturing() {
        let mut reads = vec![range(gate), range(up), range(invalid_status)];
        if let Some(weights) = selected_weights {
            reads.push(range(weights));
        }
        encoder.set_pending_buffer_ranges(reads, vec![range(output), range(invalid_status)]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(gate)),
            (2, KernelArg::Buffer(up)),
            (3, KernelArg::Buffer(weights_or_dummy)),
            (4, KernelArg::Buffer(output)),
            (5, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(THREADS, 1, 1),
    );
    Ok(())
}

/// Reduce F32 routed `[tokens, top_k, hidden_dim]` using I32 indices and F32
/// weights `[tokens, top_k]`, then add shared `[tokens, hidden_dim]` last.
/// Accumulate with FMA by ascending expert ID, stably by slot for duplicates.
/// If routing weights were applied before expert-down, pass unit weights here
/// rather than applying routing weights twice. Output is `[tokens, hidden_dim]`.
/// Invalid IDs or any nonfinite dynamic value zero the whole token and mark
/// the sticky status; the caller rejects it after its checked GPU drain.
/// Output and status must be distinct from all inputs and from each other.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_moe_weighted_reduce(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    indices: &MlxBuffer,
    weights: &MlxBuffer,
    routed: &MlxBuffer,
    shared: &MlxBuffer,
    output: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    n_tokens: usize,
) -> Result<()> {
    validate_count(n_tokens)?;
    if matches!(shape, DeepSeek41Shape::Main(experts) if experts != 384) {
        return Err(invalid("diagnostic reduction implements 384 experts"));
    }
    let k = shape.top_k();
    let h = shape.hidden_dim();
    buffer(indices, DType::I32, &[n_tokens, k], false)?;
    buffer(weights, DType::F32, &[n_tokens, k], false)?;
    buffer(routed, DType::F32, &[n_tokens, k, h], false)?;
    buffer(shared, DType::F32, &[n_tokens, h], false)?;
    buffer(output, DType::F32, &[n_tokens, h], true)?;
    validate_outputs(output, invalid_status, &[indices, weights, routed, shared])?;
    let params = ActivationParams {
        count: n_tokens as u32,
        use_weights: 1,
    };
    let pipeline = registry.get_pipeline(kernels(shape).1, device.metal_device())?;
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![
                range(indices),
                range(weights),
                range(routed),
                range(shared),
                range(invalid_status),
            ],
            vec![range(output), range(invalid_status)],
        );
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(indices)),
            (2, KernelArg::Buffer(weights)),
            (3, KernelArg::Buffer(routed)),
            (4, KernelArg::Buffer(shared)),
            (5, KernelArg::Buffer(output)),
            (6, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(n_tokens as u64, 1, 1),
        MTLSize::new(THREADS, 1, 1),
    );
    Ok(())
}
