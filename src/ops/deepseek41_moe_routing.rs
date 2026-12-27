//! DeepSeek-V4.1 score routing, actual-producer selection witness and index sanitization.
//!
//! The closed shape contract selects separate V4.1 instantiations; 0731 never
//! passes through this module. Bias affects selection only. Weights follow
//! `score / (sum + 1e-20) * 1.5` from the pinned reference.

use metal::MTLSize;

use super::deepseek41::DeepSeek41Shape;
use super::routing_selection_witness::SelectionWitness;
use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::encoder::{as_bytes, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::kernel_registry::KernelRegistry;

pub const DEEPSEEK41_MOE_ROUTE_SCALE: f32 = 1.5;
pub static DEEPSEEK41_MOE_ROUTING_SHADER_SOURCE: &str = concat!(
    "/*\n",
    include_str!("../../LICENSE-BOOST-sleef"),
    "*/\n",
    include_str!("../shaders/deepseek41_exp.h"),
    include_str!("../shaders/deepseek41_moe_routing.metal")
);

fn kernels(shape: DeepSeek41Shape) -> (&'static str, &'static str) {
    match shape {
        DeepSeek41Shape::Main(_) => (
            "deepseek41_moe_score_route_main_f32",
            "deepseek41_moe_sanitize_indices_main",
        ),
        DeepSeek41Shape::Dspark => (
            "deepseek41_moe_score_route_dspark_f32",
            "deepseek41_moe_sanitize_indices_dspark",
        ),
        DeepSeek41Shape::SyntheticMain => (
            "deepseek41_moe_score_route_synthetic_main_f32",
            "deepseek41_moe_sanitize_indices_synthetic_main",
        ),
        DeepSeek41Shape::SyntheticDspark => (
            "deepseek41_moe_score_route_synthetic_dspark_f32",
            "deepseek41_moe_sanitize_indices_synthetic_dspark",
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
        let (route, sanitize) = kernels(shape);
        registry.register_source(route, DEEPSEEK41_MOE_ROUTING_SHADER_SOURCE);
        registry.register_source(sanitize, DEEPSEEK41_MOE_ROUTING_SHADER_SOURCE);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RoutingParams {
    n_tokens: u32,
    emit_witness: u32,
    experts: u32,
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_moe_routing: {message}"))
}

fn validate_count(n_tokens: usize) -> Result<()> {
    if n_tokens == 0 || n_tokens > u32::MAX as usize {
        return Err(invalid("n_tokens must be in 1..=u32::MAX"));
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

fn disjoint(outputs: &[&MlxBuffer], inputs: &[&MlxBuffer]) -> Result<()> {
    for (i, output) in outputs.iter().enumerate() {
        let a = range(output);
        for other in outputs.iter().skip(i + 1).chain(inputs.iter()) {
            let b = range(other);
            if a.0 < b.1 && b.0 < a.1 {
                return Err(invalid("output overlaps input/output"));
            }
        }
    }
    Ok(())
}

fn annotate(enc: &mut CommandEncoder, inputs: &[&MlxBuffer], outputs: &[&MlxBuffer]) {
    if enc.is_capturing() {
        enc.set_pending_buffer_ranges(
            inputs.iter().map(|b| range(b)).collect(),
            outputs.iter().map(|b| range(b)).collect(),
        );
    }
}

/// Encode deterministic sqrt-softplus routing for the selected V4.1 shape.
///
/// Logits are F32 `[tokens, shape.experts()]`, bias is F32 `[shape.experts()]`,
/// and indices/weights are I32/F32 `[tokens, shape.top_k()]`. Exact ties choose
/// lower expert IDs. Any nonfinite producer value fails its token closed to
/// `-1` indices and zero weights and atomically ORs one into `invalid_status`.
/// The caller owns this sticky U32 `[1]` word and checks it after its GPU drain.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_moe_score_route(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    bias: &MlxBuffer,
    out_indices: &MlxBuffer,
    out_weights: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    n_tokens: usize,
) -> Result<()> {
    dispatch_deepseek41_moe_score_with_witness(
        encoder,
        registry,
        device,
        logits,
        bias,
        out_indices,
        out_weights,
        invalid_status,
        shape,
        n_tokens,
        None,
    )
}

/// The same producer and pipeline as ordinary routing, optionally exporting its
/// actual selection-domain kth/kth+1 scores and IDs. `SelectionWitness` uses
/// F32/U32 `[tokens, 2]` scores/IDs and U32 `[tokens]` status (1=scored, 3=invalid).
/// No scores are recomputed. Read only after the caller's checked GPU drain.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_moe_score_with_witness(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    bias: &MlxBuffer,
    out_indices: &MlxBuffer,
    out_weights: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    n_tokens: usize,
    witness: Option<SelectionWitness<'_>>,
) -> Result<()> {
    validate_count(n_tokens)?;
    if matches!(shape, DeepSeek41Shape::Main(experts) if experts != 384) {
        return Err(invalid("diagnostic routing implements 384 experts"));
    }
    buffer(logits, DType::F32, &[n_tokens, shape.experts()], false)?;
    buffer(bias, DType::F32, &[shape.experts()], false)?;
    buffer(out_indices, DType::I32, &[n_tokens, shape.top_k()], true)?;
    buffer(out_weights, DType::F32, &[n_tokens, shape.top_k()], true)?;
    buffer(invalid_status, DType::U32, &[1], true)?;
    if let Some(w) = witness {
        buffer(w.scores, DType::F32, &[n_tokens, 2], true)?;
        buffer(w.ids, DType::U32, &[n_tokens, 2], true)?;
        buffer(w.status, DType::U32, &[n_tokens], true)?;
        disjoint(
            &[
                out_indices,
                out_weights,
                invalid_status,
                w.scores,
                w.ids,
                w.status,
            ],
            &[logits, bias],
        )?;
    } else {
        disjoint(&[out_indices, out_weights, invalid_status], &[logits, bias])?;
    }
    let params = RoutingParams {
        n_tokens: n_tokens as u32,
        emit_witness: witness.is_some() as u32,
        experts: shape.experts() as u32,
    };
    let pipeline = registry.get_pipeline(kernels(shape).0, device.metal_device())?;
    if let Some(w) = witness {
        annotate(
            encoder,
            &[logits, bias, invalid_status],
            &[
                out_indices,
                out_weights,
                invalid_status,
                w.scores,
                w.ids,
                w.status,
            ],
        );
    } else {
        annotate(
            encoder,
            &[logits, bias, invalid_status],
            &[out_indices, out_weights, invalid_status],
        );
    }
    // These dummy bindings are never accessed when emit_witness is zero.
    let scores = witness.map_or(out_weights, |w| w.scores);
    let ids = witness.map_or(out_indices, |w| w.ids);
    let status = witness.map_or(invalid_status, |w| w.status);
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(logits)),
            (2, KernelArg::Buffer(bias)),
            (3, KernelArg::Buffer(out_indices)),
            (4, KernelArg::Buffer(out_weights)),
            (5, KernelArg::Buffer(invalid_status)),
            (6, KernelArg::Buffer(scores)),
            (7, KernelArg::Buffer(ids)),
            (8, KernelArg::Buffer(status)),
        ],
        MTLSize::new(n_tokens as u64, 1, 1),
        MTLSize::new(shape.experts().div_ceil(32) as u64 * 32, 1, 1),
    );
    Ok(())
}

/// Convert I32 `[tokens, top_k]` routes to U32 expert-matmul indices. Invalid
/// IDs become zero before any expert pointer arithmetic and atomically mark
/// the caller-owned sticky status. A valid dispatch never clears earlier bits.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_moe_sanitize_indices(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    indices: &MlxBuffer,
    safe_indices: &MlxBuffer,
    invalid_status: &MlxBuffer,
    shape: DeepSeek41Shape,
    n_tokens: usize,
) -> Result<()> {
    validate_count(n_tokens)?;
    buffer(indices, DType::I32, &[n_tokens, shape.top_k()], false)?;
    buffer(safe_indices, DType::U32, &[n_tokens, shape.top_k()], true)?;
    buffer(invalid_status, DType::U32, &[1], true)?;
    disjoint(&[safe_indices, invalid_status], &[indices])?;
    let params = RoutingParams {
        n_tokens: n_tokens as u32,
        emit_witness: 0,
        experts: shape.checked_experts()? as u32,
    };
    let pipeline = registry.get_pipeline(kernels(shape).1, device.metal_device())?;
    annotate(
        encoder,
        &[indices, invalid_status],
        &[safe_indices, invalid_status],
    );
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(indices)),
            (2, KernelArg::Buffer(safe_indices)),
            (3, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(n_tokens as u64, 1, 1),
        MTLSize::new(shape.top_k() as u64, 1, 1),
    );
    Ok(())
}
