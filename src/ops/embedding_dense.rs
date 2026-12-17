//! Direct dense GGUF embedding lookup preserving F32, F16, or BF16 storage.

use metal::MTLSize;

use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::encoder::CommandEncoder;
use crate::error::{MlxError, Result};
use crate::kernel_registry::KernelRegistry;

use super::ActivationPrecision;
use super::encode_helpers::{as_bytes, encode_with_args, KernelArg};

const KERNEL_BF16: &str = "embedding_gather_bf16_f32";
const KERNEL_HC4: &str = "embedding_gather_bf16_hc4";
const KERNEL_F16: &str = "embedding_gather_f16_f32";
const KERNEL_F32: &str = "embedding_gather_f32_f32";

pub static EMBEDDING_DENSE_SHADER_SOURCE: &str = include_str!("../shaders/embedding_dense.metal");

pub fn register(registry: &mut KernelRegistry) {
    for kernel in [KERNEL_BF16, KERNEL_F16, KERNEL_F32, KERNEL_HC4] {
        registry.register_source(kernel, EMBEDDING_DENSE_SHADER_SOURCE);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmbeddingDenseParams {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub n_tokens: usize,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuEmbeddingDenseParams {
    vocab_size: u32,
    embed_dim: u32,
    n_tokens: u32,
    reserved: u32,
}

/// Gather dense GGUF rows directly on Metal and convert only the selected
/// values to the F32 activation dtype.
pub fn embedding_gather_dense(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weight: &MlxBuffer,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &EmbeddingDenseParams,
) -> Result<()> {
    embedding_gather_dense_with_precision(
        encoder, registry, device, weight, token_ids, output, params, ActivationPrecision::F32,
    )
}

/// Gather selected rows with a completed-producer precision boundary.
/// BF16 rounds each selected value RNE and widens it into the F32 output.
pub fn embedding_gather_dense_with_precision(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weight: &MlxBuffer,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &EmbeddingDenseParams,
    precision: ActivationPrecision,
) -> Result<()> {
    gather(encoder, registry, device, weight, token_ids, output, params, precision, true)
}

/// Consume queued I32/U32 indices without reading them on the host. The
/// caller orders the producer and must reject invalid IDs after completion.
/// The shader writes zeros for out-of-range indices, including negative I32s.
pub fn embedding_gather_dense_gpu_ids(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weight: &MlxBuffer,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &EmbeddingDenseParams,
) -> Result<()> {
    gather(
        encoder, registry, device, weight, token_ids, output, params, ActivationPrecision::F32, false,
    )
}

/// Gather host-validated BF16 embedding rows directly into four contiguous
/// hyper-connection streams per token. Preserve the intermediate F32 → BF16
/// Metal conversion, including canonical NaNs and signed underflow to zero.
pub fn embedding_gather_bf16_hc4(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weight: &MlxBuffer,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &EmbeddingDenseParams,
) -> Result<()> {
    if weight.dtype() != DType::BF16
        || token_ids.dtype() != DType::U32
        || output.dtype() != DType::BF16
        || !output.is_cpu_writable()
        || output.contents_ptr() == weight.contents_ptr()
        || output.contents_ptr() == token_ids.contents_ptr()
        || (weight.byte_offset() | output.byte_offset()) % 2 != 0
    {
        return Err(MlxError::InvalidArgument(
            "embedding_dense: HC4 requires aligned BF16 weights, U32 IDs and independent writable BF16 output".into(),
        ));
    }
    dispatch(
        encoder, registry, device, weight, token_ids, output, params, KERNEL_HC4, true, 4,
    )
}

#[allow(clippy::too_many_arguments)]
fn gather(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weight: &MlxBuffer,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &EmbeddingDenseParams,
    precision: ActivationPrecision,
    host_ids: bool,
) -> Result<()> {
    let kernel = match (weight.dtype(), precision) {
        (DType::BF16, ActivationPrecision::F32) => KERNEL_BF16,
        (DType::F16, ActivationPrecision::F32) => KERNEL_F16,
        (DType::F32, ActivationPrecision::F32) => KERNEL_F32,
        (DType::BF16, ActivationPrecision::Bf16) => "embedding_gather_bf16_f32_bf16_boundary",
        (DType::F16, ActivationPrecision::Bf16) => "embedding_gather_f16_f32_bf16_boundary",
        (DType::F32, ActivationPrecision::Bf16) => "embedding_gather_f32_f32_bf16_boundary",
        (other, _) => {
            return Err(MlxError::InvalidArgument(format!(
                "embedding_dense: weight must be BF16, F16, or F32, got {other:?}"
            )))
        }
    };
    let signed = !host_ids && token_ids.dtype() == DType::I32;
    if (token_ids.dtype() != DType::U32 && !signed) || output.dtype() != DType::F32 {
        return Err(MlxError::InvalidArgument(format!(
            "embedding_dense: invalid token/output types {:?}/{:?}",
            token_ids.dtype(),
            output.dtype()
        )));
    }

    dispatch(encoder, registry, device, weight, token_ids, output, params, kernel, host_ids, 1)
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weight: &MlxBuffer,
    token_ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &EmbeddingDenseParams,
    kernel: &str,
    host_ids: bool,
    streams: usize,
) -> Result<()> {
    if params.vocab_size == 0 || params.embed_dim == 0 || params.n_tokens == 0 {
        return Err(MlxError::InvalidArgument(
            "embedding_dense: all dimensions must be greater than zero".into(),
        ));
    }
    let weight_bytes = params
        .vocab_size
        .checked_mul(params.embed_dim)
        .and_then(|elements| elements.checked_mul(weight.dtype().size_of()))
        .ok_or_else(|| MlxError::InvalidArgument("embedding_dense: weight size overflow".into()))?;
    let token_bytes = params
        .n_tokens
        .checked_mul(DType::U32.size_of())
        .ok_or_else(|| MlxError::InvalidArgument("embedding_dense: token size overflow".into()))?;
    let output_bytes = params
        .n_tokens
        .checked_mul(params.embed_dim)
        .and_then(|elements| elements.checked_mul(streams))
        .and_then(|elements| elements.checked_mul(output.dtype().size_of()))
        .ok_or_else(|| MlxError::InvalidArgument("embedding_dense: output size overflow".into()))?;
    for (name, actual, required) in [
        ("weight", weight.data_byte_len(), weight_bytes),
        ("token_ids", token_ids.data_byte_len(), token_bytes),
        ("output", output.data_byte_len(), output_bytes),
    ] {
        if actual < required {
            return Err(MlxError::InvalidArgument(format!(
                "embedding_dense: {name} buffer needs {required} bytes, got {actual}"
            )));
        }
    }
    if host_ids {
        let ids = token_ids.as_slice::<u32>()?;
        if let Some((position, id)) = ids
            .iter()
            .take(params.n_tokens)
            .enumerate()
            .find(|(_, id)| **id as usize >= params.vocab_size)
        {
            return Err(MlxError::InvalidArgument(format!(
                "embedding_dense: token_ids[{position}]={id} exceeds vocabulary {}",
                params.vocab_size
            )));
        }
    } else if params.vocab_size.max(params.n_tokens) > u32::MAX as usize / params.embed_dim {
        return Err(MlxError::InvalidArgument(
            "embedding_dense: GPU row addressing exceeds u32".into(),
        ));
    }

    let gpu_params = GpuEmbeddingDenseParams {
        vocab_size: u32::try_from(params.vocab_size)
            .map_err(|_| MlxError::InvalidArgument("embedding_dense: vocab exceeds u32".into()))?,
        embed_dim: u32::try_from(params.embed_dim).map_err(|_| {
            MlxError::InvalidArgument("embedding_dense: embed_dim exceeds u32".into())
        })?,
        n_tokens: u32::try_from(params.n_tokens).map_err(|_| {
            MlxError::InvalidArgument("embedding_dense: n_tokens exceeds u32".into())
        })?,
        reserved: 0,
    };
    let pipeline = registry.get_pipeline(kernel, device.metal_device())?;
    encode_with_args(
        encoder,
        pipeline,
        &[
            (0, KernelArg::Buffer(weight)),
            (1, KernelArg::Buffer(token_ids)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Bytes(as_bytes(&gpu_params))),
        ],
        MTLSize::new(params.embed_dim as u64, params.n_tokens as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    Ok(())
}
