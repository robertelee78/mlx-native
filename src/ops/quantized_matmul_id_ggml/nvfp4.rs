//! Expert projections over ordinary GGUF NVFP4 banks (wire type 40).
//!
//! Such a bank keeps one F32 multiplier per expert in a sibling tensor
//! ([`GgufFile::nvfp4_scale`](crate::gguf::GgufFile::nvfp4_scale)), so these
//! entry points take it beside the weight. The generic expert operations have
//! nowhere to receive it and refuse NVFP4.
use super::*;

/// NVFP4 needs one F32 factor per expert; no other type may carry any.
pub(super) fn validate_outer(
    ggml_type: GgmlType,
    n_experts: u32,
    outer: Option<&MlxBuffer>,
    operation: &'static str,
) -> Result<()> {
    match outer {
        None if ggml_type != GgmlType::NVFP4 => Ok(()),
        Some(outer) if ggml_type == GgmlType::NVFP4 => {
            if outer.dtype() != DType::F32
                || outer.data_byte_len() / DType::F32.size_of() < n_experts as usize
            {
                return Err(MlxError::InvalidArgument(format!(
                    "{operation}: NVFP4 requires one F32 outer factor for each of {n_experts} experts, got {:?} {:?}",
                    outer.dtype(),
                    outer.shape()
                )));
            }
            Ok(())
        }
        _ => Err(MlxError::UnsupportedGgmlOperation { ggml_type, operation }),
    }
}

/// [`quantized_matmul_id_ggml`] for a raw NVFP4 bank:
/// `output[t, s] = outer[ids[t, s]] * weight[ids[t, s]] * input[t]`.
///
/// `weight` holds standard 36-byte blocks of 64 values and `outer` is F32
/// `[n_experts]`. Input and output are F32, ids U32 in the caller's order.
/// `weight` may be a byte-offset view of part of each expert (the gate or up
/// half of a joined bank) with the full `expert_stride`. Routing, bounds and
/// poisoning on invalid ids match the generic operation.
#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul_id_nvfp4(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    outer: &MlxBuffer,
    ids: &MlxBuffer,
    output: &MlxBuffer,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<()> {
    let routing = ggml_routing_policy_for_registry(registry);
    validate_id_call(input, weight, ids, output, params, params.n)?;
    if plan_expert_auto_route(params.n_tokens, params.top_k, params.k, false, &routing)
        == ExpertAutoPlan::Mv
    {
        return dispatch_id_mv(
            encoder, registry, device, input, weight, Some(outer), ids, output, params, &routing,
            false,
        );
    }
    let mut scratch =
        IdMmScratch::alloc_with_top_k(device, params.n_experts, params.n_tokens, params.top_k)?;
    quantized_matmul_id_nvfp4_pooled(
        encoder, registry, device, input, weight, outer, ids, output, &mut scratch, params,
        &routing,
    )
}

/// [`quantized_matmul_id_nvfp4`] with caller-owned scratch and an explicit
/// routing policy, like [`quantized_matmul_id_ggml_pooled_with_policy`].
#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul_id_nvfp4_pooled(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    outer: &MlxBuffer,
    ids: &MlxBuffer,
    output: &MlxBuffer,
    scratch: &mut IdMmScratch,
    params: &GgmlQuantizedMatmulIdParams,
    routing: &GgmlRoutingPolicy,
) -> Result<()> {
    quantized_matmul_id_ggml_pooled_impl(
        encoder,
        registry,
        device,
        input,
        weight,
        Some(outer),
        ids,
        output,
        scratch,
        params,
        IdMmInputLayout::SharedPerToken,
        false,
        routing,
    )
}
