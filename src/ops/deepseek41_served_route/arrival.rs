//! Single-token served Main FFN input and last-arrival router.
use super::{
    error, pipeline, validate, CommandEncoder, DType, KernelArg, KernelRegistry, MTLSize,
    MlxBuffer, MlxDevice, Result,
};
use crate::encoder::as_bytes;
use crate::ops::deepseek41_served_hc::DECODE_ROUTER;

pub(super) const ARRIVAL: &str = "deepseek41_served_route_arrival";

/// Encode the HC normalization, packed operand and six routed choices together.
/// The single-row counter belongs to this invocation, not to the model. No host
/// reset is required. Order prior accesses and subsequent consumers externally;
/// the split and shared expert may run concurrently with the gate. The caller
/// must reject a sticky invalid bit before publishing the step.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_decode_route(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    residual: &MlxBuffer,
    projection: &MlxBuffer,
    previous: &MlxBuffer,
    norm: &MlxBuffer,
    gate: &MlxBuffer,
    bias: &MlxBuffer,
    mixes: &MlxBuffer,
    collapsed: &MlxBuffer,
    packed: &MlxBuffer,
    logits: &MlxBuffer,
    indices: &MlxBuffer,
    weights: &MlxBuffer,
    safe_ids: &MlxBuffer,
    invalid: &MlxBuffer,
    counter: &MlxBuffer,
    epsilon: f32,
) -> Result<()> {
    if !crate::tuned_m5(&device.name(), b'D') || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(error("expected M5 Ultra and positive finite epsilon"));
    }
    let inputs = [
        validate(residual, DType::F32, &[1, 4, 5120], false)?,
        validate(projection, DType::F32, &[24, 20480], false)?,
        validate(previous, DType::F32, &[1, 4], false)?,
        validate(norm, DType::F32, &[5120], false)?,
        validate(gate, DType::BF16, &[384, 5120], false)?,
        validate(bias, DType::F32, &[384], false)?,
    ];
    let outputs = [
        validate(mixes, DType::F32, &[1, 24], true)?,
        validate(collapsed, DType::F32, &[1, 5120], true)?,
        validate(packed, DType::BF16, &[1, 5120], true)?,
        validate(counter, DType::U32, &[1], true)?,
        validate(logits, DType::F32, &[1, 384], true)?,
        validate(indices, DType::I32, &[1, 6], true)?,
        validate(weights, DType::F32, &[1, 6], true)?,
        validate(safe_ids, DType::U32, &[1, 6], true)?,
        validate(invalid, DType::U32, &[1], true)?,
    ];
    // Check all aliases across both dispatches and acquire both pipelines
    // before writing anything, including the arrival counter.
    let hc = pipeline(registry, device, DECODE_ROUTER, 640, &inputs, &outputs)?.clone();
    let router = pipeline(registry, device, ARRIVAL, 384, &[], &[])?;
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(inputs[..4].to_vec(), outputs[..4].to_vec());
    }
    let params = [1u32, 4, epsilon.to_bits()];
    encoder.encode_threadgroups_with_args(
        &hc,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(residual)),
            (2, KernelArg::Buffer(projection)),
            (3, KernelArg::Buffer(mixes)),
            (4, KernelArg::Buffer(previous)),
            (5, KernelArg::Buffer(norm)),
            (6, KernelArg::Buffer(collapsed)),
            (7, KernelArg::Buffer(packed)),
            (8, KernelArg::Buffer(counter)),
        ],
        MTLSize::new(25, 1, 1),
        MTLSize::new(640, 1, 1),
    );
    encoder.memory_barrier();
    if encoder.is_capturing() {
        // Counter and sticky status are read-modify-write dependencies.
        encoder.set_pending_buffer_ranges(
            vec![outputs[1], inputs[4], inputs[5], outputs[3], outputs[8]],
            outputs[3..].to_vec(),
        );
    }
    encoder.encode_threadgroups_with_args(
        router,
        &[
            (1, KernelArg::Buffer(collapsed)),
            (2, KernelArg::Buffer(gate)),
            (3, KernelArg::Buffer(logits)),
            (4, KernelArg::Buffer(bias)),
            (5, KernelArg::Buffer(indices)),
            (6, KernelArg::Buffer(weights)),
            (7, KernelArg::Buffer(invalid)),
            (8, KernelArg::Buffer(safe_ids)),
            (9, KernelArg::Buffer(counter)),
        ],
        MTLSize::new(96, 1, 1),
        MTLSize::new(384, 1, 1),
    );
    Ok(())
}
