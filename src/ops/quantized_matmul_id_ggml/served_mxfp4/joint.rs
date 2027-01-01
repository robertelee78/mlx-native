//! The experts of seven to twelve rows, for agents that write together.
use super::*;
use crate::ops::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS as MOST;

pub(super) const GATE_UP: &str = "deepseek41_served_dense_joint_gate_up";
pub(super) const DOWN: &str = "deepseek41_served_dense_joint_down";
pub(super) const SUM: &str = "deepseek41_served_dense_joint_sum";

/// As [`dispatch_deepseek41_served_decode_experts`], with the same bits, for
/// seven to twelve BF16 rows and packed shared weights on an M5 Ultra or Max.
/// `sums` is F32 scratch `[rows, 7, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_joint_experts(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    shared: [&DeepSeek41DecodeWeights; 3],
    activated: &MlxBuffer,
    sums: &MlxBuffer,
    output: &MlxBuffer,
    invalid: &MlxBuffer,
) -> Result<()> {
    let error = |s: &str| MlxError::InvalidArgument(format!("served joint experts: {s}"));
    let shape = DeepSeek41Shape::Main;
    let (h, d, e) = (shape.hidden_dim(), shape.intermediate_dim(), shape.experts());
    let m = input.shape().first().copied().unwrap_or_default();
    if !(7..=MOST).contains(&m) || !crate::tuned_m5(&device.metal_device().name()) {
        return Err(error("expected seven to twelve rows on an M5 Ultra or Max"));
    }
    let [gate, up, down] = banks;
    let [sg, su, sd] = shared.map(DeepSeek41DecodeWeights::packed);
    let x = validate(input, DType::BF16, &[m, h], false)?;
    let id = validate(ids, DType::U32, &[m, 6], false)?;
    let score = validate(scores, DType::F32, &[m * 6], false)?;
    let (g, u, w) = (bank(gate, e, d, h)?, bank(up, e, d, h)?, bank(down, e, h, d)?);
    let gs = validate(sg, DType::U8, &[d, h / 32 * 33], false)?;
    let us = validate(su, DType::U8, &[d, h / 32 * 33], false)?;
    let ws = validate(sd, DType::U8, &[h, d / 32 * 33], false)?;
    let a = validate(activated, DType::BF16, &[m, 7, d], true)?;
    let t = validate(sums, DType::F32, &[m, 7, h], true)?;
    let y = validate(output, DType::F32, &[m, h], true)?;
    let flag = validate(invalid, DType::U32, &[1], true)?;
    if (x.0 | a.0) % 16 != 0 {
        return Err(error("activations must be 16-byte aligned"));
    }
    let inputs = [x, id, score, g, u, w, gs, us, ws];
    let writes = [a, t, y, flag];
    for (i, &(start, end)) in writes.iter().enumerate() {
        if inputs.iter().chain(&writes[..i]).any(|&(b, r)| start < r && b < end) {
            return Err(error("overlapping output"));
        }
    }
    let dims: [u32; 4] = [h as u32, d as u32, e as u32, m as u32];
    let dims = || KernelArg::Bytes(as_bytes(&dims));
    let buffer = KernelArg::Buffer;
    // Work groups of a few SIMDs share one expert. The shared expert has two
    // slots for its gate and up, four for down.
    let (wide, narrow) = (256, 128);
    let passes: [(_, &[(u64, KernelArg<'_>)], _, _, _, _); 3] = [
        (
            GATE_UP,
            &[
                (0, buffer(input)),
                (1, buffer(ids)),
                (2, buffer(scores)),
                (3, buffer(gate)),
                (4, buffer(up)),
                (5, buffer(sg)),
                (6, buffer(su)),
                (7, buffer(activated)),
                (8, dims()),
            ],
            d / (wide / 32) * (6 * m + 2),
            wide,
            vec![x, id, score, g, u, gs, us],
            vec![a],
        ),
        (
            DOWN,
            &[
                (0, buffer(activated)),
                (1, buffer(ids)),
                (2, buffer(down)),
                (3, buffer(sd)),
                (4, buffer(sums)),
                (5, dims()),
            ],
            h / 8 / (narrow / 32) * (6 * m + 4),
            narrow,
            vec![a, id, w, ws],
            vec![t],
        ),
        (
            SUM,
            &[(0, buffer(sums)), (1, buffer(output)), (2, buffer(invalid))],
            m * h / 256,
            256,
            vec![t, flag],
            vec![y, flag],
        ),
    ];
    let metal = device.metal_device();
    for (name, args, groups, threads, reads, writes) in passes {
        let pipeline = registry.get_pipeline(name, metal)?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < threads as u64
        {
            return Err(error("unsupported SIMD geometry"));
        }
        encoder.set_op_kind(CapturedOpKind::Other);
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(reads, writes);
        }
        let group = MTLSize::new(threads as u64, 1, 1);
        encoder.encode_threadgroups_with_args(pipeline, args, MTLSize::new(groups as u64, 1, 1), group);
        encoder.memory_barrier();
    }
    Ok(())
}
