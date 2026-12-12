//! Served BF16 MXFP4 experts. Both projections share one validated compact
//! route map. No FP16 staging: small weighted activations are normal BF16
//! numbers even when they would round to zero in FP16.
use super::*;
use crate::ops::deepseek41::{validate, DeepSeek41Shape};
use metal::MTLSize;

const GATE: &str = "deepseek41_served_dense_gate_up";
const DOWN: &str = "deepseek41_served_dense_down";

pub(crate) fn register(registry: &mut KernelRegistry) {
    let source = include_str!("../../shaders/deepseek41_served_experts.metal");
    for name in [GATE, DOWN] {
        registry.register_source(name, source);
    }
}

/// Input `[tokens, hidden]` is BF16-rounded F32. `ids` is U32 `[tokens, k]`;
/// `scores` is F32 `[tokens*k]` in that same order. Banks are contiguous
/// GGUF MXFP4 gate, up, down, each `[experts, out, in]` with no row padding
/// (or a flat U8 view of those same bytes).
/// `activated` holds the weighted BF16 SwiGLU in F32 `[tokens*k, intermediate]`.
/// `output` holds raw F32 down products `[tokens*k, hidden]` for the served
/// reduction. Invalid routing poisons the products. Check the reduction's
/// sticky flag before consuming its output. Order preceding writes first.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_experts(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    activated: &MlxBuffer,
    output: &MlxBuffer,
    shape: DeepSeek41Shape,
) -> Result<()> {
    let error = |s: &str| MlxError::InvalidArgument(format!("served MXFP4: {s}"));
    let [gate, up, down] = banks;
    let (h, d, e, k) = (
        shape.hidden_dim(),
        shape.intermediate_dim(),
        shape.experts(),
        shape.top_k(),
    );
    let tokens = input.shape().first().copied().unwrap_or_default();
    if !(1..=8192).contains(&tokens) {
        return Err(error("invalid token count"));
    }
    let rows = tokens * k;
    let x = validate(input, DType::F32, &[tokens, h], false)?;
    let id = validate(ids, DType::U32, &[tokens, k], false)?;
    let score = validate(scores, DType::F32, &[rows], false)?;
    let a = validate(activated, DType::F32, &[rows, d], true)?;
    let y = validate(output, DType::F32, &[rows, h], true)?;
    let stride = h * d / 32 * 17;
    let bank = |w: &MlxBuffer, n, width| {
        let bytes = e * stride;
        let logical = [e, n, width];
        let packed = [bytes];
        let shape: &[usize] = if w.shape().len() == 1 {
            &packed
        } else {
            &logical
        };
        crate::ops::deepseek41::validate_storage(w, DType::U8, shape, bytes, false)
    };
    let g = bank(gate, d, h)?;
    let u = bank(up, d, h)?;
    let w = bank(down, h, d)?;
    let overlaps = |(l, r), (b, end)| l < end && b < r;
    if overlaps(a, y)
        || [x, id, score, g, u, w]
            .into_iter()
            .any(|v| overlaps(a, v) || overlaps(y, v))
    {
        return Err(error("overlapping output"));
    }
    let metal = device.metal_device();
    if !metal.name().starts_with("Apple M5") {
        return Err(error("requires M5 tensor layout"));
    }
    for name in [GATE, DOWN] {
        let pipeline = registry.get_pipeline(name, metal)?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < 32
        {
            return Err(error("unsupported SIMD width"));
        }
    }
    let params = GgmlIdMmDispatchParams {
        n_tokens: tokens as u32,
        top_k: k as u32,
        n: d as u32,
        k: h as u32,
        n_experts: e as u32,
        expert_stride: stride as u64,
        ggml_type: GgmlType::MXFP4,
    };
    let tiles = compact_max_tiles(rows as u64, e as u64);
    let (desc_bytes, list_bytes) = id_mm_scratch_bytes(
        ExpertMmSchedule::CompactTiles,
        e as u32,
        tokens as u32,
        k as u32,
    )?;
    let desc = device.alloc_buffer(desc_bytes, DType::U32, vec![desc_bytes / 4])?;
    let list = device.alloc_buffer(list_bytes, DType::U32, vec![list_bytes / 4])?;
    encoder.set_op_kind(CapturedOpKind::Other);
    encode_compact_map0(
        encoder, registry, device, ids, &desc, &list, &params, tiles, false,
    )?;
    for (name, src, weight, dst, slots, n, width) in [
        (GATE, input, gate, activated, k, d, h),
        (DOWN, activated, down, output, 1, h, d),
    ] {
        let pipeline = registry.get_pipeline(name, metal)?;
        let args = [rows as u32, slots as u32, n as u32, width as u32];
        encoder.set_op_kind(CapturedOpKind::Other);
        if encoder.is_capturing() {
            let table = validate(&desc, DType::U32, desc.shape(), false)?;
            let indices = validate(&list, DType::U32, list.shape(), false)?;
            if name == GATE {
                encoder.set_pending_buffer_ranges(vec![table, indices, x, g, u, score], vec![a]);
            } else {
                encoder.set_pending_buffer_ranges(vec![table, indices, a, w], vec![y]);
            }
        }
        encoder.encode_threadgroups_with_args(
            pipeline,
            &[
                (0, KernelArg::Bytes(as_bytes(&args))),
                (1, KernelArg::Buffer(src)),
                (2, KernelArg::Buffer(weight)),
                (3, KernelArg::Buffer(&desc)),
                (4, KernelArg::Buffer(&list)),
                (5, KernelArg::Buffer(dst)),
                (6, KernelArg::Buffer(up)),
                (7, KernelArg::Buffer(scores)),
            ],
            MTLSize::new(tiles, (n / 32) as u64, 1),
            MTLSize::new(32, 1, 1),
        );
        encoder.memory_barrier();
    }
    Ok(())
}
