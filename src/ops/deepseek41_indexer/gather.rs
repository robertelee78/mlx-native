//! Served query tiles after the candidate source. The same block list indexes
//! both the BF16 keys and the original positions returned by selection.
use super::*;
use crate::ops::deepseek41_candidates::{encode_masked, DeepSeek41CandidateLayout};

pub(super) const GATHER: &str = "deepseek41_served_index_gather";
pub(super) const PREFILL_GATHER: &str = "deepseek41_served_index_prefill_gather";
const BLOCKS: usize = 2048;
const BLOCK: usize = 8;

/// One M5 stream, 1–256 queries. Match dense scoring for the tile width:
/// decode through six rows, then ordered prefill. Supply the source layer's
/// `[1, rows, 2048]` I32 block IDs (eight keys each, trailing -1 padding),
/// `[1, rows, 16384]` F32 scratch and `[1, rows, 512]` I32 destination.
/// Scores use compact order, with padding, future and nonfinite scores set to
/// -inf. Winners use original causal positions plus `offset`, including the
/// earliest gaps on -inf ties. An invalid candidate row yields all -1 IDs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_index_gather(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    candidates: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    dispatch_deepseek41_served_index_gather_open(
        encoder, registry, device, q, kv, weights, candidates, scratch, output, params,
    )?;
    encoder.memory_barrier();
    Ok(())
}

/// Like [`dispatch_deepseek41_served_index_gather`], without its final barrier.
/// Only independent work may follow until the caller orders all outputs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_index_gather_open(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    candidates: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    let (batch, rows, keys) = validate_params(params)?;
    let metal = device.metal_device();
    if batch != 1 || rows > 256 || keys < BLOCKS * BLOCK || !metal.name().starts_with("Apple M5") {
        return Err(MlxError::InvalidArgument(
            "served index gather requires one M5 stream, 1..=256 rows and at least 16384 keys"
                .into(),
        ));
    }
    let layout = DeepSeek41CandidateLayout::new(params, BLOCK as u32, BLOCKS as u32)?;
    let heads = DEEPSEEK41_INDEXER_HEADS;
    let dim = DEEPSEEK41_INDEXER_HEAD_DIM;
    let k = DEEPSEEK41_INDEXER_TOP_K;
    let inputs = [
        query_tiles::validate(q, DType::BF16, &[1, rows, heads, dim])?,
        query_tiles::validate(kv, DType::BF16, &[1, keys, dim])?,
        query_tiles::validate(weights, DType::F32, &[1, rows, heads])?,
        query_tiles::validate(candidates, DType::I32, &layout.candidates_shape())?,
    ];
    let scores = query_tiles::validate(scratch, DType::F32, &[1, rows, BLOCKS * BLOCK])?;
    let ids = query_tiles::validate(output, DType::I32, &[1, rows, k])?;
    for buf in [scratch, output] {
        query_tiles::validate_writable(buf.is_file_backed(), buf.is_cpu_writable())?;
    }
    query_tiles::no_alias(&[inputs[0], inputs[1], inputs[2], inputs[3], scores, ids])?;
    let (name, threads, columns) = if rows <= 6 {
        (GATHER, 128, 64)
    } else {
        (PREFILL_GATHER, 64, 32)
    };
    let pipeline = registry.get_pipeline(name, metal)?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(MlxError::InvalidArgument(
            "unsupported served index gather threadgroup".into(),
        ));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(inputs.to_vec(), vec![scores]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(params))),
            (1, KernelArg::Buffer(q)),
            (2, KernelArg::Buffer(kv)),
            (3, KernelArg::Buffer(weights)),
            (4, KernelArg::Buffer(scratch)),
            (5, KernelArg::Buffer(candidates)),
        ],
        MTLSize::new(rows as u64, (BLOCKS * BLOCK / columns) as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![scores, inputs[3]], vec![ids]);
    }
    encode_masked(
        encoder, registry, device, scratch, candidates, output, k, 0, layout, true,
    )
}
