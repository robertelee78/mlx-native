//! Owned DeepSeek-V4.1 lightning indexer and causal top-512 selection.

use metal::MTLSize;

use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::kernel_registry::KernelRegistry;

pub const DEEPSEEK41_INDEXER_HEADS: usize = 32;
pub const DEEPSEEK41_INDEXER_HEAD_DIM: usize = 128;
pub const DEEPSEEK41_INDEXER_TOP_K: usize = 512;
pub const DEEPSEEK41_INDEXER_SCORE_KERNEL: &str = "deepseek41_indexer_score_bf16";
pub const DEEPSEEK41_INDEXER_SCORE_RNE_KERNEL: &str = "deepseek41_indexer_score_rne_bf16";
pub const DEEPSEEK41_INDEXER_SCORE_MMA_KERNEL: &str = "deepseek41_indexer_score_mma_bf16";
pub const DEEPSEEK41_SERVED_INDEX_DECODE: &str = "deepseek41_served_index_decode";
pub const DEEPSEEK41_SERVED_INDEX_PREFILL: &str = "deepseek41_served_index_prefill";
pub const DEEPSEEK41_INDEXER_TOPK_BLOCK_KERNEL: &str = "deepseek41_indexer_topk_block_i32";
pub const DEEPSEEK41_INDEXER_TOPK_MERGE_KERNEL: &str = "deepseek41_indexer_topk_merge_i32";
pub const DEEPSEEK41_INDEXER_TOPK_FINALIZE_KERNEL: &str = "deepseek41_indexer_topk_finalize_i32";
const SCORE_THREADS: u64 = 256;
const SCORE_KEYS_PER_GROUP: usize = 64;
const SCORE_QUERIES_PER_GROUP: usize = 8;
const TOPK_BLOCK_THREADS: usize = 1024;
const TOPK_MERGE_THREADS: u64 = 256;

pub static DEEPSEEK41_INDEXER_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_indexer.metal");
pub static DEEPSEEK41_SERVED_INDEX_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_index.metal");

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(
        DEEPSEEK41_INDEXER_SCORE_KERNEL,
        DEEPSEEK41_INDEXER_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_INDEXER_SCORE_RNE_KERNEL,
        DEEPSEEK41_INDEXER_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_INDEXER_SCORE_MMA_KERNEL,
        DEEPSEEK41_INDEXER_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_SERVED_INDEX_DECODE,
        DEEPSEEK41_SERVED_INDEX_SHADER_SOURCE,
    );
    registry.register_source(gather::GATHER, DEEPSEEK41_SERVED_INDEX_SHADER_SOURCE);
    registry.register_source(
        gather::PREFILL_GATHER,
        DEEPSEEK41_SERVED_INDEX_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_SERVED_INDEX_PREFILL,
        DEEPSEEK41_SERVED_INDEX_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_INDEXER_TOPK_BLOCK_KERNEL,
        DEEPSEEK41_INDEXER_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_INDEXER_TOPK_MERGE_KERNEL,
        DEEPSEEK41_INDEXER_SHADER_SOURCE,
    );
    registry.register_source(
        DEEPSEEK41_INDEXER_TOPK_FINALIZE_KERNEL,
        DEEPSEEK41_INDEXER_SHADER_SOURCE,
    );
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeepSeek41IndexerParams {
    pub batch: u32,
    pub query_len: u32,
    pub kv_len: u32,
    pub start_pos: u32,
    pub ratio: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub top_k: u32,
    pub offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DeepSeek41IndexerOutputLayout {
    row_stride: u32,
    column_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DeepSeek41IndexerTopKPlan {
    block_threads: u32,
    block_count: u32,
    list_count: u32,
    scratch_row_stride: u32,
}

/// I32 elements required by the optimized top-k ping-pong workspace.
pub fn deepseek41_indexer_topk_scratch_elements(
    batch: usize,
    queries: usize,
    kv_len: usize,
) -> Result<usize> {
    let block_count = kv_len.div_ceil(TOPK_BLOCK_THREADS);
    checked_shape(&[batch, queries, 2, block_count, DEEPSEEK41_INDEXER_TOP_K])
}

fn checked_shape(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |count, &dim| {
        count.checked_mul(dim).ok_or_else(|| {
            MlxError::InvalidArgument(format!(
                "deepseek41_indexer: shape product overflows: {dims:?}"
            ))
        })
    })
}

fn validate_buffer(buf: &MlxBuffer, name: &str, dtype: DType, shape: &[usize]) -> Result<()> {
    query_tiles::validate(buf, dtype, shape)
        .map(|_| ())
        .map_err(|error| MlxError::InvalidArgument(format!("deepseek41_indexer: {name}: {error}")))
}

pub(super) fn buffer_range(buffer: &MlxBuffer) -> (usize, usize) {
    let start = buffer.contents_ptr() as usize + buffer.byte_offset() as usize;
    (start, start + buffer.data_byte_len())
}

fn validate_params(p: &DeepSeek41IndexerParams) -> Result<(usize, usize, usize)> {
    if p.batch == 0 || p.query_len == 0 || p.kv_len == 0 {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: batch, query_len, and kv_len must be nonzero".into(),
        ));
    }
    if p.kv_len > i32::MAX as u32 {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: kv_len exceeds signed index capacity".into(),
        ));
    }
    if p.start_pos.checked_add(p.query_len).is_none() {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: start_pos + query_len overflows".into(),
        ));
    }
    if !matches!(p.ratio, 1 | 2)
        || p.heads as usize != DEEPSEEK41_INDEXER_HEADS
        || p.head_dim as usize != DEEPSEEK41_INDEXER_HEAD_DIM
        || p.top_k as usize != DEEPSEEK41_INDEXER_TOP_K
    {
        return Err(MlxError::InvalidArgument(format!(
            "deepseek41_indexer: production shape is ratio=1/2, heads=32, head_dim=128, top_k=512; got {}, {}, {}, {}",
            p.ratio, p.heads, p.head_dim, p.top_k
        )));
    }
    if p.offset < 0 {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: offset must be nonnegative; -1 is reserved for the sentinel"
                .into(),
        ));
    }
    let valid = (p.start_pos + p.query_len) as usize / p.ratio as usize;
    if valid > p.kv_len as usize {
        return Err(MlxError::InvalidArgument(format!(
            "deepseek41_indexer: kv_len {} is shorter than {valid} causal compressed entries",
            p.kv_len
        )));
    }
    if valid > 0 && (p.offset as i64 + valid as i64 - 1) > i32::MAX as i64 {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: offset plus compressed index exceeds i32".into(),
        ));
    }
    let groups = checked_shape(&[p.batch as usize, p.query_len as usize, p.kv_len as usize])?;
    if groups > u32::MAX as usize {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: dispatch grid exceeds Metal uint indexing".into(),
        ));
    }
    Ok((p.batch as usize, p.query_len as usize, p.kv_len as usize))
}

/// Score and select compressed KV entries for prefill or one-token decode.
///
/// Computes `sum_heads(relu(dot(q, kv)) * weights)`. Prefill/decode causal
/// limits are derived from absolute query position and ratio one or two. `scratch`
/// is overwritten during top-k selection. Output is always
/// `[batch, query_len, 512]`; unavailable/invalid entries are `-1`, while
/// selected entries include `offset` and are sorted by ascending position.
/// Exact score ties choose the lower source index. Ratios one and two are supported.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_indexer(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    let (batch, queries, kv_len) = validate_params(params)?;
    let topk_elements = deepseek41_indexer_topk_scratch_elements(batch, queries, kv_len)?;
    let topk_scratch = device.alloc_buffer(
        checked_shape(&[topk_elements, DType::I32.size_of()])?,
        DType::I32,
        vec![batch, queries, topk_elements / (batch * queries)],
    )?;
    dispatch_deepseek41_indexer_into(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        &topk_scratch,
        output,
        DEEPSEEK41_INDEXER_TOP_K,
        0,
        params,
    )
}

/// Score and select compressed KV entries into a strided output row.
///
/// This is the batched-prefill sibling of [`dispatch_deepseek41_indexer`]. It
/// writes the 512 selected indices at `column_offset` inside each
/// `row_stride`-wide `[batch, query]` row, leaving every other column
/// untouched. The contiguous entry point above remains source-compatible.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_indexer_into(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    topk_scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Banks(topk_scratch),
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        DEEPSEEK41_INDEXER_SCORE_KERNEL,
        None,
    )
}

/// Diagnostic variant of [`dispatch_deepseek41_indexer_into`] matching the
/// reference BF16 score boundaries. Supply already scaled, BF16-rounded
/// head `weights` widened to F32. The dot before ReLU, weighted contribution,
/// and sum across heads each round to BF16 (nearest, ties to even).
///
/// Selection leaves the causal F32 `scratch` `[batch, query_len, kv_len]`
/// intact for candidate reduction. Size the separate I32 workspace with
/// [`deepseek41_indexer_topk_scratch_elements`].
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_indexer_into_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    topk_scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Banks(topk_scratch),
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        DEEPSEEK41_INDEXER_SCORE_RNE_KERNEL,
        None,
    )
}

/// M5 served scoring with BF16 queries and keys and already scaled F32 weights.
/// Dots, ReLU, weighted contributions and totals stay in F32. Decode (1..=6
/// queries) reduces four head partitions; prefill adds heads in order.
///
/// Like [`dispatch_deepseek41_indexer_into_bf16`], leaves all causal scores
/// in `scratch` (future or nonfinite scores are `-inf`) and writes the top
/// 512 in position order, including `offset`, with `-1` padding.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_indexer_into_served(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    topk_scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    let kernel = if params.query_len <= 6 {
        DEEPSEEK41_SERVED_INDEX_DECODE
    } else {
        DEEPSEEK41_SERVED_INDEX_PREFILL
    };
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Banks(topk_scratch),
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        kernel,
        None,
    )
}

/// The scores of [`dispatch_deepseek41_indexer_into_served`] without a
/// selection, for a caller that ranks them itself. One to six queries.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_index_scores(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scores: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    if params.query_len > 6 {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: scores alone take one to six queries".into(),
        ));
    }
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scores,
        Selection::Radix,
        None,
        DEEPSEEK41_INDEXER_TOP_K,
        0,
        params,
        DEEPSEEK41_SERVED_INDEX_DECODE,
        None,
    )
}

/// [`dispatch_deepseek41_indexer_into_served`] for one to six queries over at
/// most 131,072 keys, with the register selection and no merge workspace.
/// That function takes this selection itself from 16,384 keys on. Below, the
/// two can differ if a finished score is too small for a normal F32: this
/// selection ranks its bits, that one may count it as zero. The caller chooses.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_index_register(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    if params.query_len > 6 || params.kv_len > 131_072 {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: register selection takes one to six queries and 131,072 keys"
                .into(),
        ));
    }
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Register,
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        DEEPSEEK41_SERVED_INDEX_DECODE,
        None,
    )
}

/// Served prefill with causal radix selection and no merge workspace.
/// Same scores and strided output as [`dispatch_deepseek41_indexer_into_served`].
/// At least 128 queries are required, including on the final tile.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_index_radix(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Radix,
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        DEEPSEEK41_SERVED_INDEX_PREFILL,
        None,
    )
}

/// Encode the indexer with the same half-staged simdgroup-MMA arithmetic
/// used by the reference Metal lightning-indexer kernel.
///
/// The ordinary [`dispatch_deepseek41_indexer_into`] entry point remains the
/// BF16-to-F32 reference path. Model runtimes that need production throughput
/// can opt into this explicitly without consulting process-global state.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_indexer_into_mma(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    topk_scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Banks(topk_scratch),
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        DEEPSEEK41_INDEXER_SCORE_MMA_KERNEL,
        None,
    )
}

/// The main query projection of one to six decoded rows, for
/// [`dispatch_deepseek41_indexer_into_served_beside`]: the operands of
/// [`query::project_after_index`](super::deepseek41_served_linear::query::project_after_index).
#[derive(Clone, Copy)]
pub struct ServedIndexQuery<'a> {
    pub latent: &'a MlxBuffer,
    pub phases: &'a MlxBuffer,
    pub weights: &'a super::deepseek41_served_linear::DeepSeek41DecodeWeights,
    pub output: &'a MlxBuffer,
}

/// [`dispatch_deepseek41_indexer_into_served`] for one to six queries, with their
/// main query projection launched beside the first selection pass, not after the
/// last. The projection depends on no score, so both outputs keep their bits.
/// Order the latent and phases before dispatch and the query after it.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_indexer_into_served_beside(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    topk_scratch: &MlxBuffer,
    output: &MlxBuffer,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
    query: ServedIndexQuery<'_>,
) -> Result<()> {
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Banks(topk_scratch),
        Some(output),
        output_row_stride,
        output_column_offset,
        params,
        DEEPSEEK41_SERVED_INDEX_DECODE,
        Some(query),
    )
}

enum Selection<'a> {
    Banks(&'a MlxBuffer),
    Radix,
    Register,
    Publish(&'a MlxBuffer),
    LongPublish(&'a MlxBuffer, &'a MlxBuffer),
}

/// Long served decode, one batch with one to six rows. Only ratio-one
/// producers publishing 2,048 eight-key blocks use this selection schedule.
pub fn supports_deepseek41_long_publish(device: &MlxDevice, p: &DeepSeek41IndexerParams) -> bool {
    p.batch == 1
        && (1..=6).contains(&p.query_len)
        && p.ratio == 1
        && (131_073..=1_048_576).contains(&p.kv_len)
        && crate::tuned_m5(&device.name())
}

/// Score once and publish both ordered lists on the long served path.
/// `output` is I32 [1, rows, 512] with the direct offset. `blocks` is I32
/// [1, rows, 2048] with unshifted octet IDs. Reuses the ordinary served
/// top-k workspace; all buffers must be disjoint. Scores remain live.
/// Order inputs and destinations before calling. Includes a final barrier.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_long_publish(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    topk_scratch: &MlxBuffer,
    output: &MlxBuffer,
    blocks: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    if !supports_deepseek41_long_publish(device, params) {
        return Err(MlxError::InvalidArgument(
            "unsupported long index publication geometry".into(),
        ));
    }
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::LongPublish(topk_scratch, blocks),
        Some(output),
        DEEPSEEK41_INDEXER_TOP_K,
        0,
        params,
        DEEPSEEK41_SERVED_INDEX_DECODE,
        None,
    )?;
    encoder.memory_barrier();
    Ok(())
}

/// One octet per register, nine registers per lane. Shorter prefixes
/// already have a five-register specialization; keep that path unchanged.
pub fn supports_deepseek41_joint_publish(device: &MlxDevice, p: &DeepSeek41IndexerParams) -> bool {
    p.batch == 1
        && p.query_len == 1
        && p.ratio == 1
        && (40_961..=73_728).contains(&p.kv_len)
        && crate::tuned_m5(&device.name())
}

/// Served singleton indexer with two ordered outputs. `output` holds the
/// 512 direct IDs (with offset); `blocks` holds 2048 unshifted octet IDs
/// with the newest octet pinned. Both are contiguous I32 [1, 1, count].
/// Scores remain live. Order all inputs and destinations before dispatch.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_joint_publish(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    blocks: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    dispatch_deepseek41_joint_publish_open(
        encoder, registry, device, q, kv, weights, scratch, output, blocks, params,
    )?;
    encoder.memory_barrier();
    Ok(())
}

/// Like [`dispatch_deepseek41_joint_publish`], without its final barrier.
/// Only independent work may follow until the caller orders all outputs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_joint_publish_open(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    output: &MlxBuffer,
    blocks: &MlxBuffer,
    params: &DeepSeek41IndexerParams,
) -> Result<()> {
    if !supports_deepseek41_joint_publish(device, params) {
        return Err(MlxError::InvalidArgument(
            "unsupported joint index publication geometry".into(),
        ));
    }
    dispatch_deepseek41_indexer_into_with_score_kernel(
        encoder,
        registry,
        device,
        q,
        kv,
        weights,
        scratch,
        Selection::Publish(blocks),
        Some(output),
        DEEPSEEK41_INDEXER_TOP_K,
        0,
        params,
        DEEPSEEK41_SERVED_INDEX_DECODE,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_deepseek41_indexer_into_with_score_kernel(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    kv: &MlxBuffer,
    weights: &MlxBuffer,
    scratch: &MlxBuffer,
    selection: Selection<'_>,
    output: Option<&MlxBuffer>,
    output_row_stride: usize,
    output_column_offset: usize,
    params: &DeepSeek41IndexerParams,
    score_kernel: &str,
    beside: Option<ServedIndexQuery<'_>>,
) -> Result<()> {
    let (batch, queries, kv_len) = validate_params(params)?;
    let tail_end = output_column_offset
        .checked_add(DEEPSEEK41_INDEXER_TOP_K)
        .ok_or_else(|| {
            MlxError::InvalidArgument(
                "deepseek41_indexer: output column offset plus top-k overflows".into(),
            )
        })?;
    if tail_end > output_row_stride {
        return Err(MlxError::InvalidArgument(format!(
            "deepseek41_indexer: output tail {output_column_offset}..{tail_end} exceeds row stride {output_row_stride}"
        )));
    }
    let output_layout = DeepSeek41IndexerOutputLayout {
        row_stride: u32::try_from(output_row_stride).map_err(|_| {
            MlxError::InvalidArgument(
                "deepseek41_indexer: output row stride exceeds Metal uint indexing".into(),
            )
        })?,
        column_offset: u32::try_from(output_column_offset).map_err(|_| {
            MlxError::InvalidArgument(
                "deepseek41_indexer: output column offset exceeds Metal uint indexing".into(),
            )
        })?,
    };
    validate_buffer(
        q,
        "q",
        DType::BF16,
        &[
            batch,
            queries,
            DEEPSEEK41_INDEXER_HEADS,
            DEEPSEEK41_INDEXER_HEAD_DIM,
        ],
    )?;
    validate_buffer(
        kv,
        "kv",
        DType::BF16,
        &[batch, kv_len, DEEPSEEK41_INDEXER_HEAD_DIM],
    )?;
    validate_buffer(
        weights,
        "weights",
        DType::F32,
        &[batch, queries, DEEPSEEK41_INDEXER_HEADS],
    )?;
    validate_buffer(scratch, "scratch", DType::F32, &[batch, queries, kv_len])?;
    let block_count = kv_len.div_ceil(TOPK_BLOCK_THREADS);
    let scratch_row_stride = block_count
        .checked_mul(DEEPSEEK41_INDEXER_TOP_K)
        .ok_or_else(|| {
            MlxError::InvalidArgument("deepseek41_indexer: top-k row stride overflows".into())
        })?;
    let topk_scratch = match selection {
        Selection::Banks(buffer) | Selection::LongPublish(buffer, _) => Some(buffer),
        _ => None,
    };
    if let Some(banks) = topk_scratch {
        validate_buffer(
            banks,
            "topk_scratch",
            DType::I32,
            &[batch, queries, 2 * scratch_row_stride],
        )?;
    }
    if let Some(output) = output {
        validate_buffer(
            output,
            "output",
            DType::I32,
            &[batch, queries, output_row_stride],
        )?;
    }

    for writable in [scratch].into_iter().chain(output).chain(topk_scratch) {
        query_tiles::validate_writable(writable.is_file_backed(), writable.is_cpu_writable())?;
    }
    let mut ranges = [
        query_tiles::physical_range(q)?,
        query_tiles::physical_range(kv)?,
        query_tiles::physical_range(weights)?,
        query_tiles::physical_range(scratch)?,
        (0, 0),
        (0, 0),
        (0, 0),
    ];
    let mut used = 4;
    if let Some(output) = output {
        ranges[used] = query_tiles::physical_range(output)?;
        used += 1;
    }
    if let Some(banks) = topk_scratch {
        ranges[used] = query_tiles::physical_range(banks)?;
        used += 1;
    }
    if let Selection::Publish(blocks) | Selection::LongPublish(_, blocks) = selection {
        validate_buffer(blocks, "blocks", DType::I32, &[1, queries, 2048])?;
        query_tiles::validate_writable(blocks.is_file_backed(), blocks.is_cpu_writable())?;
        ranges[used] = query_tiles::physical_range(blocks)?;
        used += 1;
    }
    query_tiles::no_alias(&ranges[..used])?;
    if let Some(query) = &beside {
        if queries > 6 || output.is_none() {
            return Err(MlxError::InvalidArgument(
                "deepseek41_indexer: a query projection rides beside one to six selected rows"
                    .into(),
            ));
        }
        let written = query_tiles::physical_range(query.output)?;
        let read = [
            query_tiles::physical_range(query.latent)?,
            query_tiles::physical_range(query.phases)?,
        ];
        let overlaps = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
        if ranges[..used].iter().any(|&range| overlaps(range, written))
            || ranges[3..used]
                .iter()
                .any(|&range| read.iter().any(|&source| overlaps(range, source)))
        {
            return Err(MlxError::InvalidArgument(
                "deepseek41_indexer: the query projection overlaps the index".into(),
            ));
        }
    }

    let metal = device.metal_device();
    let served = matches!(
        score_kernel,
        DEEPSEEK41_SERVED_INDEX_DECODE | DEEPSEEK41_SERVED_INDEX_PREFILL
    );
    let bulk = score_kernel == DEEPSEEK41_SERVED_INDEX_PREFILL && queries >= 128;
    let short =
        score_kernel == DEEPSEEK41_SERVED_INDEX_DECODE && (1..=131072).contains(&kv_len);
    let register = matches!(selection, Selection::Register);
    let merge = if bulk || short || register || output.is_none() {
        None
    } else {
        Some(topk_scratch.ok_or_else(|| {
            MlxError::InvalidArgument(
                "deepseek41_indexer: bank-free prefill requires at least 128 queries".into(),
            )
        })?)
    };
    if served && !metal.name().starts_with("Apple M5") {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: served scores require M5 tensor register layout".into(),
        ));
    }
    let (groups_x, groups_y, threads) = match score_kernel {
        // One SIMD group per row. A group streams disjoint sets of 16 keys,
        // reusing Q across iterations for long contexts.
        DEEPSEEK41_SERVED_INDEX_DECODE => {
            (kv_len.div_ceil(16).min(320), 1, 32 * queries as u64)
        }
        DEEPSEEK41_SERVED_INDEX_PREFILL => {
            let rows = if queries <= 16 { 16 } else { 32 };
            (queries.div_ceil(rows), kv_len.div_ceil(32), 2 * rows as u64)
        }
        _ => (
            kv_len.div_ceil(SCORE_KEYS_PER_GROUP),
            queries.div_ceil(SCORE_QUERIES_PER_GROUP),
            SCORE_THREADS,
        ),
    };
    let score_pipeline = registry.get_pipeline(score_kernel, metal)?;
    if served
        && (score_pipeline.thread_execution_width() != 32
            || score_pipeline.max_total_threads_per_threadgroup() < threads
            || score_pipeline.static_threadgroup_memory_length()
                > metal.max_threadgroup_memory_length())
    {
        return Err(MlxError::InvalidArgument(
            "deepseek41_indexer: unsupported served score threadgroup geometry".into(),
        ));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    let score_params = DeepSeek41IndexerParams {
        batch: 1,
        ..*params
    };
    let mut encode_score =
        |q: &MlxBuffer, kv: &MlxBuffer, weights: &MlxBuffer, scratch: &MlxBuffer| {
            if encoder.is_capturing() {
                encoder.set_pending_buffer_ranges(
                    vec![buffer_range(q), buffer_range(kv), buffer_range(weights)],
                    vec![buffer_range(scratch)],
                );
            }
            encoder.encode_threadgroups_with_args(
                score_pipeline,
                &[
                    (0, KernelArg::Bytes(as_bytes(&score_params))),
                    (1, KernelArg::Buffer(q)),
                    (2, KernelArg::Buffer(kv)),
                    (3, KernelArg::Buffer(weights)),
                    (4, KernelArg::Buffer(scratch)),
                ],
                MTLSize::new(groups_x as u64, groups_y as u64, 1),
                MTLSize::new(threads, 1, 1),
            );
        };
    if batch == 1 {
        encode_score(q, kv, weights, scratch);
    } else {
        for batch_index in 0..batch {
            let q_view = q
                .slice_view(
                    (batch_index
                        * queries
                        * DEEPSEEK41_INDEXER_HEADS
                        * DEEPSEEK41_INDEXER_HEAD_DIM
                        * DType::BF16.size_of()) as u64,
                    queries * DEEPSEEK41_INDEXER_HEADS * DEEPSEEK41_INDEXER_HEAD_DIM,
                )
                .with_shape(vec![
                    1,
                    queries,
                    DEEPSEEK41_INDEXER_HEADS,
                    DEEPSEEK41_INDEXER_HEAD_DIM,
                ])?;
            let kv_view = kv
                .slice_view(
                    (batch_index * kv_len * DEEPSEEK41_INDEXER_HEAD_DIM * DType::BF16.size_of())
                        as u64,
                    kv_len * DEEPSEEK41_INDEXER_HEAD_DIM,
                )
                .with_shape(vec![1, kv_len, DEEPSEEK41_INDEXER_HEAD_DIM])?;
            let weights_view = weights
                .slice_view(
                    (batch_index * queries * DEEPSEEK41_INDEXER_HEADS * DType::F32.size_of())
                        as u64,
                    queries * DEEPSEEK41_INDEXER_HEADS,
                )
                .with_shape(vec![1, queries, DEEPSEEK41_INDEXER_HEADS])?;
            let scratch_view = scratch
                .slice_view(
                    (batch_index * queries * kv_len * DType::F32.size_of()) as u64,
                    queries * kv_len,
                )
                .with_shape(vec![1, queries, kv_len])?;
            encode_score(&q_view, &kv_view, &weights_view, &scratch_view);
        }
    }
    encoder.memory_barrier();
    let Some(output) = output else {
        return Ok(());
    };
    // Independent of the scores: it shares the first selection pass, and its
    // own barrier ends that pass.
    let project = |encoder: &mut CommandEncoder,
                   registry: &mut KernelRegistry,
                   query: ServedIndexQuery<'_>| {
        super::deepseek41_served_linear::query::project_after_index(
            encoder,
            registry,
            device,
            query.latent,
            query.phases,
            query.weights,
            query.output,
        )
    };

    // Bulk rows amortize streaming radix. For short decode, use a single
    // register group when the complete row fits; keep the merge schedule
    // outside the measured range. Both paths leave the original scores live.
    let Some(topk_scratch) = merge else {
        if let Selection::Publish(blocks) = selection {
            if encoder.is_capturing() {
                encoder.set_pending_buffer_ranges(
                    vec![buffer_range(scratch)],
                    vec![buffer_range(output), buffer_range(blocks)],
                );
            }
            return super::deepseek41_candidates::publish_causal(
                encoder, registry, device, scratch, output, blocks, params,
            );
        }
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(vec![buffer_range(scratch)], vec![buffer_range(output)]);
        }
        super::deepseek41_candidates::select_causal(
            encoder,
            registry,
            device,
            scratch,
            output,
            [output_layout.row_stride, output_layout.column_offset],
            params,
            matches!(selection, Selection::Radix),
        )?;
        return beside.map_or(Ok(()), |query| project(encoder, registry, query));
    };

    if score_kernel == DEEPSEEK41_SERVED_INDEX_DECODE
        && (1..=6).contains(&queries)
        && (131_073..=1_048_576).contains(&kv_len)
    {
        if let Some(query) = beside {
            project(encoder, registry, query)?;
        }
        return super::deepseek41_candidates::select_long(
            encoder,
            registry,
            device,
            scratch,
            topk_scratch,
            output,
            match selection {
                Selection::LongPublish(_, blocks) => Some(blocks),
                _ => None,
            },
            [output_layout.row_stride, output_layout.column_offset],
            params,
        );
    }

    let plan = DeepSeek41IndexerTopKPlan {
        block_threads: TOPK_BLOCK_THREADS as u32,
        block_count: block_count as u32,
        list_count: block_count as u32,
        scratch_row_stride: scratch_row_stride as u32,
    };
    let bank_elements = batch * queries * scratch_row_stride;
    let bank_a = topk_scratch
        .slice_view(0, bank_elements)
        .with_shape(vec![bank_elements])?;
    let bank_b = topk_scratch
        .slice_view((bank_elements * DType::I32.size_of()) as u64, bank_elements)
        .with_shape(vec![bank_elements])?;
    let block_pipeline =
        registry.get_pipeline(DEEPSEEK41_INDEXER_TOPK_BLOCK_KERNEL, device.metal_device())?;
    if block_pipeline.max_total_threads_per_threadgroup() < TOPK_BLOCK_THREADS as u64 {
        return Err(MlxError::InvalidArgument(format!(
            "deepseek41_indexer: Metal pipeline supports only {} top-k threads; {TOPK_BLOCK_THREADS} required",
            block_pipeline.max_total_threads_per_threadgroup()
        )));
    }
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![buffer_range(scratch)], vec![buffer_range(&bank_a)]);
    }
    encoder.encode_threadgroups_with_args_and_shared(
        block_pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(params))),
            (1, KernelArg::Bytes(as_bytes(&plan))),
            (2, KernelArg::Buffer(scratch)),
            (3, KernelArg::Buffer(&bank_a)),
        ],
        &[(0, (TOPK_BLOCK_THREADS * DType::I32.size_of()) as u64)],
        MTLSize::new((batch * queries * block_count) as u64, 1, 1),
        MTLSize::new(TOPK_BLOCK_THREADS as u64, 1, 1),
    );
    match beside {
        Some(query) => project(encoder, registry, query)?,
        None => encoder.memory_barrier(),
    }

    let merge_pipeline =
        registry.get_pipeline(DEEPSEEK41_INDEXER_TOPK_MERGE_KERNEL, device.metal_device())?;
    let mut list_count = block_count;
    let mut input = &bank_a;
    let mut merge_output = &bank_b;
    while list_count > 1 {
        let merge_plan = DeepSeek41IndexerTopKPlan {
            list_count: list_count as u32,
            ..plan
        };
        let merged_lists = list_count.div_ceil(2);
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(
                vec![buffer_range(scratch), buffer_range(input)],
                vec![buffer_range(merge_output)],
            );
        }
        encoder.encode_threadgroups_with_args(
            merge_pipeline,
            &[
                (0, KernelArg::Bytes(as_bytes(params))),
                (1, KernelArg::Bytes(as_bytes(&merge_plan))),
                (2, KernelArg::Buffer(scratch)),
                (3, KernelArg::Buffer(input)),
                (4, KernelArg::Buffer(merge_output)),
            ],
            MTLSize::new((batch * queries * merged_lists) as u64, 1, 1),
            MTLSize::new(TOPK_MERGE_THREADS, 1, 1),
        );
        encoder.memory_barrier();
        std::mem::swap(&mut input, &mut merge_output);
        list_count = merged_lists;
    }

    let final_plan = DeepSeek41IndexerTopKPlan {
        list_count: 1,
        ..plan
    };
    let finalize_pipeline = registry.get_pipeline(
        DEEPSEEK41_INDEXER_TOPK_FINALIZE_KERNEL,
        device.metal_device(),
    )?;
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![buffer_range(input)], vec![buffer_range(output)]);
    }
    encoder.encode_threadgroups_with_args(
        finalize_pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(params))),
            (1, KernelArg::Bytes(as_bytes(&final_plan))),
            (2, KernelArg::Bytes(as_bytes(&output_layout))),
            (3, KernelArg::Buffer(input)),
            (4, KernelArg::Buffer(output)),
        ],
        MTLSize::new((batch * queries) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    Ok(())
}

mod gather;
pub use gather::{
    dispatch_deepseek41_served_index_gather, dispatch_deepseek41_served_index_gather_open,
};

mod query_tiles;
pub use query_tiles::{
    deepseek41_indexer_query_tile_plan, dispatch_deepseek41_indexer_into_mma_tiled,
    DeepSeek41IndexerQueryTilePlan,
};
