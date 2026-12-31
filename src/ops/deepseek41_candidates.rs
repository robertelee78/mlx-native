//! Two-level DeepSeek-V4.1 selection over the indexer's F32 score rows.
//!
//! A compact mask lists kept block IDs in position order rather than repeating
//! a boolean at every position. Retain just that list across layers. The source
//! layer's own top-512 is unmasked; later layers supply their own scores to
//! [`dispatch_deepseek41_masked_topk_into`]. Neither path mutates those scores.

use metal::{ComputePipelineState, MTLSize};

use super::deepseek41_indexer::{buffer_range, DeepSeek41IndexerParams, DEEPSEEK41_INDEXER_TOP_K};
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

pub static DEEPSEEK41_CANDIDATES_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_candidates.metal");

const MAXIMA: &str = "deepseek41_candidate_maxima_f32";
const SELECT: &str = "deepseek41_candidate_blocks_i32";
const MASKED: &str = "deepseek41_candidate_masked_topk_i32";
const GATHERED: &str = "deepseek41_candidate_gathered_topk_i32";
const GATHERED_REGISTER: &str = "deepseek41_gathered_register_i32";
const CAUSAL: &str = "deepseek41_served_index_topk_i32";
const STRIPES: &str = "deepseek41_served_stripes_i32";
// One register per key of a whole short row: 4096, 8192 or 16384 keys.
const DENSE_REGISTER: [&str; 3] = [
    "deepseek41_dense_register_4",
    "deepseek41_dense_register_8",
    "deepseek41_dense_register_16",
];
const MASKED_REGISTER: [&str; 3] = [
    "deepseek41_masked_register_4",
    "deepseek41_masked_register_8",
    "deepseek41_masked_register_16",
];
const REGISTER_5: &str = "deepseek41_served_register_5";
const REGISTER_16: &str = "deepseek41_served_register_16";
const PUBLISH_9: &str = "deepseek41_served_publish_9";
const CHUNK_32K: &str = "deepseek41_served_chunk_32k";
const MERGE_4: &str = "deepseek41_served_merge_4";
const MERGE_8: &str = "deepseek41_served_merge_8";
const MERGE_16: &str = "deepseek41_served_merge_16";
const PUBLISH_CHUNK: &str = "deepseek41_publish_chunk_32k";
const PEAK_SLAB: &str = "deepseek41_peak_slab";
const PEAK_MERGE_4: &str = "deepseek41_peak_merge_4";
const PEAK_MERGE_8: &str = "deepseek41_peak_merge_8";
const PEAK_MERGE_16: &str = "deepseek41_peak_merge_16";
const THREADS: u64 = 256;
pub const DEEPSEEK41_CANDIDATE_KERNELS: [&str; 3] = [MAXIMA, SELECT, MASKED];

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(CAUSAL, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    registry.register_source(STRIPES, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    registry.register_source(REGISTER_5, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    registry.register_source(REGISTER_16, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    registry.register_source(PUBLISH_9, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    for name in [
        CHUNK_32K,
        MERGE_4,
        MERGE_8,
        MERGE_16,
        PUBLISH_CHUNK,
        PEAK_SLAB,
        PEAK_MERGE_4,
        PEAK_MERGE_8,
        PEAK_MERGE_16,
    ] {
        registry.register_source(name, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    }
    registry.register_source(GATHERED, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    registry.register_source(GATHERED_REGISTER, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    for name in DEEPSEEK41_CANDIDATE_KERNELS
        .into_iter()
        .chain(DENSE_REGISTER)
        .chain(MASKED_REGISTER)
    {
        registry.register_source(name, DEEPSEEK41_CANDIDATES_SHADER_SOURCE);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    queries: u32,
    width: u32,
    start: u32,
    ratio: u32,
    block_size: u32,
    blocks: u32,
    capacity: u32,
    offset: i32,
}

/// Validated score tile and mask geometry. Use the same layout for both levels.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeek41CandidateLayout {
    batch: u32,
    params: Params,
}

impl DeepSeek41CandidateLayout {
    /// Production uses 8 positions and 2048 blocks; the synthetic model uses
    /// 2 and 1. Query `j` sees `(start_pos + j + 1) / ratio` positions.
    /// Only selection fields matter here, not the heads that produced scores.
    pub fn new(p: &DeepSeek41IndexerParams, block_size: u32, top_k_blocks: u32) -> Result<Self> {
        if !matches!(block_size, 2 | 8) || !(1..=2048).contains(&top_k_blocks) {
            return Err(invalid("expected block size 2 or 8 and 1..=2048 picks"));
        }
        if p.batch == 0
            || p.query_len == 0
            || p.kv_len == 0
            || p.kv_len > i32::MAX as u32
            || !matches!(p.ratio, 1 | 2)
            || p.top_k as usize != DEEPSEEK41_INDEXER_TOP_K
            || p.batch
                .checked_mul(p.query_len)
                .and_then(|rows| rows.checked_mul(p.kv_len))
                .is_none()
        {
            return Err(invalid("invalid indexer dimensions, ratio or top-k"));
        }
        let valid = p
            .start_pos
            .checked_add(p.query_len)
            .ok_or_else(|| invalid("query position overflow"))?
            / p.ratio;
        if valid > p.kv_len || p.offset < 0 || i64::from(p.offset) + i64::from(valid) - 1 > i64::from(i32::MAX) {
            return Err(invalid("causal extent or output index out of range"));
        }
        let blocks = p.kv_len.div_ceil(block_size);
        Ok(Self {
            batch: p.batch,
            params: Params {
                queries: p.query_len,
                width: p.kv_len,
                start: p.start_pos,
                ratio: p.ratio,
                block_size,
                blocks,
                capacity: blocks.min(top_k_blocks),
                offset: p.offset,
            },
        })
    }

    fn rows(self) -> u64 {
        u64::from(self.batch) * u64::from(self.params.queries)
    }

    fn shape(self, width: u32) -> [usize; 3] {
        [self.batch as usize, self.params.queries as usize, width as usize]
    }

    /// F32 workspace: one causal maximum per block, including the newest pin.
    pub fn block_scores_shape(self) -> [usize; 3] {
        self.shape(self.params.blocks)
    }

    /// I32 compact mask: at most 2048 block IDs per row, padded with -1.
    pub fn candidates_shape(self) -> [usize; 3] {
        self.shape(self.params.capacity)
    }
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_candidates: {message}"))
}

type Range = (usize, usize);

fn validate(buf: &MlxBuffer, dtype: DType, shape: [usize; 3], writable: bool) -> Result<Range> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_of(), |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| invalid("byte extent overflow"))?;
    let base = buf.contents_ptr() as usize;
    let offset = buf.byte_offset() as usize;
    if buf.dtype() != dtype
        || buf.shape() != shape
        || buf.data_byte_len() != bytes
        || base == 0
        || base % dtype.size_of() != 0
        || offset % dtype.size_of() != 0
        || offset.checked_add(bytes).is_none_or(|end| end > buf.byte_len())
        || (writable && (buf.is_file_backed() || !buf.is_cpu_writable()))
    {
        return Err(invalid("invalid buffer dtype, shape, extent, alignment or access"));
    }
    let start = base.checked_add(offset).ok_or_else(|| invalid("address overflow"))?;
    let end = start.checked_add(bytes).ok_or_else(|| invalid("address overflow"))?;
    Ok((start, end))
}

fn disjoint(a: Range, b: Range) -> Result<()> {
    if a.0 < b.1 && b.0 < a.1 {
        return Err(invalid("writable buffer aliases another argument"));
    }
    Ok(())
}

fn pipeline<'a>(
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    name: &str,
) -> Result<&'a ComputePipelineState> {
    let metal = device.metal_device();
    let pipeline = registry.get_pipeline(name, metal)?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < THREADS
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(invalid("unsupported threadgroup geometry"));
    }
    Ok(pipeline)
}

/// The registers per thread that hold a short row, as an index into
/// `DENSE_REGISTER` and `MASKED_REGISTER`.
fn short_registers(keys: u32) -> Option<usize> {
    match keys {
        ..=4096 => Some(0),
        ..=8192 => Some(1),
        ..=16384 => Some(2),
        _ => None,
    }
}

/// The indexer has checked the single row, output extents and all aliases.
pub(super) fn publish_causal(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    output: &MlxBuffer,
    blocks: &MlxBuffer,
    index: &DeepSeek41IndexerParams,
) -> Result<()> {
    let layout = DeepSeek41CandidateLayout::new(index, 8, 2048)?;
    let select = pipeline(registry, device, PUBLISH_9)?;
    if select.max_total_threads_per_threadgroup() < 1024 {
        return Err(invalid("unsupported joint publication geometry"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    encoder.encode_threadgroups_with_args(
        select,
        &[
            (0, KernelArg::Bytes(as_bytes(&layout.params))),
            (1, KernelArg::Buffer(scores)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Buffer(blocks)),
        ],
        MTLSize::new(1, 1, 1),
        MTLSize::new(1024, 1, 1),
    );
    Ok(())
}

/// The served indexer has already validated both views, the causal extent,
/// and the strided destination. Raw scores stay live for block selection.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_causal(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    output: &MlxBuffer,
    layout: [u32; 2],
    index: &DeepSeek41IndexerParams,
    bank_free_prefill: bool,
) -> Result<()> {
    let p = Params {
        queries: index.query_len,
        width: index.kv_len,
        start: index.start_pos,
        ratio: index.ratio,
        block_size: 1,
        blocks: index.kv_len,
        capacity: index.top_k,
        offset: index.offset,
    };
    let (kernel, threads) = match (p.queries, p.width) {
        (1..=6, ..=40960) => (
            short_registers(p.width).map_or(REGISTER_5, |size| DENSE_REGISTER[size]),
            1024,
        ),
        (1..=6, _) => (REGISTER_16, 1024),
        // Only the four measured tiles of a 2048-query group. A padded
        // width alone says nothing about each row's causal extent.
        (512, 131_072..=524_288)
            if bank_free_prefill
                && index.batch == 1
                && p.ratio == 2
                && matches!(2 * p.width - p.start, 512 | 1024 | 1536 | 2048) =>
        {
            (STRIPES, THREADS)
        }
        _ => (CAUSAL, THREADS),
    };
    let select = pipeline(registry, device, kernel)?;
    if select.max_total_threads_per_threadgroup() < threads {
        return Err(invalid("unsupported register selection geometry"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    encoder.encode_threadgroups_with_args(
        select,
        &[
            (0, KernelArg::Bytes(as_bytes(&p))),
            (1, KernelArg::Buffer(scores)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Bytes(as_bytes(&layout))),
        ],
        MTLSize::new(u64::from(index.batch) * u64::from(index.query_len), 1, 1),
        MTLSize::new(threads, 1, 1),
    );
    Ok(())
}

/// Rows of 5..=32 chunks use at most 16,384 ordered IDs per row in
/// the existing validated merge workspace. Never overwrite score storage.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_long(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    workspace: &MlxBuffer,
    output: &MlxBuffer,
    candidates: Option<&MlxBuffer>,
    layout: [u32; 2],
    index: &DeepSeek41IndexerParams,
) -> Result<()> {
    const CHUNK: u32 = 32_768;
    let p = Params {
        queries: index.query_len,
        width: index.kv_len,
        start: index.start_pos,
        ratio: index.ratio,
        block_size: CHUNK,
        blocks: index.kv_len.div_ceil(CHUNK),
        capacity: index.top_k,
        offset: index.offset,
    };
    let (merge, peaks) = match p.blocks {
        5..=8 => (MERGE_4, PEAK_MERGE_4),
        9..=16 => (MERGE_8, PEAK_MERGE_8),
        17..=32 => (MERGE_16, PEAK_MERGE_16),
        _ => return Err(invalid("unsupported chunk count")),
    };
    let mut lookup = |name| {
        let ps = pipeline(registry, device, name)?;
        if ps.max_total_threads_per_threadgroup() < 1024 {
            return Err(invalid("unsupported register selection geometry"));
        }
        Ok(ps.clone())
    };
    let peak_pass = if let Some(blocks) = candidates {
        // Bound all three disjoint regions before launching: direct lists,
        // one rank per octet and one list per slab (including the ragged end).
        let words = p.blocks * 512 + p.width.div_ceil(8) + p.blocks.div_ceil(4) * 2048;
        if words as usize * p.queries as usize > workspace.element_count() {
            return Err(invalid("short long-index publication workspace"));
        }
        Some((blocks, lookup(PEAK_SLAB)?, lookup(peaks)?))
    } else {
        None
    };
    let chunks = lookup(if candidates.is_some() {
        PUBLISH_CHUNK
    } else {
        CHUNK_32K
    })?;
    let finish = pipeline(registry, device, merge)?;
    if finish.max_total_threads_per_threadgroup() < 1024 {
        return Err(invalid("unsupported register merge geometry"));
    }
    let rows = u64::from(index.batch) * u64::from(p.queries);
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder
            .set_pending_buffer_ranges(vec![buffer_range(scores)], vec![buffer_range(workspace)]);
    }
    encoder.encode_threadgroups_with_args(
        &chunks,
        &[
            (0, KernelArg::Bytes(as_bytes(&p))),
            (1, KernelArg::Buffer(scores)),
            (2, KernelArg::Buffer(workspace)),
        ],
        MTLSize::new(u64::from(p.blocks), rows, 1),
        MTLSize::new(1024, 1, 1),
    );
    encoder.memory_barrier();
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![buffer_range(scores), buffer_range(workspace)],
            vec![buffer_range(output)],
        );
    }
    encoder.encode_threadgroups_with_args(
        finish,
        &[
            (0, KernelArg::Bytes(as_bytes(&p))),
            (1, KernelArg::Buffer(scores)),
            (2, KernelArg::Buffer(workspace)),
            (3, KernelArg::Buffer(output)),
            (4, KernelArg::Bytes(as_bytes(&layout))),
        ],
        MTLSize::new(rows, 1, 1),
        MTLSize::new(1024, 1, 1),
    );
    if let Some((blocks, partial, publish)) = peak_pass {
        encoder.memory_barrier();
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(
                vec![buffer_range(workspace)],
                vec![buffer_range(workspace)],
            );
        }
        encoder.encode_threadgroups_with_args(
            &partial,
            &[
                (0, KernelArg::Bytes(as_bytes(&p))),
                (1, KernelArg::Buffer(workspace)),
            ],
            MTLSize::new(u64::from(p.blocks.div_ceil(4)), rows, 1),
            MTLSize::new(1024, 1, 1),
        );
        encoder.memory_barrier();
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(
                vec![buffer_range(workspace)],
                vec![buffer_range(blocks)],
            );
        }
        encoder.encode_threadgroups_with_args(
            &publish,
            &[
                (0, KernelArg::Bytes(as_bytes(&p))),
                (1, KernelArg::Buffer(workspace)),
                (2, KernelArg::Buffer(blocks)),
            ],
            MTLSize::new(rows, 1, 1),
            MTLSize::new(1024, 1, 1),
        );
    }
    Ok(())
}

/// Encode level one. `scores` is F32 `[batch, query_len, kv_len]` (the
/// indexer's score scratch). `block_scores` and `candidates` are disjoint
/// writable views with the layout's exact shapes. After this dispatch only
/// `candidates` must survive. Block `b` denotes all positions in that block,
/// clipped to the row width; causality is applied separately by the consumer.
/// Invalid (NaN) scores are treated as -inf. Break exact ties by lower ID.
///
/// As with the indexer, callers must use known disjoint backing storage and
/// order any prior score writes before dispatch. Includes the output barrier.
pub fn dispatch_deepseek41_candidates(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    block_scores: &MlxBuffer,
    candidates: &MlxBuffer,
    layout: DeepSeek41CandidateLayout,
) -> Result<()> {
    let p = &layout.params;
    let src = validate(scores, DType::F32, layout.shape(p.width), false)?;
    let tmp = validate(block_scores, DType::F32, layout.block_scores_shape(), true)?;
    let dst = validate(candidates, DType::I32, layout.candidates_shape(), true)?;
    disjoint(src, tmp)?;
    disjoint(src, dst)?;
    disjoint(tmp, dst)?;
    let maxima = pipeline(registry, device, MAXIMA)?.clone();
    let select = pipeline(registry, device, SELECT)?;
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![src], vec![tmp]);
    }
    encoder.encode_threadgroups_with_args(
        &maxima,
        &[
            (0, KernelArg::Bytes(as_bytes(p))),
            (1, KernelArg::Buffer(scores)),
            (2, KernelArg::Buffer(block_scores)),
        ],
        MTLSize::new(u64::from(p.blocks).div_ceil(THREADS), layout.rows(), 1),
        MTLSize::new(THREADS, 1, 1),
    );
    encoder.memory_barrier();
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![tmp], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        select,
        &[
            (0, KernelArg::Bytes(as_bytes(p))),
            (1, KernelArg::Buffer(block_scores)),
            (2, KernelArg::Buffer(candidates)),
        ],
        MTLSize::new(layout.rows(), 1, 1),
        MTLSize::new(THREADS, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Apply the compact candidate mask to a later layer's own F32 score rows
/// and select directly into an I32 `[batch, query_len, row_stride]` view.
/// Only the 512 columns starting at `column_offset` are written. The consumer
/// reads at most 2048 × 8 distinct scores per row without materializing a
/// dense masked copy. Masked scores compete at -inf, not as nonexistent keys:
/// if necessary the earliest reachable ones re-enter. Return position order,
/// shifted by the indexer offset, with unreachable entries padded to -1.
///
/// Supply the list produced by [`dispatch_deepseek41_candidates`] for this
/// tile. Out-of-range, unsorted, duplicate or non-tail-padded block IDs
/// invalidate the row (all -1). Order prior score writes before dispatch;
/// includes the output barrier.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_masked_topk_into(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    candidates: &MlxBuffer,
    output: &MlxBuffer,
    row_stride: usize,
    column_offset: usize,
    layout: DeepSeek41CandidateLayout,
) -> Result<()> {
    dispatch_deepseek41_masked_topk_into_open(
        encoder, registry, device, scores, candidates, output, row_stride, column_offset, layout,
    )?;
    encoder.memory_barrier();
    Ok(())
}

/// Like [`dispatch_deepseek41_masked_topk_into`], without its final barrier.
/// Only independent work may follow until the caller orders the output.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_masked_topk_into_open(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    candidates: &MlxBuffer,
    output: &MlxBuffer,
    row_stride: usize,
    column_offset: usize,
    layout: DeepSeek41CandidateLayout,
) -> Result<()> {
    if row_stride > u32::MAX as usize
        || column_offset
            .checked_add(DEEPSEEK41_INDEXER_TOP_K)
            .is_none_or(|end| end > row_stride)
    {
        return Err(invalid("output columns exceed row stride or Metal index range"));
    }
    let p = &layout.params;
    let src = validate(scores, DType::F32, layout.shape(p.width), false)?;
    let mask = validate(candidates, DType::I32, layout.candidates_shape(), false)?;
    let dst = validate(output, DType::I32, layout.shape(row_stride as u32), true)?;
    disjoint(src, dst)?;
    disjoint(mask, dst)?;
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![src, mask], vec![dst]);
    }
    encode_masked(
        encoder, registry, device, scores, candidates, output, row_stride, column_offset, layout, false,
    )
}

/// Both callers validate the logical and physical ranges (including the
/// different score strides) and supply the capture ranges before encoding.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_masked(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    scores: &MlxBuffer,
    candidates: &MlxBuffer,
    output: &MlxBuffer,
    row_stride: usize,
    column_offset: usize,
    layout: DeepSeek41CandidateLayout,
    compact: bool,
) -> Result<()> {
    let p = &layout.params;
    let metal_m5 = device.metal_device().name().starts_with("Apple M5");
    // Only the compact gather caller supplies exactly 2048 octets per row.
    let (kernel, threads) = match (compact, p.queries) {
        (true, 1..=6) => (GATHERED_REGISTER, 1024),
        (true, _) => (GATHERED, THREADS),
        (false, 1..=6) if p.block_size == 8 && metal_m5 => {
            match short_registers(p.capacity * p.block_size) {
                Some(size) => (MASKED_REGISTER[size], 1024),
                None => (MASKED, THREADS),
            }
        }
        (false, _) => (MASKED, THREADS),
    };
    let masked = pipeline(registry, device, kernel)?;
    if masked.max_total_threads_per_threadgroup() < threads {
        return Err(invalid("unsupported gathered register selection geometry"));
    }
    encoder.encode_threadgroups_with_args(
        masked,
        &[
            (0, KernelArg::Bytes(as_bytes(p))),
            (1, KernelArg::Buffer(scores)),
            (2, KernelArg::Buffer(candidates)),
            (3, KernelArg::Buffer(output)),
            (4, KernelArg::Bytes(as_bytes(&(row_stride as u32)))),
            (5, KernelArg::Bytes(as_bytes(&(column_offset as u32)))),
        ],
        MTLSize::new(layout.rows(), 1, 1),
        MTLSize::new(threads, 1, 1),
    );
    Ok(())
}
