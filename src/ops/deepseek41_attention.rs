//! DeepSeek-V4.1 single-stream sparse attention with serial window ordering.
//!
//! Both paths use 64-slot online softmax tiles. Only the unnormalized weights
//! used by the value product are rounded to BF16; the running sum stays F32.

use metal::{ComputePipelineState, MTLSize};

use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg, MemRange};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const HEADS: usize = 64;
const DIM: usize = 512;
const WINDOW: u32 = 128;
const TOP_K: usize = 512;
const SLOTS: usize = WINDOW as usize + TOP_K;
const THREADS: u64 = 256;
const SCORE: &str = "deepseek41_attention_score_bf16";
const REDUCE: &str = "deepseek41_attention_reduce_bf16";
const FLASH: &str = "deepseek41_attention_flash_bf16";

pub const DEEPSEEK41_ATTENTION_KERNELS: [&str; 3] = [SCORE, REDUCE, FLASH];
pub static DEEPSEEK41_ATTENTION_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_attention.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_ATTENTION_KERNELS {
        registry.register_source(name, DEEPSEEK41_ATTENTION_SHADER_SOURCE);
    }
}

/// Slab offsets count KV rows, not bytes. The ring occupies 128 rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeepSeek41AttentionParams {
    pub start_pos: u32,
    pub window_offset: u32,
    pub compressed_offset: u32,
    /// Zero for window only, one or two for shared compressed KV.
    pub ratio: u32,
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_attention: {message}"))
}

fn validate(buf: &MlxBuffer, dtype: DType, shape: &[usize], writable: bool) -> Result<MemRange> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_of(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| error("byte extent overflow"))?;
    let base = buf.contents_ptr() as usize;
    let offset = usize::try_from(buf.byte_offset()).map_err(|_| error("offset overflow"))?;
    if buf.dtype() != dtype
        || buf.shape() != shape
        || buf.data_byte_len() != bytes
        || base == 0
        || base % dtype.size_of() != 0
        || offset % dtype.size_of() != 0
        || offset.checked_add(bytes).is_none_or(|end| end > buf.byte_len())
        || (writable && (buf.is_file_backed() || !buf.is_cpu_writable()))
    {
        return Err(error("invalid buffer shape, dtype, extent, alignment or access"));
    }
    let start = base.checked_add(offset).ok_or_else(|| error("address overflow"))?;
    let end = start.checked_add(bytes).ok_or_else(|| error("address overflow"))?;
    Ok((start, end))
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
        return Err(error("unsupported threadgroup geometry"));
    }
    Ok(pipeline)
}

/// Encode a contiguous append without writing the ring. Q and output are BF16
/// `[1, rows, 64, 512]`, `window` is the incoming BF16 `[1, rows, 512]` KV,
/// and `slab` is BF16 `[1, capacity, 512]` with the prior ring and the already
/// appended compressed rows. `sinks` is F32 `[64]`. Supply I32 `[1, rows, 512]`
/// relative compressed indices, padded with -1, when compressed rows are visible.
///
/// With `scores`, write F32 `[rows, 64, 640]` scaled logits (-inf for padding)
/// before reducing. Without it, compute and consume one tile at a time in a
/// single dispatch. `invalid` is U32 `[1]`: bad indices or nonfinite data zero
/// the affected heads and atomically OR bit zero, never clearing prior faults.
/// Writable ranges must be disjoint from all other arguments. Callers order
/// prior input writes and ensure disjoint backing across separate mappings.
/// Includes the output barrier.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_attention(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    slab: &MlxBuffer,
    window: &MlxBuffer,
    sinks: &MlxBuffer,
    top_k: Option<&MlxBuffer>,
    scores: Option<&MlxBuffer>,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    p: &DeepSeek41AttentionParams,
) -> Result<()> {
    let rows = q.shape().get(1).copied().unwrap_or(0);
    let capacity = slab.shape().get(1).copied().unwrap_or(0);
    if rows == 0 || p.ratio > 2 {
        return Err(error("requires nonempty rows and ratio 0, 1 or 2"));
    }
    let end = u32::try_from(rows)
        .ok()
        .and_then(|n| p.start_pos.checked_add(n))
        .ok_or_else(|| error("position overflow"))?;
    let ring_end = p.window_offset.checked_add(WINDOW).ok_or_else(|| error("ring overflow"))?;
    if ring_end as usize > capacity {
        return Err(error("ring exceeds slab capacity"));
    }
    let visible = end.checked_div(p.ratio).unwrap_or(0);
    if visible != 0 {
        let compressed_end = p.compressed_offset.checked_add(visible)
            .ok_or_else(|| error("compressed extent overflow"))?;
        if compressed_end as usize > capacity
            || (p.compressed_offset < ring_end && p.window_offset < compressed_end)
        {
            return Err(error("compressed KV exceeds slab capacity or overlaps ring"));
        }
    }
    if top_k.is_some() != (visible != 0) {
        return Err(error("top_k required exactly when compressed KV is visible"));
    }

    let shape = [1, rows, HEADS, DIM];
    let query = validate(q, DType::BF16, &shape, false)?;
    let cache = validate(slab, DType::BF16, &[1, capacity, DIM], false)?;
    let incoming = validate(window, DType::BF16, &[1, rows, DIM], false)?;
    let sink = validate(sinks, DType::F32, &[HEADS], false)?;
    let indices = top_k
        .map(|b| validate(b, DType::I32, &[1, rows, TOP_K], false))
        .transpose()?;
    let scratch = scores
        .map(|b| validate(b, DType::F32, &[rows, HEADS, SLOTS], true))
        .transpose()?;
    let flag = validate(invalid, DType::U32, &[1], true)?;
    let dst = validate(output, DType::BF16, &shape, true)?;
    let reads = [Some(query), Some(cache), Some(incoming), Some(sink), indices];
    let writes = [Some(flag), Some(dst), scratch];
    for (i, &range) in writes.iter().enumerate() {
        let Some((start, end)) = range else { continue };
        if reads
            .iter()
            .chain(&writes[..i])
            .flatten()
            .any(|&(a, b)| start < b && a < end)
        {
            return Err(error("writable buffer aliases another argument"));
        }
    }

    // Resolve both pipelines before encoding any part of the matrix path.
    let score_pass = if let Some(buf) = scores {
        Some((buf, pipeline(registry, device, SCORE)?.clone()))
    } else {
        None
    };
    let finish = pipeline(registry, device, if scores.is_some() { REDUCE } else { FLASH })?;
    let threads = MTLSize::new(THREADS, 1, 1);
    // With no visible compressed keys, disable the entire suffix, including
    // its index reads. The unused Metal binding needs no extra allocation.
    let params = DeepSeek41AttentionParams {
        ratio: if visible == 0 { 0 } else { p.ratio },
        ..*p
    };
    let top = top_k.unwrap_or(sinks);
    if let Some((buf, pass)) = score_pass {
        encoder.set_op_kind(CapturedOpKind::Sdpa);
        if encoder.is_capturing() {
            let mut reads = vec![query, cache, incoming];
            reads.extend(indices);
            encoder.set_pending_buffer_ranges(reads, scratch.into_iter().collect());
        }
        encoder.encode_threadgroups_with_args(
            &pass,
            &[
                (0, KernelArg::Bytes(as_bytes(&params))),
                (1, KernelArg::Buffer(slab)),
                (2, KernelArg::Buffer(window)),
                (3, KernelArg::Buffer(top)),
                (4, KernelArg::Buffer(q)),
                (5, KernelArg::Buffer(buf)),
            ],
            MTLSize::new(HEADS as u64, rows as u64, (SLOTS / 64) as u64),
            threads,
        );
        encoder.memory_barrier();
    }
    encoder.set_op_kind(CapturedOpKind::Sdpa);
    if encoder.is_capturing() {
        let mut reads = vec![scratch.unwrap_or(query), cache, incoming, sink, flag];
        reads.extend(indices);
        encoder.set_pending_buffer_ranges(reads, vec![dst, flag]);
    }
    encoder.encode_threadgroups_with_args(
        finish,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(slab)),
            (2, KernelArg::Buffer(window)),
            (3, KernelArg::Buffer(top)),
            (4, KernelArg::Buffer(scores.unwrap_or(q))),
            (5, KernelArg::Buffer(sinks)),
            (6, KernelArg::Buffer(invalid)),
            (7, KernelArg::Buffer(output)),
        ],
        MTLSize::new(HEADS as u64, rows as u64, 1),
        threads,
    );
    encoder.memory_barrier();
    Ok(())
}
