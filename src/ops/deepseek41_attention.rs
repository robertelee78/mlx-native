//! DeepSeek-V4.1 single-stream sparse attention with serial window ordering.
//!
//! Both paths use 64-slot online softmax tiles. Only the unnormalized weights
//! used by the value product are rounded to BF16; the running sum stays F32.

use metal::{ComputePipelineState, MTLSize};

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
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
const ROTATE: &str = "deepseek41_attention_rotate_bf16";
const ROTATE_TAIL: &str = "deepseek41_attention_rotate_tail";

pub const DEEPSEEK41_ATTENTION_KERNELS: [&str; 3] = [SCORE, REDUCE, FLASH];
pub static DEEPSEEK41_ATTENTION_SHADER_SOURCE: &str = concat!(
    "/*\n",
    include_str!("../../LICENSE-BOOST-sleef"),
    "*/\n",
    include_str!("../shaders/deepseek41_exp.h"),
    include_str!("../shaders/deepseek41_attention.metal")
);

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(ROTATE, DEEPSEEK41_ATTENTION_SHADER_SOURCE);
    registry.register_source(ROTATE_TAIL, DEEPSEEK41_ATTENTION_SHADER_SOURCE);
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

/// The immutable donor is not indexed by real positions. Its only public
/// coordinates are its own row count and the owning compression ratio.
pub(super) fn donor(
    bank: Option<&MlxBuffer>,
    ratio: u32,
) -> Result<(u32, Option<crate::encoder::MemRange>)> {
    let Some(bank) = bank else {
        return Ok((0, None));
    };
    let [1, rows, DIM] = *bank.shape() else {
        return Err(error("expected donor [1, rows, 512]"));
    };
    if !matches!((ratio, rows), (1, 2..=128) | (2, 1..=64)) || (ratio == 1 && rows % 2 != 0) {
        return Err(error("expected 2..=128 even donor tokens at ratio 1 or 2"));
    }
    let range = validate(bank, DType::BF16, bank.shape(), false)?;
    Ok((rows as u32, Some(range)))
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

fn rotary_geometry(input: &MlxBuffer, phases: &MlxBuffer) -> Result<[usize; 4]> {
    let [1, rows, heads, dim] = *input.shape() else {
        return Err(error("expected [1, rows, heads, dim]"));
    };
    let [_, tail] = *phases.shape() else {
        return Err(error("expected [rows, tail] phases"));
    };
    if rows == 0
        || rows > u32::MAX as usize
        || heads == 0
        || heads > HEADS
        || dim > DIM
        || dim % 2 != 0
        || tail == 0
        || tail > dim
        || tail % 2 != 0
    {
        return Err(error("invalid rotary geometry"));
    }
    Ok([rows, heads, dim, tail])
}

/// Forward RoPE on BF16 `[1, rows, heads, dim]` already narrowed by the
/// projection. Only the last `tail` channels are touched. Supply disjoint
/// F32 `[rows, tail]` cosine/sine pairs and order prior writes before use.
pub fn dispatch_deepseek41_rotate_tail_in_place(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    heads_in_out: &MlxBuffer,
    phases: &MlxBuffer,
) -> Result<()> {
    let [rows, heads, dim, tail] = rotary_geometry(heads_in_out, phases)?;
    let data = validate(heads_in_out, DType::BF16, heads_in_out.shape(), true)?;
    let table = validate(phases, DType::F32, &[rows, tail], false)?;
    if data.0 < table.1 && table.0 < data.1 {
        return Err(error("rotary phases overlap heads"));
    }
    let pass = pipeline(registry, device, ROTATE_TAIL)?;
    let p = [heads as u32, dim as u32, tail as u32, 0];
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![data, table], vec![data]);
    }
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Buffer(heads_in_out)),
            (1, KernelArg::Buffer(phases)),
            (2, KernelArg::Bytes(as_bytes(&p))),
        ],
        MTLSize::new(heads as u64, rows as u64, 1),
        MTLSize::new((tail / 2) as u64, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Rotate the tail of `[1, rows, heads, dim]` F32 with `[rows, tail]`
/// interleaved cosine/sine pairs. Round the completed result to BF16.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_rotate(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    phases: &MlxBuffer,
    output: &MlxBuffer,
    inverse: bool,
) -> Result<()> {
    let [rows, heads, dim, tail] = rotary_geometry(input, phases)?;
    let src = validate(input, DType::F32, input.shape(), false)?;
    let table = validate(phases, DType::F32, &[rows, tail], false)?;
    let dst = validate(output, DType::BF16, input.shape(), true)?;
    if [src, table].iter().any(|&(a, b)| a < dst.1 && dst.0 < b) {
        return Err(error("rotary output aliases an input"));
    }
    let pass = pipeline(registry, device, ROTATE)?;
    let p = [heads as u32, dim as u32, tail as u32, u32::from(inverse)];
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![src, table], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(phases)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Bytes(as_bytes(&p))),
        ],
        MTLSize::new(heads as u64, rows as u64, 1),
        MTLSize::new((dim / 2) as u64, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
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
    dispatch(
        encoder, registry, device, q, slab, window, sinks, top_k, scores, invalid, output, p, 0,
    )
}

/// DSpark queries share the same noncausal key set: the first `visible`
/// physical rows of the already updated BF16 `[1,128,512]` target ring, then
/// every row of the BF16 `[1,block,512]` draft. Neither input is mutated.
/// Q and output are `[1,block,64,512]`, block is 2 (oracle) or 5 (1017).
/// Sink, fault, ordering and alias contracts match `dispatch_deepseek41_attention`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_dspark_attention(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    ring: &MlxBuffer,
    block: &MlxBuffer,
    sinks: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    visible: u32,
) -> Result<()> {
    if !(1..=WINDOW).contains(&visible)
        || ring.shape() != [1, WINDOW as usize, DIM]
        || !matches!(q.shape(), [1, 2 | 5, HEADS, DIM])
    {
        return Err(error(
            "invalid DSpark ring, visible length or block geometry",
        ));
    }
    let p = DeepSeek41AttentionParams {
        start_pos: 0,
        window_offset: 0,
        compressed_offset: 0,
        ratio: 0,
    };
    dispatch(
        encoder, registry, device, q, ring, block, sinks, None, None, invalid, output, &p, visible,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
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
    draft_visible: u32,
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
    let ring_end = p
        .window_offset
        .checked_add(WINDOW)
        .ok_or_else(|| error("ring overflow"))?;
    if ring_end as usize > capacity {
        return Err(error("ring exceeds slab capacity"));
    }
    let visible = end.checked_div(p.ratio).unwrap_or(0);
    if visible != 0 {
        let compressed_end = p
            .compressed_offset
            .checked_add(visible)
            .ok_or_else(|| error("compressed extent overflow"))?;
        if compressed_end as usize > capacity
            || (p.compressed_offset < ring_end && p.window_offset < compressed_end)
        {
            return Err(error(
                "compressed KV exceeds slab capacity or overlaps ring",
            ));
        }
    }
    if top_k.is_some() != (visible != 0) {
        return Err(error(
            "top_k required exactly when compressed KV is visible",
        ));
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
    let reads = [
        Some(query),
        Some(cache),
        Some(incoming),
        Some(sink),
        indices,
    ];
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
    let finish = pipeline(
        registry,
        device,
        if scores.is_some() { REDUCE } else { FLASH },
    )?;
    let threads = MTLSize::new(THREADS, 1, 1);
    // With no visible compressed keys, disable the entire suffix, including
    // its index reads. The unused Metal binding needs no extra allocation.
    let params = [
        p.start_pos,
        p.window_offset,
        p.compressed_offset,
        if visible == 0 { 0 } else { p.ratio },
        draft_visible,
        rows as u32,
    ];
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
            MTLSize::new(64, 1, 1),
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
