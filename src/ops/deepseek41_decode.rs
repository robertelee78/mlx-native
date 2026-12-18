//! M5 tensor attention at decode widths. Both entry points consume a committed
//! ring and a separate incoming block; neither publishes cache updates.

use metal::{ComputePipelineState, MTLSize};

use super::deepseek41::validate;
use super::deepseek41_attention::DeepSeek41AttentionParams;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg, MemRange as Range};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const SPLIT: &str = "deepseek41_decode_split";
const REGION: &str = "deepseek41_decode_region";
const BANK_SPLIT: &str = "deepseek41_decode_bank_split";
const BANK_REGION: &str = "deepseek41_decode_bank_region";
const MERGE: &str = "deepseek41_decode_merge";
const DRAFT: &str = "deepseek41_decode_dspark";
pub const DEEPSEEK41_DECODE_KERNELS: [&str; 3] = [SPLIT, MERGE, DRAFT];
pub static DEEPSEEK41_DECODE_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_decode.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_DECODE_KERNELS
        .into_iter()
        .chain([REGION, BANK_SPLIT, BANK_REGION])
    {
        registry.register_source(name, DEEPSEEK41_DECODE_SHADER_SOURCE);
    }
}

/// Precision at the input of the grouped output projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepSeek41DecodePolicy {
    /// BF16 both before and after inverse rotation.
    Unfused,
    /// Keep F32 through inverse rotation at every target verification width.
    Fused,
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_decode: {message}"))
}

fn pipeline<'a>(
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    name: &str,
    threads: u64,
) -> Result<&'a ComputePipelineState> {
    // The cooperative tensors use the native M5 register layout, not the
    // emulated tensor implementation on older Metal 4 devices.
    let metal = device.metal_device();
    if !metal.name().starts_with("Apple M5") {
        return Err(error("requires M5 tensor register layout"));
    }
    let pass = registry.get_pipeline(name, metal)?;
    if pass.thread_execution_width() != 32
        || pass.max_total_threads_per_threadgroup() < threads
        || pass.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(error("unsupported threadgroup geometry"));
    }
    Ok(pass)
}

struct Ranges {
    q: Range,
    cache: Range,
    incoming: Range,
    sinks: Range,
    phases: Range,
    flag: Range,
    output: Range,
}

#[allow(clippy::too_many_arguments)]
fn ranges(
    rows: usize,
    capacity: usize,
    q: &MlxBuffer,
    cache: &MlxBuffer,
    incoming: &MlxBuffer,
    sinks: &MlxBuffer,
    phases: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    indices: Option<Range>,
    scratch: Option<Range>,
    donor: Option<Range>,
) -> Result<Ranges> {
    let shape = [1, rows, 64, 512];
    let r = Ranges {
        q: validate(q, DType::BF16, &shape, false)?,
        cache: validate(cache, DType::BF16, &[1, capacity, 512], false)?,
        incoming: validate(incoming, DType::BF16, &[1, rows, 512], false)?,
        sinks: validate(sinks, DType::F32, &[64], false)?,
        phases: validate(phases, DType::F32, &[rows, 64], false)?,
        flag: validate(invalid, DType::U32, &[1], true)?,
        output: validate(output, DType::F32, &shape, true)?,
    };
    let reads = [r.q, r.cache, r.incoming, r.sinks, r.phases];
    let writes = [Some(r.output), Some(r.flag), scratch];
    for (i, &(lo, hi)) in writes.iter().flatten().enumerate() {
        if reads
            .iter()
            .chain(indices.iter())
            .chain(donor.iter())
            .chain(writes[..i].iter().flatten())
            .any(|&(a, b)| lo < b && a < hi)
        {
            return Err(error("writable buffer aliases another argument"));
        }
    }
    Ok(r)
}

/// Sparse target decode or verification. R=1..=6 uses tensor attention;
/// R=7..=16 uses scalar online softmax with `Unfused` only. Same offsets and KV
/// layout as `dispatch_deepseek41_attention`: BF16 Q `[1,R,64,512]`, slab
/// `[1,capacity,512]`, incoming window `[1,R,512]`, F32 sinks `[64]`.
/// With visible compressed KV, supply I32 `[1,R,512]` relative picks (-1
/// padding) and the logical list width (1..=512). Otherwise pass None and 0.
/// Only the logical prefix is inspected. Causality is checked per query.
///
/// `phases` contains forward F32 (cos,sin) pairs `[R,64]`. `scratch` is
/// caller-owned F32 `[R,64,8,514]`; unused splits are unspecified. `output`
/// is inverse-rotated F32 `[1,R,64,512]`. Bad picks and nonfinite data zero
/// affected heads and atomically OR bit 0 of U32 `invalid` `[1]`. Writable
/// buffers must be disjoint from all other arguments, including through
/// separate mappings. Order prior writes before calling; includes final barrier.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_decode(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    slab: &MlxBuffer,
    window: &MlxBuffer,
    sinks: &MlxBuffer,
    top_k: Option<&MlxBuffer>,
    phases: &MlxBuffer,
    scratch: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    p: &DeepSeek41AttentionParams,
    logical_k: u32,
    policy: DeepSeek41DecodePolicy,
) -> Result<()> {
    dispatch_deepseek41_decode_with_bank(
        encoder, registry, device, q, slab, window, sinks, top_k, phases, scratch, invalid, output,
        p, logical_k, policy, None,
    )
}

/// Like [`dispatch_deepseek41_decode`], with optional always-visible post-RoPE
/// BF16 `[1, D/ratio, 512]` keys/values. D is an even donor length in 2..=128.
/// The bank follows all real picks under the same sink and normalization.
/// It does not contribute to positions, the real K, or the replay floor.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_decode_with_bank(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    slab: &MlxBuffer,
    window: &MlxBuffer,
    sinks: &MlxBuffer,
    top_k: Option<&MlxBuffer>,
    phases: &MlxBuffer,
    scratch: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    p: &DeepSeek41AttentionParams,
    logical_k: u32,
    policy: DeepSeek41DecodePolicy,
    bank: Option<&MlxBuffer>,
) -> Result<()> {
    let rows = q.shape().get(1).copied().unwrap_or(0);
    let capacity = slab.shape().get(1).copied().unwrap_or(0);
    let region = rows > 6;
    if !(1..=16).contains(&rows)
        || (region && policy == DeepSeek41DecodePolicy::Fused)
        || p.ratio > 2
        || logical_k > 512
    {
        return Err(error(
            "requires 1..=6 fused or 1..=16 unfused rows, ratio 0..=2 and K <= 512",
        ));
    }
    let end = p
        .start_pos
        .checked_add(rows as u32)
        .ok_or_else(|| error("position overflow"))?;
    let ring_end = p
        .window_offset
        .checked_add(128)
        .ok_or_else(|| error("ring overflow"))?;
    if ring_end as usize > capacity {
        return Err(error("ring exceeds slab"));
    }
    let count = end.checked_div(p.ratio).unwrap_or(0);
    if (count != 0) != top_k.is_some() || (count != 0) != (logical_k != 0) {
        return Err(error("provide picks and K iff compressed KV is visible"));
    }
    if count != 0 {
        let limit = p
            .compressed_offset
            .checked_add(count)
            .ok_or_else(|| error("compressed extent overflow"))?;
        if limit as usize > capacity || (p.compressed_offset < ring_end && p.window_offset < limit)
        {
            return Err(error("compressed rows exceed slab or overlap ring"));
        }
    }
    let ids = top_k
        .map(|b| validate(b, DType::I32, &[1, rows, 512], false))
        .transpose()?;
    let (bank_rows, donor) = super::deepseek41_attention::donor(bank, p.ratio)?;
    let work = validate(scratch, DType::F32, &[rows, 64, 8, 514], true)?;
    let r = ranges(
        rows,
        capacity,
        q,
        slab,
        window,
        sinks,
        phases,
        invalid,
        output,
        ids,
        Some(work),
        donor,
    )?;
    let (kernel, threads, groups) = if region {
        (if bank.is_some() { BANK_REGION } else { REGION }, 256, 64)
    } else {
        (if bank.is_some() { BANK_SPLIT } else { SPLIT }, 128, 4)
    };
    let split = pipeline(registry, device, kernel, threads)?.clone();
    let merge = pipeline(registry, device, MERGE, 256)?;
    // The split count uses the full window; each row's actual width sets
    // the cut points inside the shader, including during initial fill.
    let columns = 128 + logical_k + bank_rows;
    let splits = if region {
        (columns / 160).max(1)
    } else {
        columns.div_ceil(32).min(8)
    };
    let params = [
        p.start_pos,
        p.window_offset,
        p.compressed_offset,
        p.ratio,
        logical_k,
        splits,
        rows as u32,
        u32::from(policy == DeepSeek41DecodePolicy::Fused),
    ];
    encoder.set_op_kind(CapturedOpKind::Sdpa);
    if encoder.is_capturing() {
        let mut reads = vec![r.q, r.cache, r.incoming, ids.unwrap_or(r.sinks)];
        reads.extend(donor);
        if region && ids.is_some() {
            reads.push(r.sinks);
        }
        encoder.set_pending_buffer_ranges(reads, vec![work]);
    }
    let args = [
        (0, KernelArg::Bytes(as_bytes(&params))),
        (1, KernelArg::Buffer(q)),
        (2, KernelArg::Buffer(slab)),
        (3, KernelArg::Buffer(window)),
        (4, KernelArg::Buffer(top_k.unwrap_or(sinks))),
        (5, KernelArg::Buffer(scratch)),
        (6, KernelArg::Buffer(sinks)),
        (7, KernelArg::Buffer(bank.unwrap_or(slab))),
        (8, KernelArg::Bytes(as_bytes(&bank_rows))),
    ];
    encoder.encode_threadgroups_with_args(
        &split,
        if bank.is_some() {
            &args
        } else if region {
            &args[..7]
        } else {
            &args[..6]
        },
        MTLSize::new(groups, rows as u64, splits as u64),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    encoder.set_op_kind(CapturedOpKind::Sdpa);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![work, r.sinks, r.phases, r.flag],
            vec![r.output, r.flag],
        );
    }
    encoder.encode_threadgroups_with_args(
        merge,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(scratch)),
            (2, KernelArg::Buffer(sinks)),
            (3, KernelArg::Buffer(phases)),
            (4, KernelArg::Buffer(invalid)),
            (5, KernelArg::Buffer(output)),
        ],
        MTLSize::new(64, rows as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Noncausal DSpark block (R=2 or 5). `start_pos` is the absolute number of
/// committed rows, not the number retained. Read the last min(start_pos,128)
/// BF16 keys in time order from `ring` `[1,128,512]`, then all incoming keys
/// from `block` `[1,R,512]`. Uses native float tensor products, F32 reductions
/// and BF16 rounding both sides of inverse rotation. Other arguments, faults
/// and ordering follow [`dispatch_deepseek41_decode`].
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_dspark_decode(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    ring: &MlxBuffer,
    block: &MlxBuffer,
    sinks: &MlxBuffer,
    phases: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    start_pos: u32,
) -> Result<()> {
    let rows = q.shape().get(1).copied().unwrap_or(0);
    if !matches!(rows, 2 | 5) || start_pos.checked_add(rows as u32).is_none() {
        return Err(error("requires a 2- or 5-row block in position range"));
    }
    let r = ranges(
        rows, 128, q, ring, block, sinks, phases, invalid, output, None, None, None,
    )?;
    let pass = pipeline(registry, device, DRAFT, 256)?;
    let params = [start_pos, rows as u32];
    encoder.set_op_kind(CapturedOpKind::Sdpa);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![r.q, r.cache, r.incoming, r.sinks, r.phases, r.flag],
            vec![r.output, r.flag],
        );
    }
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(q)),
            (2, KernelArg::Buffer(ring)),
            (3, KernelArg::Buffer(block)),
            (4, KernelArg::Buffer(sinks)),
            (5, KernelArg::Buffer(phases)),
            (6, KernelArg::Buffer(invalid)),
            (7, KernelArg::Buffer(output)),
        ],
        MTLSize::new(4, rows as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
