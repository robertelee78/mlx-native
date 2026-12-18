//! V4.1 single-stream prefill. Requires Metal 4 tensor operations. No external
//! score/probability workspace, ring write, or CPU synchronization.

use metal::MTLSize;

use super::deepseek41::validate;
use super::deepseek41_attention::DeepSeek41AttentionParams;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const HEADS: usize = 64;
const DIM: usize = 512;
const WINDOW: u32 = 128;
const TOP_K: u32 = 512;
const THREADS: u64 = 128;
const FLASH: &str = "deepseek41_prefill_flash";
const FLASH16: &str = "deepseek41_prefill_flash16";
const FLASH64: &str = "deepseek41_prefill_flash64";
const GATHER: &str = "deepseek41_prefill_gather";
const WIDE: &str = "deepseek41_prefill_wide";

const BANK_FLASH: &str = "deepseek41_prefill_bank_flash";
const BANK_FLASH16: &str = "deepseek41_prefill_bank_flash16";
const BANK_FLASH64: &str = "deepseek41_prefill_bank_flash64";
const BANK_GATHER: &str = "deepseek41_prefill_bank_gather";
const BANK_WIDE: &str = "deepseek41_prefill_bank_wide";

pub const DEEPSEEK41_PREFILL_KERNELS: [&str; 3] = [FLASH, GATHER, WIDE];
pub static DEEPSEEK41_PREFILL_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_prefill.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_PREFILL_KERNELS.into_iter().chain([
        FLASH16,
        FLASH64,
        BANK_FLASH,
        BANK_FLASH16,
        BANK_FLASH64,
        BANK_GATHER,
        BANK_WIDE,
    ]) {
        registry.register_source(name, DEEPSEEK41_PREFILL_SHADER_SOURCE);
    }
}

/// Arithmetic and rounding contract. Grouping changes the inverse rotary
/// boundary, not the public layout. The caller selects the served span's mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeepSeek41PrefillRoute {
    /// Online 128-key softmax with sink first, unnormalized half value weights.
    FlashGrouped,
    /// Global normalized half probabilities; rotate F32 before narrowing.
    GatherGrouped,
    /// As above, but round the attention heads to BF16 before rotation too.
    Gather,
    /// Non-gatherable K. Half score and separate half window/compressed
    /// products; half addition, then BF16 before and after rotation.
    Wide,
}

fn error(msg: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_prefill: {msg}"))
}

/// Attend from already rotated BF16 `q` `[1,R,64,512]` to the incoming BF16
/// `window` `[1,R,512]` and BF16 `slab` `[1,capacity,512]`. Offsets count
/// rows, with 128 physical ring slots and compressed rows already appended.
/// `replay_floor` is the earliest local position, not a compressed-row bound.
/// When `logical_k = min(512, (start_pos + R) / ratio)` is nonzero, provide
/// I32 `[1,R,512]` compressed indices (`-1` holes); the suffix after K is
/// ignored. Ratio zero means K zero. Gather and flash require K divisible by
/// 64; wide takes other K with at most 1024 total span columns.
///
/// `sinks` is F32 `[64]`. `phases` is F32 `[R,64]`, interleaved cosine and
/// positive-direction sine; the kernel applies the inverse. Output is
/// `[1,R,64,512]` BF16 heads or their exact F32 widening. Bad indices or nonfinite
/// operands zero affected heads and atomically OR bit zero of `invalid` U32
/// `[1]`. Writable buffers must be disjoint from all other arguments, including
/// across separate mappings. Caller orders input writes; includes output barrier.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_prefill(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    slab: &MlxBuffer,
    window: &MlxBuffer,
    sinks: &MlxBuffer,
    top_k: Option<&MlxBuffer>,
    phases: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    p: &DeepSeek41AttentionParams,
    replay_floor: u32,
    logical_k: u32,
    route: DeepSeek41PrefillRoute,
) -> Result<()> {
    dispatch_deepseek41_prefill_with_bank(
        encoder,
        registry,
        device,
        q,
        slab,
        window,
        sinks,
        top_k,
        phases,
        invalid,
        output,
        p,
        replay_floor,
        logical_k,
        route,
        None,
    )
}

/// Like [`dispatch_deepseek41_prefill`], with optional always-visible post-RoPE
/// BF16 `[1, D/ratio, 512]` keys/values. D is an even donor length in 2..=128.
/// The bank follows all real picks under the same sink and normalization.
/// It does not contribute to positions, the real K, or the replay floor.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_prefill_with_bank(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    q: &MlxBuffer,
    slab: &MlxBuffer,
    window: &MlxBuffer,
    sinks: &MlxBuffer,
    top_k: Option<&MlxBuffer>,
    phases: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
    p: &DeepSeek41AttentionParams,
    replay_floor: u32,
    logical_k: u32,
    route: DeepSeek41PrefillRoute,
    bank: Option<&MlxBuffer>,
) -> Result<()> {
    use DeepSeek41PrefillRoute::*;
    let [1, rows, HEADS, DIM] = *q.shape() else {
        return Err(error("expected [1, rows, 64, 512] queries"));
    };
    let [1, capacity, DIM] = *slab.shape() else {
        return Err(error("expected [1, capacity, 512] KV slab"));
    };
    if rows == 0 || p.ratio > 2 || replay_floor > p.start_pos {
        return Err(error(
            "invalid row count, compression ratio or replay floor",
        ));
    }
    let n = u32::try_from(rows).map_err(|_| error("row count overflow"))?;
    let end = p
        .start_pos
        .checked_add(n)
        .ok_or_else(|| error("position overflow"))?;
    let visible = end.checked_div(p.ratio).unwrap_or(0);
    if logical_k != visible.min(TOP_K) || top_k.is_some() != (logical_k != 0) {
        return Err(error("inconsistent logical K or compressed indices"));
    }
    let ring_end = p
        .window_offset
        .checked_add(WINDOW)
        .ok_or_else(|| error("ring overflow"))?;
    if ring_end as usize > capacity {
        return Err(error("ring exceeds slab capacity"));
    }
    if visible != 0 {
        let comp_end = p
            .compressed_offset
            .checked_add(visible)
            .ok_or_else(|| error("compressed extent overflow"))?;
        if comp_end as usize > capacity
            || (p.window_offset < comp_end && p.compressed_offset < ring_end)
        {
            return Err(error(
                "compressed KV exceeds slab capacity or overlaps ring",
            ));
        }
    }
    let prefix = (p.start_pos - replay_floor).min(WINDOW - 1);
    let span = prefix + n; // bounded by end
    if (logical_k % 64 != 0) != (route == Wide) || (route == Wide && span > 1024 - logical_k) {
        return Err(error("route cannot serve this K or span width"));
    }
    let (bank_rows, donor) = super::deepseek41_attention::donor(bank, p.ratio)?;
    let query = validate(q, DType::BF16, q.shape(), false)?;
    let cache = validate(slab, DType::BF16, slab.shape(), false)?;
    let incoming = validate(window, DType::BF16, &[1, rows, DIM], false)?;
    let sink = validate(sinks, DType::F32, &[HEADS], false)?;
    let indices = top_k
        .map(|b| validate(b, DType::I32, &[1, rows, TOP_K as usize], false))
        .transpose()?;
    let table = validate(phases, DType::F32, &[rows, 64], false)?;
    let flag = validate(invalid, DType::U32, &[1], true)?;
    if !matches!(output.dtype(), DType::BF16 | DType::F32) {
        return Err(error("expected BF16 or F32 heads"));
    }
    let dst = validate(output, output.dtype(), q.shape(), true)?;
    let reads = [query, cache, incoming, sink, table];
    let writes = [flag, dst];
    for (i, &(a, b)) in writes.iter().enumerate() {
        if reads
            .iter()
            .chain(&indices)
            .chain(&donor)
            .chain(&writes[..i])
            .any(|&(x, y)| a < y && x < b)
        {
            return Err(error("writable buffer aliases another argument"));
        }
    }
    let (flash, flash16, flash64, gather, wide) = if bank.is_some() {
        (
            BANK_FLASH,
            BANK_FLASH16,
            BANK_FLASH64,
            BANK_GATHER,
            BANK_WIDE,
        )
    } else {
        (FLASH, FLASH16, FLASH64, GATHER, WIDE)
    };
    let name = match route {
        FlashGrouped if rows == 256 && logical_k == TOP_K => flash64,
        // A merged grid keeps the 256-row reduction only when every
        // constituent span, including the first, sees the full pick width.
        FlashGrouped
            if logical_k == TOP_K
                && rows > 256
                && rows.is_multiple_of(256)
                && replay_floor == 0
                && p.start_pos + 256 >= p.ratio * TOP_K
                && device.name() == "Apple M5 Ultra" =>
        {
            flash64
        }
        FlashGrouped => flash,
        GatherGrouped | Gather => gather,
        Wide => wide,
    };
    let metal = device.metal_device();
    let pipeline = registry.get_pipeline(name, metal)?;
    let (pipeline, threads) = if name == flash64 {
        if pipeline.max_total_threads_per_threadgroup() >= 4 * THREADS
            && pipeline.static_threadgroup_memory_length() <= metal.max_threadgroup_memory_length()
        {
            (pipeline, 4 * THREADS)
        } else {
            (registry.get_pipeline(flash16, metal)?, THREADS)
        }
    } else {
        (pipeline, THREADS)
    };
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(error("unsupported threadgroup geometry"));
    }
    let params = [
        p.start_pos,
        p.window_offset,
        p.compressed_offset,
        p.ratio,
        n,
        prefix,
        logical_k,
        u32::from(matches!(route, FlashGrouped | GatherGrouped))
            | (u32::from(output.dtype() == DType::BF16) << 1),
    ];
    encoder.set_op_kind(CapturedOpKind::Sdpa);
    if encoder.is_capturing() {
        let mut inputs = reads.to_vec();
        inputs.extend(indices);
        inputs.extend(donor);
        inputs.push(flag);
        encoder.set_pending_buffer_ranges(inputs, writes.to_vec());
    }
    let args = [
        (0, KernelArg::Bytes(as_bytes(&params))),
        (1, KernelArg::Buffer(slab)),
        (2, KernelArg::Buffer(window)),
        (3, KernelArg::Buffer(top_k.unwrap_or(sinks))),
        (4, KernelArg::Buffer(q)),
        (5, KernelArg::Buffer(sinks)),
        (6, KernelArg::Buffer(phases)),
        (7, KernelArg::Buffer(invalid)),
        (8, KernelArg::Buffer(output)),
        (9, KernelArg::Buffer(bank.unwrap_or(slab))),
        (10, KernelArg::Bytes(as_bytes(&bank_rows))),
    ];
    encoder.encode_threadgroups_with_args(
        pipeline,
        if bank.is_some() { &args } else { &args[..9] },
        MTLSize::new((HEADS / 16) as u64 * THREADS / threads, rows as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
