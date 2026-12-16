//! Rank-256 Markov projection and in-place draft logit conditioning.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const MARKOV: &str = "deepseek41_served_markov";
const CANDIDATES: &str = "deepseek41_served_markov_candidates";
const PICK: &str = "deepseek41_served_markov_pick";
/// One (ordered score, token ID) pair per 128 vocabulary entries.
pub const MARKOV_PARTS: usize = 129_280 / 128;
pub const DEEPSEEK41_SERVED_MARKOV_KERNELS: [&str; 1] = [MARKOV];
pub static DEEPSEEK41_SERVED_MARKOV_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_markov.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in [MARKOV, CANDIDATES, PICK] {
        registry.register_source(name, DEEPSEEK41_SERVED_MARKOV_SHADER_SOURCE);
    }
}

/// Add `widen_bf16(round_bf16(weight * inputᵀ))` to F32 `logits` `[N]` in place.
/// Supply a selected BF16 embedding widened to F32 `[1,256]` and a BF16
/// `[N,256]` weight matrix with `1 <= N <= 129280`. The add stays in F32.
/// All three views must be contiguous and disjoint. Order prior writes to
/// all three before calling. Includes the output barrier.
pub fn dispatch_deepseek41_served_markov(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    logits: &MlxBuffer,
) -> Result<()> {
    const VOCAB: usize = 129_280;
    const THREADS: u64 = 256;
    let error =
        |message: &str| MlxError::InvalidArgument(format!("deepseek41_served_markov: {message}"));
    let &[n] = logits.shape() else {
        return Err(error("expected one logits vector"));
    };
    if !(1..=VOCAB).contains(&n) {
        return Err(error("unsupported vocabulary size"));
    }
    let x = validate(input, DType::F32, &[1, 256], false)?;
    let w = validate(weight, DType::BF16, &[n, 256], false)?;
    let y = validate(logits, DType::F32, &[n], true)?;
    for ((a, b), (c, d)) in [(x, w), (x, y), (w, y)] {
        if a < d && c < b {
            return Err(error("buffer ranges overlap"));
        }
    }
    let pipeline = registry.get_pipeline(MARKOV, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < THREADS
    {
        return Err(error("unsupported SIMD or threadgroup size"));
    }
    // Eight SIMDs each process four rows per pass. Reuse the input across
    // four passes at full vocabulary, keeping smaller grids populated.
    let groups = n.div_ceil(32).min(VOCAB / 128);
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![x, w, y], vec![y]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&(n as u32)))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(logits)),
        ],
        MTLSize::new(groups as u64, 1, 1),
        MTLSize::new(THREADS, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Greedy DSpark proposal for one position. Read the BF16 predecessor
/// embedding, widen it into the confidence suffix, and reduce the conditioned
/// logits without materializing them. Ties select the lowest ID. Any nonfinite
/// score produces `u32::MAX`; an invalid predecessor gathers zeros, so callers
/// must validate the entire ID chain before consuming the proposal.
///
/// `table` and `weight` are BF16 `[129280,256]`, `logits` is unmodified F32
/// `[129280]`, `prev` and `next` are U32 `[1]`, `suffix` is F32 `[1,256]`,
/// and `parts` is reusable U32 `[MARKOV_PARTS,2]`. Order prior writes before
/// calling. All writes must be disjoint. Includes both output barriers.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_markov_select(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    table: &MlxBuffer,
    weight: &MlxBuffer,
    logits: &MlxBuffer,
    prev: &MlxBuffer,
    suffix: &MlxBuffer,
    parts: &MlxBuffer,
    next: &MlxBuffer,
) -> Result<()> {
    let reads = [
        validate(table, DType::BF16, &[129_280, 256], false)?,
        validate(weight, DType::BF16, &[129_280, 256], false)?,
        validate(logits, DType::F32, &[129_280], false)?,
        validate(prev, DType::U32, &[1], false)?,
    ];
    let writes = [
        validate(suffix, DType::F32, &[1, 256], true)?,
        validate(parts, DType::U32, &[MARKOV_PARTS, 2], true)?,
        validate(next, DType::U32, &[1], true)?,
    ];
    for (i, &(start, end)) in writes.iter().enumerate() {
        if reads
            .iter()
            .chain(&writes[..i])
            .any(|&(a, b)| start < b && a < end)
        {
            return Err(MlxError::InvalidArgument(
                "Markov output overlaps another operand".into(),
            ));
        }
    }
    let metal = device.metal_device();
    for name in [CANDIDATES, PICK] {
        let pass = registry.get_pipeline(name, metal)?;
        if pass.thread_execution_width() != 32 || pass.max_total_threads_per_threadgroup() < 256 {
            return Err(MlxError::InvalidArgument(
                "unsupported Markov threadgroup geometry".into(),
            ));
        }
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(reads.to_vec(), writes[..2].to_vec());
    }
    encoder.encode_threadgroups_with_args(
        registry.get_pipeline(CANDIDATES, metal)?,
        &[
            (0, KernelArg::Buffer(table)),
            (1, KernelArg::Buffer(weight)),
            (2, KernelArg::Buffer(logits)),
            (3, KernelArg::Buffer(prev)),
            (4, KernelArg::Buffer(suffix)),
            (5, KernelArg::Buffer(parts)),
        ],
        MTLSize::new(MARKOV_PARTS as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![writes[1]], vec![writes[2]]);
    }
    encoder.encode_threadgroups_with_args(
        registry.get_pipeline(PICK, metal)?,
        &[
            (0, KernelArg::Buffer(parts)),
            (1, KernelArg::Buffer(next)),
            (2, KernelArg::Bytes(as_bytes(&(MARKOV_PARTS as u32)))),
        ],
        MTLSize::new(1, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
