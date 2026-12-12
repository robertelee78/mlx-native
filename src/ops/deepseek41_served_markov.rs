//! Rank-256 Markov projection and in-place draft logit conditioning.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const MARKOV: &str = "deepseek41_served_markov";
pub const DEEPSEEK41_SERVED_MARKOV_KERNELS: [&str; 1] = [MARKOV];
pub static DEEPSEEK41_SERVED_MARKOV_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_markov.metal");

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(MARKOV, DEEPSEEK41_SERVED_MARKOV_SHADER_SOURCE);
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
