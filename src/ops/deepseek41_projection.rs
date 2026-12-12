//! Ordered F32 projections for DeepSeek-V4.1 full-forward diagnostics.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const F32: &str = "deepseek41_projection_f32";
const BF16: &str = "deepseek41_projection_bf16";
const BLOCK32: &str = "deepseek41_projection_block32";
const SIMD_WIDTH: u64 = 32;

pub const DEEPSEEK41_PROJECTION_KERNELS: [&str; 3] = [F32, BF16, BLOCK32];
pub static DEEPSEEK41_PROJECTION_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_projection.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_PROJECTION_KERNELS {
        registry.register_source(name, DEEPSEEK41_PROJECTION_SHADER_SOURCE);
    }
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_projection: {message}"))
}

/// Encode `output = x * weightᵀ` with one ordered dot product per output.
/// `x` is F32 `[rows, K]`, `weight` is F32 or BF16 `[N, K]`, and `output`
/// is F32 `[rows, N]`. All dimensions must be positive and K a multiple of 64.
/// The 64 strided FMA accumulators fold in halves down to four values, then
/// sum left to right. Neither activations nor outputs are rounded to BF16.
///
/// Supply disjoint contiguous views, including across separate mappings.
/// Callers order prior writes to the inputs. Includes the output barrier.
pub fn dispatch_deepseek41_projection(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(encoder, registry, device, x, weight, output, false)
}

/// Multiply the expanded F32 values of an FP8 source linear. Both scales
/// are powers of two per K block, so the decoded dot has the same scaling.
/// Finish each group of 32 before adding it to the ordered F32 accumulator.
pub fn dispatch_deepseek41_block32(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(encoder, registry, device, x, weight, output, true)
}

fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    block32: bool,
) -> Result<()> {
    let (&[rows, k], &[n, _]) = (x.shape(), weight.shape()) else {
        return Err(error("expected rank-two input and weight"));
    };
    let step = if block32 { 32 } else { 64 };
    if rows == 0 || n == 0 || k == 0 || k % step != 0 {
        return Err(error(
            "expected nonempty matrices and whole reduction blocks",
        ));
    }
    if rows.max(n).max(k) > u32::MAX as usize {
        return Err(error("matrix dimension exceeds u32"));
    }
    let name = match weight.dtype() {
        DType::F32 if block32 => BLOCK32,
        _ if block32 => return Err(error("expected F32 decoded FP8 weights")),
        DType::F32 => F32,
        DType::BF16 => BF16,
        _ => return Err(error("expected F32 or BF16 weight")),
    };
    let input = validate(x, DType::F32, &[rows, k], false)?;
    let weights = validate(weight, weight.dtype(), &[n, k], false)?;
    let dst = validate(output, DType::F32, &[rows, n], true)?;
    for ((a, b), (c, d)) in [(input, weights), (input, dst), (weights, dst)] {
        if a < d && c < b {
            return Err(error("matrix ranges overlap"));
        }
    }

    let pipeline = registry.get_pipeline(name, device.metal_device())?;
    if pipeline.thread_execution_width() != SIMD_WIDTH
        || pipeline.max_total_threads_per_threadgroup() < SIMD_WIDTH
    {
        return Err(error("requires a 32-thread SIMD group"));
    }
    let dims = [rows as u32, n as u32, k as u32];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![input, weights], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new(n as u64, rows as u64, 1),
        MTLSize::new(SIMD_WIDTH, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
