//! Ordered F32 projections for DeepSeek-V4.1 full-forward diagnostics.

use metal::MTLSize;

use super::deepseek41::{mxfp4_bank, validate, DeepSeek41Shape};
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const F32: &str = "deepseek41_projection_f32";
const BF16: &str = "deepseek41_projection_bf16";
const BLOCK32: &str = "deepseek41_projection_block32";
const BLOCK32_BF16: &str = "deepseek41_projection_block32_bf16";
const CONTROL: &str = "deepseek41_projection_control";
const DECODED: &str = "deepseek41_projection_decoded_bf16";
const GROUPED: &str = "deepseek41_projection_grouped_bf16";
const EXPERT: &str = "deepseek41_projection_expert_block32";
const SIMD_WIDTH: u64 = 32;

pub const DEEPSEEK41_PROJECTION_KERNELS: [&str; 3] = [F32, BF16, BLOCK32];
pub const DEEPSEEK41_DSPARK_PROJECTION_KERNELS: [&str; 2] = [CONTROL, DECODED];
pub static DEEPSEEK41_PROJECTION_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_projection.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_PROJECTION_KERNELS
        .into_iter()
        .chain(DEEPSEEK41_DSPARK_PROJECTION_KERNELS)
        .chain([BLOCK32_BF16, GROUPED, EXPERT])
    {
        registry.register_source(name, DEEPSEEK41_PROJECTION_SHADER_SOURCE);
    }
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_projection: {message}"))
}

/// Encode `output = x * weightᵀ` with one ordered dot product per output.
/// `x` is F32 `[rows, K]`, `weight` is F32 or BF16 `[N, K]`, and `output`
/// is F32 `[rows, N]`. All dimensions must be positive and K a multiple of 32.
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
    dispatch(encoder, registry, device, x, weight, output, Order::Vector)
}

/// Multiply the F32 or exact BF16 values of an FP8 source linear. Both scales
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
    dispatch(encoder, registry, device, x, weight, output, Order::Block32)
}

/// DSpark diagnostic matrix order for F32 `[rows,K]` inputs. F32 control
/// weights (HC and gate) accumulate in increasing K with one FMA chain.
/// BF16 weights here are decoded FP8 projections: finish each 32-wide
/// block before adding it. Do not use this for the BF16 vocabulary head.
/// Same validated layouts, aliasing and synchronization as the vector path.
pub fn dispatch_deepseek41_dspark_projection(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(encoder, registry, device, x, weight, output, Order::Dspark)
}

/// One group of the diagnostic attention output-A contraction, before the
/// caller rounds to BF16. The BF16 einsum uses 32 strided accumulators with
/// a pairwise finish, not the vector or decoded-FP8 linear's reduction.
/// Layout and synchronization as in [`dispatch_deepseek41_projection`].
pub fn dispatch_deepseek41_grouped_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(encoder, registry, device, x, weight, output, Order::Grouped)
}

enum Order {
    Vector,
    Block32,
    Dspark,
    Grouped,
}

fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    order: Order,
) -> Result<()> {
    let (&[rows, k], &[n, _]) = (x.shape(), weight.shape()) else {
        return Err(error("expected rank-two input and weight"));
    };
    if rows == 0 || n == 0 || k == 0 || k % 32 != 0 {
        return Err(error(
            "expected nonempty matrices and whole reduction blocks",
        ));
    }
    if rows.max(n).max(k) > u32::MAX as usize {
        return Err(error("matrix dimension exceeds u32"));
    }
    let name = match (order, weight.dtype()) {
        (Order::Grouped, DType::BF16) => GROUPED,
        (Order::Grouped, _) => return Err(error("grouped projection requires BF16 weight")),
        (Order::Dspark, DType::F32) => CONTROL,
        (Order::Dspark, DType::BF16) => DECODED,
        (Order::Block32, DType::F32) => BLOCK32,
        (Order::Block32, DType::BF16) => BLOCK32_BF16,
        (Order::Vector, DType::F32) => F32,
        (Order::Vector, DType::BF16) => BF16,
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
        // The serial control dot uses one thread per output; every other
        // reduction distributes one dot over a whole SIMD group.
        MTLSize::new(
            if name == CONTROL {
                (n as u64).div_ceil(SIMD_WIDTH)
            } else {
                n as u64
            },
            rows as u64,
            1,
        ),
        MTLSize::new(SIMD_WIDTH, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Diagnostic MXFP4 projection. Finish one complete 32-value dot before
/// adding it to the accumulator. Inputs are decoded FP8 activations in F32;
/// the caller performs the BF16 rounding after this projection. Gate and up
/// share an input per token, down consumes a separate row for each slot.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_expert_block32(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    ids: &MlxBuffer,
    output: &MlxBuffer,
    shape: DeepSeek41Shape,
) -> Result<()> {
    let (&[tokens, slots], &[_, k]) = (ids.shape(), x.shape()) else {
        return Err(error("expected token-slot IDs and matrix input"));
    };
    if tokens == 0 || slots != shape.top_k() || tokens > u32::MAX as usize / slots {
        return Err(error("invalid expert route geometry"));
    }
    let (n, per_input) = if k == shape.hidden_dim() {
        (shape.intermediate_dim(), slots)
    } else if k == shape.intermediate_dim() {
        (shape.hidden_dim(), 1)
    } else {
        return Err(error("invalid expert input width"));
    };
    let rows = tokens * slots;
    let inputs = [
        validate(x, DType::F32, &[rows / per_input, k], false)?,
        mxfp4_bank(weight, shape.checked_experts()?, n, k)?,
        validate(ids, DType::U32, &[tokens, slots], false)?,
    ];
    let dst = validate(output, DType::F32, &[rows, n], true)?;
    for (i, &(start, end)) in inputs.iter().enumerate() {
        if inputs[..i]
            .iter()
            .chain([&dst])
            .any(|&(a, b)| a < end && start < b)
        {
            return Err(error("expert projection ranges overlap"));
        }
    }
    let pipeline = registry.get_pipeline(EXPERT, device.metal_device())?;
    if pipeline.thread_execution_width() != SIMD_WIDTH
        || pipeline.max_total_threads_per_threadgroup() < SIMD_WIDTH
    {
        return Err(error("requires a 32-thread SIMD group"));
    }
    let dims = [per_input as u32, shape.experts() as u32, n as u32, k as u32];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(inputs.to_vec(), vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(ids)),
            (4, KernelArg::Buffer(output)),
        ],
        MTLSize::new(n as u64, rows as u64, 1),
        MTLSize::new(SIMD_WIDTH, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
