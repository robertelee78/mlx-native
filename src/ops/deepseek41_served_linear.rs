//! Short-row attention projections over losslessly expanded MXFP8 weights.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const CONTROL: &str = "deepseek41_served_linear_control";
const WIDE_CONTROL: &str = "deepseek41_served_linear_wide_control";
const POOL: &str = "deepseek41_served_linear_pool";
const INPUT: &str = "deepseek41_served_linear_input";
const QUERY: &str = "deepseek41_served_linear_query";
const OUTPUT: &str = "deepseek41_served_linear_output";
const QUERY_BF16: &str = "deepseek41_served_linear_query_bf16";
const OUTPUT_BF16: &str = "deepseek41_served_linear_output_bf16";

pub const DEEPSEEK41_SERVED_LINEAR_KERNELS: [&str; 3] = [INPUT, QUERY, OUTPUT];
pub static DEEPSEEK41_SERVED_LINEAR_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_linear.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_SERVED_LINEAR_KERNELS.into_iter().chain([
        CONTROL,
        WIDE_CONTROL,
        POOL,
        QUERY_BF16,
        OUTPUT_BF16,
    ]) {
        registry.register_source(name, DEEPSEEK41_SERVED_LINEAR_SHADER_SOURCE);
    }
}

/// Compute `out = widen_bf16(round_bf16(x * wᵀ))` for one to six rows.
/// Disjoint contiguous F32 input `[rows,K]` and output `[rows,N]`.
/// Supply decoded MXFP8/32 weights `[N,K]` in F32 or exact BF16 storage.
/// No normalization, activation quantization, bias or rotation is applied.
/// Order writes to the inputs before dispatch; includes an output barrier.
pub fn dispatch_deepseek41_served_linear(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    project(encoder, registry, device, x, w, out, None)
}

/// Short Flash control projections: F32 [rows,5120] by BF16 [N,5120].
/// Return F32 [rows,N]. Round the indexer and standalone KV to BF16,
/// but retain both ratio-two pool projections unrounded. Rounded controls
/// use the single-row fold through six rows and a tiled fold for 7..=15.
pub fn dispatch_deepseek41_served_linear_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
    narrow: bool,
) -> Result<()> {
    project(encoder, registry, device, x, w, out, Some(narrow))
}

fn project(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
    bf16: Option<bool>,
) -> Result<()> {
    let error =
        |message: &str| MlxError::InvalidArgument(format!("deepseek41_served_linear: {message}"));
    let (&[rows, k], &[n, _]) = (x.shape(), w.shape()) else {
        return Err(error("expected rank-two input and weight"));
    };
    let wide_control = bf16 == Some(true) && (7..=15).contains(&rows);
    if !wide_control && !(1..=6).contains(&rows) {
        return Err(error(
            "expected 1..=6 rows or up to 15 for rounded controls",
        ));
    }
    let (name, columns, threads) = match (bf16, k, n) {
        (Some(true), 5120, 32) if wide_control => (WIDE_CONTROL, 1, 32),
        (Some(true), 5120, 512) if wide_control => (WIDE_CONTROL, 2, 32),
        (Some(true), 5120, 32 | 512) => (CONTROL, 1, 640),
        (Some(false), 5120, 512) => (POOL, 1, 640),
        (None, 5120, 1280 | 512) if w.dtype() == DType::BF16 => (CONTROL, 1, 640),
        (None, 1280, 4096 | 32768) if w.dtype() == DType::BF16 => (QUERY_BF16, 8, 128),
        (None, 8192, 5120) if w.dtype() == DType::BF16 => (OUTPUT_BF16, 4, 128),
        (None, 5120, 1280 | 512) => (INPUT, 1, 640),
        (None, 1280, 4096 | 32768) => (QUERY, 8, 128),
        (None, 8192, 5120) => (OUTPUT, 4, 128),
        _ => return Err(error("unsupported attention projection geometry")),
    };
    let input = validate(x, DType::F32, &[rows, k], false)?;
    let weights = validate(
        w,
        if bf16.is_some() || w.dtype() == DType::BF16 {
            DType::BF16
        } else {
            DType::F32
        },
        &[n, k],
        false,
    )?;
    let dst = validate(out, DType::F32, &[rows, n], true)?;
    for ((a, b), (c, d)) in [(input, weights), (input, dst), (weights, dst)] {
        if a < d && c < b {
            return Err(error("matrix ranges overlap"));
        }
    }
    let pipeline = registry.get_pipeline(name, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
    {
        return Err(error("unsupported SIMD or threadgroup size"));
    }
    let dims = [rows as u32, n as u32];
    let tiles = if wide_control { rows.div_ceil(5) } else { 1 };
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![input, weights], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(w)),
            (3, KernelArg::Buffer(out)),
        ],
        MTLSize::new((n / columns) as u64, tiles as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
