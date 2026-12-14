//! Served V4.1 RMSNorm. The activation crosses a BF16 boundary *before*
//! learned scaling, unlike the diagnostic graph. Keep F32 graph storage.
use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::Result;
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice, MlxError};
use metal::MTLSize;

pub const DEEPSEEK41_SERVED_NORM_KERNELS: [&str; 1] = ["deepseek41_served_norm_f32"];
const COLLAPSE_NORM: &str = "deepseek41_served_norm_collapse";
pub fn register(registry: &mut KernelRegistry) {
    for name in [DEEPSEEK41_SERVED_NORM_KERNELS[0], COLLAPSE_NORM] {
        registry.register_source(name, include_str!("../shaders/deepseek41_served_norm.metal"));
    }
}

/// Reduction topology is part of the producer, including when inputs are
/// already exactly representable as BF16.
#[derive(Debug, Clone, Copy)]
pub enum ServedNorm {
    /// General weighted norm: four adjacent values and a SIMD final sum.
    Matrix,
    /// HC and window KV: strided lanes, ordered sum of SIMD partials.
    Strided,
    /// Short target attention input and Q latent: eight values per lane.
    Decode,
}

#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
struct Params {
    width: u32,
    consecutive: u32,
    epsilon: f32,
}

/// Normalize `[rows,width]` via F32 RMS, BF16 activation and learned scale,
/// then BF16 multiplication. No inputs may be overwritten.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    epsilon: f32,
    mode: ServedNorm,
) -> Result<()> {
    norm(
        encoder, registry, device, input, weight, output, epsilon, mode, 1024,
    )
}

/// Collapse `[rows,4,5120]` BF16 residuals using the previous F32 pre-mix,
/// then apply strided served RMSNorm without storing the intermediate.
/// The result is widened BF16. All four operands must be disjoint.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_collapse_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    residual: &MlxBuffer,
    pre: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    epsilon: f32,
) -> Result<()> {
    let bad = |why: &str| MlxError::InvalidArgument(format!("served HC norm: {why}"));
    let &[rows, 4, 5120] = residual.shape() else {
        return Err(bad("expected residual [rows,4,5120]"));
    };
    if rows > u32::MAX as usize / (4 * 5120) || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(bad("invalid row count or epsilon"));
    }
    let kernel = super::deepseek41_hc::prepare_typed(
        encoder,
        registry,
        device,
        COLLAPSE_NORM,
        1024,
        3,
        [
            (residual, DType::BF16, &[rows, 4, 5120]),
            (pre, DType::F32, &[rows, 4]),
            (weight, DType::F32, &[5120]),
            (output, DType::F32, &[rows, 5120]),
        ],
    )?;
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&epsilon))),
            (1, KernelArg::Buffer(residual)),
            (2, KernelArg::Buffer(pre)),
            (3, KernelArg::Buffer(weight)),
            (4, KernelArg::Buffer(output)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(1024, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Short target FFN consumes 1..=6 rows of width 5120, with eight SIMD
/// groups each accumulating up to three batches of eight adjacent values.
pub fn dispatch_deepseek41_served_ffn_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    epsilon: f32,
) -> Result<()> {
    if !matches!(input.shape(), [1..=6, 5120]) {
        return Err(MlxError::InvalidArgument(
            "expected 1..=6 FFN rows of width 5120".into(),
        ));
    }
    norm(
        encoder,
        registry,
        device,
        input,
        weight,
        output,
        epsilon,
        ServedNorm::Decode,
        256,
    )
}

#[allow(clippy::too_many_arguments)]
fn norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    epsilon: f32,
    mode: ServedNorm,
    max_threads: usize,
) -> Result<()> {
    let bad = |reason: &str| MlxError::InvalidArgument(format!("deepseek41_served_norm: {reason}"));
    let &[rows, width] = input.shape() else {
        return Err(bad("expected [rows,width]"));
    };
    if rows == 0
        || width == 0
        || width > 5120
        || width % 32 != 0
        || rows > u32::MAX as usize / width
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(bad("invalid geometry or epsilon"));
    }
    let x = validate(input, DType::F32, &[rows, width], false)?;
    let w = validate(weight, DType::F32, &[width], false)?;
    let y = validate(output, DType::F32, &[rows, width], true)?;
    if [x, w].iter().any(|&(a, b)| a < y.1 && y.0 < b) {
        return Err(bad("output overlaps operand"));
    }
    let consecutive = match mode {
        ServedNorm::Matrix => 4,
        ServedNorm::Strided => 1,
        ServedNorm::Decode => 8,
    };
    let threads = (width / consecutive).next_multiple_of(32).min(max_threads) as u64;
    let kernel = registry.get_pipeline(DEEPSEEK41_SERVED_NORM_KERNELS[0], device.metal_device())?;
    if kernel.thread_execution_width() != 32 || kernel.max_total_threads_per_threadgroup() < threads
    {
        return Err(bad("unsupported threadgroup"));
    }
    let p = Params {
        width: width as u32,
        consecutive: consecutive as u32,
        epsilon,
    };
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![x, w], vec![y]);
    }
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&p))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
