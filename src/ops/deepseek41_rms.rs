//! Ordered V4.1 full-forward RMS reduction. Keep this out of fused RMS passes:
//! the HC operand is a completed dot, not the input to the projection.

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use metal::MTLSize;

pub const DEEPSEEK41_RMS_KERNEL: &str = "deepseek41_rms_f32";
pub static DEEPSEEK41_RMS_SHADER_SOURCE: &str = include_str!("../shaders/deepseek41_rms.metal");

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(DEEPSEEK41_RMS_KERNEL, DEEPSEEK41_RMS_SHADER_SOURCE);
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Params {
    width: u32,
    projection: u32,
    epsilon: f32,
}

/// F32 operand multiplied by the inverse RMS of the input stream.
pub enum RmsOperand<'a> {
    /// `[width]` learned scales applied to normalized input rows.
    Weights(&'a MlxBuffer),
    /// `[rows, 24]` completed HC projection of the four-lane stream.
    HcProjection(&'a MlxBuffer),
}

/// Normalize `[rows,width]` F32 data without narrowing the result. The
/// caller applies any BF16 boundary *after* the learned multiplication.
pub fn dispatch_deepseek41_rms(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    operand: RmsOperand<'_>,
    output: &MlxBuffer,
    epsilon: f32,
) -> Result<()> {
    let invalid = |msg: &str| MlxError::InvalidArgument(format!("deepseek41_rms: {msg}"));
    let &[rows, width] = input.shape() else {
        return Err(invalid("expected input matrix"));
    };
    if rows == 0
        || width == 0
        || width > 20480
        || width % 32 != 0
        || rows > u32::MAX as usize / width
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(invalid("invalid geometry or epsilon"));
    }
    let src = validate(input, DType::F32, &[rows, width], false)?;
    let (values, other, projection, columns) = match operand {
        RmsOperand::Weights(w) => (w, validate(w, DType::F32, &[width], false)?, 0, width),
        RmsOperand::HcProjection(p) => (p, validate(p, DType::F32, &[rows, 24], false)?, 1, 24),
    };
    let dst = validate(output, DType::F32, &[rows, columns], true)?;
    if [src, other].iter().any(|&(a, b)| a < dst.1 && dst.0 < b) {
        return Err(invalid("output overlaps input"));
    }
    let kernel = registry.get_pipeline(DEEPSEEK41_RMS_KERNEL, device.metal_device())?;
    if kernel.thread_execution_width() != 32 || kernel.max_total_threads_per_threadgroup() < 32 {
        return Err(invalid("expected 32-lane SIMD groups"));
    }
    let params = Params {
        width: width as u32,
        projection,
        epsilon,
    };
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![src, other], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(values)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(32, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
