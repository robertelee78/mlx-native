//! Absolute RoPE phases shared by all layers of a V4.1 forward block.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const FORWARD: &str = "deepseek41_served_phases_forward";
pub const DEEPSEEK41_SERVED_PHASES_KERNELS: [&str; 1] = [FORWARD];
pub static DEEPSEEK41_SERVED_PHASES_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_phases.metal");

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(FORWARD, DEEPSEEK41_SERVED_PHASES_SHADER_SOURCE);
}

/// Write adjacent forward `(cos, sin)` pairs into F32 `[rows, 64]` from
/// positive F32 `[32]` periods (plain or YaRN, not angular frequencies).
/// Inverse rotation uses the same table with the sine negated.
///
/// `start_pos` is the absolute token offset, including for pooled keys. For
/// a span `[start_pos, end)` supply `end / ratio - start_pos / ratio` rows;
/// skip empty spans. Use ratio 1 for tokens and 2 for completed pairs. A pair
/// completed by the first token of an odd-start span starts one token earlier.
/// All positions must be exactly representable as consecutive F32 integers.
/// Order prior writes before calling; includes a barrier for subsequent reads.
pub fn dispatch_deepseek41_served_phases(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    periods: &MlxBuffer,
    phases: &MlxBuffer,
    start_pos: u32,
    ratio: u32,
) -> Result<()> {
    let error = |msg: &str| MlxError::InvalidArgument(format!("deepseek41_served_phases: {msg}"));
    let [rows, 64] = *phases.shape() else {
        return Err(error("expected phases [rows, 64]"));
    };
    const LIMIT: u32 = 1 << 24;
    if !matches!(ratio, 1 | 2)
        || start_pos >= LIMIT
        || rows == 0
        || rows > (LIMIT / ratio - start_pos / ratio) as usize
    {
        return Err(error("invalid ratio or absolute position range"));
    }
    let read = validate(periods, DType::F32, &[32], false)?;
    let write = validate(phases, DType::F32, &[rows, 64], true)?;
    if read.0 < write.1 && write.0 < read.1 {
        return Err(error("phases overlap periods"));
    }

    let pass = registry.get_pipeline(FORWARD, device.metal_device())?;
    let params = [start_pos / ratio, ratio];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![read], vec![write]);
    }
    encoder.encode_threadgroups_with_args(
        pass,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(periods)),
            (2, KernelArg::Buffer(phases)),
        ],
        MTLSize::new(rows as u64, 1, 1),
        MTLSize::new(32, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
