//! A requantized MXFP8 matrix back on its checkpoint's grid, as BF16. A long
//! prompt block reads each matrix often enough to pay for this every time, so
//! a host without room for expanded copies can use the served BF16 kernels.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, GgmlType, KernelRegistry, MlxBuffer, MlxDevice};

pub static DEEPSEEK41_RESTORE_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_restore.metal");

const KERNELS: [(GgmlType, &str); 4] = [
    (GgmlType::Q8_0, "deepseek41_restore_q8_0"),
    (GgmlType::Q4_K, "deepseek41_restore_q4_K"),
    (GgmlType::Q5_K, "deepseek41_restore_q5_K"),
    (GgmlType::Q6_K, "deepseek41_restore_q6_K"),
];

pub fn register(registry: &mut KernelRegistry) {
    for (_, name) in KERNELS {
        registry.register_source(name, DEEPSEEK41_RESTORE_SHADER_SOURCE);
    }
}

/// Whether [`dispatch_deepseek41_restore`] reads this storage type.
pub fn restores(kind: GgmlType) -> bool {
    KERNELS.iter().any(|(k, _)| *k == kind)
}

/// Decode `stored` and round every value to the nearest E4M3 value of its
/// block of 32, as BF16 `[n, k]`. Values under 1/8192 of the block's largest
/// become zero. Order prior writes of both buffers before calling.
pub fn dispatch_deepseek41_restore(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    stored: &MlxBuffer,
    kind: GgmlType,
    out: &MlxBuffer,
) -> Result<()> {
    let error = |msg: &str| MlxError::InvalidArgument(format!("deepseek41_restore: {msg}"));
    let &(_, name) = KERNELS
        .iter()
        .find(|(k, _)| *k == kind)
        .ok_or_else(|| error("unsupported storage type"))?;
    let &[n, k] = out.shape() else {
        return Err(error("expected a matrix"));
    };
    let block = kind.block_values() as usize;
    if n == 0 || k == 0 || k % block != 0 || n.checked_mul(k).is_none_or(|v| v > u32::MAX as usize)
    {
        return Err(error("rows must hold whole blocks"));
    }
    if stored.data_byte_len() < n * k / block * kind.block_bytes() as usize {
        return Err(error("stored matrix is too small"));
    }
    let write = validate(out, DType::BF16, &[n, k], true)?;
    let start = stored.contents_ptr() as usize;
    let read = (start, start + stored.byte_len());
    if read.0 < write.1 && write.0 < read.1 {
        return Err(error("the stored matrix lies in the output"));
    }
    let pass = registry.get_pipeline(name, device.metal_device())?;
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![read], vec![write]);
    }
    encoder.encode_with_args(
        pass,
        &[(0, KernelArg::Buffer(stored)), (1, KernelArg::Buffer(out))],
        MTLSize::new((n * k / 32) as u64, 1, 1),
        MTLSize::new(pass.max_total_threads_per_threadgroup().min(256), 1, 1),
    );
    Ok(())
}
