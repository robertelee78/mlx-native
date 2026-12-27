//! Closed native geometry set for DeepSeek-V4.1 and its DSpark drafter.
//!
//! The existing DeepSeek-V4-0731 entrypoints retain their original geometry
//! and shaders. These shapes select only the separately registered V4.1 ops.

use crate::encoder::MemRange;
use crate::error::{MlxError, Result};
use crate::{DType, MlxBuffer};

/// Logical byte range used for alias checks and graph capture.
pub(super) fn validate(
    buf: &MlxBuffer,
    dtype: DType,
    shape: &[usize],
    writable: bool,
) -> Result<MemRange> {
    let error = |message: &str| MlxError::InvalidArgument(format!("deepseek41: {message}"));
    let bytes = shape
        .iter()
        .try_fold(dtype.size_of(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| error("byte extent overflow"))?;
    validate_storage(buf, dtype, shape, bytes, writable)
}

/// Packed GGUF banks expose their logical dimensions but occupy fewer bytes.
pub(super) fn validate_storage(
    buf: &MlxBuffer,
    dtype: DType,
    shape: &[usize],
    bytes: usize,
    writable: bool,
) -> Result<MemRange> {
    let error = |message: &str| MlxError::InvalidArgument(format!("deepseek41: {message}"));
    let base = buf.contents_ptr() as usize;
    let offset = usize::try_from(buf.byte_offset()).map_err(|_| error("offset overflow"))?;
    if buf.dtype() != dtype
        || buf.shape() != shape
        || buf.data_byte_len() != bytes
        || base == 0
        || base % dtype.size_of() != 0
        || offset % dtype.size_of() != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buf.byte_len())
        || (writable && (buf.is_file_backed() || !buf.is_cpu_writable()))
    {
        return Err(error(
            "invalid buffer shape, dtype, extent, alignment or access",
        ));
    }
    let start = base
        .checked_add(offset)
        .ok_or_else(|| error("address overflow"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| error("address overflow"))?;
    Ok((start, end))
}

/// MXFP4 expert banks are either packed bytes or have a logical GGUF shape.
pub(super) fn mxfp4_bank(w: &MlxBuffer, e: usize, n: usize, width: usize) -> Result<MemRange> {
    let bytes = e * n * (width / 32) * 17;
    let logical = [e, n, width];
    let packed = [bytes];
    let shape: &[usize] = if w.shape().len() == 1 {
        &packed
    } else {
        &logical
    };
    validate_storage(w, DType::U8, shape, bytes, false)
}

/// Checkpoint and oracle geometries admitted by the V4.1 native primitives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeepSeek41Shape {
    /// The verifier with its number of experts: 384, or fewer once pruned.
    Main(usize),
    Dspark,
    SyntheticMain,
    SyntheticDspark,
}

impl DeepSeek41Shape {
    /// The unpruned verifier.
    pub const MAIN: Self = Self::Main(384);

    pub const fn hidden_dim(self) -> usize {
        match self {
            Self::Main(_) | Self::Dspark => 5120,
            Self::SyntheticMain | Self::SyntheticDspark => 1024,
        }
    }

    pub const fn experts(self) -> usize {
        match self {
            Self::Main(experts) => experts,
            Self::Dspark => 128,
            Self::SyntheticMain => 16,
            Self::SyntheticDspark => 8,
        }
    }

    /// The number of experts, if the kernels can run it: from `top_k` to 384.
    pub(super) fn checked_experts(self) -> Result<usize> {
        let experts = self.experts();
        if !(self.top_k()..=384).contains(&experts) {
            return Err(MlxError::InvalidArgument(format!(
                "deepseek41: {experts} experts; from {} to 384 are supported",
                self.top_k()
            )));
        }
        Ok(experts)
    }

    pub const fn top_k(self) -> usize {
        match self {
            Self::Main(_) | Self::SyntheticMain => 6,
            Self::Dspark | Self::SyntheticDspark => 3,
        }
    }

    pub const fn intermediate_dim(self) -> usize {
        match self {
            Self::Main(_) | Self::Dspark => 2304,
            Self::SyntheticMain | Self::SyntheticDspark => 512,
        }
    }
}
