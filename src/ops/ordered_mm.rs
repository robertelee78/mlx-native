//! Dense F32 row products with an explicit, shape-independent reduction order.
//! This is an opt-in operation, not a backend choice for ordinary dense matmul.

use crate::device::metal_device_registry_id;
use crate::encoder::{CapturedOpKind, MemRange};
use crate::{
    CommandEncoder, DType, KernelArg, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result,
};
use metal::{MTLSize, MTLStorageMode};

pub(crate) const KERNELS: [&str; 2] = ["ordered_mm_four", "ordered_mm_thirty_two"];

/// Per-output F32 reduction. Products and additions round separately. Each
/// partial starts at zero and visits its assigned channels in increasing order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reduction {
    /// `K` must be divisible by four. Accumulate by channel modulo four,
    /// then return `((s0 + s1) + s2) + s3`.
    Four,
    /// `K` must be divisible by eight. For complete blocks of 32 channels,
    /// accumulate by channel modulo 32, add the upper half into the lower
    /// half at widths 32, 16 and 8, then compute `(s0 + s1) + (s2 + s3)`.
    /// Reduce the remaining 0, 8, 16 or 24 channels separately, modulo four,
    /// with the same pairwise finish. Add this tail to the main result.
    ThirtyTwo,
}

fn invalid(reason: &str) -> MlxError {
    MlxError::InvalidArgument(format!("ordered_mm: {reason}"))
}

// Check the actual window, including for separate no-copy Metal handles. The
// same half-open byte ranges describe the dependencies during graph capture.
fn window(buf: &MlxBuffer, device_id: u64) -> Result<MemRange> {
    let bytes = buf
        .shape()
        .iter()
        .try_fold(size_of::<f32>(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| invalid("byte extent overflow"))?;
    let offset = usize::try_from(buf.byte_offset()).map_err(|_| invalid("offset overflow"))?;
    if buf.dtype() != DType::F32
        || buf.data_byte_len() != bytes
        || offset % align_of::<f32>() != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buf.byte_len())
        || buf.metal_buffer().storage_mode() != MTLStorageMode::Shared
        || metal_device_registry_id(buf.metal_buffer().device()) != device_id
    {
        return Err(invalid(
            "expected an exact aligned shared F32 view on the dispatch device",
        ));
    }
    let base = buf.contents_ptr() as usize;
    if base == 0 || base % align_of::<f32>() != 0 {
        return Err(invalid("missing or misaligned backing storage"));
    }
    let start = base
        .checked_add(offset)
        .ok_or_else(|| invalid("address overflow"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| invalid("address overflow"))?;
    Ok((start, end))
}

/// Encode `dst = left × right_tᵀ` and an output memory barrier.
///
/// Supply contiguous row-major F32 views of exactly `[M,K]`, `[N,K]`, `[M,N]`
/// or `[B,M,K]`, `[B,N,K]`, `[B,M,N]`, respectively. No broadcasting. All
/// dimensions must be positive and fit signed 32 bits; see [`Reduction`] for
/// `K` alignment. Inputs may share storage. The writable destination must be
/// disjoint from both, including through separate mappings. View offsets need
/// only F32 alignment. Intended for widened BF16 values; no input conversion,
/// bias or output narrowing is performed.
///
/// Ordered does not imply gradual underflow. Apple GPU F32 arithmetic
/// flushes subnormal operands, products and partial sums to zero even
/// with safe math. This includes host-generated subnormal probabilities.
/// Do not use for graphs requiring preservation of denormals or NaN payloads.
///
/// Order preceding writes before this call and retain all bindings through
/// completion. Invalid arguments and unsupported pipelines fail before encoding.
pub fn ordered_mm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    left: &MlxBuffer,
    right_t: &MlxBuffer,
    dst: &MlxBuffer,
    reduction: Reduction,
) -> Result<()> {
    let (b, m, n, k) = match (left.shape(), right_t.shape(), dst.shape()) {
        ([m, k], [n, rk], [dm, dn]) if k == rk && m == dm && n == dn => (1, *m, *n, *k),
        ([b, m, k], [rb, n, rk], [db, dm, dn])
            if b == rb && b == db && k == rk && m == dm && n == dn =>
        {
            (*b, *m, *n, *k)
        }
        _ => {
            return Err(invalid(
                "expected [M,K], [N,K], [M,N] with matching optional batch",
            ))
        }
    };
    // Keep padded grid dimensions and tile coordinates within uint. The
    // shader promotes row and batch address calculations to ulong.
    if [b, m, n, k]
        .into_iter()
        .any(|d| d == 0 || d > i32::MAX as usize)
    {
        return Err(invalid("dimensions must be positive and fit i32"));
    }
    let [four, thirty_two] = KERNELS;
    let (name, multiple, tile_m, tile_n) = match reduction {
        Reduction::Four => (four, 4, 32, 32),
        Reduction::ThirtyTwo => (thirty_two, 8, 8, 16),
    };
    if k % multiple != 0 {
        return Err(MlxError::InvalidArgument(format!(
            "ordered_mm: K must be divisible by {multiple}"
        )));
    }
    let id = device.registry_id();
    if encoder.device_registry_id() != id {
        return Err(invalid("encoder device mismatch"));
    }
    let a = window(left, id)?;
    let b_t = window(right_t, id)?;
    let out = window(dst, id)?;
    if dst.is_file_backed() || !dst.is_cpu_writable() {
        return Err(invalid("read-only destination"));
    }
    if [a, b_t]
        .into_iter()
        .any(|(lo, hi)| lo < out.1 && out.0 < hi)
    {
        return Err(invalid("destination overlaps an input"));
    }

    let metal = device.metal_device();
    let pipeline = registry.get_pipeline(name, metal)?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < 128
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(MlxError::Unavailable {
            feature: name,
            reason: "requires SIMD32 and 128-thread groups within device memory limits",
        });
    }
    let params = [b as u32, m as u32, n as u32, (k / 4) as u32];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![a, b_t], vec![out]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(bytemuck::bytes_of(&params))),
            (1, KernelArg::Buffer(left)),
            (2, KernelArg::Buffer(right_t)),
            (3, KernelArg::Buffer(dst)),
        ],
        MTLSize::new(
            n.div_ceil(tile_n) as u64,
            m.div_ceil(tile_m) as u64,
            b as u64,
        ),
        MTLSize::new(16, 8, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
