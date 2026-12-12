//! DeepSeek-V4.1 ratio-two learned pooling, without overlap or APE.
//!
//! Projections/gates are FP32; pooled values round to BF16 before RMSNorm.
//! Output/cache are BF16, pre-RoPE and pre-fake-quantization. Ratio one is the
//! reference's separate BF16 projection/RMSNorm path, not learned pooling.
use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::kernel_registry::KernelRegistry;
use metal::MTLSize;

pub const DEEPSEEK41_COMPRESS_RATIO: usize = 2;
pub const DEEPSEEK41_COMPRESSOR_KERNEL: &str = "deepseek41_compressor_bf16";
pub static DEEPSEEK41_COMPRESSOR_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_compressor.metal");
const SERVED: &str = "deepseek41_served_pool";
pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(
        SERVED,
        include_str!("../shaders/deepseek41_served_pool.metal"),
    );
    registry.register_source(
        DEEPSEEK41_COMPRESSOR_KERNEL,
        DEEPSEEK41_COMPRESSOR_SHADER_SOURCE,
    );
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeepSeek41CompressorParams {
    pub batch: u32,
    pub seq_len: u32,
    pub start_pos: u32,
    pub ratio: u32,
    pub head_dim: u32,
    pub cache_len: u32,
    pub epsilon: f32,
    /// Zero emits only to output, for subsequent RoPE/fake quantization.
    pub write_cache: u32,
}
impl DeepSeek41CompressorParams {
    /// Number of completed pairs in this contiguous transaction.
    pub fn output_count(&self) -> usize {
        self.start_pos
            .checked_add(self.seq_len)
            .map_or(0, |end| (end / 2 - self.start_pos / 2) as usize)
    }
    /// A no-output transaction writes a zero placeholder row, not the cache.
    pub fn output_slots(&self) -> usize {
        self.output_count().max(1)
    }
}
fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_compressor: {message}"))
}
fn product(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .ok_or_else(|| invalid("shape/byte product overflow"))
    })
}
fn validate(buffer: &MlxBuffer, dtype: DType, shape: &[usize]) -> Result<(usize, usize)> {
    let bytes = product(&[product(shape)?, dtype.size_of()])?;
    if buffer.dtype() != dtype || buffer.shape() != shape || buffer.data_byte_len() != bytes {
        return Err(invalid(
            "buffer dtype, logical byte length or shape mismatch",
        ));
    }
    let offset =
        usize::try_from(buffer.byte_offset()).map_err(|_| invalid("buffer offset overflow"))?;
    if offset
        .checked_add(bytes)
        .map_or(true, |end| end > buffer.byte_len())
    {
        return Err(invalid("logical range exceeds physical buffer"));
    }
    let base = buffer.contents_ptr() as usize;
    let start = base
        .checked_add(offset)
        .ok_or_else(|| invalid("buffer address overflow"))?;
    if base == 0 || start % dtype.size_of() != 0 {
        return Err(invalid("null or unaligned buffer"));
    }
    Ok((
        start,
        start
            .checked_add(bytes)
            .ok_or_else(|| invalid("buffer end overflow"))?,
    ))
}
fn validate_params(p: &DeepSeek41CompressorParams) -> Result<()> {
    if p.batch == 0 || p.seq_len == 0 || p.ratio != 2 || !matches!(p.head_dim, 128 | 512) {
        return Err(invalid(
            "requires nonzero batch/seq_len, ratio=2 and head_dim=128 or 512",
        ));
    }
    let end = p
        .start_pos
        .checked_add(p.seq_len)
        .ok_or_else(|| invalid("position overflow"))?;
    if !p.epsilon.is_finite() || p.epsilon <= 0.0 || p.write_cache > 1 {
        return Err(invalid(
            "epsilon must be finite/positive and write_cache zero or one",
        ));
    }
    if p.write_cache != 0 && end / 2 > p.cache_len {
        return Err(invalid("compressed cache is too short"));
    }
    if product(&[p.batch as usize, p.output_slots()])? > u32::MAX as usize {
        return Err(invalid("dispatch grid exceeds Metal uint indexing"));
    }
    Ok(())
}
/// Encode prefill or a contiguous append, including appends starting on odd positions.
///
/// Inputs are `[batch, seq_len, head_dim]` FP32 and norm is `[head_dim]` FP32.
/// State is `[batch, 2, head_dim]` FP32; slot `position % 2` retains the latest
/// token of that parity. Position zero resets inactive state to zero/-infinity.
/// Output is `[batch, output_slots(), head_dim]` BF16; cache, when enabled, is
/// `[batch, cache_len, head_dim]` BF16. Disabled cache is not accessed/validated.
/// Caller supplies state from the immediately preceding contiguous transaction
/// and known nonaliasing backing provenance (distinct mappings cannot be detected).
/// Writable ranges must be disjoint from every other argument.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_compressor(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    kv: &MlxBuffer,
    score: &MlxBuffer,
    norm: &MlxBuffer,
    kv_state: &MlxBuffer,
    score_state: &MlxBuffer,
    output: &MlxBuffer,
    cache: &MlxBuffer,
    params: &DeepSeek41CompressorParams,
) -> Result<()> {
    encode(
        encoder,
        registry,
        device,
        kv,
        score,
        norm,
        kv_state,
        score_state,
        output,
        cache,
        params,
        false,
    )
}

/// Served variant of [`dispatch_deepseek41_compressor`]. Requires 512 columns.
/// Round the normalized value to BF16 before multiplying the learned scale.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_pool(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    kv: &MlxBuffer,
    score: &MlxBuffer,
    norm: &MlxBuffer,
    kv_state: &MlxBuffer,
    score_state: &MlxBuffer,
    output: &MlxBuffer,
    cache: &MlxBuffer,
    params: &DeepSeek41CompressorParams,
) -> Result<()> {
    encode(
        encoder,
        registry,
        device,
        kv,
        score,
        norm,
        kv_state,
        score_state,
        output,
        cache,
        params,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    kv: &MlxBuffer,
    score: &MlxBuffer,
    norm: &MlxBuffer,
    kv_state: &MlxBuffer,
    score_state: &MlxBuffer,
    output: &MlxBuffer,
    cache: &MlxBuffer,
    params: &DeepSeek41CompressorParams,
    served: bool,
) -> Result<()> {
    if served && params.head_dim != 512 {
        return Err(invalid("served pooling needs 512 columns"));
    }
    validate_params(params)?;
    let b = params.batch as usize;
    let s = params.seq_len as usize;
    let d = params.head_dim as usize;
    let cache_enabled = params.write_cache != 0;
    let ranges = [
        validate(kv, DType::F32, &[b, s, d])?,
        validate(score, DType::F32, &[b, s, d])?,
        validate(norm, DType::F32, &[d])?,
        validate(kv_state, DType::F32, &[b, 2, d])?,
        validate(score_state, DType::F32, &[b, 2, d])?,
        validate(output, DType::BF16, &[b, params.output_slots(), d])?,
        if cache_enabled {
            validate(cache, DType::BF16, &[b, params.cache_len as usize, d])?
        } else {
            (0, 0)
        },
    ];
    let range_count = if cache_enabled { 7 } else { 6 };
    for buffer in [
        Some(kv_state),
        Some(score_state),
        Some(output),
        if cache_enabled { Some(cache) } else { None },
    ]
    .into_iter()
    .flatten()
    {
        if buffer.is_file_backed() || !buffer.is_cpu_writable() {
            return Err(invalid(
                "writable arguments require writable non-file-backed storage",
            ));
        }
    }
    for a in 3..range_count {
        for c in 0..a {
            if ranges[a].0 < ranges[c].1 && ranges[c].0 < ranges[a].1 {
                return Err(invalid("writable range aliases another argument"));
            }
        }
    }
    let (name, threads) = if served {
        (SERVED, 128)
    } else {
        (DEEPSEEK41_COMPRESSOR_KERNEL, 256)
    };
    let pipeline = registry.get_pipeline(name, device.metal_device())?;
    if (served && pipeline.thread_execution_width() != 32)
        || pipeline.max_total_threads_per_threadgroup() < threads
        || pipeline.static_threadgroup_memory_length()
            > device.metal_device().max_threadgroup_memory_length()
    {
        return Err(invalid("pipeline exceeds device threadgroup limits"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        let mut reads = ranges[..5].to_vec();
        if params.start_pos == 0 {
            reads.truncate(3);
        }
        encoder.set_pending_buffer_ranges(reads, ranges[3..range_count].to_vec());
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(params))),
            (1, KernelArg::Buffer(kv)),
            (2, KernelArg::Buffer(score)),
            (3, KernelArg::Buffer(norm)),
            (4, KernelArg::Buffer(kv_state)),
            (5, KernelArg::Buffer(score_state)),
            (6, KernelArg::Buffer(output)),
            (7, KernelArg::Buffer(cache)),
        ],
        MTLSize::new((b * params.output_slots()) as u64, 1, 1),
        MTLSize::new(threads, 1, 1),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn params() -> DeepSeek41CompressorParams {
        DeepSeek41CompressorParams {
            batch: 1,
            seq_len: 1,
            start_pos: 0,
            ratio: 2,
            head_dim: 512,
            cache_len: 8,
            epsilon: 1e-20,
            write_cache: 1,
        }
    }
    #[test]
    fn pair_counts_cover_odd_boundaries_and_overflow() {
        for start in 0..9 {
            for seq in 1..9 {
                let p = DeepSeek41CompressorParams {
                    start_pos: start,
                    seq_len: seq,
                    ..params()
                };
                let count = (start..start + seq)
                    .filter(|position| (position + 1) % 2 == 0)
                    .count();
                assert_eq!(p.output_count(), count);
                assert_eq!(p.output_slots(), count.max(1));
                assert!(validate_params(&p).is_ok());
            }
        }
        let p = DeepSeek41CompressorParams {
            start_pos: u32::MAX,
            ..params()
        };
        assert!(validate_params(&p).is_err());
    }
    #[test]
    fn unsupported_geometry_and_cache_extents_reject() {
        for ratio in [0, 1, 4, 128] {
            assert!(validate_params(&DeepSeek41CompressorParams { ratio, ..params() }).is_err());
        }
        for head_dim in [0, 64, 256, 1024] {
            assert!(validate_params(&DeepSeek41CompressorParams {
                head_dim,
                ..params()
            })
            .is_err());
        }
        for epsilon in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(validate_params(&DeepSeek41CompressorParams {
                epsilon,
                ..params()
            })
            .is_err());
        }
        assert!(validate_params(&DeepSeek41CompressorParams {
            seq_len: 2,
            cache_len: 0,
            ..params()
        })
        .is_err());
        assert!(validate_params(&DeepSeek41CompressorParams {
            seq_len: 2,
            cache_len: 0,
            write_cache: 0,
            ..params()
        })
        .is_ok());
        assert!(product(&[usize::MAX, 2]).is_err());
    }
}
