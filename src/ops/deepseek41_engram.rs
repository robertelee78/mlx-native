//! Four-lane Engram injection at the BF16 residual boundary (DeepSeek-V4.1
//! 08c8657f02291e11b6f6b63e0e16014f8e748518, inference/model.py:328–365,1250–1270).

use metal::MTLSize;

use crate::encoder::{as_bytes, CapturedOpKind, KernelArg};
use crate::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result};

pub const DEEPSEEK41_ENGRAM_GATE_KERNEL: &str = "deepseek41_engram_gate_bf16";
pub static DEEPSEEK41_ENGRAM_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_engram.metal");

const SERVED: &str = "deepseek41_engram_served";

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(
        DEEPSEEK41_ENGRAM_GATE_KERNEL,
        DEEPSEEK41_ENGRAM_SHADER_SOURCE,
    );
    registry.register_source(SERVED, DEEPSEEK41_ENGRAM_SHADER_SOURCE);
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GateParams {
    rows: u32,
    width: u32,
    stripes: u32,
    masked: u32,
    norm_eps: f32,
    dot_scale: f32,
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_engram: {message}"))
}

fn range(buf: &MlxBuffer, dtype: DType, shape: &[usize]) -> Result<(usize, usize)> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_of(), |n, &d| n.checked_mul(d))
        .ok_or_else(|| invalid("buffer extent overflow"))?;
    let offset = buf.byte_offset() as usize;
    let base = buf.contents_ptr() as usize;
    if buf.dtype() != dtype
        || buf.shape() != shape
        || buf.data_byte_len() < bytes
        || base == 0
        || offset % dtype.size_of() != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buf.byte_len())
    {
        return Err(invalid("buffer dtype, shape, alignment or extent mismatch"));
    }
    let start = base
        .checked_add(offset)
        .filter(|start| start % dtype.size_of() == 0)
        .ok_or_else(|| invalid("invalid buffer origin"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| invalid("buffer address overflow"))?;
    Ok((start, end))
}

/// Encode one Engram gate/add, without allocating scratch, submitting or waiting.
///
/// * `stream` and `output`: contiguous BF16 `[B, L, 4, D]`, `1 <= D <= 5120`.
/// * `projected_kv`: contiguous BF16 `[B, L, 5*D]`, four lane keys followed
///   by one shared value. The caller supplies the already-rounded projection.
/// * `gate_weight`: contiguous F32 `[4, D]`, the converter's elementwise
///   `float(q_weight) * float(k_weight)` product, not BF16-rounded.
/// * `token_mask`: optional U8 `[B, L]`; zero copies all four lanes bitwise,
///   nonzero enables injection. `None` enables every token.
///
/// Each lane uses its own unweighted stream/key mean squares plus `norm_eps`.
/// Products, reductions, normalization, signed sqrt (magnitude floor 1e-6),
/// sigmoid, value multiplication and addition are F32. Only the completed
/// residual sum rounds to BF16 (nearest, ties to even). Supply finite inputs
/// and writable output disjoint from all input storage, including external
/// aliases not detectable by virtual address.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_engram_gate_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    stream: &MlxBuffer,
    projected_kv: &MlxBuffer,
    gate_weight: &MlxBuffer,
    token_mask: Option<&MlxBuffer>,
    output: &MlxBuffer,
    norm_eps: f32,
) -> Result<()> {
    encode(
        encoder,
        registry,
        device,
        stream,
        projected_kv,
        gate_weight,
        token_mask,
        output,
        norm_eps,
        false,
    )
}

/// Served variant of [`dispatch_deepseek41_engram_gate_bf16`]. Uses four adjacent columns per thread, SIMD
/// reductions and the stable signed sigmoid for widths 1024 and 5120.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_engram_served(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    stream: &MlxBuffer,
    projected_kv: &MlxBuffer,
    gate_weight: &MlxBuffer,
    token_mask: Option<&MlxBuffer>,
    output: &MlxBuffer,
    norm_eps: f32,
) -> Result<()> {
    encode(
        encoder,
        registry,
        device,
        stream,
        projected_kv,
        gate_weight,
        token_mask,
        output,
        norm_eps,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    stream: &MlxBuffer,
    projected_kv: &MlxBuffer,
    gate_weight: &MlxBuffer,
    token_mask: Option<&MlxBuffer>,
    output: &MlxBuffer,
    norm_eps: f32,
    served: bool,
) -> Result<()> {
    let &[batch, length, 4, width] = stream.shape() else {
        return Err(invalid("expected [batch, length, 4, width] stream"));
    };
    let rows = batch
        .checked_mul(length)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n != 0)
        .ok_or_else(|| invalid("invalid batch * length"))?;
    if !(1..=5120).contains(&width) || !norm_eps.is_finite() || norm_eps <= 0.0 {
        return Err(invalid("invalid hidden width or normalization epsilon"));
    }
    if output.is_file_backed() || !output.is_cpu_writable() {
        return Err(invalid("output requires writable, non-file-backed storage"));
    }
    let out = range(output, DType::BF16, stream.shape())?;
    let input = |buf: &MlxBuffer, dtype, shape: &[usize]| {
        let span = range(buf, dtype, shape)?;
        if span.0 < out.1 && out.0 < span.1 {
            return Err(invalid("output overlaps an input"));
        }
        Ok(span)
    };
    let h = input(stream, DType::BF16, stream.shape())?;
    let kv = input(projected_kv, DType::BF16, &[batch, length, 5 * width])?;
    let weight = input(gate_weight, DType::F32, &[4, width])?;
    let mask = token_mask
        .map(|buf| input(buf, DType::U8, &[batch, length]))
        .transpose()?;
    let params = GateParams {
        rows,
        width: width as u32,
        stripes: width.div_ceil(512) as u32,
        masked: u32::from(mask.is_some()),
        norm_eps,
        dot_scale: if served {
            (width as f32).sqrt().recip()
        } else {
            (width as f64).sqrt().recip() as f32
        },
    };
    let (kernel, threads) = if served {
        (
            SERVED,
            match width {
                1024 => 128,
                5120 => 1024,
                _ => return Err(invalid("unsupported served width")),
            },
        )
    } else {
        (
            DEEPSEEK41_ENGRAM_GATE_KERNEL,
            u64::from(params.stripes) * 32,
        )
    };
    let pipeline = registry.get_pipeline(kernel, device.metal_device())?;
    if served
        && (pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < threads)
    {
        return Err(invalid("unsupported served SIMD geometry"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        let mut reads = Vec::with_capacity(3 + usize::from(mask.is_some()));
        reads.extend([h, kv, weight]);
        reads.extend(mask);
        encoder.set_pending_buffer_ranges(reads, vec![out]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(stream)),
            (2, KernelArg::Buffer(projected_kv)),
            (3, KernelArg::Buffer(gate_weight)),
            // Keep the Metal binding populated even for the mask-free path.
            (4, KernelArg::Buffer(token_mask.unwrap_or(stream))),
            (5, KernelArg::Buffer(output)),
        ],
        MTLSize::new(u64::from(rows), 4, 1),
        MTLSize::new(threads, 1, 1),
    );
    Ok(())
}
