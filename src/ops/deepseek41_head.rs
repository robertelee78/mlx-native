//! Shared affine U8 vocabulary head. Preparation and projection both write
//! caller-owned buffers; no unpacked weight matrix or device scratch is needed.

use metal::{ComputePipelineState, MTLSize};

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg, MemRange};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const QUANTIZE: &str = "deepseek41_head_quantize";
const FAST: &str = "deepseek41_head_fast";
const WIDE: [&str; 4] = [
    "deepseek41_head_wide2",
    "deepseek41_head_wide3",
    "deepseek41_head_wide4",
    "deepseek41_head_wide5",
];
const STRIPED: &str = "deepseek41_head_striped";
const GROUPED: &str = "deepseek41_head_grouped";

pub const DEEPSEEK41_HEAD_KERNELS: [&str; 8] = [
    QUANTIZE, FAST, WIDE[0], WIDE[1], WIDE[2], WIDE[3], STRIPED, GROUPED,
];
pub static DEEPSEEK41_HEAD_SHADER_SOURCE: &str = include_str!("../shaders/deepseek41_head.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_HEAD_KERNELS {
        registry.register_source(name, DEEPSEEK41_HEAD_SHADER_SOURCE);
    }
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_head: {message}"))
}

fn pipeline<'a>(
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    name: &str,
    threads: u64,
) -> Result<&'a ComputePipelineState> {
    let metal = device.metal_device();
    let pipeline = registry.get_pipeline(name, metal)?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(error("unsupported threadgroup geometry"));
    }
    Ok(pipeline)
}

fn packed(
    n: usize,
    k: usize,
    codes: &MlxBuffer,
    scales: &MlxBuffer,
    biases: &MlxBuffer,
    invalid: &MlxBuffer,
    writable: bool,
) -> Result<[MemRange; 4]> {
    if n == 0 || k == 0 || k % 64 != 0 || n.max(k) > u32::MAX as usize {
        return Err(error(
            "expected positive u32 dimensions and K divisible by 64",
        ));
    }
    let shape = [n, k / 64];
    Ok([
        validate(codes, DType::U32, &[n, k / 4], writable)?,
        validate(scales, DType::BF16, &shape, writable)?,
        validate(biases, DType::BF16, &shape, writable)?,
        validate(invalid, DType::U32, &[1], true)?,
    ])
}

fn disjoint(reads: &[MemRange], writes: &[MemRange]) -> Result<()> {
    for (i, &(start, end)) in writes.iter().enumerate() {
        if reads
            .iter()
            .chain(&writes[..i])
            .any(|&(a, b)| start < b && a < end)
        {
            return Err(error("writable buffer aliases another argument"));
        }
    }
    Ok(())
}

/// Encode conversion of BF16 `[N,K]` weights to group-64 affine U8. Each
/// U32 `[N,K/4]` word holds four codes in increasing K from its low byte.
/// Both scales and biases are BF16 `[N,K/64]`. Codes use the F32 metadata
/// before narrowing. Invalid groups are zeroed and atomically OR bit zero
/// into `invalid` (U32 `[1]`); neither dispatch clears previous faults.
///
/// Supply contiguous matrices, positive N and K, and K divisible by 64.
/// Order prior writes and keep writable ranges disjoint from every other
/// argument, including across distinct mappings. Includes the output barrier.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_head_quantize(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    weights: &MlxBuffer,
    codes: &MlxBuffer,
    scales: &MlxBuffer,
    biases: &MlxBuffer,
    invalid: &MlxBuffer,
) -> Result<()> {
    let &[n, k] = weights.shape() else {
        return Err(error("expected rank-two weights"));
    };
    let writes = packed(n, k, codes, scales, biases, invalid, true)?;
    let source = validate(weights, DType::BF16, &[n, k], false)?;
    disjoint(&[source], &writes)?;
    let pipe = pipeline(registry, device, QUANTIZE, 128)?;
    let dims = [n as u32, k as u32];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![source, writes[3]], writes.to_vec());
    }
    encoder.encode_threadgroups_with_args(
        pipe,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(weights)),
            (2, KernelArg::Buffer(codes)),
            (3, KernelArg::Buffer(scales)),
            (4, KernelArg::Buffer(biases)),
            (5, KernelArg::Buffer(invalid)),
        ],
        MTLSize::new((k as u64).div_ceil(256), n as u64, 1),
        MTLSize::new(128, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

// A full vocabulary already fills the grid. Smaller aligned heads use up
// to four contiguous partitions with >=256 inputs each, targeting at most
// 256 groups of 64 output columns on the reference Ultra.
fn grouped_partitions(n: usize, k: usize) -> u32 {
    if n % 64 == 0 {
        for parts in [4, 2] {
            if (n / 64) * parts <= 256 && k % (64 * parts) == 0 && k / parts >= 256 {
                return parts as u32;
            }
        }
    }
    1
}

/// Project F32 `[M,K]` through the packed head produced by
/// [`dispatch_deepseek41_head_quantize`]. Input and completed logits are
/// rounded to BF16; output is widened F32 `[M,N]`. No activation quantizer.
/// One row uses a factored affine dot; 2–5 reuse F32 reconstructed weights;
/// 6–16 use striped tensor reductions; 17–24 use contiguous tensor reductions.
/// Nonfinite logits are zeroed and set bit zero in the sticky `invalid` flag.
/// Layout, disjointness and synchronization requirements match preparation.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_head(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    codes: &MlxBuffer,
    scales: &MlxBuffer,
    biases: &MlxBuffer,
    invalid: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    let (&[m, k], &[n, _]) = (input.shape(), codes.shape()) else {
        return Err(error("expected rank-two input and codes"));
    };
    if !(1..=24).contains(&m) {
        return Err(error("expected 1 through 24 rows"));
    }
    let [q, s, b, flag] = packed(n, k, codes, scales, biases, invalid, false)?;
    let x = validate(input, DType::F32, &[m, k], false)?;
    let dst = validate(output, DType::F32, &[m, n], true)?;
    disjoint(&[x, q, s, b], &[dst, flag])?;
    let (name, columns, groups) = match m {
        1 => (FAST, 8, 2),
        2..=5 => (WIDE[m - 2], 8, 2),
        6..=16 => (STRIPED, 32, 8),
        _ => (GROUPED, 32, grouped_partitions(n, k)),
    };
    let threads = u64::from(groups) * 32;
    let pipe = pipeline(registry, device, name, threads)?;
    let dims = [m as u32, n as u32, k as u32, groups];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![x, q, s, b, flag], vec![dst, flag]);
    }
    encoder.encode_threadgroups_with_args(
        pipe,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(codes)),
            (3, KernelArg::Buffer(scales)),
            (4, KernelArg::Buffer(biases)),
            (5, KernelArg::Buffer(invalid)),
            (6, KernelArg::Buffer(output)),
        ],
        MTLSize::new((n as u64).div_ceil(columns), (m as u64).div_ceil(16), 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
