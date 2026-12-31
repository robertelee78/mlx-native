//! Served V4.1 grouped output A, downstream of fused target decode.

use metal::MTLSize;

use super::deepseek41::validate;
use super::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const VECTOR: &str = "deepseek41_served_projection_vector";
const MX_VECTOR: &str = "deepseek41_served_projection_mx_vector";
const MX_VERIFY: &str = "deepseek41_served_projection_mx_verify";
const MX_MID: &str = "deepseek41_served_projection_mx_mid";
const MX_MID_JOINT: &str = "deepseek41_served_projection_mx_mid_joint";
pub const DEEPSEEK41_SERVED_PROJECTION_KERNELS: [&str; 1] = [VECTOR];
pub static DEEPSEEK41_SERVED_PROJECTION_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_projection.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_SERVED_PROJECTION_KERNELS
        .into_iter()
        .chain([MX_VECTOR, MX_VERIFY, MX_MID, MX_MID_JOINT])
    {
        registry.register_source(name, DEEPSEEK41_SERVED_PROJECTION_SHADER_SOURCE);
    }
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_served_projection: {message}"))
}

/// Project already inverse-rotated F32 `[R,64*512]` heads from fused decode.
/// Keep F32 operands and the same dot reduction at every verify width.
/// `weight` is the resident decoded BF16 `[G*rank,K]` or `[G,rank,K]`, where
/// `K = (64/G)*512`. Each head gets its own F32 dot; sum in head order and
/// round once to BF16, widened into F32 `output` `[R,G*rank]`.
///
/// Supply disjoint contiguous views, including across separate mappings.
/// Order prior writes before calling. Includes the output barrier.
pub fn dispatch_deepseek41_served_projection(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    project(encoder, registry, device, input, weight, output, false)
}

pub(super) fn project(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    packed: bool,
) -> Result<()> {
    const HEADS: usize = 64;
    const DIM: usize = 512;
    let rows = input.shape().first().copied().unwrap_or(0);
    let joint = packed
        && (7..=DEEPSEEK41_SERVED_JOINT_ROWS).contains(&rows)
        && output.dtype() == DType::BF16
        && crate::tuned_m5(&device.name());
    if !joint && !(1..=6).contains(&rows) {
        return Err(error("expected 1..=6 rows, or 12 for packed weights"));
    }
    let k = if packed {
        4096
    } else {
        weight.shape().last().copied().unwrap_or(0)
    };
    if k == 0 || k % DIM != 0 || (HEADS * DIM) % k != 0 {
        return Err(error("weight width must partition 64 whole heads"));
    }
    let groups = HEADS * DIM / k;
    let rank = match *weight.shape() {
        [n, _] if n % groups == 0 => n / groups,
        [g, rank, _] if g == groups => rank,
        _ => return Err(error("expected [G*rank,K] or [G,rank,K] weight")),
    };
    // Keep the served wo_a plan's tile and extent limits, even though the
    // local ordered reduction needs neither device counters nor scratch.
    let tile = if rows <= 3 { 64 } else { 128 };
    let columns = 8;
    if rank == 0 || rank % tile != 0 || rank / tile > 1024 / groups {
        return Err(error("rank does not fit served projection tiles"));
    }
    let width = groups * rank;
    let x = validate(input, DType::F32, &[rows, HEADS * DIM], false)?;
    let w = if packed {
        validate(weight, DType::U8, &[8192, 4096 / 32 * 33], false)?
    } else {
        validate(weight, DType::BF16, weight.shape(), false)?
    };
    let verify = packed && rows >= 2 && crate::tuned_m5(&device.name());
    let narrow = verify && (joint || matches!(rows, 2 | 4..=6)) && output.dtype() == DType::BF16;
    let dtype = if narrow { DType::BF16 } else { DType::F32 };
    let out = validate(output, dtype, &[rows, width], true)?;
    for ((a, b), (c, d)) in [(x, w), (x, out), (w, out)] {
        if a < d && c < b {
            return Err(error("matrix ranges overlap"));
        }
    }

    let metal = device.metal_device();
    let kernel = if joint {
        MX_MID_JOINT
    } else if narrow {
        MX_MID
    } else if verify {
        MX_VERIFY
    } else if packed {
        MX_VECTOR
    } else {
        VECTOR
    };
    let pipeline = registry.get_pipeline(kernel, metal)?;
    let threads = (k / DIM).min(8) as u64 * 32;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
        || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
    {
        return Err(error("unsupported threadgroup geometry"));
    }
    let params = [rows as u32, rank as u32, width as u32, (k / DIM) as u32];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![x, w], vec![out]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new((rank / columns * (1 + usize::from(joint))) as u64, groups as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
