//! Q5_K matrices times 1 to 8 F32 rows, on the weights as the file stores
//! them. A row's bits depend on K only, so one row computed alone equals the
//! same row computed with others: drafts can be checked several at a time.

use crate::encoder::{as_bytes, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MTLSize, MlxBuffer, MlxDevice};

const SOURCE: &str = include_str!("../shaders/q5_k_rows.metal");
const BLOCK_VALUES: usize = 256;
const BLOCK_BYTES: usize = 176;
/// Most rows of one call.
pub const Q5_K_ROWS_MAX: usize = 8;

/// By rows per threadgroup, for short and for longer K.
const KERNELS: [[&str; 5]; 2] = [
    [
        "kernel_mul_mv_q5_K_rows1_g4",
        "kernel_mul_mv_q5_K_rows2_g4",
        "kernel_mul_mv_q5_K_rows3_g4",
        "kernel_mul_mv_q5_K_rows4_g4",
        "kernel_mul_mv_q5_K_rows5_g4",
    ],
    [
        "kernel_mul_mv_q5_K_rows1_g1",
        "kernel_mul_mv_q5_K_rows2_g1",
        "kernel_mul_mv_q5_K_rows3_g1",
        "kernel_mul_mv_q5_K_rows4_g1",
        "kernel_mul_mv_q5_K_rows5_g1",
    ],
];

pub fn register(registry: &mut KernelRegistry) {
    for name in KERNELS.iter().flatten() {
        registry.register_source(*name, SOURCE);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Args {
    k: i32,
    n: i32,
    m: i32,
    groups: i32,
    x_row: i32,
    x_group: i32,
    o_row: i32,
    o_group: i32,
    round: i32,
}

/// Kernel, weight rows per threadgroup and input rows per threadgroup. Fewer
/// than eight blocks a row would leave lanes of a simdgroup idle.
pub(crate) fn plan(k: usize, m: usize) -> Option<(&'static str, usize, usize)> {
    let r = match m {
        1..=5 => m,
        6 => 3,
        7 | 8 => 4,
        _ => return None,
    };
    let long = k / BLOCK_VALUES >= 8;
    let per_group = if long { 1 } else { 4 };
    Some((KERNELS[usize::from(long)][r - 1], 2 * per_group, r))
}

/// `groups` matrices `[n, k]`, one behind the other in `weight`, each times its
/// own `k` values of every input row: `[m, groups * k]` to `[m, groups * n]`.
/// `round_bf16` gives the results the values a BF16 output would hold.
/// Order prior writes of the input before calling.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_q5_k_rows(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    [m, groups, n, k]: [usize; 4],
    round_bf16: bool,
) -> Result<()> {
    let error = |what: &str| MlxError::InvalidArgument(format!("q5_k_rows: {what}"));
    if input.dtype() != DType::F32 || output.dtype() != DType::F32 || weight.dtype() != DType::U8 {
        return Err(error("needs Q5_K blocks, F32 input and F32 output"));
    }
    if n == 0 || groups == 0 || k == 0 || k % BLOCK_VALUES != 0 {
        return Err(error("rows must hold whole blocks"));
    }
    let (name, align, r) = plan(k, m).ok_or_else(|| error("takes 1 to 8 rows"))?;
    let bytes = |a: usize, b: usize, c: usize| {
        a.checked_mul(b)
            .and_then(|v| v.checked_mul(c))
            .filter(|&v| v <= i32::MAX as usize)
            .ok_or_else(|| error("size overflow"))
    };
    if weight.data_byte_len() / BLOCK_BYTES < bytes(groups, n, k / BLOCK_VALUES)?
        || input.data_byte_len() / 4 < bytes(m, groups, k)?
        || output.data_byte_len() / 4 < bytes(m, groups, n)?
    {
        return Err(error("a buffer is too small"));
    }
    let range = |buf: &MlxBuffer, align: usize| {
        let start = (buf.contents_ptr() as usize).checked_add(buf.byte_offset() as usize);
        start
            .filter(|start| buf.contents_ptr() as usize != 0 && start % align == 0)
            .and_then(|start| Some((start, start.checked_add(buf.data_byte_len())?)))
            .ok_or_else(|| error("a buffer is not aligned to its values"))
    };
    let written = range(output, 4)?;
    for read in [range(weight, 2)?, range(input, 4)?] {
        if read.0 < written.1 && written.0 < read.1 {
            return Err(error("the output overlaps an input"));
        }
    }
    if output.is_file_backed() || !output.is_cpu_writable() {
        return Err(error("the output is read-only"));
    }
    let args = Args {
        k: k as i32,
        n: n as i32,
        m: m as i32,
        groups: groups as i32,
        x_row: (groups * k) as i32,
        x_group: k as i32,
        o_row: (groups * n) as i32,
        o_group: n as i32,
        round: i32::from(round_bf16),
    };
    let pipeline = registry.get_pipeline(name, device.metal_device())?.clone();
    encoder.dispatch_tracked_threadgroups_with_args(
        &pipeline,
        &[
            (0, KernelArg::Buffer(weight)),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Bytes(as_bytes(&args))),
        ],
        &[weight, input],
        &[output],
        MTLSize::new(
            n.div_ceil(align) as u64,
            m.div_ceil(r) as u64,
            groups as u64,
        ),
        MTLSize::new(32, 2, 1),
    );
    Ok(())
}
