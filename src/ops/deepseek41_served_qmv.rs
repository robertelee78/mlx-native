//! Short-row projections over losslessly expanded MXFP8/32 weights.

use metal::MTLSize;

use super::deepseek41::validate;
use super::deepseek41_served_linear::DeepSeek41DraftWeights;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const SINGLE_BF16: &str = "deepseek41_served_qmv_single_bf16";
const SINGLE_F32: &str = "deepseek41_served_qmv_single_f32";
const WIDE_BF16: &str = "deepseek41_served_qmv_wide_bf16";
const WIDE_F32: &str = "deepseek41_served_qmv_wide_f32";
const DRAFT_FIVE: &str = "deepseek41_served_qmv_draft_five";
const KV_BF16: [&str; 5] = [
    "deepseek41_served_qmv_kv_two",
    "deepseek41_served_qmv_kv_three",
    "deepseek41_served_qmv_kv_four",
    "deepseek41_served_qmv_kv_five",
    "deepseek41_served_qmv_kv_six",
];
const THREADS: u64 = 64;

pub const DEEPSEEK41_SERVED_QMV_KERNELS: [&str; 4] = [SINGLE_BF16, SINGLE_F32, WIDE_BF16, WIDE_F32];
pub static DEEPSEEK41_SERVED_QMV_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_qmv.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_SERVED_QMV_KERNELS
        .into_iter()
        .chain(KV_BF16)
        .chain([DRAFT_FIVE])
    {
        registry.register_source(name, DEEPSEEK41_SERVED_QMV_SHADER_SOURCE);
    }
}

/// Multiply prepared BF16-rounded F32 `input [M,K]` by decoded MXFP8/32
/// `weight [N,K]` in BF16 or F32 storage. Round the F32 dot once to BF16
/// and widen into F32 `output [M,N]`. No activation quantization or bias.
///
/// Q-A/B, O-B, separate shared projections and span-local index queries
/// (1280 → 4096) accept 1..=5 rows. Draft FC and Engram KV accept 1..=6;
/// these and draft KV use identical arithmetic at every verification width.
/// Unfused grouped heads use input [M,32768],
/// weight [8192,4096] or [8,1024,4096] and output [M,8192]; each group
/// of 1024 output columns reads its own 4096-channel input slice.
/// Grouped products use 1..=17 rows. The separate single-group KV
/// projection uses the vector reduction through eleven rows on Ultra:
/// its 512 columns are too narrow for the striped matrix kernel. This
/// is not the fused target attention reduction.
/// Supply contiguous disjoint views and order input writes before dispatch.
/// Includes the output barrier.
pub fn dispatch_deepseek41_served_qmv(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(encoder, registry, device, input, weight, output, false)
}

impl DeepSeek41DraftWeights {
    /// Five-row DSpark Q-A/B, grouped O-A, O-B or shared FFN with the decoded wide QMV
    /// fold. F32 in, BF16-rounded F32 out. Includes the output barrier.
    pub fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        input: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        dispatch(
            encoder,
            registry,
            device,
            input,
            self.packed(),
            output,
            true,
        )
    }
}

fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    draft: bool,
) -> Result<()> {
    let error =
        |message: &str| MlxError::InvalidArgument(format!("deepseek41_served_qmv: {message}"));
    let &[m, width] = input.shape() else {
        return Err(error("expected input matrix"));
    };
    let (k, n) = match (draft, m, width, weight.shape()) {
        (true, 5, k, [n, bytes])
            if DeepSeek41DraftWeights::ungrouped_wide(*n, k) && *bytes == k / 32 * 33 =>
        {
            (k, *n)
        }
        (true, 5, 32768, [8192, bytes]) if *bytes == 4096 / 32 * 33 => (4096, 8192),
        (false, 1..=17, 32768, [8192, 4096] | [8, 1024, 4096]) if weight.dtype() == DType::BF16 => {
            (4096, 8192)
        }
        (false, _, _, [n, k]) if *k == width && width != 4096 => (width, *n),
        _ => return Err(error("invalid weight geometry")),
    };
    if !matches!(
        (k, n),
        (15360 | 8192 | 2304, 5120)
            | (5120, 512 | 1280 | 2304)
            | (1280, 4096 | 32768)
            | (6144, 25600)
            | (4096, 8192)
    ) {
        return Err(error("unsupported projection geometry"));
    }
    let max_rows = match n {
        512 => 11,
        25600 => 6,
        5120 if k == 15360 => 6,
        _ => 5,
    };
    if width == k && !(1..=max_rows).contains(&m) {
        return Err(error("row count outside short projection range"));
    }
    let single =
        m == 1 || (m <= 6 && matches!((k, n), (6144, 25600) | (15360, 5120) | (5120, 512)));
    let name = match (single, weight.dtype()) {
        (false, DType::U8) if draft => DRAFT_FIVE,
        // Draft FC and the three KV windows share the same per-row fold.
        // Use the fixed row count without packing another weight bank.
        (true, DType::BF16)
            if matches!((k, n), (5120, 512) | (15360, 5120))
                && (2..=6).contains(&m)
                && device.name() == "Apple M5 Ultra" =>
        {
            KV_BF16[m - 2]
        }
        (true, DType::BF16) => SINGLE_BF16,
        (true, DType::F32) => SINGLE_F32,
        (_, DType::BF16) => WIDE_BF16,
        (_, DType::F32) => WIDE_F32,
        _ => return Err(error("expected decoded BF16 or F32 weight")),
    };
    let x = validate(input, DType::F32, &[m, width], false)?;
    let w = validate(weight, weight.dtype(), weight.shape(), false)?;
    let dst = validate(output, DType::F32, &[m, n], true)?;
    for ((a, b), (c, d)) in [(x, w), (x, dst), (w, dst)] {
        if a < d && c < b {
            return Err(error("matrix ranges overlap"));
        }
    }
    let pipeline = registry.get_pipeline(name, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < THREADS
    {
        return Err(error("unsupported SIMD or threadgroup size"));
    }
    let columns = if single { 8 } else { 4 };
    let tiles = if single { 1 } else { m.div_ceil(5) };
    let dims = [
        m.div_ceil(tiles) as u32,
        n as u32,
        (k / 4) as u32,
        (width / 4) as u32,
        m as u32,
    ];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![x, w], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new((n / columns) as u64, tiles as u64, 1),
        MTLSize::new(THREADS, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
