//! Short-row attention projections over losslessly expanded MXFP8 weights.

use metal::MTLSize;

use super::deepseek41::validate;
use super::deepseek41_served_hc::ServedHcExpand;
use super::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS as JOINT_ROWS;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

pub mod query;

const CONTROL: &str = "deepseek41_served_linear_control";
const WIDE_CONTROL: &str = "deepseek41_served_linear_wide_control";
const POOL: &str = "deepseek41_served_linear_pool";
const INPUT: &str = "deepseek41_served_linear_input";
const QUERY: &str = "deepseek41_served_linear_query";
const OUTPUT: &str = "deepseek41_served_linear_output";
const QUERY_BF16: &str = "deepseek41_served_linear_query_bf16";
const OUTPUT_BF16: &str = "deepseek41_served_linear_output_bf16";
const PACK: &str = "deepseek41_served_linear_pack";
const QUERY_MX: &str = "deepseek41_served_linear_query_mx";
const OUTPUT_MX: &str = "deepseek41_served_linear_output_mx";
const PACK_GROUPED: &str = "deepseek41_served_linear_pack_grouped";
const INPUT_MX: &str = "deepseek41_served_linear_input_mx";
const INPUT_ONE: &str = "deepseek41_served_linear_input_mx_one";
const QUERY_ONE: &str = "deepseek41_served_linear_query_mx_one";
const OUTPUT_ONE: &str = "deepseek41_served_linear_output_mx_one";
const INPUT_VERIFY: [&str; 5] = [
    "deepseek41_served_linear_input_mx_two",
    "deepseek41_served_linear_input_mx_three",
    "deepseek41_served_linear_input_mx_four",
    "deepseek41_served_linear_input_mx_five",
    "deepseek41_served_linear_input_mx_six",
];
const QUERY_VERIFY: [&str; 5] = [
    "deepseek41_served_linear_query_mx_two",
    "deepseek41_served_linear_query_mx_three",
    "deepseek41_served_linear_query_mx_four",
    "deepseek41_served_linear_query_mx_five",
    "deepseek41_served_linear_query_mx_six",
];
const OUTPUT_VERIFY: [&str; 5] = [
    "deepseek41_served_linear_output_mx_two",
    "deepseek41_served_linear_output_mx_three",
    "deepseek41_served_linear_output_mx_four",
    "deepseek41_served_linear_output_mx_five",
    "deepseek41_served_linear_output_mx_six",
];
const OUTPUT_MID_TWO: &str = "deepseek41_served_linear_output_mid_two";
const OUTPUT_MID: [&str; 3] = [
    "deepseek41_served_linear_output_mid_four",
    "deepseek41_served_linear_output_mid_five",
    "deepseek41_served_linear_output_mid_six",
];
const ENGRAM: [&str; 6] = [
    "deepseek41_served_linear_engram_one",
    "deepseek41_served_linear_engram_two",
    "deepseek41_served_linear_engram_three",
    "deepseek41_served_linear_engram_four",
    "deepseek41_served_linear_engram_five",
    "deepseek41_served_linear_engram_six",
];
const INPUT_JOINT: &str = "deepseek41_served_linear_input_mx_joint";
const QUERY_JOINT: &str = "deepseek41_served_linear_query_mx_joint";
const OUTPUT_MID_JOINT: &str = "deepseek41_served_linear_output_mid_joint";
const ENGRAM_JOINT: &str = "deepseek41_served_linear_engram_joint";
const OUTPUT_EXPAND: &str = "deepseek41_served_linear_output_mx_one_expand";
const PAIR: [&str; 6] = [
    "deepseek41_served_linear_pair_one",
    "deepseek41_served_linear_pair_two",
    "deepseek41_served_linear_pair_three",
    "deepseek41_served_linear_pair_four",
    "deepseek41_served_linear_pair_five",
    "deepseek41_served_linear_pair_six",
];
const ROTATED_VERIFY: [&str; 5] = [
    "deepseek41_served_verify_query_two",
    "deepseek41_served_verify_query_three",
    "deepseek41_served_verify_query_four",
    "deepseek41_served_verify_query_five",
    "deepseek41_served_verify_query_six",
];
const HEADS_ONE: &str = "deepseek41_served_linear_heads_one";
const EARLY_LATENT: &str = "deepseek41_served_early_latent";
const ROTATED_QUERY: &str = "deepseek41_served_rotated_query";

pub const DEEPSEEK41_SERVED_LINEAR_KERNELS: [&str; 3] = [INPUT, QUERY, OUTPUT];
pub static DEEPSEEK41_SERVED_LINEAR_SHADER_SOURCE: &str = concat!(
    include_str!("../shaders/deepseek41_activation_quant.h"),
    include_str!("../shaders/deepseek41_expand_one.h"),
    include_str!("../shaders/deepseek41_served_linear.metal")
);

pub fn register(registry: &mut KernelRegistry) {
    let linear = DEEPSEEK41_SERVED_LINEAR_KERNELS
        .into_iter()
        .chain(INPUT_VERIFY)
        .chain(QUERY_VERIFY)
        .chain(OUTPUT_VERIFY)
        .chain(OUTPUT_MID)
        .chain(ENGRAM)
        .chain(PAIR)
        .chain(ROTATED_VERIFY);
    for name in linear.chain([
        CONTROL,
        WIDE_CONTROL,
        POOL,
        QUERY_BF16,
        OUTPUT_BF16,
        PACK,
        PACK_GROUPED,
        INPUT_MX,
        QUERY_MX,
        OUTPUT_MX,
        INPUT_ONE,
        QUERY_ONE,
        OUTPUT_ONE,
        OUTPUT_MID_TWO,
        INPUT_JOINT,
        QUERY_JOINT,
        OUTPUT_MID_JOINT,
        ENGRAM_JOINT,
        OUTPUT_EXPAND,
        HEADS_ONE,
        EARLY_LATENT,
        ROTATED_QUERY,
    ]) {
        registry.register_source(name, DEEPSEEK41_SERVED_LINEAR_SHADER_SOURCE);
    }
}

/// Immutable, GPU-verified E4M3/32 codes followed by E8M0 scales. Only
/// load-time packing creates these; raw U8 matrices are not decode weights.
pub struct DeepSeek41DecodeWeights {
    data: MlxBuffer,
}

/// DSpark banks use the same lossless codes as target weights,
/// but use distinct projection shapes and reduction trees.
pub struct DeepSeek41DraftWeights(DeepSeek41DecodeWeights);

impl DeepSeek41DraftWeights {
    // [N, K] banks with the five-row wide fold and one input per row.
    // Grouped O-A has a different input stride; FC and KV use the single fold.
    pub(super) fn ungrouped_wide(n: usize, k: usize) -> bool {
        matches!(
            (n, k),
            (1280 | 2304, 5120) | (32768, 1280) | (5120, 2304 | 8192)
        )
    }

    /// Losslessly pack ready BF16 draft Q-A/B, grouped O-A, O-B, shared FFN
    /// or tap FC. No dense copy. `None` rejects the entire inexact bank.
    pub fn try_pack(
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        source: &MlxBuffer,
    ) -> Result<Option<Self>> {
        let (n, k) = match source.shape() {
            &[n, k] if Self::ungrouped_wide(n, k) => (n, k),
            [5120, 15360] => (5120, 15360),
            [8192, 4096] | [8, 1024, 4096] => (8192, 4096),
            _ => return Err(error("expected a draft projection")),
        };
        validate(source, DType::BF16, source.shape(), false)?;
        Ok(DeepSeek41DecodeWeights::pack(registry, device, source, n, k, None)?.map(Self))
    }

    /// Additional resident bytes, excluding the original BF16 matrix.
    pub fn byte_len(&self) -> usize {
        self.0.byte_len()
    }

    pub(super) fn packed(&self) -> &MlxBuffer {
        self.0.packed()
    }
}

impl DeepSeek41DecodeWeights {
    /// Pack main attention, Engram KV or shared expert weights, emitting BF16
    /// storage. The F32 source must be ready for reading. `None` means
    /// at least one value could not be represented exactly in both forms.
    pub fn try_pack(
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        source: &MlxBuffer,
    ) -> Result<Option<(MlxBuffer, Self)>> {
        let &[n, k] = source.shape() else {
            return Err(error("expected rank-two decode matrix"));
        };
        use crate::ops::deepseek41::DeepSeek41Shape::{Main, SyntheticMain};
        let shared = [Main, SyntheticMain].into_iter().any(|shape| {
            let (h, d) = (shape.hidden_dim(), shape.intermediate_dim());
            (n, k) == (h, d) || (n, k) == (d, h)
        });
        if !shared
            && !matches!(
                (n, k),
                (32768, 1280) | (5120, 8192) | (1280 | 512, 5120) | (25600, 6144)
            )
        {
            return Err(error(
                "expected main attention, Engram KV or shared expert weights",
            ));
        }
        validate(source, DType::F32, &[n, k], false)?;
        let dense = device.alloc_buffer(n * k * 2, DType::BF16, vec![n, k])?;
        let decode = Self::pack(registry, device, source, n, k, Some(&dense))?;
        Ok(decode.map(|codes| (dense, codes)))
    }

    /// Pack already-rounded BF16 output-A. A group has eight heads; never
    /// accept a different partition with the same number of elements.
    pub fn try_pack_grouped(
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        source: &MlxBuffer,
    ) -> Result<Option<Self>> {
        if !matches!(source.shape(), [8192, 4096] | [8, 1024, 4096]) {
            return Err(error("expected main grouped O-A"));
        }
        validate(source, DType::BF16, source.shape(), false)?;
        Self::pack(registry, device, source, 8192, 4096, None)
    }

    fn pack(
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        source: &MlxBuffer,
        n: usize,
        k: usize,
        dense: Option<&MlxBuffer>,
    ) -> Result<Option<Self>> {
        let kernel = if dense.is_some() { PACK } else { PACK_GROUPED };
        let pipeline = registry.get_pipeline(kernel, device.metal_device())?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < 256
        {
            return Err(error("unsupported pack geometry"));
        }
        let bytes = n * k / 32 * 33;
        let data = device.alloc_buffer(bytes, DType::U8, vec![n, k / 32 * 33])?;
        let mut failed = device.alloc_buffer(4, DType::U32, vec![1])?;
        failed.as_mut_slice::<u32>()?[0] = 0;
        let mut encoder = device.command_encoder()?;
        // Only the F32 pack writes a second, wide-path matrix at slot 1.
        let args = [
            (0, KernelArg::Buffer(source)),
            (2, KernelArg::Buffer(&data)),
            (3, KernelArg::Buffer(&failed)),
            (1, KernelArg::Buffer(dense.unwrap_or(source))),
        ];
        encoder.encode_threadgroups_with_args(
            pipeline,
            &args[..3 + usize::from(dense.is_some())],
            MTLSize::new((n * k / 256) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        encoder.commit_and_wait()?;
        Ok((failed.as_slice::<u32>()?[0] == 0).then_some(Self { data }))
    }

    pub(super) fn packed(&self) -> &MlxBuffer {
        &self.data
    }

    /// Additional resident bytes, excluding the wide-path BF16 matrix.
    pub fn byte_len(&self) -> usize {
        self.data.data_byte_len()
    }

    /// Same arithmetic and ordering as the corresponding BF16 linear or
    /// grouped projection. Grouped O-A consumes all 64 heads per row.
    /// Engram KV accepts one row, or up to six on M5 Ultra. There all these
    /// weights also take up to [`JOINT_ROWS`] rows.
    /// For 2 or 4–12 rows on M5 Ultra, packed grouped O-A may write its rounded
    /// output directly to BF16 and packed O-B may read that BF16 matrix.
    /// The products of a block are summed before its scale is applied. So
    /// finite inputs must not exceed 2^122 in magnitude, and those below
    /// 2^-64 may count for less than with BF16 weights, equally at any width.
    /// Nor does a sum overflow here that only the scaled products would let
    /// overflow on the way: the equality holds where no such sum does.
    pub fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        x: &MlxBuffer,
        out: &MlxBuffer,
    ) -> Result<()> {
        if self.data.shape()[0] == 8192 {
            return super::deepseek41_served_projection::project(
                encoder, registry, device, x, &self.data, out, true,
            );
        }
        project(
            encoder,
            registry,
            device,
            x,
            &self.data,
            out,
            Projection::Decode,
            None,
        )
    }

    /// Emit both the rounded O-B update and the resulting residual stream.
    /// Only one row of the packed 8192 → 5120 projection is valid.
    pub fn dispatch_expand(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        x: &MlxBuffer,
        out: &MlxBuffer,
        expansion: ServedHcExpand<'_>,
    ) -> Result<()> {
        project(
            encoder,
            registry,
            device,
            x,
            &self.data,
            out,
            Projection::Decode,
            Some(expansion),
        )
    }
}

#[derive(Clone, Copy)]
enum Projection {
    Dense,
    Control(bool),
    Decode,
}

fn error(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_served_linear: {message}"))
}

/// Compute `out = widen_bf16(round_bf16(x * wᵀ))` for one to six rows.
/// Disjoint contiguous F32 input `[rows,K]` and output `[rows,N]`.
/// Supply decoded MXFP8/32 weights `[N,K]` in F32 or exact BF16 storage.
/// No normalization, activation quantization, bias or rotation is applied.
/// Order writes to the inputs before dispatch; includes an output barrier.
pub fn dispatch_deepseek41_served_linear(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    project(encoder, registry, device, x, w, out, Projection::Dense, None)
}

/// Short Flash control projections: F32 [rows,5120] by BF16 [N,5120].
/// Return F32 [rows,N]. Round the indexer and standalone KV to BF16,
/// but retain both ratio-two pool projections unrounded. Rounded controls
/// use the single-row fold through six rows and a tiled fold for 7..=15.
pub fn dispatch_deepseek41_served_linear_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
    narrow: bool,
) -> Result<()> {
    project(
        encoder,
        registry,
        device,
        x,
        w,
        out,
        Projection::Control(narrow),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn project(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
    mode: Projection,
    expansion: Option<ServedHcExpand<'_>>,
) -> Result<()> {
    use Projection::{Control, Decode, Dense};
    let (&[rows, k], &[n, _]) = (x.shape(), w.shape()) else {
        return Err(error("expected rank-two input and weight"));
    };
    let wide_control = matches!(mode, Control(true)) && (7..=15).contains(&rows);
    // The verified rows of several agents, on an M5 Ultra or Max.
    let joint = matches!(mode, Decode)
        && (7..=JOINT_ROWS).contains(&rows)
        && expansion.is_none()
        && crate::tuned_m5(&device.metal_device().name());
    if !wide_control && !joint && !(1..=6).contains(&rows) {
        return Err(error(
            "expected 1..=6 rows, 12 for packed weights or 15 for rounded controls",
        ));
    }
    let fixed_verify = matches!(mode, Decode)
        && (2..=6).contains(&rows)
        && crate::tuned_m5(&device.metal_device().name());
    let fixed = |one, general, verify: &[&'static str; 5]| match rows {
        1 => one,
        _ if fixed_verify => verify[rows - 2],
        _ => general,
    };
    // Only Q-B and O-B pair SIMD groups on six rows. Q-A/KV still use
    // twenty SIMD groups per column, regardless of the fixed row bound.
    let stripe = |one, general, verify: &[&'static str; 5], cols| {
        let columns = if fixed_verify && rows == 6 {
            cols / 2
        } else {
            cols
        };
        (fixed(one, general, verify), columns, 128)
    };
    let mid = (joint || (fixed_verify && matches!(rows, 2 | 4..=6)))
        && (k, n) == (8192, 5120)
        && x.dtype() == DType::BF16;
    let (name, columns, threads) = match (mode, k, n) {
        (Decode, 1280, 32768) if joint => (QUERY_JOINT, 4, rows.div_ceil(4) as u64 * 64),
        (Decode, 8192, 5120) if joint && mid => (OUTPUT_MID_JOINT, 2, rows.div_ceil(4) as u64 * 64),
        (Decode, 5120, 1280 | 512) if joint => (INPUT_JOINT, 1, 640),
        (Decode, 6144, 25600) if joint => (ENGRAM_JOINT, 2, 64),
        _ if joint => return Err(error("unsupported projection of joint rows")),
        (Decode, 1280, 32768) => stripe(QUERY_ONE, QUERY_MX, &QUERY_VERIFY, 8),
        (Decode, 8192, 5120) if mid && rows == 2 => (OUTPUT_MID_TWO, 2, 64),
        (Decode, 8192, 5120) if mid => (OUTPUT_MID[rows - 4], if rows == 6 { 2 } else { 4 }, 128),
        (Decode, 8192, 5120) => stripe(OUTPUT_ONE, OUTPUT_MX, &OUTPUT_VERIFY, 4),
        (Decode, 5120, 1280 | 512) => (fixed(INPUT_ONE, INPUT_MX, &INPUT_VERIFY), 1, 640),
        (Decode, 6144, 25600) if rows == 1 || fixed_verify => (ENGRAM[rows - 1], 2, 64),
        (Control(true), 5120, 32) if wide_control => (WIDE_CONTROL, 1, 32),
        (Control(true), 5120, 512) if wide_control => (WIDE_CONTROL, 2, 32),
        (Control(true), 5120, 32 | 512) => (CONTROL, 1, 640),
        (Control(false), 5120, 512) => (POOL, 1, 640),
        (Dense, 5120, 1280 | 512) if w.dtype() == DType::BF16 => (CONTROL, 1, 640),
        (Dense, 1280, 4096 | 32768) if w.dtype() == DType::BF16 => (QUERY_BF16, 8, 128),
        (Dense, 8192, 5120) if w.dtype() == DType::BF16 => (OUTPUT_BF16, 4, 128),
        (Dense, 5120, 1280 | 512) => (INPUT, 1, 640),
        (Dense, 1280, 4096 | 32768) => (QUERY, 8, 128),
        (Dense, 8192, 5120) => (OUTPUT, 4, 128),
        _ => return Err(error("unsupported projection geometry")),
    };
    let dtype = if mid { DType::BF16 } else { DType::F32 };
    let input = validate(x, dtype, &[rows, k], false)?;
    let weights = match mode {
        Decode => validate(w, DType::U8, &[n, k / 32 * 33], false)?,
        Dense if w.dtype() != DType::BF16 => validate(w, DType::F32, &[n, k], false)?,
        _ => validate(w, DType::BF16, &[n, k], false)?,
    };
    let dst = validate(out, DType::F32, &[rows, n], true)?;
    for ((a, b), (c, d)) in [(input, weights), (input, dst), (weights, dst)] {
        if a < d && c < b {
            return Err(error("matrix ranges overlap"));
        }
    }
    let ranges = if let Some(hc) = expansion {
        if name != OUTPUT_ONE {
            return Err(error("HC expansion requires singleton packed O-B"));
        }
        Some(hc.ranges(rows, n, &[input, weights], &[dst])?)
    } else {
        None
    };
    let name = if expansion.is_some() {
        OUTPUT_EXPAND
    } else {
        name
    };
    let pipeline = registry.get_pipeline(name, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
    {
        return Err(error("unsupported SIMD or threadgroup size"));
    }
    let dims = [rows as u32, n as u32];
    let tiles = if wide_control { rows.div_ceil(5) } else { 1 };
    encoder.set_op_kind(CapturedOpKind::Other);
    ServedHcExpand::capture(encoder, &[input, weights], &[dst], ranges);
    let args = [
        (0, KernelArg::Bytes(as_bytes(&dims))),
        (1, KernelArg::Buffer(x)),
        (2, KernelArg::Buffer(w)),
        (3, KernelArg::Buffer(out)),
    ];
    let grid = if name == INPUT_JOINT || name == ENGRAM_JOINT {
        // Columns last: groups of the same columns are neighbours.
        let part = if name == INPUT_JOINT { 6 } else { 3 };
        MTLSize::new(rows.div_ceil(part) as u64, (n / columns) as u64, 1)
    } else {
        MTLSize::new((n / columns) as u64, tiles as u64, 1)
    };
    let group = MTLSize::new(threads, 1, 1);
    if let Some(hc) = expansion {
        let [a, b, c, d] = args;
        let fused = [
            a,
            b,
            c,
            d,
            (4, KernelArg::Buffer(hc.residual)),
            (5, KernelArg::Buffer(hc.post)),
            (6, KernelArg::Buffer(hc.comb)),
            (7, KernelArg::Buffer(hc.stream)),
        ];
        encoder.encode_threadgroups_with_args(pipeline, &fused, grid, group);
    } else {
        encoder.encode_threadgroups_with_args(pipeline, &args, grid, group);
    }
    encoder.memory_barrier();
    Ok(())
}
