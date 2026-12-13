//! Short-row attention projections over losslessly expanded MXFP8 weights.

use metal::MTLSize;

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};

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

pub const DEEPSEEK41_SERVED_LINEAR_KERNELS: [&str; 3] = [INPUT, QUERY, OUTPUT];
pub static DEEPSEEK41_SERVED_LINEAR_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_served_linear.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_SERVED_LINEAR_KERNELS.into_iter().chain([
        CONTROL,
        WIDE_CONTROL,
        POOL,
        QUERY_BF16,
        OUTPUT_BF16,
        PACK,
        QUERY_MX,
        OUTPUT_MX,
    ]) {
        registry.register_source(name, DEEPSEEK41_SERVED_LINEAR_SHADER_SOURCE);
    }
}

/// Immutable, GPU-verified E4M3/32 codes followed by E8M0 scales. Only
/// load-time packing creates these; raw U8 matrices are not decode weights.
pub struct DeepSeek41DecodeWeights {
    data: MlxBuffer,
}

impl DeepSeek41DecodeWeights {
    /// Pack a main Q-B or O-B matrix, also emitting its wide-path BF16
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
        if !matches!((n, k), (32768, 1280) | (5120, 8192)) {
            return Err(error("expected main Q-B or O-B"));
        }
        validate(source, DType::F32, &[n, k], false)?;
        let pipeline = registry.get_pipeline(PACK, device.metal_device())?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < 256
        {
            return Err(error("unsupported pack geometry"));
        }
        let dense = device.alloc_buffer(n * k * 2, DType::BF16, vec![n, k])?;
        let bytes = n * k / 32 * 33;
        let data = device.alloc_buffer(bytes, DType::U8, vec![n, k / 32 * 33])?;
        let mut failed = device.alloc_buffer(4, DType::U32, vec![1])?;
        failed.as_mut_slice::<u32>()?[0] = 0;
        let mut encoder = device.command_encoder()?;
        encoder.encode_threadgroups_with_args(
            pipeline,
            &[
                (0, KernelArg::Buffer(source)),
                (1, KernelArg::Buffer(&dense)),
                (2, KernelArg::Buffer(&data)),
                (3, KernelArg::Buffer(&failed)),
            ],
            MTLSize::new((n * k / 256) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        encoder.commit_and_wait()?;
        Ok((failed.as_slice::<u32>()?[0] == 0).then_some((dense, Self { data })))
    }

    /// Additional resident bytes, excluding the wide-path BF16 matrix.
    pub fn byte_len(&self) -> usize {
        self.data.data_byte_len()
    }

    /// Same arithmetic, geometry and ordering as
    /// [`dispatch_deepseek41_served_linear`] with exact BF16 weights.
    pub fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        x: &MlxBuffer,
        out: &MlxBuffer,
    ) -> Result<()> {
        project(
            encoder,
            registry,
            device,
            x,
            &self.data,
            out,
            Projection::Decode,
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
    project(encoder, registry, device, x, w, out, Projection::Dense)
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
    )
}

fn project(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    w: &MlxBuffer,
    out: &MlxBuffer,
    mode: Projection,
) -> Result<()> {
    use Projection::{Control, Decode, Dense};
    let (&[rows, k], &[n, _]) = (x.shape(), w.shape()) else {
        return Err(error("expected rank-two input and weight"));
    };
    let wide_control = matches!(mode, Control(true)) && (7..=15).contains(&rows);
    if !wide_control && !(1..=6).contains(&rows) {
        return Err(error(
            "expected 1..=6 rows or up to 15 for rounded controls",
        ));
    }
    let (name, columns, threads) = match (mode, k, n) {
        (Decode, 1280, 32768) => (QUERY_MX, 8, 128),
        (Decode, 8192, 5120) => (OUTPUT_MX, 4, 128),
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
        _ => return Err(error("unsupported attention projection geometry")),
    };
    let input = validate(x, DType::F32, &[rows, k], false)?;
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
    let pipeline = registry.get_pipeline(name, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
    {
        return Err(error("unsupported SIMD or threadgroup size"));
    }
    let dims = [rows as u32, n as u32];
    let tiles = if wide_control { rows.div_ceil(5) } else { 1 };
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![input, weights], vec![dst]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&dims))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(w)),
            (3, KernelArg::Buffer(out)),
        ],
        MTLSize::new((n / columns) as u64, tiles as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
