//! Wide served BF16 products, including strided attention output groups.
use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use metal::MTLSize;

pub const DEEPSEEK41_SERVED_DENSE_KERNELS: [&str; 2] = [
    "deepseek41_served_dense_float",
    "deepseek41_served_dense_bfloat",
];
const SOURCE: &str = include_str!("../shaders/deepseek41_served_dense.metal");

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_SERVED_DENSE_KERNELS {
        registry.register_source(name, SOURCE);
    }
}

// Short MXFP8 products split K before narrowing. Large prefill products
// instead operate on the dense materialization. A different partition count
// changes BF16 ties even for exactly representable operands.
fn partitions(m: usize, n: usize, k: usize) -> usize {
    if !(8..1024).contains(&m)
        || n % 64 != 0
        || k % 128 != 0
        || (m <= 16 && k >= 1024 && n >= 1024)
        || (m < 12 && m * n < 16384)
    {
        return 1;
    }
    let tiles = (n / 64) * m.div_ceil(64);
    let mut count = 1;
    while count < 4 && tiles * count * 2 <= 256 && k % (128 * count) == 0 && k / (2 * count) >= 256
    {
        count *= 2;
    }
    count
}

/// `input [M,G*K]` and `output [M,G*N]` are F32. Weight `[G*N,K]`
/// or `[G,N,K]` is decoded FP8 in F32 or BF16 storage for a single
/// group. Grouped output heads are dense BF16 without split K. Each
/// group is independent. Round both inputs and the final result to BF16;
/// accumulate in F32. Do not use for full-precision controls.
/// All views contiguous and disjoint. Order prior writes before dispatch.
pub fn dispatch_deepseek41_served_dense(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(
        encoder,
        registry,
        device,
        input,
        weight,
        output,
        Product::Dense,
    )
}

/// Project one output slice of a joined gate/up or query/KV matrix.
/// Same buffer contract as [`dispatch_deepseek41_served_dense`], single
/// group only. Use the original matrix width for the split-K schedule,
/// even when the loader stores the projections in separate buffers.
pub fn dispatch_deepseek41_served_dense_slice<const JOINED: usize>(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(
        encoder,
        registry,
        device,
        input,
        weight,
        output,
        Product::Slice(JOINED),
    )
}

/// Unrounded F32 router scores for the served main graph above GEMV width.
/// Input: BF16-rounded F32 [M,5120]. Weight: BF16 [384,5120]. Output:
/// F32 [M,384]. Same ordering and alias rules as the dense product.
pub fn dispatch_deepseek41_served_router_mm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(
        encoder,
        registry,
        device,
        input,
        weight,
        output,
        Product::Wide(384),
    )
}

/// Project either half of the served gated compressor before pair pooling.
/// BF16-rounded F32 `[M,5120]` and BF16 `[512,5120]` produce unrounded
/// F32 `[M,512]`, M > 16. Same alias and ordering rules as the router.
pub fn dispatch_deepseek41_served_pool_mm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(
        encoder,
        registry,
        device,
        input,
        weight,
        output,
        Product::Wide(512),
    )
}

/// BF16-rounded ratio-one KV or indexer control over compressor spans.
/// `[M,5120]` times `[512|32,5120]` gives `[M,512|32]` in widened F32.
/// Same input, alias and ordering rules as [`dispatch_deepseek41_served_pool_mm`].
pub fn dispatch_deepseek41_served_span_mm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    dispatch(
        encoder,
        registry,
        device,
        input,
        weight,
        output,
        Product::Span,
    )
}

enum Product {
    Span,
    Dense,
    Slice(usize),
    Wide(usize),
}

fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weight: &MlxBuffer,
    output: &MlxBuffer,
    product: Product,
) -> Result<()> {
    let err = |msg: &str| MlxError::InvalidArgument(format!("deepseek41_served_dense: {msg}"));
    let &[m, width] = input.shape() else {
        return Err(err("expected input matrix"));
    };
    let k = weight.shape().last().copied().unwrap_or(0);
    if m == 0 || width == 0 || k == 0 || k % 16 != 0 || width % k != 0 {
        return Err(err("incomplete input groups or K tile"));
    }
    let groups = width / k;
    let n = match *weight.shape() {
        [cols, _] if cols % groups == 0 => cols / groups,
        [g, n, _] if g == groups => n,
        _ => return Err(err("invalid grouped weight")),
    };
    if n == 0 || n % 32 != 0 || groups > 64 || [width, m, n].into_iter().any(|s| s > 1 << 20) {
        return Err(err("invalid tile extent"));
    }
    if let Product::Slice(cols) = product {
        if groups != 1 || cols <= n || cols > 1 << 20 || cols % 32 != 0 {
            return Err(err("invalid joined projection width"));
        }
    }
    let name = match weight.dtype() {
        DType::F32 => DEEPSEEK41_SERVED_DENSE_KERNELS[0],
        DType::BF16 => DEEPSEEK41_SERVED_DENSE_KERNELS[1],
        _ => return Err(err("invalid matrix type")),
    };
    let x = validate(input, DType::F32, &[m, width], false)?;
    let w = validate(weight, weight.dtype(), weight.shape(), false)?;
    let y = validate(output, DType::F32, &[m, groups * n], true)?;
    for ((a, b), (c, d)) in [(x, w), (x, y), (w, y)] {
        if a < d && c < b {
            return Err(err("matrix ranges overlap"));
        }
    }
    let metal = device.metal_device();
    if !metal.name().starts_with("Apple M5") {
        return Err(err("requires M5 tensor layout"));
    }
    let pipeline = registry.get_pipeline(name, metal)?;
    if pipeline.thread_execution_width() != 32 || pipeline.max_total_threads_per_threadgroup() < 32
    {
        return Err(err("unsupported SIMD width"));
    }
    let (span, narrow) = match product {
        // Compressor projections operate on logical 256-row spans, not
        // the whole prefill. Only the router crosses over to a single K pass.
        Product::Wide(_) | Product::Span => {
            let (cols, narrow) = match product {
                Product::Wide(cols) => (cols, false),
                Product::Span if matches!(n, 32 | 512) => (n, true),
                _ => return Err(err("invalid compressor projection")),
            };
            if m <= 16
                || weight.dtype() != DType::BF16
                || weight.shape() != [cols, 5120]
                || groups != 1
            {
                return Err(err("invalid control projection"));
            }
            (
                if cols == 384 && k < 3 * m.max(n) {
                    k
                } else {
                    2048
                },
                narrow,
            )
        }
        Product::Slice(cols) => (k / partitions(m, cols, k), true),
        Product::Dense if groups == 1 => (k / partitions(m, n, k), true),
        Product::Dense => (k, true),
    };
    let params = [
        m as u32,
        n as u32,
        k as u32,
        groups as u32,
        (span / 4) as u32,
        narrow as u32,
    ];
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![x, w], vec![y]);
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new((n / 32) as u64, m.div_ceil(32) as u64, groups as u64),
        MTLSize::new(32, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
