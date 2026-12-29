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
const ROWS_BF16: &str = "deepseek41_served_dense_rows_bf16";
const ROWS_F32: &str = "deepseek41_served_dense_rows_f32";
const THIN: &str = "deepseek41_served_dense_thin";
const COMPACT: &str = "deepseek41_served_dense_compact";
const COMPACT_BF16: &str = "deepseek41_served_dense_compact_bf16";
/// Two, three and four sections of K, by input: F32, then BF16.
const SECTIONS: [[&str; 2]; 3] = [
    ["deepseek41_served_dense_sections2_float", "deepseek41_served_dense_sections2_bfloat"],
    // Only the control projections split K in three.
    ["deepseek41_served_dense_sections3_float", "deepseek41_served_dense_sections3_bfloat"],
    ["deepseek41_served_dense_sections4_float", "deepseek41_served_dense_sections4_bfloat"],
];
const OUTPUT_B: &str = "deepseek41_served_dense_ultra_output_b";
const SHARED: &str = "deepseek41_served_dense_ultra_shared";
const QUERY_A: &str = "deepseek41_served_dense_ultra_query_a";
/// By output: F32, then BF16.
const ROWS_FIRST: [&str; 2] =
    ["deepseek41_served_dense_rows_first", "deepseek41_served_dense_rows_first_bf16"];
const SOURCE: &str = include_str!("../shaders/deepseek41_served_dense.metal");

pub fn register(registry: &mut KernelRegistry) {
    registry.register_source(THIN, SOURCE);
    registry.register_source(COMPACT, SOURCE);
    for name in SECTIONS.into_iter().flatten().chain(ROWS_FIRST) {
        registry.register_source(name, SOURCE);
    }
    registry.register_source(COMPACT_BF16, SOURCE);
    registry.register_source(OUTPUT_B, SOURCE);
    registry.register_source(SHARED, SOURCE);
    registry.register_source(QUERY_A, SOURCE);
    registry.register_source(ROWS_BF16, SOURCE);
    registry.register_source(ROWS_F32, SOURCE);
    for name in DEEPSEEK41_SERVED_DENSE_KERNELS {
        registry.register_source(name, SOURCE);
    }
}

// Short MXFP8 products split K before narrowing. Large prefill products
// instead operate on the dense materialization. A different partition count
// changes BF16 ties even for exactly representable operands.
fn partitions(m: usize, n: usize, k: usize) -> usize {
    if !(8..1024).contains(&m) || n % 64 != 0 || k % 128 != 0 || (m < 12 && m * n < 16384) {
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

/// `input [M,G*K]` is F32, or BF16 with BF16 weights and N divisible by 64
/// for M >= 2048, or for M5 Ultra single-group suffixes (32 <= M < 2048,
/// K divisible by 128). `output [M,G*N]` is F32. Weight `[G*N,K]`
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

/// Wide, single-partition BF16 projection. Same layout and rounding as
/// [`dispatch_deepseek41_served_dense`], with BF16 input, weights and output.
/// Requires N a multiple of 64 per group and M >= 2048, except that M5 Ultra
/// also accepts M >= 32 for main Q-B and grouped O-A (both unsplit).
pub fn dispatch_deepseek41_served_dense_bf16(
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
        Product::Compact,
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
/// Input: BF16-rounded F32 [M,5120], or BF16 with M in 17..=1706, where K is
/// split in three. Weight: BF16 [384,5120]. Output: F32 [M,384]. Same
/// ordering and alias rules as the dense product.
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
/// Index keys use `[M,512]` and `[128,512]` with one 16..=256-row
/// compressor span per call. M controls the reduction, including on tails.
/// Same precision, alias and ordering rules as [`dispatch_deepseek41_served_pool_mm`].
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
    Compact,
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
    // Each logical span uses four interleaved 64-channel stripes for
    // narrow output or up to 64 rows. F32 pool/router products never do.
    let thin = matches!(product, Product::Span) && (n == 32 || m <= 64);
    let logical_n = match product {
        Product::Slice(cols) => cols,
        Product::Dense if groups == 1 => n,
        _ => 0,
    };
    let striped = (6..=16).contains(&m) && logical_n >= 1024 && k >= 1024 && k % 128 == 0;
    let parts = if !striped && logical_n != 0 {
        partitions(m, logical_n, k)
    } else {
        1
    };
    let compact_output = matches!(product, Product::Compact);
    // Neither main Q-B nor grouped O-A partitions K in the widened path.
    let attention = compact_output
        && matches!((groups, k, n), (1, 1280, 32768) | (8, 4096, 1024));
    let suffix = (32..2048).contains(&m)
        && (logical_n != 0 || attention)
        && k % 128 == 0
        && input.dtype() == DType::BF16
        && crate::tuned_m5(&device.name());
    let tile = if (m >= 2048 || suffix) && n % 64 == 0 {
        64
    } else {
        32
    };
    if compact_output && (tile != 64 || weight.dtype() != DType::BF16) {
        return Err(err("BF16 output requires a supported BF16 tile"));
    }
    let name = match weight.dtype() {
        DType::BF16 if compact_output => COMPACT_BF16,
        DType::BF16
            if input.dtype() == DType::BF16
                && tile == 64
                && matches!(product, Product::Dense | Product::Slice(_)) =>
        {
            COMPACT
        }
        DType::BF16 if striped => ROWS_BF16,
        DType::F32 if striped => ROWS_F32,
        DType::BF16 if thin => THIN,
        DType::F32 => DEEPSEEK41_SERVED_DENSE_KERNELS[0],
        DType::BF16 => DEEPSEEK41_SERVED_DENSE_KERNELS[1],
        _ => return Err(err("invalid matrix type")),
    };
    let router = matches!(product, Product::Wide(384)) && input.dtype() == DType::BF16;
    let storage = if name == COMPACT || compact_output || router {
        DType::BF16
    } else {
        DType::F32
    };
    let x = validate(input, storage, &[m, width], false)?;
    let w = validate(weight, weight.dtype(), weight.shape(), false)?;
    let dtype = if compact_output { DType::BF16 } else { DType::F32 };
    let y = validate(output, dtype, &[m, groups * n], true)?;
    for ((a, b), (c, d)) in [(x, w), (x, y), (w, y)] {
        if a < d && c < b {
            return Err(err("matrix ranges overlap"));
        }
    }
    let metal = device.metal_device();
    if !metal.name().starts_with("Apple M5") {
        return Err(err("requires M5 tensor layout"));
    }
    // Tune only widened compact products: one K partition, ordered K16
    // products, unchanged BF16 rounding. Each SIMD group owns 32x32.
    let (name, cols, stripe) = if name == COMPACT && m >= 4096 && crate::tuned_m5(&metal.name()) {
        match (logical_n, n, k) {
            (5120, 5120, 8192) => (OUTPUT_B, 64, 1),
            (4608, 2304, 5120) => (SHARED, 128, 1),
            (1792, 1280, 5120) => (QUERY_A, 128, 4),
            _ => (name, tile, 1),
        }
    } else {
        (name, tile, 1)
    };
    let (span, narrow) = match product {
        // Compressor projections operate on logical 256-row spans, not
        // the whole prefill. Only the router crosses over to a single K pass.
        Product::Wide(cols) => {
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
                false,
            )
        }
        Product::Span => {
            if m < 16 || groups != 1 || weight.dtype() != DType::BF16 || weight.shape() != [n, k] {
                return Err(err("invalid compressor span"));
            }
            let span = match (k, n) {
                (5120, 32 | 512) => 2048,
                // With 256 keys a single matrix product wins. For a
                // smaller grid the reduction splits at the K midpoint.
                (512, 128) if m <= 256 => {
                    if m == 256 {
                        512
                    } else {
                        256
                    }
                }
                _ => return Err(err("invalid compressor projection")),
            };
            (span, true)
        }
        Product::Compact => (k, true),
        Product::Dense | Product::Slice(_) => (k / parts, true),
    };
    // One SIMD group per section of K, next to each other, for the same tile.
    let sections = k.div_ceil(span);
    let beside = groups == 1
        && !striped
        && (2..=4).contains(&sections)
        && (name == COMPACT || name == DEEPSEEK41_SERVED_DENSE_KERNELS[1]);
    if router && !(beside && sections == 3) {
        return Err(err("BF16 router input requires three sections of K"));
    }
    let (name, tile, cols) = if beside {
        (SECTIONS[sections - 2][usize::from(storage == DType::BF16)], 32, 32)
    } else {
        (name, tile, cols)
    };
    // A few row tiles of a large matrix read its weights from memory once each.
    // Next to each other they share them. The products and sums are the same.
    let rows_first = !beside
        && [COMPACT, COMPACT_BF16].contains(&name)
        && (129..=1536).contains(&m)
        && groups * n * k >= 1 << 25
        && n % 128 == 0
        && crate::tuned_m5(&metal.name());
    let (name, cols) = if rows_first {
        (ROWS_FIRST[usize::from(compact_output)], 128)
    } else {
        (name, cols)
    };
    let threads = match () {
        _ if striped => 256,
        _ if beside => 32 * sections as u64,
        _ => (tile * cols / 32) as u64,
    };
    let pipeline = registry.get_pipeline(name, metal)?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
    {
        return Err(err("unsupported SIMD width"));
    }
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
        if rows_first {
            MTLSize::new(m.div_ceil(tile) as u64, (n / cols) as u64, groups as u64)
        } else {
            MTLSize::new(
                (n / cols * stripe) as u64,
                m.div_ceil(tile * stripe) as u64,
                groups as u64,
            )
        },
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
