//! Served BF16 MXFP4 experts. Wide projections share one validated compact
//! route map. No FP16 staging: small weighted activations are normal BF16
//! numbers even when they would round to zero in FP16.
use super::*;
use crate::ops::deepseek41::{mxfp4_bank, validate, DeepSeek41Shape};
use crate::ops::deepseek41_served_hc::ServedHcExpand;
use crate::ops::deepseek41_served_linear::DeepSeek41DecodeWeights;
use crate::ops::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS;
use metal::MTLSize;

const GATE: &str = "deepseek41_served_dense_gate_up";
const DOWN: &str = "deepseek41_served_dense_down";
const DIRECT_COMPACT_GATE: &str = "deepseek41_served_dense_direct_compact_gate_up";
const DIRECT_COMPACT_DOWN: &str = "deepseek41_served_dense_direct_compact_down";
const DIRECT_COMPACT_DOWN_BF16: &str = "deepseek41_served_dense_direct_compact_down_bf16";
const TILED_GATE: &str = "deepseek41_served_dense_tiled_gate_up";
const TILED_DOWN: &str = "deepseek41_served_dense_tiled_down";
const COMPACT_GATE: &str = "deepseek41_served_dense_compact_gate_up";
const COMPACT_DOWN: &str = "deepseek41_served_dense_compact_down";
const COMPACT_DOWN_BF16: &str = "deepseek41_served_dense_compact_down_bf16";
const SMALL_GATE: &str = "deepseek41_served_dense_small_gate_up";
const SMALL_DOWN: &str = "deepseek41_served_dense_small_down";
const SMALL_DOWN_BF16: &str = "deepseek41_served_dense_small_down_bf16";

const GATHER_GATE: &str = "deepseek41_served_dense_gather_gate_up";
const GATHER_DOWN: &str = "deepseek41_served_dense_gather_down";
const DECODE_GATE: &str = "deepseek41_served_dense_decode_gate_up";
const DECODE_DOWN: &str = "deepseek41_served_dense_decode_down";
const DECODE_GATE_BF16: &str = "deepseek41_served_dense_decode_gate_up_bf16";
const DECODE_DOWN_BF16: &str = "deepseek41_served_dense_decode_down_bf16";
const DECODE_GATE_MX: &str = "deepseek41_served_dense_decode_gate_up_mx";
const DECODE_DOWN_MX: &str = "deepseek41_served_dense_decode_down_mx";
const DECODE_GATE_MX_COMPACT: &str = "deepseek41_served_dense_decode_gate_up_mx_compact";
const COMPACT_GATE_BY_ROWS: [&str; 6] = [
    "deepseek41_served_dense_decode_gate_up_mx_compact_one",
    "deepseek41_served_dense_decode_gate_up_mx_compact_two",
    "deepseek41_served_dense_decode_gate_up_mx_compact_three",
    "deepseek41_served_dense_decode_gate_up_mx_compact_four",
    "deepseek41_served_dense_decode_gate_up_mx_compact_five",
    "deepseek41_served_dense_decode_gate_up_mx_compact_six",
];
const DECODE_SHARED_ONE: &str = "deepseek41_served_dense_decode_shared_one";
const DECODE_DOWN_MX_COMPACT: &str = "deepseek41_served_dense_decode_down_mx_compact";
const COMPACT_DOWN_STRIPES: [&str; 5] = [
    "deepseek41_served_dense_decode_down_mx_compact_two",
    "deepseek41_served_dense_decode_down_mx_compact_three",
    "deepseek41_served_dense_decode_down_mx_compact_four",
    "deepseek41_served_dense_decode_down_mx_compact_five",
    "deepseek41_served_dense_decode_down_mx_compact_six",
];
const DECODE_GATE_JOINT: &str = "deepseek41_served_dense_decode_gate_up_mx_compact_joint";
const DECODE_DOWN_JOINT: &str = "deepseek41_served_dense_decode_down_mx_compact_joint";
const DECODE_DOWN_EXPAND: &str = "deepseek41_served_dense_decode_down_mx_compact_expand";
const COMPACT_DOWN_EXPAND: [&str; 5] = [
    "deepseek41_served_dense_decode_down_mx_compact_two_expand",
    "deepseek41_served_dense_decode_down_mx_compact_three_expand",
    "deepseek41_served_dense_decode_down_mx_compact_four_expand",
    "deepseek41_served_dense_decode_down_mx_compact_five_expand",
    "deepseek41_served_dense_decode_down_mx_compact_six_expand",
];

// The kernels load whole words. GGUF aligns every tensor to at least eight bytes.
fn bank(w: &MlxBuffer, experts: usize, n: usize, width: usize) -> Result<(usize, usize)> {
    if w.byte_offset() % 4 != 0 {
        return Err(MlxError::InvalidArgument("served MXFP4: bank does not start on a word".into()));
    }
    mxfp4_bank(w, experts, n, width)
}

pub(crate) fn register(registry: &mut KernelRegistry) {
    let source = concat!(
        include_str!("../../shaders/deepseek41_expand_one.h"),
        include_str!("../../shaders/deepseek41_served_experts.metal")
    );
    for name in [
        GATE,
        DOWN,
        DIRECT_COMPACT_GATE,
        DIRECT_COMPACT_DOWN,
        DIRECT_COMPACT_DOWN_BF16,
        TILED_GATE,
        TILED_DOWN,
        COMPACT_GATE,
        COMPACT_DOWN,
        COMPACT_DOWN_BF16,
        SMALL_GATE,
        SMALL_DOWN,
        SMALL_DOWN_BF16,
        GATHER_GATE,
        GATHER_DOWN,
        DECODE_GATE,
        DECODE_DOWN,
        DECODE_GATE_BF16,
        DECODE_DOWN_BF16,
        DECODE_GATE_MX,
        DECODE_DOWN_MX,
        DECODE_GATE_MX_COMPACT,
        DECODE_SHARED_ONE,
        DECODE_DOWN_MX_COMPACT,
        DECODE_DOWN_EXPAND,
        DECODE_GATE_JOINT,
        DECODE_DOWN_JOINT,
    ]
    .into_iter()
    .chain(COMPACT_GATE_BY_ROWS)
    .chain(COMPACT_DOWN_STRIPES)
    .chain(COMPACT_DOWN_EXPAND)
    {
        registry.register_source(name, source);
    }
}

#[derive(Clone, Copy)]
struct WidePlan {
    gate: &'static str,
    down: &'static str,
    tile_rows: usize,
    max_tiles_per_slab: usize,
    threads: u64,
    down_cols: usize,
    /// Nonzero for the compact schedule in two exact lists: tiles of fewer
    /// rows go to the 64-row kernels. One leaves them all in the first.
    split_rows: usize,
}

impl WidePlan {
    const DIRECT: Self = Self {
        gate: GATE,
        down: DOWN,
        tile_rows: 32,
        max_tiles_per_slab: usize::MAX,
        threads: 32,
        down_cols: 32,
        split_rows: 0,
    };

    fn for_tokens(tokens: usize, shape: DeepSeek41Shape, dtype: DType, device: &MlxDevice) -> Self {
        // Ultra amortizes staged weight loads even on short tool results.
        // Keep their F32 storage and leave the <=16-row gather path alone.
        let average = tokens.saturating_mul(shape.top_k()) / shape.experts();
        let staged_ultra = tokens > 16
            && matches!(shape, DeepSeek41Shape::Main)
            && dtype == served_expert_input_dtype(tokens)
            && crate::tuned_m5(&device.metal_device().name());
        if average < 96 && !staged_ultra {
            return Self::DIRECT;
        }
        // A smaller tile stages less, so each core works on more of them at
        // once: most experts of a short prompt hold a few rows and wait for
        // their weights. In a long one the experts that fill 128 rows do the
        // same work past half as many rendezvous, and only the others, of at
        // most 64 rows, take the smaller tile.
        let compact = staged_ultra && dtype == DType::BF16;
        let tile_rows = if compact && tokens <= 2560 { 64 } else { 128 };
        Self {
            gate: TILED_GATE,
            down: TILED_DOWN,
            tile_rows,
            // Finish the columns of a single compact route tile together.
            max_tiles_per_slab: if staged_ultra { 1 } else { 16 },
            threads: (tile_rows * 2) as u64,
            down_cols: 64,
            split_rows: match (compact, tile_rows) {
                (false, _) => 0,
                (true, 64) => 1,
                (true, _) => 65,
            },
        }
    }
}

/// Preferred storage for both the expert input and its weighted intermediate.
/// The F32 representation remains valid at every token count.
pub fn served_expert_input_dtype(tokens: usize) -> DType {
    // The CED replay window and larger prefill calls amortize input packing.
    if tokens >= 128 {
        DType::BF16
    } else {
        DType::F32
    }
}

/// Input `[tokens, hidden]` is BF16-rounded F32, or BF16 when selected by
/// [`served_expert_input_dtype`]. `ids` is U32 `[tokens, k]`;
/// `scores` is F32 `[tokens*k]` in that same order. Banks are contiguous
/// GGUF MXFP4 gate, up, down, each `[held, out, in]` with no row padding
/// (or a flat U8 view of the full bank). `held` is the shape's expert count, or
/// fewer when every ID stays below it.
/// `activated` holds the weighted BF16 SwiGLU in the input storage type
/// `[tokens*k, intermediate]`, in original token/slot order.
/// `output` holds `[tokens*k, hidden]` raw F32 down products. For BF16 input,
/// a BF16 output instead applies the served reduction's per-slot rounding at
/// the store. Invalid routing poisons the products. Check the reduction's
/// sticky flag before consuming its output. Order preceding writes first.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_experts(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    activated: &MlxBuffer,
    output: &MlxBuffer,
    shape: DeepSeek41Shape,
) -> Result<()> {
    let tokens = input.shape().first().copied().unwrap_or_default();
    dispatch::<false>(
        encoder,
        registry,
        device,
        input,
        ids,
        scores,
        banks,
        activated,
        output,
        shape,
        WidePlan::for_tokens(tokens, shape, input.dtype(), device),
    )
}

// A gate-only instantiation isolates map + fused activation in the GPU probe.
#[allow(clippy::too_many_arguments)]
fn dispatch<const GATE_ONLY: bool>(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    activated: &MlxBuffer,
    output: &MlxBuffer,
    shape: DeepSeek41Shape,
    mut plan: WidePlan,
) -> Result<()> {
    let error = |s: &str| MlxError::InvalidArgument(format!("served MXFP4: {s}"));
    let [gate, up, down] = banks;
    // Banks may hold only the first experts of the layer; the kernels poison a
    // route to any other.
    let e = match gate.shape() {
        &[held, _, _] => held,
        _ => shape.experts(),
    };
    let (h, d, k) = (
        shape.hidden_dim(),
        shape.intermediate_dim(),
        shape.top_k(),
    );
    if !(k..=shape.experts()).contains(&e) {
        return Err(error("invalid expert count"));
    }
    let tokens = input.shape().first().copied().unwrap_or_default();
    if !(1..=8192).contains(&tokens) {
        return Err(error("invalid token count"));
    }
    let rows = tokens * k;
    let storage = match input.dtype() {
        DType::BF16 if served_expert_input_dtype(tokens) == DType::BF16 => {
            let rounded = output.dtype() == DType::BF16;
            (plan.gate, plan.down) = match (plan.tile_rows, rounded) {
                (128, true) => (COMPACT_GATE, COMPACT_DOWN_BF16),
                (128, false) => (COMPACT_GATE, COMPACT_DOWN),
                (64, true) => (SMALL_GATE, SMALL_DOWN_BF16),
                (64, false) => (SMALL_GATE, SMALL_DOWN),
                (_, true) => (DIRECT_COMPACT_GATE, DIRECT_COMPACT_DOWN_BF16),
                (_, false) => (DIRECT_COMPACT_GATE, DIRECT_COMPACT_DOWN),
            };
            DType::BF16
        }
        _ => DType::F32,
    };
    let x = validate(input, storage, &[tokens, h], false)?;
    let id = validate(ids, DType::U32, &[tokens, k], false)?;
    let score = validate(scores, DType::F32, &[rows], false)?;
    let a = validate(activated, storage, &[rows, d], true)?;
    let product = match output.dtype() {
        DType::BF16 if storage == DType::BF16 => DType::BF16,
        _ => DType::F32,
    };
    let y = validate(output, product, &[rows, h], true)?;
    let stride = h * d / 32 * 17;
    let g = bank(gate, e, d, h)?;
    let u = bank(up, e, d, h)?;
    let w = bank(down, e, h, d)?;
    let overlaps = |(l, r), (b, end)| l < end && b < r;
    if overlaps(a, y)
        || [x, id, score, g, u, w]
            .into_iter()
            .any(|v| overlaps(a, v) || overlaps(y, v))
    {
        return Err(error("overlapping output"));
    }
    let metal = device.metal_device();
    // Verification and DSpark use unsorted indexed vector products, not
    // the wide prefill MMA. Keep each route in its original token slot.
    if tokens <= 16 {
        for name in [GATHER_GATE, GATHER_DOWN] {
            let p = registry.get_pipeline(name, metal)?;
            if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < 32 {
                return Err(error("unsupported SIMD width"));
            }
        }
        for (name, src, bank, dst, slots, n, width) in [
            (GATHER_GATE, input, gate, activated, k, d, h),
            (GATHER_DOWN, activated, down, output, 1, h, d),
        ] {
            let args = [slots as u32, n as u32, width as u32, e as u32];
            encoder.set_op_kind(CapturedOpKind::Other);
            if encoder.is_capturing() {
                if name == GATHER_GATE {
                    encoder.set_pending_buffer_ranges(vec![x, id, g, u, score], vec![a]);
                } else {
                    encoder.set_pending_buffer_ranges(vec![a, id, w], vec![y]);
                }
            }
            encoder.encode_threadgroups_with_args(
                registry.get_pipeline(name, metal)?,
                &[
                    (0, KernelArg::Bytes(as_bytes(&args))),
                    (1, KernelArg::Buffer(src)),
                    (2, KernelArg::Buffer(bank)),
                    (3, KernelArg::Buffer(ids)),
                    (4, KernelArg::Buffer(dst)),
                    (5, KernelArg::Buffer(up)),
                    (6, KernelArg::Buffer(scores)),
                ],
                MTLSize::new((n / 4) as u64, rows as u64, 1),
                MTLSize::new(32, 1, 1),
            );
            encoder.memory_barrier();
        }
        return Ok(());
    }
    if !metal.name().starts_with("Apple M5") {
        return Err(error("requires M5 tensor layout"));
    }
    // The tiles of fewer than `split_rows` rows, on the 64-row kernels.
    let rest = (plan.split_rows > 1).then(|| match product {
        DType::BF16 => (SMALL_GATE, SMALL_DOWN_BF16),
        _ => (SMALL_GATE, SMALL_DOWN),
    });
    for (name, threads) in [(plan.gate, plan.threads), (plan.down, plan.threads)]
        .into_iter()
        .chain(rest.into_iter().flat_map(|(gate, down)| [(gate, 128), (down, 128)]))
    {
        let pipeline = registry.get_pipeline(name, metal)?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < threads
        {
            return Err(error("unsupported SIMD width"));
        }
    }
    let params = GgmlIdMmDispatchParams {
        n_tokens: tokens as u32,
        top_k: k as u32,
        n: d as u32,
        k: h as u32,
        n_experts: e as u32,
        expert_stride: stride as u64,
        ggml_type: GgmlType::MXFP4,
    };
    // Sum ceil(count[e] / tile_rows), at most one partial per expert.
    // The validated geometry bounds rows by 8192 * 6, experts by 384.
    let mut tiles = rows.min(rows.div_ceil(plan.tile_rows) + e - 1);
    // Finish nearby column groups for a bounded set of routes before
    // moving to the next slab. The direct kernel uses only x and y.
    let slab = tiles.min(plan.max_tiles_per_slab);
    // A split schedule: the tiles of fewer rows, one per expert at most, and
    // the grids of both lists follow those of at least `split_rows`.
    let mut desc_words = 1 + 3 * tiles;
    if plan.split_rows != 0 {
        tiles = tiles.min(rows / plan.split_rows).max(1);
        desc_words = 1 + 3 * tiles + 1 + 3 * e + 3 * 2 * SPLIT_GRIDS;
    }
    let list_bytes = (rows + e) * 4;
    let mut desc = device.alloc_buffer(desc_words * 4, DType::U32, vec![desc_words])?;
    let list = device.alloc_buffer(list_bytes, DType::U32, vec![list_bytes / 4])?;
    let second = (1 + 3 * tiles) * 4;
    let grids = second + (1 + 3 * e) * 4;
    if plan.split_rows != 0 {
        // The schedule completes each grid with its tile count.
        let words = &mut desc.as_mut_slice::<u32>()?[grids / 4..];
        for (grid, n) in words.chunks_exact_mut(3).zip([d / 32, h / plan.down_cols].repeat(2)) {
            grid[..2].copy_from_slice(&[1, n as u32]);
        }
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    encode_compact_map0_tiled(
        encoder,
        registry,
        device,
        ids,
        &desc,
        &list,
        &params,
        tiles as u64,
        false,
        plan.tile_rows as u32,
        plan.split_rows as u32,
    )?;
    let table = validate(&desc, DType::U32, desc.shape(), false)?;
    let indices = validate(&list, DType::U32, list.shape(), false)?;
    let lists = [
        Some((plan.gate, plan.down, plan.threads, desc.slice_view(0, 1 + 3 * tiles), tiles)),
        rest.map(|(gate, down)| (gate, down, 128, desc.slice_view(second as u64, 1 + 3 * e), e)),
    ];
    for (stage, (src, weight, dst, slots, n, width, cols)) in [
        (input, gate, activated, k, d, h, 32),
        (activated, down, output, 1, h, d, plan.down_cols),
    ]
    .into_iter()
    .enumerate()
    {
        let args = [rows as u32, slots as u32, n as u32, width as u32];
        // Neither list writes a row of the other: no barrier between them.
        for (i, (gate, down, threads, schedule, bound)) in lists.iter().flatten().enumerate() {
            let pipeline = registry.get_pipeline([gate, down][stage], metal)?;
            encoder.set_op_kind(CapturedOpKind::Other);
            if encoder.is_capturing() {
                if stage == 0 {
                    encoder
                        .set_pending_buffer_ranges(vec![table, indices, x, g, u, score], vec![a]);
                } else {
                    encoder.set_pending_buffer_ranges(vec![table, indices, a, w], vec![y]);
                }
            }
            let bindings = [
                (0, KernelArg::Bytes(as_bytes(&args))),
                (1, KernelArg::Buffer(src)),
                (2, KernelArg::Buffer(weight)),
                (3, KernelArg::Buffer(schedule)),
                (4, KernelArg::Buffer(&list)),
                (5, KernelArg::Buffer(dst)),
                (6, KernelArg::Buffer(up)),
                (7, KernelArg::Buffer(scores)),
            ];
            let columns = (n / cols) as u64;
            let group = MTLSize::new(*threads, 1, 1);
            if plan.split_rows != 0 {
                encoder.encode_threadgroups_indirect_with_args(
                    pipeline,
                    &bindings,
                    &desc,
                    (grids + (i * SPLIT_GRIDS + stage) * 12) as u64,
                    MTLSize::new(1, columns, *bound as u64),
                    group,
                );
            } else {
                let grid = MTLSize::new(slab as u64, columns, bound.div_ceil(slab) as u64);
                encoder.encode_threadgroups_with_args(pipeline, &bindings, grid, group);
            }
        }
        encoder.memory_barrier();
        if GATE_ONLY {
            break;
        }
    }
    Ok(())
}

/// The gate, up and down matrices must use one representation. Only a
/// successful lossless pack can supply encoded bytes to the short kernels.
#[derive(Clone, Copy)]
pub enum SharedWeights<'a> {
    Dense([&'a MlxBuffer; 3]),
    Packed([&'a DeepSeek41DecodeWeights; 3]),
}

impl<'a> From<[&'a MlxBuffer; 3]> for SharedWeights<'a> {
    fn from(dense: [&'a MlxBuffer; 3]) -> Self {
        Self::Dense(dense)
    }
}

/// Fused text decode for 1..=6 target rows, or 12 with packed companions and
/// BF16 storage on an M5 Ultra or Max. IDs, scores and packed gate/up/down
/// banks follow [`dispatch_deepseek41_served_experts`]. Shared
/// gate/up/down weights are either dense `[out, in]` (all F32 or all
/// BF16) or three verified MXFP8 companions, in the same order.
/// Input `[tokens, hidden]` and `activated` `[tokens, 7, intermediate]` (shared
/// expert last) use BF16-rounded F32. With packed companions, both may instead
/// use BF16 storage with 16-byte aligned starts. All dot products remain F32.
/// Unlike wide prefill, combine all seven raw down products *before* BF16
/// rounding. Returns that update in F32 `[tokens, hidden]` for HC expansion.
/// Order input writes first. Check the sticky U32 `[1]` invalid flag before
/// consuming the output. Never clear a pre-existing fault.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_decode_experts<'a>(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    shared: impl Into<SharedWeights<'a>>,
    activated: &MlxBuffer,
    output: &MlxBuffer,
    invalid: &MlxBuffer,
    shape: DeepSeek41Shape,
) -> Result<()> {
    dispatch_deepseek41_served_decode_with_hc(
        encoder, registry, device, input, ids, scores, banks, shared, activated, output, invalid,
        shape, None,
    )
}

/// As [`dispatch_deepseek41_served_decode_experts`], optionally expanding
/// the rounded update in the same dispatch. Expansion requires compact rows:
/// one, or two to six on M5 Ultra. A fault sets the sticky flag and
/// contributes a zero update.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_decode_with_hc<'a>(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    shared: impl Into<SharedWeights<'a>>,
    activated: &MlxBuffer,
    output: &MlxBuffer,
    invalid: &MlxBuffer,
    shape: DeepSeek41Shape,
    expansion: Option<ServedHcExpand<'_>>,
) -> Result<()> {
    decode(
        encoder, registry, device, input, ids, scores, banks, shared.into(), activated, output,
        invalid, shape, expansion, false,
    )
}

/// Singleton packed variant of [`dispatch_deepseek41_served_decode_with_hc`].
/// Order the BF16 input, shared gate/up banks and activation scratch first.
/// The shared slot runs independently while route IDs, scores and HC coefficients
/// may still be pending on this encoder. A buffer barrier precedes the six
/// routed slots and another follows the final reduction.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_served_decode_split(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    shared: [&DeepSeek41DecodeWeights; 3],
    activated: &MlxBuffer,
    output: &MlxBuffer,
    invalid: &MlxBuffer,
    shape: DeepSeek41Shape,
    expansion: ServedHcExpand<'_>,
) -> Result<()> {
    decode(
        encoder, registry, device, input, ids, scores, banks, SharedWeights::Packed(shared),
        activated, output, invalid, shape, Some(expansion), true,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    scores: &MlxBuffer,
    banks: [&MlxBuffer; 3],
    shared: SharedWeights<'_>,
    activated: &MlxBuffer,
    output: &MlxBuffer,
    invalid: &MlxBuffer,
    shape: DeepSeek41Shape,
    expansion: Option<ServedHcExpand<'_>>,
    split: bool,
) -> Result<()> {
    let error = |s: &str| MlxError::InvalidArgument(format!("served decode experts: {s}"));
    let m = input.shape().first().copied().unwrap_or_default();
    if !(1..=DEEPSEEK41_SERVED_JOINT_ROWS).contains(&m)
        || !matches!(
            shape,
            DeepSeek41Shape::Main | DeepSeek41Shape::SyntheticMain
        )
    {
        return Err(error("expected one to twelve target rows"));
    }
    let (h, d, e) = (
        shape.hidden_dim(),
        shape.intermediate_dim(),
        shape.experts(),
    );
    let [gate, up, down] = banks;
    let compact = matches!(shared, SharedWeights::Packed(_)) && input.dtype() == DType::BF16;
    if split && (m != 1 || !compact) {
        return Err(error("split decode requires one packed BF16 row"));
    }
    let compact_ultra = compact && crate::tuned_m5(&device.metal_device().name());
    let joint = m > 6;
    if joint && (!compact_ultra || expansion.is_some()) {
        return Err(error("more than six rows require packed BF16 weights and no expansion"));
    }
    let (shared, dtype, gate_kernel, down_kernel) = match shared {
        SharedWeights::Dense(weights) => match weights[0].dtype() {
            DType::F32 => (weights, DType::F32, DECODE_GATE, DECODE_DOWN),
            DType::BF16 => (weights, DType::BF16, DECODE_GATE_BF16, DECODE_DOWN_BF16),
            _ => return Err(error("expected F32 or BF16 shared weights")),
        },
        SharedWeights::Packed(weights) if compact => (
            weights.map(DeepSeek41DecodeWeights::packed),
            DType::U8,
            if joint {
                DECODE_GATE_JOINT
            } else if compact_ultra {
                COMPACT_GATE_BY_ROWS[m - 1]
            } else {
                DECODE_GATE_MX_COMPACT
            },
            DECODE_DOWN_MX_COMPACT,
        ),
        SharedWeights::Packed(weights) => (
            weights.map(DeepSeek41DecodeWeights::packed),
            DType::U8,
            DECODE_GATE_MX,
            DECODE_DOWN_MX,
        ),
    };
    let [sg, su, sd] = shared;
    let storage = if compact { DType::BF16 } else { DType::F32 };
    let x = validate(input, storage, &[m, h], false)?;
    let id = validate(ids, DType::U32, &[m, 6], false)?;
    let score = validate(scores, DType::F32, &[m * 6], false)?;
    let g = bank(gate, e, d, h)?;
    let u = bank(up, e, d, h)?;
    let w = bank(down, e, h, d)?;
    let width = |k| if dtype == DType::U8 { k / 32 * 33 } else { k };
    let gs = validate(sg, dtype, &[d, width(h)], false)?;
    let us = validate(su, dtype, &[d, width(h)], false)?;
    let ws = validate(sd, dtype, &[h, width(d)], false)?;
    let a = validate(activated, storage, &[m, 7, d], true)?;
    if compact && (x.0 | a.0) % 16 != 0 {
        return Err(error("compact activations must be 16-byte aligned"));
    }
    let y = validate(output, DType::F32, &[m, h], true)?;
    let flag = validate(invalid, DType::U32, &[1], true)?;
    let writes = [a, y, flag];
    let inputs = [x, id, score, g, u, w, gs, us, ws];
    for (i, &(start, end)) in writes.iter().enumerate() {
        if inputs
            .iter()
            .chain(&writes[..i])
            .any(|&(b, r)| start < r && b < end)
        {
            return Err(error("overlapping output"));
        }
    }
    let (down_kernel, ranges) = if let Some(hc) = expansion {
        if !compact || (m > 1 && !compact_ultra) {
            return Err(error("HC expansion requires compact rows"));
        }
        (DECODE_DOWN_EXPAND, Some(hc.ranges(m, h, &inputs, &writes)?))
    } else {
        (down_kernel, None)
    };
    let metal = device.metal_device();
    let p = registry.get_pipeline(gate_kernel, metal)?;
    if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < 32 {
        return Err(error("unsupported SIMD geometry"));
    }
    // One group holds all rows of its columns, so that they share the experts
    // they have in common. Keep the single-row fallback on a 2-D grid: its
    // shader reads tile.y directly.
    let mut schedule = None;
    if compact_ultra && m > 1 {
        let name = match expansion {
            Some(_) => COMPACT_DOWN_EXPAND[m - 2],
            None if joint => DECODE_DOWN_JOINT,
            None => COMPACT_DOWN_STRIPES[m - 2],
        };
        let cols = 8;
        let threads = ((6 * m).min(30) + cols / 4) as u64 * 32;
        let p = registry.get_pipeline(name, metal)?;
        if p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= threads {
            let grid = MTLSize::new((h / cols) as u64, 1, 1);
            schedule = Some((name, grid, threads));
        } else if expansion.is_some() {
            return Err(error("unsupported SIMD geometry"));
        }
    }
    let (down_kernel, grid, threads) = if let Some(schedule) = schedule {
        schedule
    } else {
        let threads = 224;
        let p = registry.get_pipeline(down_kernel, metal)?;
        if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < threads {
            return Err(error("unsupported SIMD geometry"));
        }
        (down_kernel, MTLSize::new((h / 4) as u64, m as u64, 1), threads)
    };
    let dims = [h as u32, d as u32, e as u32, m as u32];
    if split {
        let pass = registry.get_pipeline(DECODE_SHARED_ONE, metal)?;
        if pass.thread_execution_width() != 32 || pass.max_total_threads_per_threadgroup() < 32 {
            return Err(error("unsupported SIMD geometry"));
        }
        encoder.set_op_kind(CapturedOpKind::Other);
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(vec![x, gs, us], vec![(a.0 + 6 * d * 2, a.1)]);
        }
        encoder.encode_threadgroups_with_args(
            pass,
            &[
                (0, KernelArg::Buffer(input)),
                (1, KernelArg::Buffer(sg)),
                (2, KernelArg::Buffer(su)),
                (3, KernelArg::Buffer(activated)),
                (4, KernelArg::Bytes(as_bytes(&dims))),
            ],
            MTLSize::new(d as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );
        encoder.memory_barrier();
    }
    // Spread the shared expert's multirow work across the packed gate launch.
    let slots = (6 * m + if joint { 2 } else { usize::from(!split) }) as u64;
    let gate_grid = if dtype == DType::U8 && m > 1 {
        MTLSize::new(d as u64 * slots, 1, 1)
    } else {
        MTLSize::new(d as u64, slots, 1)
    };
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        if split {
            encoder.set_pending_buffer_ranges(vec![x, id, score, g, u], vec![(a.0, a.0 + 6 * d * 2)]);
        } else {
            encoder.set_pending_buffer_ranges(vec![x, id, score, g, u, gs, us], vec![a]);
        }
    }
    encoder.encode_threadgroups_with_args(
        registry.get_pipeline(gate_kernel, metal)?,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(ids)),
            (2, KernelArg::Buffer(scores)),
            (3, KernelArg::Buffer(gate)),
            (4, KernelArg::Buffer(up)),
            (5, KernelArg::Buffer(sg)),
            (6, KernelArg::Buffer(su)),
            (7, KernelArg::Buffer(activated)),
            (8, KernelArg::Bytes(as_bytes(&dims))),
        ],
        gate_grid,
        MTLSize::new(32, 1, 1),
    );
    encoder.memory_barrier();
    encoder.set_op_kind(CapturedOpKind::Other);
    ServedHcExpand::capture(encoder, &[a, id, w, ws, flag], &[y, flag], ranges);
    let pipeline = registry.get_pipeline(down_kernel, metal)?;
    let args = [
        (0, KernelArg::Buffer(activated)),
        (1, KernelArg::Buffer(ids)),
        (2, KernelArg::Buffer(down)),
        (3, KernelArg::Buffer(sd)),
        (4, KernelArg::Buffer(output)),
        (5, KernelArg::Buffer(invalid)),
        (6, KernelArg::Bytes(as_bytes(&dims))),
    ];
    let group = MTLSize::new(threads, 1, 1);
    if let Some(hc) = expansion {
        let [a, b, c, d, e, f, g] = args;
        let fused = [
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            (7, KernelArg::Buffer(hc.residual)),
            (8, KernelArg::Buffer(hc.post)),
            (9, KernelArg::Buffer(hc.comb)),
            (10, KernelArg::Buffer(hc.stream)),
        ];
        encoder.encode_threadgroups_with_args(pipeline, &fused, grid, group);
    } else {
        encoder.encode_threadgroups_with_args(pipeline, &args, grid, group);
    }
    encoder.memory_barrier();
    Ok(())
}

#[cfg(all(test, target_vendor = "apple"))]
mod tiled_probe;
