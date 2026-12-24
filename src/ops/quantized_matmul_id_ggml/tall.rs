//! Expert products in tiles of up to 128 routed rows, for windows that send
//! many rows to each expert (a prompt).
//!
//! Three steps: the F32 input is copied to F16 (the 32-row tiles round it the
//! same way, once per tile), `map0c` lists the routes in 128-row tiles, and
//! `kernel_mul_mm_id_<type>_tensor_f32_tall` multiplies. Every result has the
//! same bits as with 32-row tiles, so the choice is only about speed.
use super::*;

/// Routed rows of one tile.
pub(super) const TILE_ROWS: u32 = 128;
const TILE_COLUMNS: u64 = 64;
const THREADS: u64 = 256;
/// Rows per expert, on average, from which these tiles are not slower.
const MIN_ROWS_PER_EXPERT: u32 = 16;
/// `map0c` needs three words of the 32 KiB threadgroup memory per expert. Larger
/// counts keep the 32-row path, which reports what does not fit.
const MAX_EXPERTS: u32 = 2_048;

/// Matches `TallTileParams` in quantized_matmul_id_mm_tensor.metal.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParams {
    k: i32,
    n: i32,
    top_k: i32,
    tokens: i32,
    row_stride: u64,
    expert_stride: u64,
    slotted: i32,
    _pad: i32,
}

/// One product over the shared input and routes.
pub(super) struct Product<'a> {
    pub weight: &'a MlxBuffer,
    pub outer: Option<&'a MlxBuffer>,
    pub output: &'a MlxBuffer,
}

fn kernel_name(ggml_type: GgmlType) -> Result<String> {
    Ok(format!("{}_tall", ggml_type.id_mm_tensor_kernel_name()?))
}

/// Whether a call runs in tall tiles. The kernels place their operands by the
/// lane layout of the M5 family's tensor units. Growing the F16 copy drops the
/// old one, which a command buffer must then retain by itself.
pub(super) fn fits(
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    params: &GgmlQuantizedMatmulIdParams,
    routing: &GgmlRoutingPolicy,
) -> Result<bool> {
    let rows = u64::from(params.n_tokens) * u64::from(params.top_k);
    if routing.expert_mm_schedule != ExpertMmSchedule::CompactTiles
        || rows < u64::from(MIN_ROWS_PER_EXPERT) * u64::from(params.n_experts)
        || params.n_experts > MAX_EXPERTS
        || !tensor_mm_auto_selected(
            params.ggml_type,
            routing.expert_tensor_mm,
            routing.q5_0_tensor_mm,
        )
        || !device.metal_device().name().starts_with("Apple M5")
        || crate::encoder::command_buffer_uses_unretained_references()
        || !probe_tensor_mm_id(registry, device)?
    {
        return Ok(false);
    }
    let pipeline = registry.get_pipeline(&kernel_name(params.ggml_type)?, device.metal_device())?;
    Ok(pipeline.thread_execution_width() == 32
        && pipeline.max_total_threads_per_threadgroup() >= THREADS)
}

/// Encode `products`, which share `input` and `ids`. The caller has validated
/// the buffers. With `reuse_schedule` the scratch holds the routes of `ids`,
/// in tiles of any height up to [`TILE_ROWS`].
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    products: &[Product<'_>],
    scratch: &mut IdMmScratch,
    params: &GgmlQuantizedMatmulIdParams,
    layout: IdMmInputLayout,
    reuse_schedule: bool,
) -> Result<()> {
    scratch.check_capacity(params.n_experts, params.n_tokens, params.top_k)?;
    let (htpe_bytes, hids_bytes) = id_mm_scratch_bytes(
        ExpertMmSchedule::CompactTiles,
        params.n_experts,
        params.n_tokens,
        params.top_k,
    )?;
    if scratch.htpe.data_byte_len() < htpe_bytes || scratch.hids.data_byte_len() < hids_bytes {
        return Err(MlxError::InvalidArgument(format!(
            "tall expert tiles: schedule buffers need {htpe_bytes} and {hids_bytes} bytes, got {} and {}",
            scratch.htpe.data_byte_len(),
            scratch.hids.data_byte_len(),
        )));
    }
    for product in products {
        validate_outer(
            params.ggml_type,
            params.n_experts,
            product.outer,
            "expert_mm",
        )?;
    }
    let metal = device.metal_device();
    let rows = u64::from(params.n_tokens) * u64::from(params.top_k);
    let slotted = layout == IdMmInputLayout::Slotted;
    let input_rows = if slotted {
        rows
    } else {
        u64::from(params.n_tokens)
    };
    let elements = input_rows.saturating_mul(u64::from(params.k));
    // The kernels count in signed 32-bit steps of up to 128 weights and copy
    // four values per 32-bit grid position.
    if [params.k, params.n, params.n_experts]
        .iter()
        .any(|&value| value > i32::MAX as u32 - 128)
        || elements / 4 > u64::from(u32::MAX)
    {
        return Err(MlxError::InvalidArgument(
            "tall expert tiles: K, N, n_experts or the input exceeds the Metal ABI".into(),
        ));
    }
    let bytes = elements as usize * DType::F16.size_of();
    if scratch
        .rows_half
        .as_ref()
        .is_none_or(|half| half.byte_len() < bytes)
    {
        scratch.rows_half =
            Some(device.alloc_buffer(bytes, DType::F16, vec![elements as usize])?);
    }
    let range = |buffer: &MlxBuffer| {
        let start = (buffer.contents_ptr() as usize).saturating_add(buffer.byte_offset() as usize);
        (start, start.saturating_add(buffer.data_byte_len()))
    };

    // An earlier product of this encoder may still read the scratch.
    encoder.memory_barrier();
    let copy = registry.get_pipeline("kernel_mul_mm_id_rows_half", metal)?;
    let half = scratch.rows_half.as_ref().expect("allocated above");
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(vec![range(input)], vec![range(half)]);
    }
    encoder.encode_with_args(
        copy,
        &[(0, KernelArg::Buffer(input)), (1, KernelArg::Buffer(half))],
        metal::MTLSize::new(elements / 4, 1, 1),
        metal::MTLSize::new(256, 1, 1),
    );
    if reuse_schedule {
        encoder.memory_barrier();
    } else {
        scratch.invalidate_schedule();
        // Its barrier covers the copy too.
        encode_compact_map0_tiled(
            encoder,
            registry,
            device,
            ids,
            &scratch.htpe,
            &scratch.hids,
            &GgmlIdMmDispatchParams {
                n_tokens: params.n_tokens,
                top_k: params.top_k,
                n: params.n,
                k: params.k,
                n_experts: params.n_experts,
                expert_stride: params.expert_stride,
                ggml_type: params.ggml_type,
            },
            compact_max_tiles(rows, u64::from(params.n_experts)),
            false,
            TILE_ROWS,
        )?;
        scratch.record_schedule(encoder, ids, params, TILE_ROWS);
    }

    // At most one partial tile per expert; slots past the live ones return.
    let height = u64::from(scratch.schedule_key.map_or(32, |key| key.tile_rows));
    let tiles = rows.min(rows.div_ceil(height) + u64::from(params.n_experts) - 1);
    let gpu = GpuParams {
        k: params.k as i32,
        n: params.n as i32,
        top_k: params.top_k as i32,
        tokens: params.n_tokens as i32,
        row_stride: u64::from(params.k / params.ggml_type.block_values())
            * u64::from(params.ggml_type.block_bytes()),
        expert_stride: params.expert_stride,
        slotted: i32::from(slotted),
        _pad: 0,
    };
    let pipeline = registry.get_pipeline(&kernel_name(params.ggml_type)?, metal)?;
    let half = scratch.rows_half.as_ref().expect("allocated above");
    for product in products {
        if encoder.is_capturing() {
            let mut reads = vec![
                range(product.weight),
                range(half),
                range(&scratch.htpe),
                range(&scratch.hids),
            ];
            reads.extend(product.outer.map(range));
            encoder.set_pending_buffer_ranges(reads, vec![range(product.output)]);
        }
        encoder.encode_threadgroups_with_args(
            pipeline,
            &[
                (0, KernelArg::Bytes(as_bytes(&gpu))),
                (1, KernelArg::Buffer(product.weight)),
                (2, KernelArg::Buffer(half)),
                (3, KernelArg::Buffer(&scratch.htpe)),
                (4, KernelArg::Buffer(&scratch.hids)),
                (5, KernelArg::Buffer(product.output)),
                (
                    6,
                    KernelArg::Buffer(product.outer.unwrap_or(product.weight)),
                ),
            ],
            metal::MTLSize::new(tiles, u64::from(params.n).div_ceil(TILE_COLUMNS), 1),
            metal::MTLSize::new(THREADS, 1, 1),
        );
    }
    Ok(())
}
