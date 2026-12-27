//! Expert products in tiles of up to 128 routed rows, for windows that send
//! many rows to each expert (a prompt).
//!
//! Three steps: the F32 input is copied to F16 (the 32-row tiles round it the
//! same way, once per tile), `map0c` lists the routes in 128-row tiles, and
//! `kernel_mul_mm_id_<type>_tensor_f32_tall` multiplies. Every result has the
//! same bits as with 32-row tiles, so the choice is only about speed.
//!
//! [`quantized_matmul_id_ggml_half`] is for callers that keep the rows between
//! two products in F16: it reads them without the copy and can write F16.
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
/// The kernels count in signed 32-bit steps of up to 128 weights. The copy takes
/// four values per 32-bit grid position, which bounds the input as well.
const MAX_WIDTH: u32 = i32::MAX as u32 - 128;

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

fn kernel_name(ggml_type: GgmlType, output: DType) -> Result<String> {
    let name = ggml_type.id_mm_tensor_kernel_name()?;
    Ok(match output {
        DType::F16 => name.replace("_tensor_f32", "_tensor_f16_tall"),
        _ => format!("{name}_tall"),
    })
}

/// Whether [`quantized_matmul_id_ggml_half`] runs such a product. Never for
/// NVFP4, whose factor per expert it does not take.
pub fn quantized_matmul_id_ggml_takes_half(
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    params: &GgmlQuantizedMatmulIdParams,
) -> Result<bool> {
    if half_shape(params).is_none() {
        return Ok(false);
    }
    let routing = ggml_routing_policy_for_registry(registry);
    let plan = plan_expert_auto_route(params.n_tokens, params.top_k, params.k, false, &routing);
    Ok(plan == ExpertAutoPlan::Mm
        && fits(registry, device, params, &routing)?
        && launches(registry, device, params.ggml_type, DType::F16)?)
}

/// The bytes that each weight of a product must have, if the type has these
/// kernels and the shape is one.
fn half_shape(p: &GgmlQuantizedMatmulIdParams) -> Option<usize> {
    if [p.n_tokens, p.top_k, p.n, p.k, p.n_experts].contains(&0)
        || p.top_k > p.n_experts
        || p.ggml_type == GgmlType::NVFP4
        || p.ggml_type.id_mm_tensor_kernel_name().is_err()
        || p.k % p.ggml_type.block_values() != 0
        || (p.n_experts > 1 && p.expert_stride % block_align(p.ggml_type) != 0)
    {
        return None;
    }
    required_expert_weight_bytes(p.ggml_type, p.n_experts, p.n, p.k, p.expert_stride).ok()
}

/// Where a weight block may start. The types whose blocks are read in words of
/// four bytes have sizes that are multiples of it.
fn block_align(ggml_type: GgmlType) -> u64 {
    match ggml_type.block_bytes() {
        size if size % 4 == 0 => 4,
        size if size % 2 == 0 => 2,
        _ => 1,
    }
}

/// Routed products of F16 rows (`slotted`: one per route, not per token) with
/// each weight of `products`, into its F32 or F16 buffer. F16 results are the
/// F32 ones rounded to the nearest; from 65,520 on that is infinity, which the
/// caller has to look for. No result may share memory with another buffer of
/// the call, unused room at the end of a view included. `reuse`: `scratch` holds the routes of `ids`.
/// Only where [`quantized_matmul_id_ggml_takes_half`] says so.
#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul_id_ggml_half(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    ids: &MlxBuffer,
    products: &[(&MlxBuffer, &MlxBuffer)],
    scratch: &mut IdMmScratch,
    params: &GgmlQuantizedMatmulIdParams,
    slotted: bool,
    reuse: bool,
) -> Result<()> {
    let invalid =
        |what: &str| MlxError::InvalidArgument(format!("quantized_matmul_id_ggml_half: {what}"));
    let p = params;
    let weight_bytes = half_shape(p).ok_or_else(|| invalid("weight type or shape"))?;
    if !quantized_matmul_id_ggml_takes_half(registry, device, params)? {
        return Err(invalid("no such tiles for this GPU or shape"));
    }
    let rows = p.n_tokens as usize * p.top_k as usize;
    let input_rows = if slotted { rows } else { p.n_tokens as usize };
    let (n, k) = (p.n as usize, p.k as usize);
    // `align`: what the kernels load at once from this buffer.
    let holds = |b: &MlxBuffer, ty: DType, factors: [usize; 2], align: u64| -> Result<bool> {
        let bytes = checked_byte_extent("F16 tiles", &[factors[0], factors[1], ty.size_of()])?;
        Ok(b.dtype() == ty && b.data_byte_len() >= bytes && b.byte_offset() % align == 0)
    };
    if !holds(input, DType::F16, [input_rows, k], 8)? || !holds(ids, DType::U32, [rows, 1], 4)? {
        return Err(invalid(
            "needs F16 input rows, aligned to 8 bytes, and U32 routes",
        ));
    }
    validate_id_mm_scratch_dtypes(
        "quantized_matmul_id_ggml_half",
        &scratch.htpe,
        &scratch.hids,
    )?;
    let mut read = vec![range(input), range(ids)];
    let mut written = vec![range(&scratch.htpe), range(&scratch.hids)];
    for &(weight, output) in products {
        if weight.dtype() != DType::U8
            || weight.data_byte_len() < weight_bytes
            || weight.byte_offset() % block_align(p.ggml_type) != 0
        {
            return Err(invalid("weight blocks"));
        }
        if !holds(output, DType::F16, [rows, n], 2)? && !holds(output, DType::F32, [rows, n], 4)? {
            return Err(invalid("needs F16 or F32 room for the results"));
        }
        read.push(range(weight));
        written.push(range(output));
    }
    let meet = |a: &(usize, usize), b: &(usize, usize)| a.0 < b.1 && b.0 < a.1;
    if written.iter().enumerate().any(|(i, w)| {
        read.iter().any(|r| meet(w, r)) || written[..i].iter().any(|other| meet(w, other))
    }) {
        return Err(invalid("a result or the schedule overlaps another buffer"));
    }
    let layout = match slotted {
        true => IdMmInputLayout::Slotted,
        false => IdMmInputLayout::SharedPerToken,
    };
    let schedule = ggml_routing_policy_for_registry(registry).expert_mm_schedule;
    let reuse = reuse && scratch.reuse_schedule(encoder, ids, params, schedule, TILE_ROWS)?;
    let products: Vec<_> = products
        .iter()
        .map(|&(weight, output)| Product {
            weight,
            outer: None,
            output,
        })
        .collect();
    dispatch(
        encoder, registry, device, input, ids, &products, scratch, params, layout, reuse,
    )
}

fn range(buffer: &MlxBuffer) -> (usize, usize) {
    let start = (buffer.contents_ptr() as usize).saturating_add(buffer.byte_offset() as usize);
    (start, start.saturating_add(buffer.data_byte_len()))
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
        || [params.k, params.n].iter().any(|&value| value > MAX_WIDTH)
        || rows.saturating_mul(u64::from(params.k)) / 4 > u64::from(u32::MAX)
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
    launches(registry, device, params.ggml_type, DType::F32)
}

/// Whether the kernel with these results runs with the lanes it needs.
fn launches(
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    ggml_type: GgmlType,
    output: DType,
) -> Result<bool> {
    let name = kernel_name(ggml_type, output)?;
    let pipeline = registry.get_pipeline(&name, device.metal_device())?;
    Ok(pipeline.thread_execution_width() == 32
        && pipeline.max_total_threads_per_threadgroup() >= THREADS)
}

/// Encode `products`, which share `input` and `ids`. The caller has validated
/// the buffers. F16 input is read in place. With `reuse_schedule` the scratch
/// holds the routes of `ids`, in tiles of any height up to [`TILE_ROWS`].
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
    let elements = input_rows * u64::from(params.k);
    let bytes = elements as usize * DType::F16.size_of();
    let ready = input.dtype() == DType::F16;
    if !ready
        && scratch
            .rows_half
            .as_ref()
            .is_none_or(|half| half.byte_len() < bytes)
    {
        scratch.rows_half =
            Some(device.alloc_buffer(bytes, DType::F16, vec![elements as usize])?);
    }

    // An earlier product of this encoder may still read the scratch.
    encoder.memory_barrier();
    if let (false, Some(half)) = (ready, &scratch.rows_half) {
        let copy = registry.get_pipeline("kernel_mul_mm_id_rows_half", metal)?;
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(vec![range(input)], vec![range(half)]);
        }
        encoder.encode_with_args(
            copy,
            &[(0, KernelArg::Buffer(input)), (1, KernelArg::Buffer(half))],
            metal::MTLSize::new(elements / 4, 1, 1),
            metal::MTLSize::new(256, 1, 1),
        );
    }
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
    let half = match &scratch.rows_half {
        Some(half) if !ready => half,
        _ => input,
    };
    for product in products {
        let name = kernel_name(params.ggml_type, product.output.dtype())?;
        let pipeline = registry.get_pipeline(&name, metal)?;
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
