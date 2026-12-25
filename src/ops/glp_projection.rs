//! Raw-bank GLP projection. The caller owns coefficient scratch and submission.
use crate::encoder::{as_bytes, CapturedOpKind, KernelArg};
use crate::{DType, GraphSession, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result};
use metal::MTLSize;

pub const GLP_PROJECTION_KERNELS: [&str; 6] = [
    "glp_projection_coeff_f32",
    "glp_projection_coeff_bf16",
    "glp_projection_apply_f32",
    "glp_projection_apply_bf16",
    "glp_projection_apply_norm_f32",
    "glp_projection_apply_norm_bf16",
];
pub const GLP_PROJECTION_SHADER_SOURCE: &str = include_str!("../shaders/glp_projection.metal");
pub fn register(registry: &mut KernelRegistry) {
    for name in GLP_PROJECTION_KERNELS {
        registry.register_source(name, GLP_PROJECTION_SHADER_SOURCE);
    }
}
fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("glp_projection: {message}"))
}
fn span(
    buf: &MlxBuffer,
    dtype: DType,
    shape: &[usize],
    writable: bool,
    prefix: bool,
) -> Result<(usize, usize)> {
    let count = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| invalid("geometry overflow"))?;
    let bytes = count
        .checked_mul(dtype.size_of())
        .ok_or_else(|| invalid("byte extent overflow"))?;
    let available = buf
        .shape()
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| invalid("buffer geometry overflow"))?;
    let offset = usize::try_from(buf.byte_offset()).map_err(|_| invalid("offset overflow"))?;
    let base = buf.contents_ptr() as usize;
    if buf.dtype() != dtype
        || (if prefix {
            available < count
        } else {
            buf.shape() != shape
        })
        || bytes > buf.data_byte_len()
        || base == 0
        || base % dtype.size_of() != 0
        || offset % dtype.size_of() != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buf.byte_len())
        || (writable && (buf.is_file_backed() || !buf.is_cpu_writable()))
    {
        return Err(invalid("invalid dtype, geometry, storage or writable view"));
    }
    let start = base
        .checked_add(offset)
        .ok_or_else(|| invalid("address overflow"))?;
    Ok((
        start,
        start
            .checked_add(bytes)
            .ok_or_else(|| invalid("address overflow"))?,
    ))
}

/// Project an arithmetic stream mean, then subtract the same raw-basis update
/// from every stream. No bank normalization or implicit dose is performed.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_glp_projection(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    state: &MlxBuffer,
    directions: &MlxBuffer,
    probes: &MlxBuffer,
    biases: &MlxBuffer,
    strengths: &MlxBuffer,
    coefficients: &MlxBuffer,
    rows: u32,
    width: u32,
    streams: u32,
    rank: u32,
    relu: bool,
) -> Result<()> {
    encode(
        session,
        registry,
        device,
        state,
        directions,
        probes,
        biases,
        strengths,
        coefficients,
        rows,
        width,
        streams,
        rank,
        relu,
        false,
    )
}

/// The same projection, then every changed row of each stream is scaled back
/// to the length it had (GLP `preserve_norm`). For the `concat` convention pass
/// the joined streams as one stream of their total width.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_glp_projection_keep_norm(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    state: &MlxBuffer,
    directions: &MlxBuffer,
    probes: &MlxBuffer,
    biases: &MlxBuffer,
    strengths: &MlxBuffer,
    coefficients: &MlxBuffer,
    rows: u32,
    width: u32,
    streams: u32,
    rank: u32,
    relu: bool,
) -> Result<()> {
    encode(
        session,
        registry,
        device,
        state,
        directions,
        probes,
        biases,
        strengths,
        coefficients,
        rows,
        width,
        streams,
        rank,
        relu,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    state: &MlxBuffer,
    directions: &MlxBuffer,
    probes: &MlxBuffer,
    biases: &MlxBuffer,
    strengths: &MlxBuffer,
    coefficients: &MlxBuffer,
    rows: u32,
    width: u32,
    streams: u32,
    rank: u32,
    relu: bool,
    keep_norm: bool,
) -> Result<()> {
    if rows == 0 || width == 0 || rank == 0 || !matches!(streams, 1 | 4) {
        return Err(invalid(
            "positive rows/width/rank and one or four streams required",
        ));
    }
    if !matches!(state.dtype(), DType::F32 | DType::BF16) {
        return Err(invalid("state must be F32 or BF16"));
    }
    let (r, w, s, k) = (
        rows as usize,
        width as usize,
        streams as usize,
        rank as usize,
    );
    let ranges = [
        span(state, state.dtype(), &[r, s, w], true, true)?,
        span(directions, DType::F32, &[k, w], false, false)?,
        span(probes, DType::F32, &[k, w], false, false)?,
        span(biases, DType::F32, &[k], false, false)?,
        span(strengths, DType::F32, &[k], false, false)?,
        span(coefficients, DType::F32, &[r, k], true, true)?,
    ];
    for writable in [0, 5] {
        for other in 0..ranges.len() {
            if writable != other
                && ranges[writable].0 < ranges[other].1
                && ranges[other].0 < ranges[writable].1
            {
                return Err(invalid("writable active spans overlap"));
            }
        }
    }
    let dtype_index = usize::from(state.dtype() == DType::BF16);
    let apply = GLP_PROJECTION_KERNELS[if keep_norm { 4 } else { 2 } + dtype_index];
    // Resolve both pipelines before encoding any work.
    for name in [GLP_PROJECTION_KERNELS[dtype_index], apply] {
        let p = registry.get_pipeline(name, device.metal_device())?;
        if p.thread_execution_width() != 32 || p.max_total_threads_per_threadgroup() < 256 {
            return Err(invalid("unsupported threadgroup geometry"));
        }
    }
    let params = [rows, width, streams, rank, u32::from(relu)];
    session.barrier_between(&[state, probes, biases, strengths], &[coefficients]);
    let encoder = session.encoder_mut();
    encoder.set_op_kind(CapturedOpKind::Other);
    let pipeline =
        registry.get_pipeline(GLP_PROJECTION_KERNELS[dtype_index], device.metal_device())?;
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(state)),
            (2, KernelArg::Buffer(probes)),
            (3, KernelArg::Buffer(biases)),
            (4, KernelArg::Buffer(strengths)),
            (5, KernelArg::Buffer(coefficients)),
        ],
        MTLSize::new(rank.into(), rows.into(), 1),
        MTLSize::new(256, 1, 1),
    );
    session.barrier_between(&[coefficients, directions, strengths, state], &[state]);
    let encoder = session.encoder_mut();
    encoder.set_op_kind(CapturedOpKind::Other);
    let pipeline = registry.get_pipeline(apply, device.metal_device())?;
    if keep_norm {
        encoder.encode_threadgroups_with_args(
            pipeline,
            &[
                (0, KernelArg::Bytes(as_bytes(&params))),
                (1, KernelArg::Buffer(state)),
                (2, KernelArg::Buffer(directions)),
                (3, KernelArg::Buffer(coefficients)),
            ],
            MTLSize::new(streams.into(), rows.into(), 1),
            MTLSize::new(256, 1, 1),
        );
        return Ok(());
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(state)),
            (2, KernelArg::Buffer(directions)),
            (3, KernelArg::Buffer(strengths)),
            (4, KernelArg::Buffer(coefficients)),
        ],
        MTLSize::new(u64::from(width).div_ceil(256), rows.into(), 1),
        MTLSize::new(256, 1, 1),
    );
    Ok(())
}
