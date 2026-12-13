//! Flash-1017 served HC. Split decisions remain F32, while each
//! collapse or expansion publishes a BF16 value in F32 storage.
use super::deepseek41_hc::prepare;
use crate::encoder::{as_bytes, KernelArg};
use crate::{CommandEncoder, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result};
use metal::MTLSize;

pub const DEEPSEEK41_SERVED_HC_KERNELS: [&str; 4] = [
    "deepseek41_served_hc_dot",
    "deepseek41_served_hc_split",
    "deepseek41_served_hc_collapse",
    "deepseek41_served_hc_expand",
];
const DECODE_DOT: &str = "deepseek41_served_hc_decode_dot";
const DECODE_INPUT: &str = "deepseek41_served_hc_decode_input";
const DECODE_SPLIT: &str = "deepseek41_served_hc_decode_split";
pub fn register(registry: &mut KernelRegistry) {
    for kernel in
        DEEPSEEK41_SERVED_HC_KERNELS
            .into_iter()
            .chain([DECODE_DOT, DECODE_INPUT, DECODE_SPLIT])
    {
        registry.register_source(
            kernel,
            include_str!("../shaders/deepseek41_served_hc.metal"),
        );
    }
}

/// Produce normalized `[rows,24]` control projections of `[rows,4,width]`.
/// One group of 1024 threads computes six coefficients of up to four rows.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_dot(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    mixes: &MlxBuffer,
    epsilon: f32,
) -> Result<()> {
    let invalid = || MlxError::InvalidArgument("invalid served HC dot geometry or epsilon".into());
    let &[rows, 4, width] = x.shape() else {
        return Err(invalid());
    };
    if width == 0
        || width > 5120
        || rows > u32::MAX as usize / (4 * width)
        || !epsilon.is_finite()
        || epsilon <= 0.
    {
        return Err(invalid());
    }
    let kernel = prepare(
        encoder,
        registry,
        device,
        DEEPSEEK41_SERVED_HC_KERNELS[0],
        1024,
        2,
        [
            (x, &[rows, 4, width]),
            (weight, &[24, 4 * width]),
            (mixes, &[rows, 24]),
        ],
    )?;
    let params = [rows as u32, 4 * width as u32, epsilon.to_bits()];
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(mixes)),
        ],
        MTLSize::new(4, rows.div_ceil(4) as u64, 1),
        MTLSize::new(1024, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Publish lagged pre, post and 20-iteration Sinkhorn weights from normalized mixes.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_split_sinkhorn(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    mixes: &MlxBuffer,
    scale: &MlxBuffer,
    base: &MlxBuffer,
    pre: &MlxBuffer,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    n_tokens: u32,
) -> Result<()> {
    super::deepseek41_hc::encode_split_sinkhorn(
        DEEPSEEK41_SERVED_HC_KERNELS[1],
        encoder,
        registry,
        device,
        mixes,
        scale,
        base,
        pre,
        post,
        comb,
        n_tokens,
    )
}

fn decode_geometry(x: &MlxBuffer, epsilon: f32) -> Result<(usize, usize)> {
    let invalid = || MlxError::InvalidArgument("invalid served HC dot geometry or epsilon".into());
    let &[rows, 4, width] = x.shape() else {
        return Err(invalid());
    };
    if width != 5120 || !(1..=6).contains(&rows) || !epsilon.is_finite() || epsilon <= 0. {
        return Err(invalid());
    }
    Ok((rows, width))
}

/// Short target HC: project the next coefficients and normalize the
/// collapse using the *previous* pre-mix. All six bindings must be disjoint.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_decode_input(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    previous: &MlxBuffer,
    norm: &MlxBuffer,
    mixes: &MlxBuffer,
    output: &MlxBuffer,
    epsilon: f32,
    ffn: bool,
) -> Result<()> {
    let (rows, width) = decode_geometry(x, epsilon)?;
    let kernel = prepare(
        encoder,
        registry,
        device,
        DECODE_INPUT,
        640,
        4,
        [
            (x, &[rows, 4, width]),
            (weight, &[24, 4 * width]),
            (previous, &[rows, 4]),
            (norm, &[width]),
            (mixes, &[rows, 24]),
            (output, &[rows, width]),
        ],
    )?;
    let params = [rows as u32, if ffn { 4 } else { 8 }, epsilon.to_bits()];
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(mixes)),
            (4, KernelArg::Buffer(previous)),
            (5, KernelArg::Buffer(norm)),
            (6, KernelArg::Buffer(output)),
        ],
        MTLSize::new(25, rows as u64, 1),
        MTLSize::new(640, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Short target control projection for 1..=6 rows of four 5120-wide streams.
/// FFN and attention partition each stream into 128 and 256 element chunks respectively.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_decode_dot(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weight: &MlxBuffer,
    mixes: &MlxBuffer,
    epsilon: f32,
    ffn: bool,
) -> Result<()> {
    let (rows, width) = decode_geometry(x, epsilon)?;
    let kernel = prepare(
        encoder,
        registry,
        device,
        DECODE_DOT,
        640,
        2,
        [
            (x, &[rows, 4, width]),
            (weight, &[24, 4 * width]),
            (mixes, &[rows, 24]),
        ],
    )?;
    let params = [rows as u32, if ffn { 4 } else { 8 }, epsilon.to_bits()];
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(mixes)),
        ],
        MTLSize::new(24, rows as u64, 1),
        MTLSize::new(640, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Short FFN Sinkhorn uses quad reductions across the four rows of each mix.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_ffn_split(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    mixes: &MlxBuffer,
    scale: &MlxBuffer,
    base: &MlxBuffer,
    pre: &MlxBuffer,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    n_tokens: u32,
) -> Result<()> {
    if !(1..=6).contains(&n_tokens) {
        return Err(MlxError::InvalidArgument("expected 1..=6 FFN rows".into()));
    }
    super::deepseek41_hc::encode_split_sinkhorn(
        DECODE_SPLIT,
        encoder,
        registry,
        device,
        mixes,
        scale,
        base,
        pre,
        post,
        comb,
        n_tokens,
    )
}

/// FMA collapse with the previous sublayer’s pre coefficients.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_pre(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weights: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: u32,
    n_embd: u32,
) -> Result<()> {
    super::deepseek41_hc::encode_pre(
        DEEPSEEK41_SERVED_HC_KERNELS[2],
        encoder,
        registry,
        device,
        x,
        weights,
        output,
        n_tokens,
        n_embd,
    )
}

/// FMA residual expansion including the final weighted update.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_post(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    residual: &MlxBuffer,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: u32,
    n_embd: u32,
) -> Result<()> {
    super::deepseek41_hc::encode_post(
        DEEPSEEK41_SERVED_HC_KERNELS[3],
        encoder,
        registry,
        device,
        x,
        residual,
        post,
        comb,
        output,
        n_tokens,
        n_embd,
    )
}
