//! Flash-1017 served HC. Wide four-stream activations may use BF16 or
//! F32 storage; controls, collapsed values and sublayer updates stay F32.
use super::deepseek41_hc::{prepare, prepare_typed};
use super::deepseek41_served_qmv::DEEPSEEK41_SERVED_JOINT_ROWS;
use crate::encoder::{as_bytes, KernelArg};
use crate::{
    CommandEncoder, DType, GraphSession, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result,
};
use metal::MTLSize;

pub const DEEPSEEK41_SERVED_HC_KERNELS: [&str; 4] = [
    "deepseek41_served_hc_dot",
    "deepseek41_served_hc_split",
    "deepseek41_served_hc_collapse",
    "deepseek41_served_hc_expand",
];
const DECODE_DOT: &str = "deepseek41_served_hc_decode_dot";
const DECODE_FIXED: &str = "deepseek41_served_hc_decode_fixed";
const DECODE_PAIR: &str = "deepseek41_served_hc_decode_pair";
const DECODE_INPUT: &str = "deepseek41_served_hc_decode_input";
pub(super) const DECODE_ROUTER: &str = "deepseek41_served_hc_decode_router";
const DECODE_SPLIT: &str = "deepseek41_served_hc_decode_split";
const BF16_DOT: &str = "deepseek41_served_hc_dot_bf16";
const BF16_PRE: &str = "deepseek41_served_hc_collapse_bf16";
const BF16_POST: &str = "deepseek41_served_hc_expand_bf16";
const STEER: [&str; 4] = [
    "deepseek41_served_hc_steer_update",
    "deepseek41_served_hc_steer_update_bf16",
    "deepseek41_served_hc_steer_streams",
    "deepseek41_served_hc_steer_streams_bf16",
];

pub fn register(registry: &mut KernelRegistry) {
    for kernel in
        DEEPSEEK41_SERVED_HC_KERNELS
            .into_iter()
            .chain([DECODE_DOT, DECODE_INPUT, DECODE_ROUTER, DECODE_SPLIT])
            .chain([DECODE_FIXED, DECODE_PAIR])
            .chain([BF16_DOT, BF16_PRE, BF16_POST])
    {
        registry.register_source(
            kernel,
            include_str!("../shaders/deepseek41_served_hc.metal"),
        );
    }
    for kernel in STEER {
        registry.register_source(
            kernel,
            include_str!("../shaders/deepseek41_served_hc_steer.metal"),
        );
    }
    super::deepseek41_served_hc_held::register(registry);
}

fn stream_kernel(
    stream: &MlxBuffer,
    wide: &'static str,
    compact: &'static str,
) -> Result<&'static str> {
    match stream.dtype() {
        DType::F32 => Ok(wide),
        DType::BF16 => Ok(compact),
        _ => Err(MlxError::InvalidArgument(
            "expected F32 or BF16 HC stream".into(),
        )),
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
    let kernel = prepare_typed(
        encoder,
        registry,
        device,
        stream_kernel(x, DEEPSEEK41_SERVED_HC_KERNELS[0], BF16_DOT)?,
        1024,
        2,
        [
            (x, x.dtype(), &[rows, 4, width]),
            (weight, DType::F32, &[24, 4 * width]),
            (mixes, DType::F32, &[rows, 24]),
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
    if width != 5120 || !(1..=DEEPSEEK41_SERVED_JOINT_ROWS).contains(&rows) || !epsilon.is_finite() || epsilon <= 0. {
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
    // Two columns share stream reads at 2 and 4 rows. Keep one group
    // per column for the other widths, plus one independent collapse.
    let (name, groups) = match rows {
        2 | 4 if crate::tuned_m5(&device.name()) => (DECODE_PAIR, 13),
        3 | 5.. if crate::tuned_m5(&device.name()) => (DECODE_FIXED, 25),
        _ => (DECODE_INPUT, 25),
    };
    let kernel = prepare(
        encoder,
        registry,
        device,
        name,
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
        MTLSize::new(groups, rows as u64, 1),
        MTLSize::new(640, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Short target control projection for 1..=12 rows of four 5120-wide streams.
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

/// Split a single target row, letting independent work overlap the Sinkhorn iterations.
/// Unlike the standalone splits, the graph owns the output barrier: register later
/// accesses with `barrier_between` or call `barrier` before untracked access.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_split_one(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    mixes: &MlxBuffer,
    scale: &MlxBuffer,
    base: &MlxBuffer,
    pre: &MlxBuffer,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    ffn: bool,
) -> Result<()> {
    dispatch_served_hc_split_tracked(
        session, registry, device, mixes, scale, base, pre, post, comb, 1, ffn,
    )
}

/// Split 1..=12 target rows. Only independent projections may overlap the
/// split. Track every dependent read or reuse with `barrier_between`, or
/// fence the session before untracked access.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_split_tracked(
    session: &mut GraphSession<'_>,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    mixes: &MlxBuffer,
    scale: &MlxBuffer,
    base: &MlxBuffer,
    pre: &MlxBuffer,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    rows: u32,
    ffn: bool,
) -> Result<()> {
    if !(1..=DEEPSEEK41_SERVED_JOINT_ROWS as u32).contains(&rows) {
        return Err(MlxError::InvalidArgument(
            "expected 1..=12 HC split rows".into(),
        ));
    }
    let kernel = if ffn {
        DECODE_SPLIT
    } else {
        DEEPSEEK41_SERVED_HC_KERNELS[1]
    };
    session.barrier_between(&[mixes, scale, base], &[pre, post, comb]);
    super::deepseek41_hc::encode_split_unfenced(
        kernel,
        session.encoder_mut(),
        registry,
        device,
        mixes,
        scale,
        base,
        pre,
        post,
        comb,
        rows,
    )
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
    if !(1..=DEEPSEEK41_SERVED_JOINT_ROWS as u32).contains(&n_tokens) {
        return Err(MlxError::InvalidArgument("expected 1..=12 FFN rows".into()));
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
        stream_kernel(x, DEEPSEEK41_SERVED_HC_KERNELS[2], BF16_PRE)?,
        x.dtype(),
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
/// Residual and output must use the same storage dtype and be disjoint.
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
        stream_kernel(residual, DEEPSEEK41_SERVED_HC_KERNELS[3], BF16_POST)?,
        residual.dtype(),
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

/// One GLP direction for [`dispatch_served_hc_post_steered`]: `[1,width]`
/// direction and probe, `[1]` bias and strength, all F32. Strength zero steers
/// nothing.
#[derive(Clone, Copy)]
pub struct ServedHcSteer<'a> {
    pub direction: &'a MlxBuffer,
    /// A buffer of its own; the direction itself when absent.
    pub probe: Option<&'a MlxBuffer>,
    pub bias: &'a MlxBuffer,
    pub strength: &'a MlxBuffer,
    pub relu: bool,
    /// Steer the four expanded streams by their mean, not the update before.
    pub streams: bool,
}

/// Widest update the joined kernel holds in its threads.
pub const SERVED_HC_STEER_MAX_WIDTH: usize = 5120;

/// [`dispatch_served_hc_post`] joined with a rank-one
/// `dispatch_glp_projection`, bit for bit. `x` keeps its unsteered values.
/// Steering the update may store its rounded `output` in BF16, and steering
/// the streams may read a `residual` stored so; everything else is F32.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_post_steered(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    residual: &MlxBuffer,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    output: &MlxBuffer,
    steer: ServedHcSteer<'_>,
    n_tokens: u32,
    n_embd: u32,
) -> Result<()> {
    let invalid = |m: &str| MlxError::InvalidArgument(format!("served HC steering: {m}"));
    let (t, d) = (n_tokens as usize, n_embd as usize);
    if d > SERVED_HC_STEER_MAX_WIDTH {
        return Err(invalid("update too wide"));
    }
    let (kernel, stored, written) = match (steer.streams, residual.dtype(), output.dtype()) {
        (false, DType::F32, DType::BF16) => (STEER[1], DType::F32, DType::BF16),
        (true, DType::BF16, DType::F32) => (STEER[3], DType::BF16, DType::F32),
        (streams, ..) => (STEER[2 * usize::from(streams)], DType::F32, DType::F32),
    };
    let float = DType::F32;
    let x_arg = (x, float, &[t, d][..]);
    let residual_arg = (residual, stored, &[t, 4, d][..]);
    let post_arg = (post, float, &[t, 4][..]);
    let comb_arg = (comb, float, &[t, 4, 4][..]);
    let direction_arg = (steer.direction, float, &[1, d][..]);
    let bias_arg = (steer.bias, float, &[1][..]);
    let strength_arg = (steer.strength, float, &[1][..]);
    let output_arg = (output, written, &[t, 4, d][..]);
    let pipeline = match steer.probe {
        None => prepare_typed(
            encoder,
            registry,
            device,
            kernel,
            256,
            7,
            [
                x_arg,
                residual_arg,
                post_arg,
                comb_arg,
                direction_arg,
                bias_arg,
                strength_arg,
                output_arg,
            ],
        ),
        Some(probe) => prepare_typed(
            encoder,
            registry,
            device,
            kernel,
            256,
            8,
            [
                x_arg,
                residual_arg,
                post_arg,
                comb_arg,
                direction_arg,
                bias_arg,
                strength_arg,
                (probe, float, &[1, d][..]),
                output_arg,
            ],
        ),
    }?;
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (
                0,
                KernelArg::Bytes(as_bytes(&[n_embd, u32::from(steer.relu)])),
            ),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(residual)),
            (3, KernelArg::Buffer(post)),
            (4, KernelArg::Buffer(comb)),
            (5, KernelArg::Buffer(output)),
            (6, KernelArg::Buffer(steer.direction)),
            (7, KernelArg::Buffer(steer.probe.unwrap_or(steer.direction))),
            (8, KernelArg::Buffer(steer.bias)),
            (9, KernelArg::Buffer(steer.strength)),
        ],
        MTLSize::new(n_tokens.into(), 1, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// F32 four-stream update fused into a singleton Flash projection. The raw
/// rounded projection is still written; all four views must be disjoint.
#[derive(Clone, Copy)]
pub struct ServedHcExpand<'a> {
    pub residual: &'a MlxBuffer,
    pub post: &'a MlxBuffer,
    pub comb: &'a MlxBuffer,
    pub stream: &'a MlxBuffer,
}

type Span = (usize, usize);

impl ServedHcExpand<'_> {
    pub(crate) fn ranges(
        self,
        rows: usize,
        hidden: usize,
        inputs: &[Span],
        outputs: &[Span],
    ) -> Result<[Span; 4]> {
        use super::deepseek41::validate;
        let ranges = [
            validate(self.residual, DType::F32, &[rows, 4, hidden], false)?,
            validate(self.post, DType::F32, &[rows, 4], false)?,
            validate(self.comb, DType::F32, &[rows, 4, 4], false)?,
            validate(self.stream, DType::F32, &[rows, 4, hidden], true)?,
        ];
        for (i, &(a, b)) in ranges.iter().enumerate() {
            if inputs
                .iter()
                .chain(outputs)
                .chain(&ranges[..i])
                .any(|&(c, d)| a < d && c < b)
            {
                return Err(MlxError::InvalidArgument("overlapping HC expansion".into()));
            }
        }
        Ok(ranges)
    }

    pub(crate) fn capture(
        encoder: &mut CommandEncoder,
        inputs: &[Span],
        outputs: &[Span],
        expansion: Option<[Span; 4]>,
    ) {
        if encoder.is_capturing() {
            let mut reads = Vec::with_capacity(inputs.len() + 3 * usize::from(expansion.is_some()));
            let mut writes = Vec::with_capacity(outputs.len() + usize::from(expansion.is_some()));
            reads.extend_from_slice(inputs);
            writes.extend_from_slice(outputs);
            if let Some([residual, post, comb, stream]) = expansion {
                reads.extend([residual, post, comb]);
                writes.push(stream);
            }
            encoder.set_pending_buffer_ranges(reads, writes);
        }
    }
}
