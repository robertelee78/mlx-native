//! Served HC for a steered prompt whose four streams stay in BF16. A GLP
//! projection leaves unrounded values, so the streams keep what the expansion
//! rounded, and one F32 coefficient per row stands beside them. Each reader
//! subtracts `coeff * direction` itself. The values, the order of every sum
//! and each rounding are those of the separate F32 steps.
use super::deepseek41::validate;
use super::deepseek41_served_hc::{dispatch_served_hc_post, ServedHcSteer};
use super::deepseek41_served_norm::CollapseNormOutput;
use crate::encoder::{as_bytes, CapturedOpKind, KernelArg};
use crate::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result};
use metal::{ComputePipelineState, MTLSize};

const DOT: &str = "deepseek41_served_hc_held_dot";
const NORM: [&str; 3] = [
    "deepseek41_served_hc_held_norm",
    "deepseek41_served_hc_held_norm_bf16",
    "deepseek41_served_hc_held_norm_both",
];
const EXPAND: &str = "deepseek41_served_hc_held_expand";
const UPDATE: [&str; 2] = [
    "deepseek41_served_hc_held_expand_update_first",
    "deepseek41_served_hc_held_expand_update",
];
const COEFF: [&str; 4] = [
    "deepseek41_served_hc_held_coeff_update",
    "deepseek41_served_hc_held_coeff_streams",
    "deepseek41_served_hc_held_coeff_lifted",
    "deepseek41_served_hc_held_coeff_row",
];
const SETTLE: [&str; 2] = [
    "deepseek41_served_hc_held_settle",
    "deepseek41_served_hc_held_settle_bf16",
];
const WIDTH: usize = 5120;

pub(super) fn register(registry: &mut KernelRegistry) {
    for kernel in [DOT, EXPAND]
        .into_iter()
        .chain(NORM)
        .chain(UPDATE)
        .chain(COEFF)
        .chain(SETTLE)
    {
        registry.register_source(
            kernel,
            include_str!("../shaders/deepseek41_served_hc_steer.metal"),
        );
    }
}

/// What the readers of a `[rows,4,5120]` BF16 stream still have to subtract:
/// `coeff[row] * direction`. The F32 direction is `[1,5120]` for all four
/// streams alike, or `[1,20480]` over them; `coeff` is `[rows]`.
#[derive(Clone, Copy)]
pub struct ServedHcHeld<'a> {
    pub direction: &'a MlxBuffer,
    pub coeff: &'a MlxBuffer,
}

/// The steering that [`dispatch_served_hc_held_post`] does in its step. Each
/// writes the `[rows]` coefficients to its second field.
#[derive(Clone, Copy)]
pub enum HeldSteer<'a> {
    None,
    /// The update before the expansion. Nothing is left to subtract after it.
    Update(ServedHcSteer<'a>, &'a MlxBuffer),
    /// The expanded streams by their mean.
    Streams(ServedHcSteer<'a>, &'a MlxBuffer),
    /// What the update adds to the streams, with a direction over all four.
    Lifted(ServedHcSteer<'a>, &'a MlxBuffer),
    /// The expanded streams as one row of 20,480.
    Row(ServedHcSteer<'a>, &'a MlxBuffer),
}

type Arg<'a> = (&'a MlxBuffer, DType, &'a [usize]);

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("served HC held streams: {message}"))
}

fn params(rows: usize, span: usize, relu: bool, epsilon: f32) -> [u32; 5] {
    [
        rows as u32,
        WIDTH as u32,
        span as u32,
        u32::from(relu),
        epsilon.to_bits(),
    ]
}

fn rows(x: &MlxBuffer) -> Result<usize> {
    match *x.shape() {
        [rows, 4, WIDTH] if rows > 0 && rows <= u32::MAX as usize / (4 * WIDTH) => Ok(rows),
        _ => Err(invalid("expected streams [rows,4,5120]")),
    }
}

fn span(direction: &MlxBuffer) -> Result<usize> {
    match *direction.shape() {
        [1, WIDTH] => Ok(0),
        [1, w] if w == 4 * WIDTH => Ok(WIDTH),
        _ => Err(invalid("expected one direction of 5120 or 20480 values")),
    }
}

/// Inputs may share memory with each other, an output with nothing.
fn prepare<'r>(
    encoder: &mut CommandEncoder,
    registry: &'r mut KernelRegistry,
    device: &MlxDevice,
    kernel: &str,
    threads: u64,
    inputs: &[Arg<'_>],
    outputs: &[Arg<'_>],
) -> Result<&'r ComputePipelineState> {
    let check = |args: &[Arg<'_>], write| {
        args.iter()
            .map(|&(buffer, dtype, shape)| validate(buffer, dtype, shape, write))
            .collect::<Result<Vec<_>>>()
    };
    let (reads, writes) = (check(inputs, false)?, check(outputs, true)?);
    for (i, &(a, b)) in writes.iter().enumerate() {
        if reads
            .iter()
            .chain(&writes[..i])
            .any(|&(c, d)| a < d && c < b)
        {
            return Err(invalid("output overlaps an operand"));
        }
    }
    let pipeline = registry.get_pipeline(kernel, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
    {
        return Err(invalid("unsupported threadgroup geometry"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(reads, writes);
    }
    Ok(pipeline)
}

/// `dispatch_served_hc_dot` of the steered streams.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_held_dot(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    held: ServedHcHeld<'_>,
    weight: &MlxBuffer,
    mixes: &MlxBuffer,
    epsilon: f32,
) -> Result<()> {
    let n = rows(x)?;
    let span = span(held.direction)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(invalid("invalid epsilon"));
    }
    let inputs = [
        (x, DType::BF16, &[n, 4, WIDTH][..]),
        (weight, DType::F32, &[24, 4 * WIDTH]),
        (held.coeff, DType::F32, &[n]),
        (held.direction, DType::F32, held.direction.shape()),
    ];
    let outputs = [(mixes, DType::F32, &[n, 24][..])];
    let kernel = prepare(encoder, registry, device, DOT, 1024, &inputs, &outputs)?;
    let params = params(n, span, false, epsilon);
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weight)),
            (3, KernelArg::Buffer(mixes)),
            (4, KernelArg::Buffer(held.coeff)),
            (5, KernelArg::Buffer(held.direction)),
        ],
        MTLSize::new(4, n.div_ceil(4) as u64, 1),
        MTLSize::new(1024, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// `dispatch_deepseek41_served_collapse_norm_into` of the steered streams.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_held_norm(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    held: ServedHcHeld<'_>,
    pre: &MlxBuffer,
    weight: &MlxBuffer,
    output: CollapseNormOutput<'_>,
    epsilon: f32,
) -> Result<()> {
    let n = rows(x)?;
    let span = span(held.direction)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(invalid("invalid epsilon"));
    }
    let shape = &[n, WIDTH][..];
    let (kernel, outputs) = match output {
        CollapseNormOutput::F32(wide) => (NORM[0], vec![(wide, DType::F32, shape)]),
        CollapseNormOutput::Bf16(narrow) => (NORM[1], vec![(narrow, DType::BF16, shape)]),
        CollapseNormOutput::Both(wide, narrow) => (
            NORM[2],
            vec![(wide, DType::F32, shape), (narrow, DType::BF16, shape)],
        ),
    };
    let inputs = [
        (x, DType::BF16, &[n, 4, WIDTH][..]),
        (pre, DType::F32, &[n, 4]),
        (weight, DType::F32, &[WIDTH]),
        (held.coeff, DType::F32, &[n]),
        (held.direction, DType::F32, held.direction.shape()),
    ];
    // A kernel with one output does not touch the other binding.
    let (wide, narrow) = (outputs[0].0, outputs[outputs.len() - 1].0);
    let kernel = prepare(encoder, registry, device, kernel, 1024, &inputs, &outputs)?;
    let params = params(n, span, false, epsilon);
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(pre)),
            (3, KernelArg::Buffer(weight)),
            (4, KernelArg::Buffer(wide)),
            (5, KernelArg::Buffer(narrow)),
            (6, KernelArg::Buffer(held.coeff)),
            (7, KernelArg::Buffer(held.direction)),
        ],
        MTLSize::new(n.div_ceil(4) as u64, 1, 1),
        MTLSize::new(1024, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// `dispatch_served_hc_post` from BF16 streams to BF16 streams, with the
/// steering of this step. `held` belongs to `residual`; without it the
/// residual holds its final values.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_served_hc_held_post(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    y: &MlxBuffer,
    residual: &MlxBuffer,
    held: Option<ServedHcHeld<'_>>,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    output: &MlxBuffer,
    steer: HeldSteer<'_>,
) -> Result<()> {
    let coefficients =
        |encoder: &mut CommandEncoder, registry: &mut KernelRegistry, kernel, steer, coeff| {
            held_coefficients(
                encoder, registry, device, kernel, y, post, output, steer, coeff,
            )
        };
    let mut update = None;
    match steer {
        HeldSteer::Update(steer, coeff) => {
            coefficients(encoder, registry, 0, steer, coeff)?;
            encoder.memory_barrier();
            update = Some((steer.direction, coeff));
        }
        // They depend on the update only, and the expansion not on them.
        HeldSteer::Lifted(steer, coeff) => coefficients(encoder, registry, 2, steer, coeff)?,
        _ => {}
    }
    held_expand(
        encoder, registry, device, y, residual, held, post, comb, output, update,
    )?;
    encoder.memory_barrier();
    match steer {
        HeldSteer::Streams(steer, coeff) => coefficients(encoder, registry, 1, steer, coeff)?,
        HeldSteer::Row(steer, coeff) => coefficients(encoder, registry, 3, steer, coeff)?,
        _ => return Ok(()),
    }
    encoder.memory_barrier();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn held_expand(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    y: &MlxBuffer,
    residual: &MlxBuffer,
    held: Option<ServedHcHeld<'_>>,
    post: &MlxBuffer,
    comb: &MlxBuffer,
    output: &MlxBuffer,
    update: Option<(&MlxBuffer, &MlxBuffer)>,
) -> Result<()> {
    let n = rows(residual)?;
    let kernel = match (update, &held) {
        (None, None) => {
            return dispatch_served_hc_post(
                encoder,
                registry,
                device,
                y,
                residual,
                post,
                comb,
                output,
                n as u32,
                WIDTH as u32,
            )
        }
        (None, Some(_)) => EXPAND,
        (Some(_), held) => UPDATE[usize::from(held.is_some())],
    };
    let (y_shape, streams, four, sixteen, each) =
        ([n, WIDTH], [n, 4, WIDTH], [n, 4], [n, 4, 4], [n]);
    let mut inputs = vec![
        (y, DType::F32, &y_shape[..]),
        (residual, DType::BF16, &streams),
        (post, DType::F32, &four),
        (comb, DType::F32, &sixteen),
    ];
    let mut args = vec![
        (1, KernelArg::Buffer(y)),
        (2, KernelArg::Buffer(residual)),
        (3, KernelArg::Buffer(post)),
        (4, KernelArg::Buffer(comb)),
        (5, KernelArg::Buffer(output)),
    ];
    if let Some((direction, coeff)) = update {
        inputs.extend([
            (direction, DType::F32, &[1, WIDTH][..]),
            (coeff, DType::F32, &each),
        ]);
        args.extend([
            (6, KernelArg::Buffer(direction)),
            (10, KernelArg::Buffer(coeff)),
        ]);
    }
    let mut step = 0;
    if let Some(held) = &held {
        step = span(held.direction)?;
        inputs.extend([
            (held.coeff, DType::F32, &each[..]),
            (held.direction, DType::F32, held.direction.shape()),
        ]);
        args.extend([
            (11, KernelArg::Buffer(held.coeff)),
            (12, KernelArg::Buffer(held.direction)),
        ]);
    }
    let params = params(n, step, false, 1.0);
    args.push((0, KernelArg::Bytes(as_bytes(&params))));
    let outputs = [(output, DType::BF16, &streams[..])];
    let kernel = prepare(encoder, registry, device, kernel, 128, &inputs, &outputs)?;
    encoder.encode_with_args(
        kernel,
        &args,
        MTLSize::new(WIDTH as u64, n.div_ceil(4) as u64, 1),
        MTLSize::new(128, 1, 1),
    );
    Ok(())
}

/// The caller fences. `which` counts the kernels of `COEFF`.
#[allow(clippy::too_many_arguments)]
fn held_coefficients(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    which: usize,
    y: &MlxBuffer,
    post: &MlxBuffer,
    streams: &MlxBuffer,
    steer: ServedHcSteer<'_>,
    coeff: &MlxBuffer,
) -> Result<()> {
    let n = rows(streams)?;
    let probe = steer.probe.unwrap_or(steer.direction);
    let width = if which < 2 { WIDTH } else { 4 * WIDTH };
    let (y_shape, stream_shape, four) = ([n, WIDTH], [n, 4, WIDTH], [n, 4]);
    let source = match which {
        0 | 2 => (y, DType::F32, &y_shape[..]),
        _ => (streams, DType::BF16, &stream_shape[..]),
    };
    let inputs = [
        source,
        (post, DType::F32, &four),
        (probe, DType::F32, &[1, width]),
        (steer.bias, DType::F32, &[1]),
        (steer.strength, DType::F32, &[1]),
    ];
    let each = [n];
    let outputs = [(coeff, DType::F32, &each[..])];
    let kernel = prepare(
        encoder,
        registry,
        device,
        COEFF[which],
        256,
        &inputs,
        &outputs,
    )?;
    let params = params(n, 0, steer.relu, 1.0);
    encoder.encode_threadgroups_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(y)),
            (3, KernelArg::Buffer(post)),
            (5, KernelArg::Buffer(streams)),
            (7, KernelArg::Buffer(probe)),
            (8, KernelArg::Buffer(steer.bias)),
            (9, KernelArg::Buffer(steer.strength)),
            (10, KernelArg::Buffer(coeff)),
        ],
        MTLSize::new(n.div_ceil(4) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    Ok(())
}

/// Write the steered values: as F32 to `output`, or rounded to BF16 in place.
pub fn dispatch_served_hc_held_settle(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    held: ServedHcHeld<'_>,
    output: Option<&MlxBuffer>,
) -> Result<()> {
    let n = rows(x)?;
    let span = span(held.direction)?;
    let (shape, coeff_shape) = (&[n, 4, WIDTH][..], [n]);
    let mut inputs = vec![
        (held.coeff, DType::F32, &coeff_shape[..]),
        (held.direction, DType::F32, held.direction.shape()),
    ];
    let (kernel, out, dtype) = match output {
        Some(out) => {
            inputs.push((x, DType::BF16, shape));
            (SETTLE[0], out, DType::F32)
        }
        None => (SETTLE[1], x, DType::BF16),
    };
    let outputs = [(out, dtype, shape)];
    let kernel = prepare(encoder, registry, device, kernel, 1, &inputs, &outputs)?;
    let params = params(n, span, false, 1.0);
    encoder.encode_with_args(
        kernel,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(out)),
            (3, KernelArg::Buffer(held.coeff)),
            (4, KernelArg::Buffer(held.direction)),
        ],
        MTLSize::new(WIDTH as u64, n as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
