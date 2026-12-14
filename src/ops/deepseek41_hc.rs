//! Ordered four-stream Hyper-Connections for the V4.1 full-forward diagnostic.
//! Inputs and outputs are contiguous F32. Activations carry BF16 values; only
//! the completed pre/post activations round to BF16. Coefficients remain F32.
//! Supply finite data and disjoint storage, including across separate mappings.
//! Arithmetic overflow propagates as nonfinite output, never a zero activation.
//! Each dispatch includes its output barrier.

use metal::{ComputePipelineState, MTLSize};

use super::deepseek41::validate;
use crate::encoder::{as_bytes, CapturedOpKind, KernelArg};
use crate::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice, MlxError, Result};

const SPLIT: &str = "deepseek41_hc_split_sinkhorn_f32";
const DRAFT_SPLIT: &str = "deepseek41_hc_dspark_split_sinkhorn_f32";
const PRE: &str = "deepseek41_hc_pre_f32";
const POST: &str = "deepseek41_hc_post_f32";
const VECTOR_THREADS: u64 = 128;

pub const DEEPSEEK41_HC_KERNELS: [&str; 3] = [SPLIT, PRE, POST];
pub static DEEPSEEK41_HC_SHADER_SOURCE: &str = concat!(
    "/*\n",
    include_str!("../../LICENSE-BOOST-sleef"),
    "*/\n",
    include_str!("../shaders/deepseek41_exp.h"),
    include_str!("../shaders/deepseek41_hc.metal")
);

pub fn register(registry: &mut KernelRegistry) {
    for name in DEEPSEEK41_HC_KERNELS.into_iter().chain([DRAFT_SPLIT]) {
        registry.register_source(name, DEEPSEEK41_HC_SHADER_SOURCE);
    }
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_hc: {message}"))
}

pub(super) fn prepare<'a, const N: usize>(
    encoder: &mut CommandEncoder,
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    kernel: &str,
    threads: u64,
    inputs: usize,
    buffers: [(&MlxBuffer, &[usize]); N],
) -> Result<&'a ComputePipelineState> {
    prepare_typed(
        encoder,
        registry,
        device,
        kernel,
        threads,
        inputs,
        buffers.map(|(buf, shape)| (buf, DType::F32, shape)),
    )
}

pub(super) fn prepare_typed<'a, const N: usize>(
    encoder: &mut CommandEncoder,
    registry: &'a mut KernelRegistry,
    device: &MlxDevice,
    kernel: &str,
    threads: u64,
    inputs: usize,
    buffers: [(&MlxBuffer, DType, &[usize]); N],
) -> Result<&'a ComputePipelineState> {
    let mut ranges = [(0, 0); N];
    for (i, (buf, dtype, shape)) in buffers.into_iter().enumerate() {
        if shape.contains(&0) {
            return Err(invalid("token count and embedding width must be positive"));
        }
        let (start, end) = validate(buf, dtype, shape, i >= inputs)?;
        if ranges[..i].iter().any(|&(a, b)| start < b && a < end) {
            return Err(invalid("overlapping buffer ranges"));
        }
        ranges[i] = (start, end);
    }
    let pipeline = registry.get_pipeline(kernel, device.metal_device())?;
    if pipeline.thread_execution_width() != 32
        || pipeline.max_total_threads_per_threadgroup() < threads
    {
        return Err(invalid("unsupported threadgroup geometry"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(ranges[..inputs].to_vec(), ranges[inputs..].to_vec());
    }
    Ok(pipeline)
}

/// Split `[tokens, 24]` mixes using `[3]` scales and `[24]` biases. Produce
/// `[tokens, 4]` pre and post weights and `[tokens, source, destination]`
/// combination matrices with 20 Sinkhorn iterations and epsilon 1e-6.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_hc_split_sinkhorn(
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
    encode_split_sinkhorn(
        SPLIT, encoder, registry, device, mixes, scale, base, pre, post, comb, n_tokens,
    )
}

/// As [`dispatch_hc_split_sinkhorn`], for a single DSpark block. Unlike
/// serial target rows, its four-lane gates are contiguous across tokens.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_hc_dspark_split_sinkhorn(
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
    let kernel = match n_tokens {
        2 => SPLIT,
        5 => DRAFT_SPLIT,
        _ => return Err(invalid("expected a two- or five-token DSpark block")),
    };
    encode_split_sinkhorn(
        kernel, encoder, registry, device, mixes, scale, base, pre, post, comb, n_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_split_sinkhorn(
    kernel: &str,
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
    encode_split_unfenced(
        kernel, encoder, registry, device, mixes, scale, base, pre, post, comb, n_tokens,
    )?;
    encoder.memory_barrier();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_split_unfenced(
    kernel: &str,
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
    let t = n_tokens as usize;
    let pipeline = prepare(
        encoder,
        registry,
        device,
        kernel,
        32,
        3,
        [
            (mixes, &[t, 24]),
            (scale, &[3]),
            (base, &[24]),
            (pre, &[t, 4]),
            (post, &[t, 4]),
            (comb, &[t, 4, 4]),
        ],
    )?;
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(mixes)),
            (1, KernelArg::Buffer(scale)),
            (2, KernelArg::Buffer(base)),
            (3, KernelArg::Buffer(pre)),
            (4, KernelArg::Buffer(post)),
            (5, KernelArg::Buffer(comb)),
        ],
        MTLSize::new(n_tokens.into(), 1, 1),
        MTLSize::new(32, 1, 1),
    );
    Ok(())
}

/// Collapse `[tokens, 4, width]` activations with `[tokens, 4]` pre weights
/// into `[tokens, width]`, summing independently rounded products in lane order.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_hc_pre(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weights: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: u32,
    n_embd: u32,
) -> Result<()> {
    encode_pre(
        PRE, DType::F32, encoder, registry, device, x, weights, output, n_tokens, n_embd,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_pre(
    kernel: &str,
    stream: DType,
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    x: &MlxBuffer,
    weights: &MlxBuffer,
    output: &MlxBuffer,
    n_tokens: u32,
    n_embd: u32,
) -> Result<()> {
    let (t, d) = (n_tokens as usize, n_embd as usize);
    let pipeline = prepare_typed(
        encoder,
        registry,
        device,
        kernel,
        VECTOR_THREADS,
        2,
        [
            (x, stream, &[t, 4, d]),
            (weights, DType::F32, &[t, 4]),
            (output, DType::F32, &[t, d]),
        ],
    )?;
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&n_embd))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(weights)),
            (3, KernelArg::Buffer(output)),
        ],
        MTLSize::new(
            u64::from(n_embd).div_ceil(VECTOR_THREADS),
            n_tokens.into(),
            1,
        ),
        MTLSize::new(VECTOR_THREADS, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Expand `[tokens, width]` sublayer activations using `[tokens, 4]` post
/// weights. Add the ordered mix of `[tokens, 4, width]` residuals using
/// `[tokens, source, destination]` comb. Output is `[tokens, 4, width]`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_hc_post(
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
    encode_post(
        POST, DType::F32, encoder, registry, device, x, residual, post, comb, output, n_tokens,
        n_embd,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_post(
    kernel: &str,
    stream: DType,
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
    let (t, d) = (n_tokens as usize, n_embd as usize);
    let pipeline = prepare_typed(
        encoder,
        registry,
        device,
        kernel,
        VECTOR_THREADS,
        4,
        [
            (x, DType::F32, &[t, d]),
            (residual, stream, &[t, 4, d]),
            (post, DType::F32, &[t, 4]),
            (comb, DType::F32, &[t, 4, 4]),
            (output, stream, &[t, 4, d]),
        ],
    )?;
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&n_embd))),
            (1, KernelArg::Buffer(x)),
            (2, KernelArg::Buffer(residual)),
            (3, KernelArg::Buffer(post)),
            (4, KernelArg::Buffer(comb)),
            (5, KernelArg::Buffer(output)),
        ],
        MTLSize::new(
            u64::from(n_embd).div_ceil(VECTOR_THREADS),
            n_tokens.into(),
            1,
        ),
        MTLSize::new(VECTOR_THREADS, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}
