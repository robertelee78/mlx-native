//! Served Flash-1017 vision path, not the CPU oracle. Inputs and outputs
//! are BF16 values widened to F32 except for the stored projection weights.
//! Order input writes before dispatch. Outputs never alias inputs.
use super::{activation_elements, buffer, disjoint, invalid};
use crate::encoder::{CapturedOpKind, KernelArg};
use crate::ops::deepseek41::validate;
use crate::{CommandEncoder, DType, KernelRegistry, MlxBuffer, Result};
use metal::{DeviceRef, MTLSize};

const ATTENTION: &str = "deepseek41_vision_served_attention";
const LINEAR: &str = "deepseek41_vision_served_linear";
const SWIGLU: &str = "deepseek41_vision_served_swiglu";
const GELU: &str = "deepseek41_vision_served_gelu";

pub(super) fn register(registry: &mut KernelRegistry) {
    for name in [ATTENTION, LINEAR] {
        registry.register_source(
            name,
            include_str!("../../shaders/deepseek41_vision_served.metal"),
        );
    }
    for name in [SWIGLU, GELU] {
        registry.register_source(name, super::DEEPSEEK41_VISION_SHADER_SOURCE);
    }
}

fn encode(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &DeviceRef,
    name: &str,
    params: &[u32],
    inputs: &[&MlxBuffer],
    out: &MlxBuffer,
    grid: MTLSize,
    threads: u64,
) -> Result<()> {
    for input in inputs {
        disjoint(input, out)?;
    }
    if matches!(name, ATTENTION | LINEAR) && !device.name().starts_with("Apple M5") {
        return Err(invalid("served vision requires M5 tensor layout"));
    }
    let pass = registry.get_pipeline(name, device)?;
    if pass.thread_execution_width() != 32 || pass.max_total_threads_per_threadgroup() < threads {
        return Err(invalid("unsupported vision threadgroup"));
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        let range = |b: &MlxBuffer| {
            let start = b.contents_ptr() as usize + b.byte_offset() as usize;
            (start, start + b.data_byte_len())
        };
        encoder
            .set_pending_buffer_ranges(inputs.iter().map(|b| range(b)).collect(), vec![range(out)]);
    }
    let mut args = [
        (0, KernelArg::Bytes(bytemuck::cast_slice(params))),
        (1, KernelArg::Buffer(inputs[0])),
        (2, KernelArg::Buffer(out)),
        (3, KernelArg::Buffer(out)),
        (4, KernelArg::Buffer(out)),
    ];
    for (idx, b) in inputs.iter().enumerate().skip(1) {
        args[idx + 1].1 = KernelArg::Buffer(b);
    }
    encoder.encode_threadgroups_with_args(
        pass,
        &args[..inputs.len() + 2],
        grid,
        MTLSize::new(threads, 1, 1),
    );
    encoder.memory_barrier();
    Ok(())
}

/// Full non-causal 16-head attention. Q, K, V and output: `[rows,1024]`.
/// Three inputs are separate token-major matrices, Q/K already rotated.
pub fn attention(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &DeviceRef,
    qkv: [&MlxBuffer; 3],
    out: &MlxBuffer,
) -> Result<()> {
    let &[rows, 1024] = out.shape() else {
        return Err(invalid("expected [rows,1024] output"));
    };
    if !(1..=9216).contains(&rows) {
        return Err(invalid("invalid patch rows"));
    }
    for x in qkv {
        validate(x, DType::F32, out.shape(), false)?;
    }
    validate(out, DType::F32, out.shape(), true)?;
    encode(
        encoder,
        registry,
        device,
        ATTENTION,
        &[rows as u32],
        &qkv,
        out,
        MTLSize::new(rows.div_ceil(64) as u64, 16, 1),
        128,
    )
}

/// Regular matrix projections of the 14x14 RGB tower and 3x3 aligner.
/// `x=[M,K]`, `w=[N,K]`, optional `bias=[N]` and `out=[M,N]`.
/// The patch kernel accepts F32 storage; any bias is added *after* rounding.
pub fn linear(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &DeviceRef,
    x: &MlxBuffer,
    w: &MlxBuffer,
    bias: Option<&MlxBuffer>,
    out: &MlxBuffer,
) -> Result<()> {
    let (&[m, k], &[n, _]) = (x.shape(), w.shape()) else {
        return Err(invalid("expected matrices"));
    };
    if !(1..=9216).contains(&m)
        || !matches!(
            (k, n),
            (588, 1024) | (1024, 3072 | 1024 | 2816) | (2816, 1024) | (9216 | 5120, 5120)
        )
    {
        return Err(invalid("unsupported projection geometry"));
    }
    let format = match w.dtype() {
        DType::BF16 => 0,
        DType::F16 => 1,
        DType::F32 => 2,
        _ => return Err(invalid("unsupported vision weight type")),
    };
    validate(x, DType::F32, &[m, k], false)?;
    validate(w, w.dtype(), &[n, k], false)?;
    validate(out, DType::F32, &[m, n], true)?;
    if let Some(b) = bias {
        validate(b, DType::F32, &[n], false)?;
    }
    encode(
        encoder,
        registry,
        device,
        LINEAR,
        &[
            m as u32,
            k as u32,
            n as u32,
            format,
            u32::from(bias.is_some()),
        ],
        &[x, w, bias.unwrap_or(x)],
        out,
        MTLSize::new((n / 32) as u64, m.div_ceil(16) as u64, 1),
        32,
    )
}

/// Stable BF16 sigmoid, BF16 SiLU and BF16 gated product.
pub fn swiglu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &DeviceRef,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    let n = activation_elements(gate, out)?;
    buffer(up, n, false)?;
    encode(
        encoder,
        registry,
        device,
        SWIGLU,
        &[n],
        &[gate, up],
        out,
        MTLSize::new(n.div_ceil(256) as u64, 1, 1),
        256,
    )
}

/// Aligner erf GELU with all intermediate BF16 boundaries.
pub fn gelu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &DeviceRef,
    x: &MlxBuffer,
    out: &MlxBuffer,
) -> Result<()> {
    let n = activation_elements(x, out)?;
    encode(
        encoder,
        registry,
        device,
        GELU,
        &[n],
        &[x],
        out,
        MTLSize::new(n.div_ceil(256) as u64, 1, 1),
        256,
    )
}
