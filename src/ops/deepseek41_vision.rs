//! Missing operation-level contracts from official DeepSeek-V4.1 vision.py.
//!
//! Authority: checkpoint 08c8657f02291e11b6f6b63e0e16014f8e748518,
//! vision.py SHA-256 5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c.
//! This is not a vision graph or a model-admission API. Use `served` for the
//! separately rounded Flash-1017 inference graph.
//!
//! All activation storage here is contiguous F32. Logical BF16 inputs must
//! already be BF16-rounded and widened; inputs are never implicitly rounded.
//! `ActivationPrecision::Bf16` rounds completed producers RNE to BF16 and
//! widens exactly, following the existing activation-precision convention.
//! All outputs must be disjoint from inputs, including overlapping views.
//! Dispatches allocate no buffers or scratch and do not submit commands.

pub mod served;

use metal::MTLSize;

use super::ActivationPrecision;
use crate::encoder::{as_bytes, CapturedOpKind, KernelArg};
use crate::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxError, Result};

pub static DEEPSEEK41_VISION_SHADER_SOURCE: &str =
    include_str!("../shaders/deepseek41_vision.metal");

pub fn register(registry: &mut KernelRegistry) {
    served::register(registry);
    for name in [
        "deepseek41_vision_rope_f32",
        "deepseek41_vision_unfold3x3_f32",
        "deepseek41_vision_gelu_erf_f32",
        "deepseek41_vision_swiglu_bf16_f32",
    ] {
        registry.register_source(name, DEEPSEEK41_VISION_SHADER_SOURCE);
    }
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_vision: {message}"))
}

fn count(dimensions: &[u32]) -> Result<u32> {
    dimensions.iter().try_fold(1u32, |product, &dim| {
        if dim == 0 {
            return Err(invalid("dimensions must be nonzero"));
        }
        product
            .checked_mul(dim)
            .ok_or_else(|| invalid("u32 indexing overflow"))
    })
}

fn buffer(buffer: &MlxBuffer, elements: u32, write: bool) -> Result<()> {
    let end = usize::try_from(buffer.byte_offset())
        .ok()
        .and_then(|offset| offset.checked_add(buffer.data_byte_len()));
    if buffer.dtype() != DType::F32
        || buffer.element_count() != elements as usize
        || buffer.data_byte_len() < elements as usize * 4
        || buffer.byte_offset() % 4 != 0
        || end.map_or(true, |end| end > buffer.byte_len())
        || (write && !buffer.is_cpu_writable())
    {
        return Err(invalid(
            "expected an aligned, in-bounds F32 view; outputs must be writable",
        ));
    }
    Ok(())
}

fn disjoint(input: &MlxBuffer, output: &MlxBuffer) -> Result<()> {
    let a = input.contents_ptr() as usize + input.byte_offset() as usize;
    let b = output.contents_ptr() as usize + output.byte_offset() as usize;
    if a < b + output.data_byte_len() && b < a + input.data_byte_len() {
        return Err(invalid("input/output views must not overlap"));
    }
    Ok(())
}

fn precision_flag(precision: ActivationPrecision) -> u32 {
    u32::from(precision == ActivationPrecision::Bf16)
}

/// Source-grid coordinates for contiguous patch rows `[patch_count, heads, head_dim]`.
///
/// `patch_start` is the row-major global patch index of the first supplied row.
/// It permits bounded slices/corner proofs without materializing an entire grid.
/// Set it to zero and `patch_count = grid_height * grid_width` for a full image.
#[derive(Debug, Clone, Copy)]
pub struct DeepSeek41VisionRopeParams {
    pub grid_height: u32,
    pub grid_width: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub patch_start: u32,
    pub patch_count: u32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RopeGpuParams {
    width: u32,
    heads: u32,
    dim: u32,
    patch_start: u32,
    elements: u32,
    bf16: u32,
    theta: f32,
    padding: u32,
}

/// Official split-full-head RoPE, NOT Gemma's rotate-within-each-half layout.
///
/// For D=64, pairs are `(i, i+32)`: i=0..15 uses height, i=16..31
/// uses width; both use frequency `theta^(-2*(i % 16)/32)`. Arithmetic
/// is F32, with one optional BF16 boundary after each complete rotated value.
/// DS41 uses 16 heads, D=64 and theta=10000, without a fixed patch-grid size.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_vision_rope(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &metal::DeviceRef,
    input: &MlxBuffer,
    output: &MlxBuffer,
    params: &DeepSeek41VisionRopeParams,
    precision: ActivationPrecision,
) -> Result<()> {
    let patches = count(&[params.grid_height, params.grid_width])?;
    let elements = count(&[params.patch_count, params.heads, params.head_dim])?;
    if params.head_dim % 4 != 0
        || !params.theta.is_finite()
        || params.theta <= 0.0
        || params
            .patch_start
            .checked_add(params.patch_count)
            .map_or(true, |end| end > patches)
    {
        return Err(invalid("invalid RoPE dimension, theta or patch range"));
    }
    buffer(input, elements, false)?;
    buffer(output, elements, true)?;
    disjoint(input, output)?;
    let gpu = RopeGpuParams {
        width: params.grid_width,
        heads: params.heads,
        dim: params.head_dim,
        patch_start: params.patch_start,
        elements,
        bf16: precision_flag(precision),
        theta: params.theta,
        padding: 0,
    };
    let pipeline = registry.get_pipeline("deepseek41_vision_rope_f32", device)?;
    encoder.set_op_kind(CapturedOpKind::Other);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(output)),
            (2, KernelArg::Bytes(as_bytes(&gpu))),
        ],
        MTLSize::new((elements / 2) as u64, 1, 1),
        MTLSize::new(256.min((elements / 2) as u64), 1, 1),
    );
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UnfoldGpuParams {
    height: u32,
    width: u32,
    channels: u32,
    out_width: u32,
    elements: u32,
}

/// Padded nonoverlapping 3x3 unfold from `[height,width,channels]`.
///
/// Output is `[ceil(height/3)*ceil(width/3), channels*9]`, flattened
/// channel-first within each block: `channel*9 + dy*3 + dx`. Bottom/right
/// padding is positive zero. This matches permute(CHW), pad, F.unfold(3,3),
/// transpose, and is NOT a patch-major 3x3 concatenation. DS41 channels=1024.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_vision_unfold3x3(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &metal::DeviceRef,
    input: &MlxBuffer,
    output: &MlxBuffer,
    height: u32,
    width: u32,
    channels: u32,
) -> Result<()> {
    let input_elements = count(&[height, width, channels])?;
    let oh = height.div_ceil(3);
    let ow = width.div_ceil(3);
    let elements = count(&[oh, ow, channels, 9])?;
    buffer(input, input_elements, false)?;
    buffer(output, elements, true)?;
    disjoint(input, output)?;
    let gpu = UnfoldGpuParams {
        height,
        width,
        channels,
        out_width: ow,
        elements,
    };
    let pipeline = registry.get_pipeline("deepseek41_vision_unfold3x3_f32", device)?;
    encoder.set_op_kind(CapturedOpKind::Other);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(output)),
            (2, KernelArg::Bytes(as_bytes(&gpu))),
        ],
        MTLSize::new(elements as u64, 1, 1),
        MTLSize::new(256.min(elements as u64), 1, 1),
    );
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ActivationGpuParams {
    elements: u32,
    bf16: u32,
}

fn activation_elements(input: &MlxBuffer, output: &MlxBuffer) -> Result<u32> {
    let n = u32::try_from(input.element_count()).map_err(|_| invalid("u32 indexing overflow"))?;
    if n == 0 {
        return Err(invalid("activation must not be empty"));
    }
    buffer(input, n, false)?;
    buffer(output, n, true)?;
    disjoint(input, output)?;
    Ok(n)
}

/// Default PyTorch GELU: `0.5*x*(1+erf(x/sqrt(2)))`, not tanh GELU.
/// DS41 aligner width=5120. One optional BF16 rounding at the output.
pub fn dispatch_deepseek41_vision_gelu(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &metal::DeviceRef,
    input: &MlxBuffer,
    output: &MlxBuffer,
    precision: ActivationPrecision,
) -> Result<()> {
    let n = activation_elements(input, output)?;
    let gpu = ActivationGpuParams {
        elements: n,
        bf16: precision_flag(precision),
    };
    let pipeline = registry.get_pipeline("deepseek41_vision_gelu_erf_f32", device)?;
    encoder.set_op_kind(CapturedOpKind::Other);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(output)),
            (2, KernelArg::Bytes(as_bytes(&gpu))),
        ],
        MTLSize::new(n as u64, 1, 1),
        MTLSize::new(256.min(n as u64), 1, 1),
    );
    Ok(())
}

/// BF16 `F.silu(gate) * up`, preserving BOTH official producer boundaries.
///
/// Gate/up are already BF16-rounded values in F32 storage. SiLU is evaluated
/// in F32, rounded RNE to BF16, widened, multiplied by up, then rounded RNE
/// again. No clamp, expert weighting or GELU. DS41 intermediate width=2816.
/// For logical F32 use the existing generic `silu_mul::dispatch_silu_mul`.
pub fn dispatch_deepseek41_vision_swiglu_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &metal::DeviceRef,
    gate: &MlxBuffer,
    up: &MlxBuffer,
    output: &MlxBuffer,
) -> Result<()> {
    let n = activation_elements(gate, output)?;
    buffer(up, n, false)?;
    disjoint(up, output)?;
    let gpu = ActivationGpuParams {
        elements: n,
        bf16: 1,
    };
    let pipeline = registry.get_pipeline("deepseek41_vision_swiglu_bf16_f32", device)?;
    encoder.set_op_kind(CapturedOpKind::Other);
    encoder.encode_with_args(
        pipeline,
        &[
            (0, KernelArg::Buffer(gate)),
            (1, KernelArg::Buffer(up)),
            (2, KernelArg::Buffer(output)),
            (3, KernelArg::Bytes(as_bytes(&gpu))),
        ],
        MTLSize::new(n as u64, 1, 1),
        MTLSize::new(256.min(n as u64), 1, 1),
    );
    Ok(())
}
