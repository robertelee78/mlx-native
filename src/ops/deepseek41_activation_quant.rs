//! BF16 activation quantization at the V4.1 reference boundaries.
//!
//! Formats are explicit and never select the existing block-64/prefix-only or
//! Hadamard kernels. Encoded values and scales are separate contiguous U8
//! planes: FP8 has one code per value; FP4 packs consecutive even/odd values
//! into the low/high nibble. This is activation storage, not a GGUF block.

use metal::MTLSize;

use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::encoder::{as_bytes, CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::kernel_registry::KernelRegistry;

pub static DEEPSEEK41_ACTIVATION_QUANT_SHADER_SOURCE: &str = concat!(
    include_str!("../shaders/deepseek41_activation_quant.h"),
    include_str!("../shaders/deepseek41_activation_quant.metal")
);

/// The three distinct activation contracts; no rotation is applied by any.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeepSeek41ActivationFormat {
    /// E4M3 values and ceiling-power-of-two E8M0 scales, per 32 values.
    Fp8E4m3E8m0Block32,
    /// E2M1 values and ceiling-power-of-two E8M0 scales, per 32 values.
    Mxfp4E2m1E8m0Block32,
    /// E2M1 values and rounded/saturating E4M3 scales, per 16 values.
    KvFp4E2m1E4m3Block16,
}

impl DeepSeek41ActivationFormat {
    pub const fn block_size(self) -> usize {
        match self {
            Self::Fp8E4m3E8m0Block32 | Self::Mxfp4E2m1E8m0Block32 => 32,
            Self::KvFp4E2m1E4m3Block16 => 16,
        }
    }

    /// Physical U8 elements per row of the encoded value plane.
    pub const fn encoded_width(self, width: usize) -> usize {
        match self {
            Self::Fp8E4m3E8m0Block32 => width,
            Self::Mxfp4E2m1E8m0Block32 | Self::KvFp4E2m1E4m3Block16 => width / 2,
        }
    }

    pub const fn kernel_name(self, fake_quant: bool) -> &'static str {
        match (self, fake_quant) {
            (Self::Fp8E4m3E8m0Block32, false) => "deepseek41_activation_quant_fp8_e4m3_e8m0_b32",
            (Self::Fp8E4m3E8m0Block32, true) => {
                "deepseek41_activation_quant_fp8_e4m3_e8m0_b32_fake_bf16"
            }
            (Self::Mxfp4E2m1E8m0Block32, false) => {
                "deepseek41_activation_quant_mxfp4_e2m1_e8m0_b32"
            }
            (Self::Mxfp4E2m1E8m0Block32, true) => {
                "deepseek41_activation_quant_mxfp4_e2m1_e8m0_b32_fake_bf16"
            }
            (Self::KvFp4E2m1E4m3Block16, false) => {
                "deepseek41_activation_quant_kvfp4_e2m1_e4m3_b16"
            }
            (Self::KvFp4E2m1E4m3Block16, true) => {
                "deepseek41_activation_quant_kvfp4_e2m1_e4m3_b16_fake_bf16"
            }
        }
    }
}

/// Validated, allocation-free geometry. Rows flatten all leading tensor axes.
/// FP8 admits the eight served widths; indexer MXFP4 admits 128 and compressed
/// KV admits 512. Unsupported widths fail instead of selecting another format.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeepSeek41ActivationQuantLayout {
    format: DeepSeek41ActivationFormat,
    rows: u32,
    width: u32,
}

impl DeepSeek41ActivationQuantLayout {
    pub fn new(format: DeepSeek41ActivationFormat, rows: usize, width: usize) -> Result<Self> {
        let supported = match format {
            DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32 => {
                matches!(width, 512 | 1280 | 2304 | 4096 | 5120 | 6144 | 8192 | 15360)
            }
            DeepSeek41ActivationFormat::Mxfp4E2m1E8m0Block32 => width == 128,
            DeepSeek41ActivationFormat::KvFp4E2m1E4m3Block16 => width == 512,
        };
        if !supported || rows == 0 || rows > u32::MAX as usize {
            return Err(invalid("unsupported format/width or row count"));
        }
        rows.checked_mul(width)
            .and_then(|elements| elements.checked_mul(2))
            .ok_or_else(|| invalid("BF16 extent overflow"))?;
        Ok(Self {
            format,
            rows: rows as u32,
            width: width as u32,
        })
    }

    pub const fn format(self) -> DeepSeek41ActivationFormat {
        self.format
    }
    pub const fn rows(self) -> usize {
        self.rows as usize
    }
    pub const fn width(self) -> usize {
        self.width as usize
    }
}

pub fn register(registry: &mut KernelRegistry) {
    for format in [
        DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32,
        DeepSeek41ActivationFormat::Mxfp4E2m1E8m0Block32,
        DeepSeek41ActivationFormat::KvFp4E2m1E4m3Block16,
    ] {
        for fake in [false, true] {
            registry.register_source(
                format.kernel_name(fake),
                DEEPSEEK41_ACTIVATION_QUANT_SHADER_SOURCE,
            );
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QuantParams {
    rows: u32,
    width: u32,
}

fn invalid(message: &str) -> MlxError {
    MlxError::InvalidArgument(format!("deepseek41_activation_quant: {message}"))
}

fn validate_buffer(buf: &MlxBuffer, dtype: DType, shape: &[usize], write: bool) -> Result<()> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size_of(), |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| invalid("buffer extent overflow"))?;
    let end = usize::try_from(buf.byte_offset())
        .ok()
        .and_then(|offset| offset.checked_add(buf.data_byte_len()));
    if buf.dtype() != dtype
        || buf.shape() != shape
        || buf.data_byte_len() < bytes
        || buf.byte_offset() % dtype.size_of() as u64 != 0
        || end.map_or(true, |end| end > buf.byte_len())
        || (write && !buf.is_cpu_writable())
    {
        return Err(invalid(
            "buffer dtype/shape/logical span/alignment/writability mismatch",
        ));
    }
    Ok(())
}

fn range(buf: &MlxBuffer) -> (usize, usize) {
    let start = buf.contents_ptr() as usize + buf.byte_offset() as usize;
    (start, start + buf.data_byte_len())
}

fn disjoint(a: &MlxBuffer, b: &MlxBuffer) -> Result<()> {
    let a = range(a);
    let b = range(b);
    if a.0 < b.1 && b.0 < a.1 {
        return Err(invalid(
            "writable planes/status must not overlap other bindings",
        ));
    }
    Ok(())
}

fn params(layout: DeepSeek41ActivationQuantLayout) -> QuantParams {
    QuantParams {
        rows: layout.rows,
        width: layout.width,
    }
}

/// Quantize BF16 `[rows,width]` into caller-owned U8 value and scale planes.
/// Values are `[rows,format.encoded_width(width)]`; scales are
/// `[rows,width/format.block_size()]`. All four buffers must be disjoint.
///
/// `invalid_status` is a sticky caller-owned U32 `[1]`, initially zero. Nonfinite
/// BF16 input atomically ORs bit 0; outputs of that group are invalid. No CPU
/// scan, allocation, copy, submission or status reset occurs here. The caller
/// must check status after a checked completion before consuming the outputs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_deepseek41_activation_quant_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    values: &MlxBuffer,
    scales: &MlxBuffer,
    invalid_status: &MlxBuffer,
    layout: DeepSeek41ActivationQuantLayout,
) -> Result<()> {
    validate_buffer(input, DType::BF16, &[layout.rows(), layout.width()], false)?;
    validate_buffer(
        values,
        DType::U8,
        &[layout.rows(), layout.format.encoded_width(layout.width())],
        true,
    )?;
    validate_buffer(
        scales,
        DType::U8,
        &[layout.rows(), layout.width() / layout.format.block_size()],
        true,
    )?;
    validate_buffer(invalid_status, DType::U32, &[1], true)?;
    for (a, b) in [
        (input, values),
        (input, scales),
        (input, invalid_status),
        (values, scales),
        (values, invalid_status),
        (scales, invalid_status),
    ] {
        disjoint(a, b)?;
    }
    let pipeline =
        registry.get_pipeline(layout.format.kernel_name(false), device.metal_device())?;
    let params = params(layout);
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![range(input), range(invalid_status)],
            vec![range(values), range(scales), range(invalid_status)],
        );
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(values)),
            (3, KernelArg::Buffer(scales)),
            (4, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(
            (layout.width() / layout.format.block_size()) as u64,
            layout.rows as u64,
            1,
        ),
        MTLSize::new(32, 1, 1),
    );
    Ok(())
}

/// In-place quantize/reconstruct into BF16 `[rows,width]`, including the RoPE
/// tail. Rounds exactly at the reference BF16 reconstruction boundary. It uses
/// neither encoded-output scratch nor a Hadamard rotation. Finite extrema can
/// reconstruct to infinity in E8M0 formats, as in the reference. The sticky
/// status/completion contract is the same as the encoded-output dispatch.
pub fn dispatch_deepseek41_activation_fake_quant_bf16(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    data: &MlxBuffer,
    invalid_status: &MlxBuffer,
    layout: DeepSeek41ActivationQuantLayout,
) -> Result<()> {
    validate_buffer(data, DType::BF16, &[layout.rows(), layout.width()], true)?;
    validate_buffer(invalid_status, DType::U32, &[1], true)?;
    disjoint(data, invalid_status)?;
    let pipeline = registry.get_pipeline(layout.format.kernel_name(true), device.metal_device())?;
    let params = params(layout);
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![range(data), range(invalid_status)],
            vec![range(data), range(invalid_status)],
        );
    }
    encoder.encode_threadgroups_with_args(
        pipeline,
        &[
            (0, KernelArg::Bytes(as_bytes(&params))),
            (1, KernelArg::Buffer(data)),
            (2, KernelArg::Buffer(invalid_status)),
        ],
        MTLSize::new(
            (layout.width() / layout.format.block_size()) as u64,
            layout.rows as u64,
            1,
        ),
        MTLSize::new(32, 1, 1),
    );
    Ok(())
}
