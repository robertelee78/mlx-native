//! Baseline microscaling storage. Parsing never reads or maps tensor payloads.
use super::{compute_byte_len, GgmlType, MetadataValue};
use crate::{MlxError, Result};

pub const ENGRAM_ENCODING_KEY: &str = "deepseek41.engram.encoding";

/// Why a colliding wire-43 storage description cannot be admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GgufType43Rejection {
    InvalidExtent,
    AmbiguousExtent,
    UnknownEncodingMarker,
    InvalidEncodingMarker,
    EncodingExtentMismatch,
}

/// Original directory identity and the complete on-disk tensor extent.
/// Extent includes padding; `TensorInfo::byte_len` excludes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufTensorStorageInfo {
    pub wire_type_id: u32,
    pub extent_bytes: u64,
    pub alignment: u64,
}

pub(super) fn layout_error(tensor: &str, extent: u64, reason: GgufType43Rejection) -> MlxError {
    MlxError::GgufType43Layout {
        tensor: tensor.into(),
        extent_bytes: extent,
        reason,
    }
}

pub(super) fn classify_type43(
    tensor: &str,
    shape: &[usize],
    extent: u64,
    alignment: u64,
    marker: Option<&MetadataValue>,
) -> Result<(GgmlType, usize)> {
    let marked = match marker {
        None => None,
        Some(MetadataValue::String(value)) => Some(match value.as_str() {
            "mxfp8" | "mxfp8_e4m3_e8m0_32" => GgmlType::MXFP8,
            "f8_e4m3" => GgmlType::F8_E4M3,
            _ => {
                return Err(layout_error(
                    tensor,
                    extent,
                    GgufType43Rejection::UnknownEncodingMarker,
                ))
            }
        }),
        Some(_) => {
            return Err(layout_error(
                tensor,
                extent,
                GgufType43Rejection::InvalidEncodingMarker,
            ))
        }
    };
    // An invalid block row is not a candidate. In particular, FP8 rows need
    // not be multiples of 32, whereas scaled MXFP8 blocks cannot span rows.
    let candidate = |kind| {
        compute_byte_len(shape, kind).ok().filter(|&bytes| {
            let bytes = bytes as u64;
            extent >= bytes && extent - bytes <= alignment
        })
    };
    let scaled = candidate(GgmlType::MXFP8);
    let plain = candidate(GgmlType::F8_E4M3);
    match (marked, scaled, plain) {
        (Some(GgmlType::MXFP8), Some(bytes), _) => Ok((GgmlType::MXFP8, bytes)),
        (Some(GgmlType::F8_E4M3), _, Some(bytes)) => Ok((GgmlType::F8_E4M3, bytes)),
        (Some(_), _, _) => Err(layout_error(
            tensor,
            extent,
            GgufType43Rejection::EncodingExtentMismatch,
        )),
        (None, Some(bytes), None) => Ok((GgmlType::MXFP8, bytes)),
        (None, None, Some(bytes)) => Ok((GgmlType::F8_E4M3, bytes)),
        (None, Some(_), Some(_)) => Err(layout_error(
            tensor,
            extent,
            GgufType43Rejection::AmbiguousExtent,
        )),
        (None, None, None) => Err(layout_error(
            tensor,
            extent,
            GgufType43Rejection::InvalidExtent,
        )),
    }
}

pub(super) fn wire_type_id(kind: GgmlType) -> u32 {
    match kind {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q5_0 => 6,
        GgmlType::Q4_1 => super::GGML_TYPE_Q4_1,
        GgmlType::Q5_1 => 7,
        GgmlType::Q8_0 => 8,
        GgmlType::Q2_K => 10,
        GgmlType::Q3_K => 11,
        GgmlType::Q4_K => 12,
        GgmlType::Q5_K => 13,
        GgmlType::Q6_K => 14,
        GgmlType::IQ2_XXS => 16,
        GgmlType::IQ2_XS => super::GGML_TYPE_IQ2_XS,
        GgmlType::IQ3_XXS => 18,
        GgmlType::IQ1_S => super::GGML_TYPE_IQ1_S,
        GgmlType::IQ1_M => super::GGML_TYPE_IQ1_M,
        GgmlType::Q1_0 => super::GGML_TYPE_Q1_0,
        GgmlType::Q2_0 => super::GGML_TYPE_Q2_0,
        GgmlType::IQ3_S => super::GGML_TYPE_IQ3_S,
        GgmlType::IQ2_S => 22,
        GgmlType::IQ4_NL => 20,
        GgmlType::IQ4_XS => 23,
        GgmlType::I16 => 25,
        GgmlType::I32 => 26,
        GgmlType::BF16 => 30,
        GgmlType::MXFP4 => 39,
        GgmlType::NVFP4 => 40,
        GgmlType::MXFP8 | GgmlType::F8_E4M3 => 43,
    }
}

// Reference A 3c809f44383bcebc318b8cddd8c6d11aaa861e9b,
// ggml/src/ggml-impl.h and ggml/src/ggml-quants.c. FP4 codes are
// doubled E2M1 values: negative-zero code 8 decodes to positive zero.
const FP4_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

pub(super) fn fp8(code: u8, preserve_nan_sign: bool) -> f32 {
    let magnitude = code & 0x7f;
    if magnitude == 0x7f {
        return if preserve_nan_sign && code & 0x80 != 0 {
            -f32::NAN
        } else {
            f32::NAN
        };
    }
    let exponent = magnitude >> 3;
    let mantissa = magnitude & 7;
    let value = if exponent == 0 {
        f32::from(mantissa) * (1.0 / 512.0)
    } else {
        f32::from(8 + mantissa) * f32::from_bits(u32::from(exponent + 117) << 23)
    };
    if code & 0x80 != 0 {
        -value
    } else {
        value
    }
}

/// Generic storage decoding, not converter source validation. NaN payload/sign
/// is not portable. Reference MXFP4 uses the half-scale bit construction even
/// for 0xff; fork MXFP8 explicitly treats a 0xff scale as NaN. C3 rejects
/// invalid source scales separately and must not change this decoder contract.
pub(super) fn decode(data: &[u8], kind: GgmlType, output: &mut [f32]) -> Result<()> {
    let bytes = kind.block_bytes() as usize;
    let values = kind.block_values() as usize;
    let count = (data.len() / bytes)
        .checked_mul(values)
        .ok_or_else(|| MlxError::GgufParseError("microscaling decoded length overflow".into()))?;
    if data.len() % bytes != 0 || output.len() < count {
        return Err(MlxError::GgufParseError(format!(
            "{kind:?} requires complete {bytes}-byte blocks and {count} output values"
        )));
    }
    for (block, out) in data
        .chunks_exact(bytes)
        .zip(output.chunks_exact_mut(values))
    {
        match kind {
            GgmlType::F8_E4M3 => out[0] = fp8(block[0], false),
            GgmlType::MXFP4 => {
                let e = block[0];
                let scale = f32::from_bits(if e < 2 {
                    0x0020_0000 << e
                } else {
                    u32::from(e - 1) << 23
                });
                for j in 0..16 {
                    out[j] = f32::from(FP4_DOUBLED[(block[1 + j] & 15) as usize]) * scale;
                    out[j + 16] = f32::from(FP4_DOUBLED[(block[1 + j] >> 4) as usize]) * scale;
                }
            }
            GgmlType::MXFP8 => {
                // Reference B 4c4de092d03c1be09101c03adde849b0d7a93a40,
                // dequantize_row_mxfp8: preserve FP8 * scale multiplication,
                // including subnormal rounding and extreme finite overflow.
                let scale = match block[0] {
                    0 => f32::from_bits(0x0040_0000),
                    255 => f32::NAN,
                    e => f32::from_bits(u32::from(e) << 23),
                };
                for (value, &code) in out.iter_mut().zip(&block[1..]) {
                    *value = fp8(code, true) * scale;
                }
            }
            _ => {
                return Err(MlxError::UnsupportedDtype(format!(
                    "{kind:?} is not microscaling/FP8 storage"
                )))
            }
        }
    }
    Ok(())
}
