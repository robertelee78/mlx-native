//! Source-preserving expert row codecs. Storage does not select a compute kernel.
//! Packed matrix names are a nonempty base (at most 64 bytes) plus `.weight`.
//! All widths count logical values, including both signs of zero.
use super::{microscaling, GgmlType, GgufFile, GgufTensorSource, MetadataValue, TensorInfo};
use crate::{MlxError, Result};
use std::collections::HashMap;

pub const ENCODING_KEY: &str = "inkling2_loop.expert_encoding";
pub const ENCODING: &str = "nvfp4_64_amax_divisor_mxfp8_32_v1";
const ARCH: &str = "inkling2_loop";

fn invalid(message: &str) -> MlxError {
    MlxError::GgufParseError(format!("Inkling expert: {message}"))
}

fn nvfp4(tensor: &str, message: &str) -> MlxError {
    MlxError::GgufParseError(format!("NVFP4 tensor '{tensor}' {message}"))
}

/// Only a checked pair can supply the NVFP4 outer factor. MXFP8 has no outer factor.
#[derive(Clone, Copy, Debug)]
pub struct ExpertCodec(Option<f32>);

impl ExpertCodec {
    pub const MXFP8: Self = Self(None);

    pub fn nvfp4(amax: f32, denominator: f32) -> Result<Self> {
        if !amax.is_finite() || amax < 0. || !denominator.is_finite() || denominator <= 0. {
            return Err(invalid("bad amax or denominator"));
        }
        let outer = amax / denominator;
        if !outer.is_finite() {
            return Err(invalid("outer factor overflow"));
        }
        Ok(Self(Some(outer)))
    }

    pub fn outer(self) -> Option<f32> {
        self.0
    }

    fn kind(self) -> GgmlType {
        if self.0.is_some() {
            GgmlType::NVFP4
        } else {
            GgmlType::MXFP8
        }
    }

    /// Pack one complete physical source row. The caller selects corresponding
    /// value and scale rows together, including when splitting gate/up planes.
    /// Discard the destination on error, including failure in a later block.
    pub fn pack_row(self, codes: &[u8], scales: &[u8], wire: &mut [u8]) -> Result<()> {
        let (n, s) = if self.0.is_some() { (36, 4) } else { (33, 1) };
        let blocks = wire.len() / n;
        if blocks == 0
            || wire.len() % n != 0
            || codes.len() != blocks * 32
            || scales.len() != blocks * s
        {
            return Err(invalid("inconsistent source row extents"));
        }
        for ((src, factors), dst) in codes
            .chunks_exact(32)
            .zip(scales.chunks_exact(s))
            .zip(wire.chunks_exact_mut(n))
        {
            dst[..s].copy_from_slice(factors);
            if let Some(outer) = self.0 {
                for ((group, bytes), &factor) in src
                    .chunks_exact(8)
                    .zip(dst[4..].chunks_exact_mut(8))
                    .zip(factors)
                {
                    let scale = scale4(factor)?;
                    for i in 0..4 {
                        bytes[2 * i] = (group[i] & 15) | (group[i + 4] << 4);
                        bytes[2 * i + 1] = (group[i] >> 4) | (group[i + 4] & 0xf0);
                    }
                    if !(6. * scale * outer).is_finite() {
                        for &b in group {
                            checked4(b & 15, scale, outer)?;
                            checked4(b >> 4, scale, outer)?;
                        }
                    }
                }
            } else {
                if factors[0] == 255 || src.iter().any(|v| v & 127 == 127) {
                    return Err(invalid("invalid MXFP8 code or scale"));
                }
                dst[1..].copy_from_slice(src);
                // At exponent <= 119 even the largest finite code fits.
                if factors[0] > 246 {
                    self.decode_row(dst, &mut [0.; 32])?;
                }
            }
        }
        Ok(())
    }

    /// Decode a packed row to exact F32 source values. No BF16/F16 intermediate.
    /// Output may be partially written on invalid data; discard it on failure.
    pub fn decode_row(self, wire: &[u8], output: &mut [f32]) -> Result<()> {
        let kind = self.kind();
        let bytes = kind.block_bytes() as usize;
        let width = kind.block_values() as usize;
        if wire.is_empty()
            || wire.len() % bytes != 0
            || (wire.len() / bytes).checked_mul(width) != Some(output.len())
        {
            return Err(invalid("invalid packed row length"));
        }
        if let Some(outer) = self.0 {
            for (block, values) in wire.chunks_exact(36).zip(output.chunks_exact_mut(64)) {
                for (i, group) in values.chunks_exact_mut(16).enumerate() {
                    let scale = scale4(block[i])?;
                    for j in 0..8 {
                        let b = block[4 + 8 * i + j];
                        group[j] = checked4(b & 15, scale, outer)?;
                        group[j + 8] = checked4(b >> 4, scale, outer)?;
                    }
                }
            }
        } else {
            microscaling::decode(wire, kind, output)?;
            if !output.iter().all(|v| v.is_finite()) {
                return Err(invalid("nonfinite MXFP8 value"));
            }
        }
        Ok(())
    }
}

fn scale4(code: u8) -> Result<f32> {
    if code >= 127 {
        return Err(invalid("invalid E4M3 block scale"));
    }
    Ok(microscaling::fp8(code, false))
}

fn checked4(code: u8, scale: f32, outer: f32) -> Result<f32> {
    const MAG: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let x = MAG[(code & 7) as usize];
    let value = (if code < 8 { x } else { -x }) * scale * outer;
    if !value.is_finite() {
        return Err(invalid("NVFP4 decode overflow"));
    }
    Ok(value)
}

pub(super) fn marked(metadata: &HashMap<String, MetadataValue>, inherited: bool) -> Result<bool> {
    let arch =
        matches!(metadata.get("general.architecture"), Some(MetadataValue::String(s)) if s == ARCH);
    let Some(marker) = metadata.get(ENCODING_KEY) else {
        return Ok(false);
    };
    if !arch
        || !matches!(marker, MetadataValue::String(s) if s == ENCODING)
        || metadata.contains_key(super::ENGRAM_ENCODING_KEY)
        || inherited
        || metadata.keys().any(|k| k.starts_with("split."))
    {
        return Err(invalid("conflicting encoding, architecture or split file"));
    }
    Ok(true)
}

pub(super) fn check_directory(tensors: &HashMap<String, TensorInfo>) -> Result<()> {
    for info in tensors.values() {
        let nv = info.ggml_type == GgmlType::NVFP4;
        if !nv && info.ggml_type != GgmlType::MXFP8 {
            if matches!(info.ggml_type, GgmlType::MXFP4 | GgmlType::F8_E4M3) {
                return Err(invalid("conflicting expert storage type"));
            }
            continue;
        }
        let [experts, _, _] = info.shape[..] else {
            return Err(invalid("expected [experts, rows, width]"));
        };
        let base = info
            .name
            .strip_suffix(".weight")
            .filter(|s| !s.is_empty() && s.len() <= 64)
            .ok_or_else(|| invalid("invalid weight name"))?;
        for (suffix, count) in [
            ("amax", experts),
            ("outer_scale_denominator", 1),
            ("scale", experts),
        ] {
            match tensors.get(&format!("{base}.{suffix}")) {
                Some(t) if nv && t.ggml_type == GgmlType::F32 && t.shape == [count] => (),
                None if !nv => (),
                _ => return Err(invalid("missing, unexpected or malformed scale companion")),
            }
        }
    }
    Ok(())
}

/// Bounded row access to an already validated packed matrix. Supports ordinary
/// sequential expansion and arbitrary expert selection without a full mapping.
pub struct ExpertRows<'a> {
    source: GgufTensorSource<'a>,
    factors: Vec<f32>,
    row_bytes: usize,
}

impl ExpertRows<'_> {
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn read_row(
        &self,
        expert: usize,
        row: usize,
        wire: &mut [u8],
        dst: &mut [f32],
    ) -> Result<()> {
        let shape = match self.source.tensor_info().shape[..] {
            [rows, width] => [1, rows, width],
            [experts, rows, width] => [experts, rows, width],
            _ => return Err(invalid("expected [experts, rows, width]")),
        };
        if expert >= shape[0]
            || row >= shape[1]
            || wire.len() != self.row_bytes
            || dst.len() != shape[2]
        {
            return Err(invalid("row or workspace outside matrix"));
        }
        // Header admission already bounded the complete physical byte range.
        let offset = (expert * shape[1] + row) * self.row_bytes;
        self.source
            .read_exact_at(self.source.range().start + offset as u64, wire)
            .map_err(|e| MlxError::IoError(e.to_string()))?;
        ExpertCodec(self.factors.get(expert).copied()).decode_row(wire, dst)
    }

    pub(super) fn expand(&self, output: &mut [f32]) -> Result<()> {
        // Decode whole blocks from one expert per read. Cap scratch independently
        // of the declared row width, including for unusually wide matrices.
        let info = self.source.tensor_info();
        let block_bytes = info.ggml_type.block_bytes() as usize;
        let block_values = info.ggml_type.block_values() as usize;
        let experts = if info.shape.len() == 2 { 1 } else { info.shape[0] };
        let per_expert = output.len() / experts;
        let blocks = (per_expert / block_values).min(256 * 1024 / block_bytes);
        let mut wire = vec![0; blocks * block_bytes];
        let mut offset = self.source.range().start;
        for (expert, values) in output.chunks_exact_mut(per_expert).enumerate() {
            let codec = ExpertCodec(self.factors.get(expert).copied());
            for chunk in values.chunks_mut(blocks * block_values) {
                let bytes = &mut wire[..chunk.len() / block_values * block_bytes];
                self.source
                    .read_exact_at(offset, bytes)
                    .map_err(|e| MlxError::IoError(e.to_string()))?;
                codec.decode_row(bytes, chunk)?;
                offset += bytes.len() as u64;
            }
        }
        Ok(())
    }
}

impl GgufFile {
    pub(super) fn is_packed_expert(&self, info: &TensorInfo) -> bool {
        matches!(info.ggml_type, GgmlType::NVFP4 | GgmlType::MXFP8)
            && self.metadata.contains_key(ENCODING_KEY)
    }

    /// Outer factors of an ordinary NVFP4 weight, as public files store them:
    /// `<base>.scale`, F32, one direct multiplier per expert of an
    /// `[experts, rows, width]` bank, or one for a `[rows, width]` matrix.
    /// A file quantized without outer factors has no such tensor; every
    /// factor is then one.
    pub fn nvfp4_scale(&self, name: &str) -> Result<Vec<f32>> {
        let source = self.tensor_source(name)?;
        let info = source.tensor_info();
        let count = match info.shape[..] {
            [experts, _, _] => experts,
            [_, _] => 1,
            _ => return Err(nvfp4(name, "is not a matrix or a bank of experts")),
        };
        if info.ggml_type != GgmlType::NVFP4 {
            return Err(nvfp4(name, "is not NVFP4"));
        }
        let scale = match name.strip_suffix(".weight") {
            Some(base) => format!("{base}.scale"),
            None => return Err(nvfp4(name, "does not end in .weight")),
        };
        let Some(info) = self.tensor_info(&scale) else {
            return Ok(vec![1.; count]);
        };
        if info.ggml_type != GgmlType::F32 || info.shape != [count] {
            return Err(nvfp4(&scale, &format!("must be F32 [{count}]")));
        }
        let factors = self.read_tensor_f32_host(&scale)?;
        if !factors.iter().all(|v| v.is_finite()) {
            return Err(nvfp4(&scale, "holds a non-finite factor"));
        }
        Ok(factors)
    }

    /// Rows of an ordinary NVFP4 weight with [`Self::nvfp4_scale`] applied.
    /// A `[rows, width]` matrix reads as expert zero.
    pub fn nvfp4_rows(&self, name: &str) -> Result<ExpertRows<'_>> {
        let factors = self.nvfp4_scale(name)?;
        let source = self.tensor_source(name)?;
        let info = source.tensor_info();
        let width = *info.shape.last().unwrap_or(&1);
        let row_bytes = info.byte_len / (info.shape.iter().product::<usize>() / width);
        Ok(ExpertRows { source, factors, row_bytes })
    }

    /// Check every outer scale before reading the first expert payload byte.
    /// Header-only entry points check companion types and extents, not values.
    pub fn inkling_expert_rows(&self, name: &str) -> Result<ExpertRows<'_>> {
        let source = self.tensor_source(name)?;
        let info = source.tensor_info();
        if !self.is_packed_expert(info) {
            return Err(invalid("not a marked expert weight"));
        }
        let mut factors = Vec::new();
        if info.ggml_type == GgmlType::NVFP4 {
            let base = name
                .strip_suffix(".weight")
                .ok_or_else(|| invalid("weight name"))?;
            let read = |suffix| self.read_tensor_f32_host(&format!("{base}.{suffix}"));
            let denominator = read("outer_scale_denominator")?[0];
            let amax = read("amax")?;
            factors = read("scale")?;
            for (&a, &factor) in amax.iter().zip(&factors) {
                if ExpertCodec::nvfp4(a, denominator)?
                    .outer()
                    .map(f32::to_bits)
                    != Some(factor.to_bits())
                {
                    return Err(invalid("scale differs from amax / denominator"));
                }
            }
        }
        let row_bytes = info.byte_len / info.shape[0] / info.shape[1];
        Ok(ExpertRows {
            source,
            factors,
            row_bytes,
        })
    }
}
