//! Allocation-free CPU decoding of selected Engram rows.
use super::{dequantize_to_f32, GgmlType};
use crate::{MlxError, Result};
use half::bf16;
use std::{io, ops::Range};

/// Maximum workspace width and logical width of production Engram rows.
pub const ENGRAM_ROW_WIDTH: usize = 256;

/// Caller-owned scratch, reusable across batches and formats. No table-sized
/// allocation, mapping, sorting, or row cache is performed by this decoder.
pub struct GgufRowWorkspace {
    encoded: [u8; ENGRAM_ROW_WIDTH * 2],
    decoded: [f32; ENGRAM_ROW_WIDTH],
}

impl Default for GgufRowWorkspace {
    fn default() -> Self {
        Self {
            encoded: [0; ENGRAM_ROW_WIDTH * 2],
            decoded: [0.0; ENGRAM_ROW_WIDTH],
        }
    }
}

/// Validated CPU table layout in an absolute source address space.
///
/// `GgmlType::MXFP8` and `GgmlType::F8_E4M3` are already-resolved storage
/// layouts, not wire IDs. GGUF callers must retain the parser's wire-43 extent
/// and encoding-marker classification. This API does not reclassify wire 43.
#[derive(Clone, Copy, Debug)]
pub struct GgufRowDecoder {
    kind: GgmlType,
    rows: u64,
    offset: u64,
    row_bytes: usize,
    width: usize,
}

fn malformed(message: impl Into<String>) -> MlxError {
    MlxError::GgufParseError(message.into())
}

impl GgufRowDecoder {
    /// Validate a logical table extent, excluding GGUF alignment padding.
    /// `offset` is absolute in the source; `extent_bytes` must describe exactly
    /// `rows` complete rows. All table and row addressing uses checked u64 math.
    pub fn new(kind: GgmlType, rows: u64, offset: u64, extent_bytes: u64) -> Result<Self> {
        Self::with_width(kind, rows, ENGRAM_ROW_WIDTH, offset, extent_bytes)
    }

    /// One complete block per head in the compact V4.1 oracle, or the
    /// production width. Neither layout permits a block to straddle rows.
    pub fn with_width(
        kind: GgmlType,
        rows: u64,
        width: usize,
        offset: u64,
        extent_bytes: u64,
    ) -> Result<Self> {
        match kind {
            GgmlType::MXFP8
            | GgmlType::F8_E4M3
            | GgmlType::Q8_0
            | GgmlType::Q6_K
            | GgmlType::Q5_K
            | GgmlType::IQ4_NL
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_S
            | GgmlType::IQ2_XS
            | GgmlType::IQ1_S
            | GgmlType::IQ3_S
            | GgmlType::BF16 => {}
            _ => {
                return Err(MlxError::UnsupportedDtype(format!(
                    "{kind:?} is not supported for Engram row decoding"
                )))
            }
        }
        if rows == 0 {
            return Err(malformed("Engram table row count must be non-zero"));
        }
        let block = kind.block_values() as usize;
        if !matches!(width, 32 | ENGRAM_ROW_WIDTH) || width % block != 0 {
            return Err(malformed(format!(
                "unsupported {kind:?} Engram width {width}"
            )));
        }
        let row_bytes = width / block * kind.block_bytes() as usize;
        let expected = rows
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| malformed("Engram table byte length overflows u64"))?;
        if extent_bytes != expected {
            return Err(malformed(format!(
                "Engram {kind:?} table extent {extent_bytes} does not match {rows} complete {row_bytes}-byte rows ({expected} bytes)"
            )));
        }
        offset
            .checked_add(expected)
            .ok_or_else(|| malformed("Engram table end overflows u64"))?;
        Ok(Self {
            kind,
            rows,
            offset,
            row_bytes,
            width,
        })
    }

    pub fn row_count(&self) -> u64 {
        self.rows
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    pub fn ggml_type(&self) -> GgmlType {
        self.kind
    }

    /// Absolute byte range of one row; no pointer-sized table offset is used.
    pub fn row_range(&self, row: u64) -> Result<Range<u64>> {
        if row >= self.rows {
            return Err(MlxError::InvalidArgument(format!(
                "Engram row {row} is outside table row count {}",
                self.rows
            )));
        }
        let start = row
            .checked_mul(self.row_bytes as u64)
            .and_then(|relative| self.offset.checked_add(relative))
            .ok_or_else(|| malformed("Engram row offset overflows u64"))?;
        let end = start
            .checked_add(self.row_bytes as u64)
            .ok_or_else(|| malformed("Engram row end overflows u64"))?;
        Ok(start..end)
    }

    fn validate_selection(
        &self,
        source: &Range<u64>,
        rows: &[u64],
        output_len: usize,
    ) -> Result<()> {
        if source.start > source.end {
            return Err(malformed(format!(
                "Engram source range {}..{} is reversed",
                source.start, source.end
            )));
        }
        let required = rows.len().checked_mul(self.width).ok_or_else(|| {
            MlxError::InvalidArgument("Engram selected output length overflows usize".into())
        })?;
        if output_len < required {
            return Err(MlxError::InvalidArgument(format!(
                "Engram output has {output_len} values; {} selected rows require {required}",
                rows.len()
            )));
        }
        for (index, &row) in rows.iter().enumerate() {
            let range = self.row_range(row)?;
            if range.start < source.start || range.end > source.end {
                return Err(malformed(format!(
                    "Engram selection {index} row {row} range {}..{} is outside source range {}..{}",
                    range.start, range.end, source.start, source.end
                )));
            }
        }
        Ok(())
    }

    fn decode_row(
        &self,
        bytes: &[u8],
        decoded: &mut [f32; ENGRAM_ROW_WIDTH],
        output: &mut [bf16],
    ) -> Result<()> {
        if self.kind == GgmlType::BF16 {
            // Already BF16: preserve every payload bit, including signaling NaNs.
            for (value, pair) in output.iter_mut().zip(bytes.chunks_exact(2)) {
                *value = bf16::from_le_bytes([pair[0], pair[1]]);
            }
        } else {
            // The existing F32 decoder owns all codec arithmetic and errors.
            dequantize_to_f32(bytes, self.kind, &mut decoded[..self.width])?;
            for (value, &scalar) in output.iter_mut().zip(decoded.iter()) {
                *value = bf16::from_f32(scalar);
            }
        }
        Ok(())
    }

    /// Decode only `rows`, in selection order, including noncontiguous and
    /// duplicate indices. `source_offset` is the absolute address of `bytes[0]`;
    /// the slice can be a bounded window, not the complete table.
    ///
    /// Output needs at least `rows.len() * self.width()` values; its tail is untouched.
    /// Invalid selections/ranges/lengths are rejected before writing output.
    /// Quantized and FP8 values use the canonical F32 codec followed by BF16
    /// round-to-nearest, ties-to-even, preserving subnormals and signed zeros.
    /// NaNs must remain NaNs; their payload/sign is not a portable codec contract.
    pub fn decode_bytes_bf16(
        &self,
        bytes: &[u8],
        source_offset: u64,
        rows: &[u64],
        output: &mut [bf16],
        workspace: &mut GgufRowWorkspace,
    ) -> Result<()> {
        let end = source_offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| malformed("Engram byte-window end overflows u64"))?;
        self.validate_selection(&(source_offset..end), rows, output.len())?;
        for (&row, out) in rows.iter().zip(output.chunks_exact_mut(self.width)) {
            let range = self.row_range(row)?;
            // Validation above proves this relative range is inside the slice.
            let start = usize::try_from(range.start - source_offset)
                .map_err(|_| malformed("Engram byte-window index exceeds usize"))?;
            self.decode_row(
                &bytes[start..start + self.row_bytes],
                &mut workspace.decoded,
                out,
            )?;
        }
        Ok(())
    }

    /// Decode selected rows using a bounded absolute read-at source.
    ///
    /// `read_exact_at(offset, dst)` must fill all of `dst` or return an I/O
    /// error. For a file, pass `|offset, dst| file.read_exact_at(dst, offset)`
    /// with `std::os::unix::fs::FileExt` in scope and a range bounded by the
    /// retained file's metadata length. The callback is invoked once per
    /// selected row, never for unselected rows, and never with a table-sized
    /// buffer. Sorting/deduplication and parallel I/O belong to the caller.
    ///
    /// Validation occurs before any I/O/output write. A later I/O failure can
    /// leave earlier output rows written; the failing row is not written.
    pub fn read_at_bf16<F>(
        &self,
        source: Range<u64>,
        mut read_exact_at: F,
        rows: &[u64],
        output: &mut [bf16],
        workspace: &mut GgufRowWorkspace,
    ) -> Result<()>
    where
        F: FnMut(u64, &mut [u8]) -> io::Result<()>,
    {
        self.validate_selection(&source, rows, output.len())?;
        for (&row, out) in rows.iter().zip(output.chunks_exact_mut(self.width)) {
            let range = self.row_range(row)?;
            let bytes = &mut workspace.encoded[..self.row_bytes];
            read_exact_at(range.start, bytes).map_err(|error| {
                MlxError::IoError(format!(
                    "Engram row {row} read at {}..{}: {error}",
                    range.start, range.end
                ))
            })?;
            self.decode_row(bytes, &mut workspace.decoded, out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_rows_never_cross_a_block_or_touch_output_padding() {
        let mut bytes = [0x38u8; 66];
        bytes[0] = 127;
        bytes[33] = 128;
        let d = GgufRowDecoder::with_width(GgmlType::MXFP8, 2, 32, 57, 66).unwrap();
        let mut out = [bf16::ZERO; 97];
        d.decode_bytes_bf16(
            &bytes,
            57,
            &[1, 0, 1],
            &mut out,
            &mut GgufRowWorkspace::default(),
        )
        .unwrap();
        for (i, value) in out.iter().enumerate() {
            assert_eq!(
                value.to_f32(),
                match i {
                    32..64 => 1.0,
                    96 => 0.0,
                    _ => 2.0,
                }
            );
        }
        assert!(GgufRowDecoder::with_width(GgmlType::MXFP8, 2, 32, 57, 65).is_err());
        assert!(GgufRowDecoder::with_width(GgmlType::Q6_K, 2, 32, 0, 0).is_err());
    }
}
