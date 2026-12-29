//! GGUF v3 file format parser.
//!
//! Parses GGUF headers, metadata, and tensor info on open.  Tensor data is
//! loaded lazily on demand into [`MlxBuffer`]s — either as raw GGML blocks
//! (for GPU quantized matmul) or dequantized to F32 (for norm weights etc.).
//!
//! # Example
//!
//! ```ignore
//! use mlx_native::gguf::GgufFile;
//! use std::path::Path;
//!
//! let gguf = GgufFile::open(Path::new("model.gguf"))?;
//! let names = gguf.tensor_names();
//! let buf = gguf.load_tensor("blk.0.attn_q.weight", &device)?;
//! let norm = gguf.load_tensor_f32("blk.0.attn_norm.weight", &device)?;
//! ```

mod header;
pub mod inkling;
mod iq;
mod map_plan;
mod microscaling;
mod rows;
mod shards;
pub use shards::{GgufShardError, GgufShardInfo, GgufTensorSource};
pub use rows::{GgufRowDecoder, GgufRowWorkspace, ENGRAM_ROW_WIDTH};
pub use microscaling::{GgufTensorStorageInfo, GgufType43Rejection, ENGRAM_ENCODING_KEY};
pub use header::{GgufHeaderLimits,GgufHeaderUsage};
pub use map_plan::{GgufMappedTensorPlan,GgufMappedSegmentPlan,GgufTensorViewPlan,GgufExcludedTensorPlan};

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};

use crate::ops::quantized_matmul_ggml::GgmlType;
use crate::{DType, MlxBuffer, MlxBufferPool, MlxDevice, MlxError, Result};

// ---------------------------------------------------------------------------
// GGUF constants
// ---------------------------------------------------------------------------

/// GGUF magic number: "GGUF" as little-endian u32 (bytes: 0x47 0x47 0x55 0x46).
const GGUF_MAGIC: u32 = 0x4655_4747;

/// GGUF version we support.
const GGUF_VERSION: u32 = 3;

/// Default alignment for the tensor data section.
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Metadata key that overrides the default alignment.
const GGUF_ALIGNMENT_KEY: &str = "general.alignment";

// ---------------------------------------------------------------------------
// GGUF metadata value type IDs
// ---------------------------------------------------------------------------

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

// ---------------------------------------------------------------------------
// GGML type IDs (from ggml.h)
// ---------------------------------------------------------------------------

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q5_0: u32 = 6;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q5_1: u32 = 7;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q2_K: u32 = 10;
const GGML_TYPE_Q3_K: u32 = 11;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q5_K: u32 = 13;
const GGML_TYPE_Q6_K: u32 = 14;
const GGML_TYPE_IQ2_XXS: u32 = 16;
const GGML_TYPE_IQ2_XS: u32 = 17;
const GGML_TYPE_IQ3_XXS: u32 = 18;
const GGML_TYPE_IQ1_S: u32 = 19;
const GGML_TYPE_IQ1_M: u32 = 29;
const GGML_TYPE_Q1_0: u32 = 41;
const GGML_TYPE_Q2_0: u32 = 42;
const GGML_TYPE_IQ3_S: u32 = 21;
const GGML_TYPE_IQ2_S: u32 = 22;
const GGML_TYPE_I16: u32 = 25;
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_IQ4_XS: u32 = 23;
const GGML_TYPE_I32: u32 = 26;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_MXFP4: u32 = 39;
const GGML_TYPE_NVFP4: u32 = 40;
const GGML_TYPE_COLLIDING_FP8: u32 = 43;

/// IQ4_NL non-linear codebook constants. 16 signed entries selected by
/// 4-bit indices in `block_iq4_nl::qs`. Verified byte-equal with
/// the reference codebook. ADR-022 Phase 1.
const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// GGUF metadata value types.
#[derive(Debug, Clone)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl MetadataValue {
    /// Try to interpret this value as a string reference.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Try to interpret this value as a u32.
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetadataValue::Uint32(v) => Some(*v),
            MetadataValue::Uint8(v) => Some(*v as u32),
            MetadataValue::Uint16(v) => Some(*v as u32),
            // Writers disagree on width and sign; the value decides.
            MetadataValue::Int8(v) => u32::try_from(*v).ok(),
            MetadataValue::Int16(v) => u32::try_from(*v).ok(),
            MetadataValue::Int32(v) => u32::try_from(*v).ok(),
            MetadataValue::Int64(v) => u32::try_from(*v).ok(),
            MetadataValue::Uint64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Try to interpret this value as an f32.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetadataValue::Float32(v) => Some(*v),
            MetadataValue::Float64(v) => Some(*v as f32),
            _ => None,
        }
    }
}

/// Information about a single tensor in the GGUF file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Tensor name (e.g. "blk.0.attn_q.weight").
    pub name: String,
    /// Tensor shape in logical outermost-first order. GGUF stores dimensions
    /// innermost-first; the parser reverses them exactly once at the boundary.
    pub shape: Vec<usize>,
    /// GGML quantization type.
    pub ggml_type: GgmlType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
    /// Total byte length of this tensor's data.
    pub byte_len: usize,
    /// Zero-based physical shard whose data section owns this tensor.
    pub shard_index: usize,
}

/// A parsed GGUF file, ready for lazy tensor loading.
///
/// The file is kept open so that tensor data can be read on demand via
/// [`load_tensor`](GgufFile::load_tensor) and
/// [`load_tensor_f32`](GgufFile::load_tensor_f32).
pub struct GgufFile {
    metadata: HashMap<String, MetadataValue>,
    tensors: HashMap<String, TensorInfo>,
    sources: Vec<shards::Source>,
    bounded_header_usage:Option<GgufHeaderUsage>,
    excluded_tensors: HashSet<String>,
}

/// File-backed Metal segments and typed tensor views for one GGUF/device pair.
///
/// Large models are split only when they exceed Metal's per-buffer limit.
/// Individual tensors are views into these shared resources, matching the
/// resource topology used by the reference Metal mmap loader.
pub struct GgufMappedTensorSet<'a> {
    gguf: &'a GgufFile,
    segments: Vec<MappedTensorSegment>,
    storage_plan: GgufMappedTensorStoragePlan,
}

struct MappedTensorSegment {
    shard_index: usize,
    file_start: usize,
    file_end: usize,
    buffer: MlxBuffer,
}

/// Pointer-free physical storage plan for one GGUF's shared Metal mappings.
///
/// The plan is computed from the same page-rounded segment ranges consumed by
/// [`GgufFile::map_tensor_data`]. It therefore lets callers perform memory
/// admission before creating mmap or Metal resources without approximating
/// tensor padding, shared pages, gaps, or the device's per-buffer limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufMappedTensorStoragePlan {
    segment_physical_byte_lens: Vec<usize>,
    physical_byte_len: usize,
    excluded_byte_len: usize,
    excluded_tensor_count: usize,
}

impl GgufMappedTensorStoragePlan {
    fn from_ranges(ranges: &[MappedTensorRange]) -> Result<Self> {
        let mut physical_byte_len = 0usize;
        let mut segment_physical_byte_lens = Vec::with_capacity(ranges.len());
        for range in ranges {
            physical_byte_len = physical_byte_len
                .checked_add(range.physical_byte_len)
                .ok_or_else(|| {
                    MlxError::InvalidArgument(
                        "GGUF mapped tensor physical byte total overflow".into(),
                    )
                })?;
            segment_physical_byte_lens.push(range.physical_byte_len);
        }
        Ok(Self {
            segment_physical_byte_lens,
            physical_byte_len,
            excluded_byte_len: 0,
            excluded_tensor_count: 0,
        })
    }

    /// Total page-rounded bytes owned by the planned Metal resources.
    pub fn physical_byte_len(&self) -> usize {
        self.physical_byte_len
    }

    /// Logical packed bytes excluded from Metal, not a physical-RAM credit.
    /// Shared-page prefix/tail bytes remain counted in physical_byte_len.
    pub fn excluded_byte_len(&self) -> usize { self.excluded_byte_len }

    pub fn excluded_tensor_count(&self) -> usize { self.excluded_tensor_count }

    /// Number of shared Metal resources in the plan.
    pub fn segment_count(&self) -> usize {
        self.segment_physical_byte_lens.len()
    }

    /// Page-rounded physical byte length of each shared Metal resource.
    pub fn segment_physical_byte_lens(&self) -> &[usize] {
        &self.segment_physical_byte_lens
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MappedTensorRange {
    shard_index: usize,
    file_start: usize,
    file_end: usize,
    physical_byte_len: usize,
}

impl GgufMappedTensorSet<'_> {
    /// Return a typed view of a raw GGUF tensor without allocating or copying
    /// its payload.
    pub fn load_tensor(&self, name: &str) -> Result<MlxBuffer> {
        self.gguf.require_included(name)?;
        let info = self.gguf.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        let file_start = self.gguf.sources[info.shard_index].info.tensor_data_offset
            .checked_add(info.offset).and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| MlxError::InvalidArgument(format!("tensor '{}' file offset does not fit this host", info.name)))?;
        let file_end = file_start.checked_add(info.byte_len).ok_or_else(|| {
            MlxError::InvalidArgument(format!("tensor '{}' file range overflow", info.name))
        })?;
        let segment = self
            .segments
            .iter()
            .find(|segment| segment.shard_index == info.shard_index
                && segment.file_start <= file_start && file_end <= segment.file_end)
            .ok_or_else(|| {
                MlxError::InvalidArgument(format!(
                    "tensor '{}' is not contained in a mapped GGUF segment",
                    info.name
                ))
            })?;
        segment.buffer.data_view(
            file_start - segment.file_start,
            info.byte_len,
            raw_tensor_dtype(info.ggml_type),
            info.shape.clone(),
        )
    }

    /// Number of shared Metal resources backing all tensor views.
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    /// Exact page-rounded bytes owned by the shared Metal resources.
    pub fn physical_byte_len(&self) -> usize {
        self.storage_plan.physical_byte_len()
    }

    /// Physical storage plan used to construct this mapped tensor set.
    pub fn storage_plan(&self) -> &GgufMappedTensorStoragePlan {
        &self.storage_plan
    }
}

// ---------------------------------------------------------------------------
// Low-level read helpers
// ---------------------------------------------------------------------------

/// Read a little-endian u8.
fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read u8: {e}")))?;
    Ok(buf[0])
}

/// Read a little-endian i8.
fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

/// Read a little-endian u16.
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read u16: {e}")))?;
    Ok(u16::from_le_bytes(buf))
}

/// Read a little-endian i16.
fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read i16: {e}")))?;
    Ok(i16::from_le_bytes(buf))
}

/// Read a little-endian u32.
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read u32: {e}")))?;
    Ok(u32::from_le_bytes(buf))
}

/// Read a little-endian i32.
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read i32: {e}")))?;
    Ok(i32::from_le_bytes(buf))
}

/// Read a little-endian u64.
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read u64: {e}")))?;
    Ok(u64::from_le_bytes(buf))
}

/// Read a little-endian i64.
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read i64: {e}")))?;
    Ok(i64::from_le_bytes(buf))
}

/// Read a little-endian f32.
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read f32: {e}")))?;
    Ok(f32::from_le_bytes(buf))
}

/// Read a little-endian f64.
fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)
        .map_err(|e| MlxError::GgufParseError(format!("read f64: {e}")))?;
    Ok(f64::from_le_bytes(buf))
}

/// Read a GGUF-format string: u64 length followed by UTF-8 bytes (not
/// null-terminated).
// ---------------------------------------------------------------------------
// GGML type mapping
// ---------------------------------------------------------------------------

/// Map a GGML type ID (u32 from the GGUF file) to our `GgmlType` enum.
fn ggml_type_from_u32(id: u32) -> Result<GgmlType> {
    match id {
        GGML_TYPE_F32 => Ok(GgmlType::F32),
        GGML_TYPE_F16 => Ok(GgmlType::F16),
        GGML_TYPE_Q4_0 => Ok(GgmlType::Q4_0),
        GGML_TYPE_Q5_0 => Ok(GgmlType::Q5_0),
        GGML_TYPE_Q4_1 => Ok(GgmlType::Q4_1),
        GGML_TYPE_Q5_1 => Ok(GgmlType::Q5_1),
        GGML_TYPE_Q8_0 => Ok(GgmlType::Q8_0),
        GGML_TYPE_Q2_K => Ok(GgmlType::Q2_K),
        GGML_TYPE_Q3_K => Ok(GgmlType::Q3_K),
        GGML_TYPE_Q4_K => Ok(GgmlType::Q4_K),
        GGML_TYPE_Q5_K => Ok(GgmlType::Q5_K),
        GGML_TYPE_Q6_K => Ok(GgmlType::Q6_K),
        GGML_TYPE_IQ2_XXS => Ok(GgmlType::IQ2_XXS),
        GGML_TYPE_IQ2_XS => Ok(GgmlType::IQ2_XS),
        GGML_TYPE_IQ3_XXS => Ok(GgmlType::IQ3_XXS),
        GGML_TYPE_IQ1_S => Ok(GgmlType::IQ1_S),
        GGML_TYPE_IQ1_M => Ok(GgmlType::IQ1_M),
        GGML_TYPE_Q1_0 => Ok(GgmlType::Q1_0),
        GGML_TYPE_Q2_0 => Ok(GgmlType::Q2_0),
        GGML_TYPE_IQ3_S => Ok(GgmlType::IQ3_S),
        GGML_TYPE_IQ2_S => Ok(GgmlType::IQ2_S),
        GGML_TYPE_I16 => Ok(GgmlType::I16),
        GGML_TYPE_IQ4_NL => Ok(GgmlType::IQ4_NL),
        GGML_TYPE_IQ4_XS => Ok(GgmlType::IQ4_XS),
        GGML_TYPE_I32 => Ok(GgmlType::I32),
        GGML_TYPE_BF16 => Ok(GgmlType::BF16),
        GGML_TYPE_MXFP4 => Ok(GgmlType::MXFP4),
        GGML_TYPE_NVFP4 => Ok(GgmlType::NVFP4),
        GGML_TYPE_COLLIDING_FP8 => Err(MlxError::GgufParseError(
            "wire 43 requires tensor extent and encoding-marker classification".into(),
        )),
        other => Err(MlxError::GgufParseError(format!(
            "unsupported GGML type ID {other}"
        ))),
    }
}

/// Compute the byte length of a tensor from its shape and GGML type.
///
/// For quantized types, the logical innermost dimension (`shape.last()` after
/// the parser's boundary reversal) must be divisible by the block's element
/// count. GGML blocks never span rows.
fn compute_byte_len(shape: &[usize], ggml_type: GgmlType) -> Result<usize> {
    let (&innermost, outer_shape) = shape.split_last().ok_or_else(|| {
        MlxError::GgufParseError("tensor shape must contain at least one dimension".into())
    })?;
    if innermost == 0 || outer_shape.contains(&0) {
        return Err(MlxError::GgufParseError(
            "tensor shape dimensions must be non-zero".into(),
        ));
    }

    let elems_per_block = ggml_type.block_values() as usize;
    let bytes_per_block = ggml_type.block_bytes() as usize;

    if innermost % elems_per_block != 0 {
        return Err(MlxError::GgufParseError(format!(
            "innermost dimension {innermost} not divisible by block size {elems_per_block} \
             for type {:?}; GGML blocks cannot span rows",
            ggml_type
        )));
    }

    let outer_rows = outer_shape.iter().try_fold(1usize, |rows, dimension| {
        rows.checked_mul(*dimension)
            .ok_or_else(|| MlxError::GgufParseError("tensor outer-row count overflow".into()))
    })?;
    let blocks_per_row = innermost / elems_per_block;
    outer_rows
        .checked_mul(blocks_per_row)
        .and_then(|blocks| blocks.checked_mul(bytes_per_block))
        .ok_or_else(|| MlxError::GgufParseError("tensor byte length overflow".into()))
}

// ---------------------------------------------------------------------------
// Dequantization
// ---------------------------------------------------------------------------

/// Convert a raw little-endian f16 (2 bytes) to f32.
#[inline]
fn f16_from_le_bytes(bytes: [u8; 2]) -> f32 {
    f16::from_le_bytes(bytes).to_f32()
}

/// Convert a raw little-endian BF16 scalar to f32 for diagnostic callers.
#[inline]
fn bf16_from_le_bytes(bytes: [u8; 2]) -> f32 {
    bf16::from_le_bytes(bytes).to_f32()
}

/// Dequantize Q4_0 blocks to f32.
///
/// Block layout (18 bytes, 32 elements):
///   f16 d          — scale
///   u8  qs[16]     — packed 4-bit values (low nibble = first 16, high nibble = last 16)
fn dequantize_q4_0(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 18;
    const BLOCK_ELEMS: usize = 32;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q4_0 data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q4_0 output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..18]; // 16 bytes

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        for j in 0..16 {
            let x0 = (qs[j] & 0x0F) as i16 - 8;
            let x1 = (qs[j] >> 4) as i16 - 8;
            out[j] = x0 as f32 * d;
            out[j + 16] = x1 as f32 * d;
        }
    }
    Ok(())
}

/// Dequantize Q5_0 blocks to f32.
///
/// Block layout (22 bytes, 32 elements):
///   f16 d          — scale
///   u32 qh         — one high bit for each quantized value
///   u8  qs[16]     — packed low nibbles (first 16, then second 16)
fn dequantize_q5_0(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 22;
    const BLOCK_ELEMS: usize = 32;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q5_0 data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q5_0 output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let qs = &block[6..22];
        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        for j in 0..16 {
            let low = (qs[j] & 0x0f) as u32 | (((qh >> j) & 1) << 4);
            let high = (qs[j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
            out[j] = (low as i32 - 16) as f32 * d;
            out[j + 16] = (high as i32 - 16) as f32 * d;
        }
    }
    Ok(())
}

/// Dequantize Q8_0 blocks to f32.
///
/// Block layout (34 bytes, 32 elements):
///   f16 d         — scale
///   i8  qs[32]    — signed 8-bit quantized values
fn dequantize_q8_0(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 34;
    const BLOCK_ELEMS: usize = 32;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q8_0 data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q8_0 output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..34]; // 32 bytes of i8

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        for j in 0..32 {
            out[j] = (qs[j] as i8) as f32 * d;
        }
    }
    Ok(())
}

/// Extract a (scale, min) pair for sub-block `j` from the 12-byte scales
/// array used by Q4_K and Q5_K.
///
/// This matches candle's `get_scale_min_k4` exactly:
///
/// For j < 4:
///   scale = scales[j] & 63
///   min   = scales[j + 4] & 63
///
/// For j >= 4:
///   scale = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
///   min   = (scales[j + 4] >> 4)  | ((scales[j]     >> 6) << 4)
#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        let sc = scales[j] & 63;
        let m = scales[j + 4] & 63;
        (sc, m)
    } else {
        let sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Dequantize GGML Q2_K super-blocks to f32.
///
/// Each 84-byte block stores sixteen 16-value groups. `scales[g]` packs
/// a 4-bit multiplier in its low nibble and a 4-bit minimum multiplier
/// in its high nibble. Four consecutive groups share one two-bit plane
/// in `qs`; the two 128-value halves use separate 32-byte regions.
fn dequantize_q2_k(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 84;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q2_K data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q2_K output buffer too small".into(),
        ));
    }

    for block_index in 0..num_blocks {
        let block = &data[block_index * BLOCK_BYTES..(block_index + 1) * BLOCK_BYTES];
        let scales = &block[..16];
        let qs = &block[16..80];
        let d = f16_from_le_bytes([block[80], block[81]]);
        let dmin = f16_from_le_bytes([block[82], block[83]]);
        let out = &mut output[block_index * BLOCK_ELEMS..(block_index + 1) * BLOCK_ELEMS];

        for (group, &scale) in scales.iter().enumerate() {
            let scale_value = d * (scale & 0x0f) as f32;
            let min_value = dmin * (scale >> 4) as f32;
            let half = group / 8;
            let group_in_half = group % 8;
            let shift = 2 * (group_in_half / 2);
            let q_offset = half * 32 + (group_in_half % 2) * 16;

            for lane in 0..16 {
                let quant = (qs[q_offset + lane] >> shift) & 0x03;
                out[group * 16 + lane] = scale_value * quant as f32 - min_value;
            }
        }
    }

    Ok(())
}

/// Dequantize GGML Q3_K super-blocks to f32.
///
/// Each 110-byte block stores 256 values as 16 groups of 16. `qs` carries
/// the low two bits and `hmask` selects whether the decoded value is in
/// `[0, 3]` or `[-4, -1]`. The 16 group scales are signed values represented
/// by packed 6-bit integers biased by 32.
///
/// Layout and unpacking follow the ggml
/// `block_q3_K` / `dequantize_row_q3_K` definitions.
fn dequantize_q3_k(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 110;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q3_K data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q3_K output buffer too small".into(),
        ));
    }

    for block_index in 0..num_blocks {
        let block = &data[block_index * BLOCK_BYTES..(block_index + 1) * BLOCK_BYTES];
        let hmask = &block[..32];
        let qs = &block[32..96];
        let scales = &block[96..108];
        let d = f16_from_le_bytes([block[108], block[109]]);
        let out = &mut output[block_index * BLOCK_ELEMS..(block_index + 1) * BLOCK_ELEMS];

        for group in 0..16 {
            let low = if group < 8 {
                scales[group] & 0x0f
            } else {
                scales[group - 8] >> 4
            };
            let high = (scales[8 + group % 4] >> (2 * (group / 4))) & 0x03;
            let group_scale = d * ((low | (high << 4)) as f32 - 32.0);

            let half = group / 8;
            let group_in_half = group % 8;
            let q_offset = half * 32 + (group_in_half % 2) * 16;
            let shift = 2 * (group_in_half / 2);
            let high_mask = 1u8 << (group / 2);

            for lane in 0..16 {
                let low_bits = ((qs[q_offset + lane] >> shift) & 0x03) as i8;
                let quant = low_bits
                    - if hmask[(group_in_half % 2) * 16 + lane] & high_mask == 0 {
                        4
                    } else {
                        0
                    };
                out[group * 16 + lane] = group_scale * quant as f32;
            }
        }
    }

    Ok(())
}

/// Dequantize Q5_K blocks to f32.
///
/// Block layout (176 bytes, 256 elements):
///   f16 d           — super-block scale      (offset 0,  2 bytes)
///   f16 dmin        — super-block minimum     (offset 2,  2 bytes)
///   u8  scales[12]  — packed 6-bit scales/mins (offset 4,  12 bytes; shared with Q4_K)
///   u8  qh[32]      — high bits of quants      (offset 16, 32 bytes = QK_K/8)
///   u8  qs[128]     — low 4 bits of quants     (offset 48, 128 bytes = QK_K/2)
///
/// 8 sub-blocks of 32 elements each. Dequantization walks pairs of
/// sub-blocks (is, is+1), each pair consumes 32 bytes of qs (low nibble
/// for is, high nibble for is+1). The qh array is SHARED across all 4
/// pairs — the high bit per element is masked out of qh using shifting
/// selector values `u1 = 1 << (2*pair_idx)` / `u2 = 2 << (2*pair_idx)`.
///
/// Spec source: derived from the ggml `dequantize_row_q5_K` definition.
/// No code copied — formula reproduced from the mathematical definition.
fn dequantize_q5_k(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 176;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q5_K data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q5_K output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];

        let d = f16_from_le_bytes([block[0], block[1]]);
        let dmin = f16_from_le_bytes([block[2], block[3]]);
        let scales = &block[4..16]; // 12 bytes
        let qh = &block[16..48]; // 32 bytes — high bit of quants
        let qs = &block[48..176]; // 128 bytes — low 4 bits

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        // Process 4 pairs of sub-blocks (256 values total).
        // u1 / u2 are the high-bit selector masks: they shift left by 2 each
        // iteration so the 4 pairs pick bits 0/1, 2/3, 4/5, 6/7 of each qh byte.
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        let mut ys_index = 0usize;
        let mut ql_off = 0usize;

        while ql_off < 128 {
            let ql = &qs[ql_off..ql_off + 32];

            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = dmin * m2 as f32;

            // Sub-block `is` (low nibble + high bit from qh masked by u1).
            for l in 0..32 {
                let low = (ql[l] & 0x0F) as u32;
                let high = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q = low + high;
                out[ys_index] = d1 * q as f32 - m1;
                ys_index += 1;
            }
            // Sub-block `is + 1` (high nibble + high bit from qh masked by u2).
            for l in 0..32 {
                let low = (ql[l] >> 4) as u32;
                let high = if (qh[l] & u2) != 0 { 16 } else { 0 };
                let q = low + high;
                out[ys_index] = d2 * q as f32 - m2;
                ys_index += 1;
            }

            is += 2;
            ql_off += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(())
}

/// Dequantize I16 tensors to f32.
///
/// Simple bitcast: `f32_val = i16_val as f32`. No scale metadata is used
/// (apex GGUF convention — raw int16 values are meaningful as-is).
///
/// ADR-013 Decision 12 originally anticipated a per-tensor scale factor,
/// but the apex GGUF does not emit one; values are stored as raw ints.
/// If future GGUFs emit a scale, extend this with a scale parameter.
fn dequantize_i16(data: &[u8], output: &mut [f32]) -> Result<()> {
    if data.len() % 2 != 0 {
        return Err(MlxError::GgufParseError(format!(
            "I16 data length {} not even",
            data.len()
        )));
    }
    let num_elements = data.len() / 2;
    if output.len() < num_elements {
        return Err(MlxError::GgufParseError(
            "I16 output buffer too small".into(),
        ));
    }
    for i in 0..num_elements {
        let v = i16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
        output[i] = v as f32;
    }
    Ok(())
}

/// Convert raw little-endian I32 values to f32 for callers that explicitly
/// request a floating-point view. The normal hash-router load path preserves
/// exact integers through [`GgufFile::load_tensor`].
fn dequantize_i32(data: &[u8], output: &mut [f32]) -> Result<()> {
    if data.len() % 4 != 0 {
        return Err(MlxError::GgufParseError(format!(
            "I32 data length {} is not divisible by four",
            data.len()
        )));
    }
    let num_elements = data.len() / 4;
    if output.len() < num_elements {
        return Err(MlxError::GgufParseError(
            "I32 output buffer too small".into(),
        ));
    }
    for (chunk, value) in data.chunks_exact(4).zip(output.iter_mut()) {
        *value = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32;
    }
    Ok(())
}

/// Dequantize Q4_K blocks to f32.
///
/// Block layout (144 bytes, 256 elements):
///   f16 d          — super-block scale          (offset 0,  2 bytes)
///   f16 dmin       — super-block minimum         (offset 2,  2 bytes)
///   u8  scales[12] — packed sub-block scales/mins (offset 4, 12 bytes)
///   u8  qs[128]    — packed 4-bit quantized values (offset 16, 128 bytes)
///
/// 8 sub-blocks of 32 elements each.  Each pair of sub-blocks (64 elements)
/// shares 32 bytes of qs — the low nibble gives the first sub-block, the
/// high nibble gives the second.
fn dequantize_q4_k(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 144;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q4_K data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q4_K output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];

        let d = f16_from_le_bytes([block[0], block[1]]);
        let dmin = f16_from_le_bytes([block[2], block[3]]);
        let scales = &block[4..16]; // 12 bytes
        let qs = &block[16..144]; // 128 bytes

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        // Process 4 pairs of sub-blocks (8 sub-blocks total, 256 elements).
        // Each iteration handles 64 elements: sub-block `is` (low nibbles)
        // and sub-block `is+1` (high nibbles) from 32 bytes of qs.
        let mut is = 0usize;
        let mut ys_index = 0usize;

        // Step through the 256-element super-block in chunks of 64.
        // j tracks the byte offset within qs.
        let mut j = 0usize;
        while j < 128 {
            let q = &qs[j..j + 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            // Low nibbles: sub-block `is` (32 elements)
            for byte in q.iter() {
                out[ys_index] = d1 * (*byte & 0xF) as f32 - min1;
                ys_index += 1;
            }
            // High nibbles: sub-block `is + 1` (32 elements)
            for byte in q.iter() {
                out[ys_index] = d2 * (*byte >> 4) as f32 - min2;
                ys_index += 1;
            }

            is += 2;
            j += 32;
        }
    }
    Ok(())
}

/// Dequantize Q6_K blocks to f32.
///
/// Block layout (210 bytes, 256 elements):
///   u8   ql[128]   — low 4 bits of quantized values  (offset 0, 128 bytes)
///   u8   qh[64]    — high 2 bits of quantized values  (offset 128, 64 bytes)
///   i8   scales[16] — sub-block scales                (offset 192, 16 bytes)
///   f16  d          — super-block scale               (offset 208, 2 bytes)
///
/// 256 elements organized as 2 groups of 128.  Each group of 128 has its own
/// ql[64], qh[32] region and produces 4 interleaved sub-groups of 32.
fn dequantize_q6_k(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 210;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q6_K data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q6_K output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];

        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208]; // i8 scales[16]
        let d = f16_from_le_bytes([block[208], block[209]]);

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        // Process in two groups of 128 (idx = 0 and idx = 1).
        for idx in 0..2 {
            let ql_base = &ql[64 * idx..];
            let qh_base = &qh[32 * idx..];
            let sc_base = &sc[8 * idx..];
            let out_base = &mut out[128 * idx..];

            for l in 0..32 {
                let is = l / 16; // 0 for l in 0..16, 1 for l in 16..32

                let q1 = ((ql_base[l] & 0xF) | ((qh_base[l] & 3) << 4)) as i8 - 32_i8;
                let q2 = ((ql_base[l + 32] & 0xF) | (((qh_base[l] >> 2) & 3) << 4)) as i8 - 32_i8;
                let q3 = ((ql_base[l] >> 4) | (((qh_base[l] >> 4) & 3) << 4)) as i8 - 32_i8;
                let q4 = ((ql_base[l + 32] >> 4) | (((qh_base[l] >> 6) & 3) << 4)) as i8 - 32_i8;

                out_base[l] = d * sc_base[is] as i8 as f32 * q1 as f32;
                out_base[l + 32] = d * sc_base[is + 2] as i8 as f32 * q2 as f32;
                out_base[l + 64] = d * sc_base[is + 4] as i8 as f32 * q3 as f32;
                out_base[l + 96] = d * sc_base[is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
    Ok(())
}

/// Dequantize F16 data to F32.
fn dequantize_f16(data: &[u8], output: &mut [f32]) -> Result<()> {
    if data.len() % 2 != 0 {
        return Err(MlxError::GgufParseError("F16 data length not even".into()));
    }
    let count = data.len() / 2;
    if output.len() < count {
        return Err(MlxError::GgufParseError(
            "F16 output buffer too small".into(),
        ));
    }
    for i in 0..count {
        output[i] = f16_from_le_bytes([data[2 * i], data[2 * i + 1]]);
    }
    Ok(())
}

/// Convert BF16 data to F32 for diagnostic and explicitly-F32 callers.
/// The default raw loader preserves the BF16 payload and dtype unchanged.
fn dequantize_bf16(data: &[u8], output: &mut [f32]) -> Result<()> {
    if data.len() % 2 != 0 {
        return Err(MlxError::GgufParseError("BF16 data length not even".into()));
    }
    let count = data.len() / 2;
    if output.len() < count {
        return Err(MlxError::GgufParseError(
            "BF16 output buffer too small".into(),
        ));
    }
    for i in 0..count {
        output[i] = bf16_from_le_bytes([data[2 * i], data[2 * i + 1]]);
    }
    Ok(())
}

/// Reinterpret F32 little-endian bytes into the output slice.
fn copy_f32(data: &[u8], output: &mut [f32]) -> Result<()> {
    if data.len() % 4 != 0 {
        return Err(MlxError::GgufParseError(
            "F32 data length not multiple of 4".into(),
        ));
    }
    let count = data.len() / 4;
    if output.len() < count {
        return Err(MlxError::GgufParseError(
            "F32 output buffer too small".into(),
        ));
    }
    for i in 0..count {
        output[i] = f32::from_le_bytes([
            data[4 * i],
            data[4 * i + 1],
            data[4 * i + 2],
            data[4 * i + 3],
        ]);
    }
    Ok(())
}

/// Dequantize Q5_1 blocks to f32.
///
/// Block layout (24 bytes, 32 elements):
///   f16 d   — block scale            (offset 0,  2 bytes)
///   f16 m   — block min term         (offset 2,  2 bytes)
///   u32 qh  — high-bit pack          (offset 4,  4 bytes)
///   u8  qs[16] — packed 4-bit lo nibbles (offset 8, 16 bytes)
///
/// Per-element: `out[j]      = d * x0 + m`, `out[j + 16] = d * x1 + m`,
/// where `x0 = (qs[j] & 0x0F) | ((qh >> j) << 4) & 0x10`,
///       `x1 = (qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10)`.
///
/// Peer port of `dequantize_row_q5_1`.
/// ADR-022 Phase 1.
fn dequantize_q5_1(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 24;
    const BLOCK_ELEMS: usize = 32;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "Q5_1 data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "Q5_1 output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];

        let d = f16_from_le_bytes([block[0], block[1]]);
        let m = f16_from_le_bytes([block[2], block[3]]);
        let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        let qs = &block[8..24]; // 16 bytes

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        for j in 0..(BLOCK_ELEMS / 2) {
            // High-bit packed: bit j of qh contributes to position j;
            // bit (j + 16) contributes to position j + 16. Mirrors
            // `dequantize_row_q5_1` byte-for-byte.
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((qs[j] & 0x0F) | xh_0) as i32;
            let x1 = ((qs[j] >> 4) | xh_1) as i32;
            out[j] = (x0 as f32) * d + m;
            out[j + BLOCK_ELEMS / 2] = (x1 as f32) * d + m;
        }
    }
    Ok(())
}

/// Dequantize IQ4_NL blocks to f32.
///
/// Block layout (18 bytes, 32 elements):
///   f16 d      — block scale                (offset 0,  2 bytes)
///   u8  qs[16] — 16 × pair of 4-bit indices (offset 2, 16 bytes)
///
/// Per-element: `out[j]      = d * KVALUES_IQ4_NL[qs[j] & 0x0F]`,
///              `out[j + 16] = d * KVALUES_IQ4_NL[qs[j] >> 4]`.
///
/// Peer port of `dequantize_row_iq4_nl`.
/// Codebook table verified byte-equal against the reference. ADR-022 Phase 1.
fn dequantize_iq4_nl(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 18;
    const BLOCK_ELEMS: usize = 32;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "IQ4_NL data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "IQ4_NL output buffer too small".into(),
        ));
    }

    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];

        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..18];

        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];

        for j in 0..(BLOCK_ELEMS / 2) {
            let lo = (qs[j] & 0x0F) as usize;
            let hi = (qs[j] >> 4) as usize;
            out[j] = d * KVALUES_IQ4_NL[lo] as f32;
            out[j + BLOCK_ELEMS / 2] = d * KVALUES_IQ4_NL[hi] as f32;
        }
    }
    Ok(())
}

/// Dequantize raw IQ4_XS bytes to f32. Pure-Rust mirror of
/// `dequantize_row_iq4_xs`.
///
/// Block layout (256-element super-block, 136 bytes):
///   - d:        2 bytes f16 super-block scale
///   - scales_h: 2 bytes u16, holds 8 × 2-bit sub-block scale tops
///   - scales_l: 4 bytes, holds 8 × 4-bit sub-block scale low nibbles
///     (two sub-blocks per byte: low nibble = sub-block 2k, high nibble = 2k+1)
///   - qs:     128 bytes, nibble-packed 4-bit codebook indices
///
/// Per sub-block ib32 ∈ [0,7]:
///   ls = (scales_l[ib32/2] >> 4*(ib32%2)) & 0xf
///      | ((scales_h >> 2*ib32) & 3) << 4
///   dl = d * (ls - 32)
/// Per element pair (j in [0,15]) in sub-block ib32:
///   out[j]      = dl * KVALUES_IQ4_NL[qs[16*ib32 + j] & 0xf]
///   out[j + 16] = dl * KVALUES_IQ4_NL[qs[16*ib32 + j] >> 4]
///
/// Codebook is shared with IQ4_NL. ADR-033 §Pi 2026-05-22.
fn dequantize_iq4_xs(data: &[u8], output: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 136;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "IQ4_XS data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }
    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "IQ4_XS output buffer too small".into(),
        ));
    }
    for i in 0..num_blocks {
        let block = &data[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let d = f16_from_le_bytes([block[0], block[1]]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..];
        let out = &mut output[i * BLOCK_ELEMS..(i + 1) * BLOCK_ELEMS];
        for ib32 in 0..(BLOCK_ELEMS / 32) {
            let lo_nibble = (scales_l[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf;
            let hi_two = ((scales_h >> (2 * ib32)) & 0x3) as u8;
            let ls = (lo_nibble | (hi_two << 4)) as i32;
            let dl = d * ((ls - 32) as f32);
            let qs_sub = &qs[16 * ib32..16 * (ib32 + 1)];
            let out_sub = &mut out[32 * ib32..32 * (ib32 + 1)];
            for j in 0..16 {
                let lo = (qs_sub[j] & 0x0f) as usize;
                let hi = (qs_sub[j] >> 4) as usize;
                out_sub[j] = dl * KVALUES_IQ4_NL[lo] as f32;
                out_sub[j + 16] = dl * KVALUES_IQ4_NL[hi] as f32;
            }
        }
    }
    Ok(())
}

/// Dequantize GGML IQ2_XXS super-blocks to f32.
///
/// Block layout (66 bytes, 256 values): `f16 d` then `u16 qs[32]`. Each
/// 32-value sub-block `ib32` reads two little-endian `u32` from
/// `qs[4*ib32 .. 4*ib32 + 4]`: the low word holds four 8-bit grid indices,
/// the high word four 7-bit sign indices (bits `7l..7l+7`) and a 4-bit
/// scale (bits 28..32). The expressions follow ggml's
/// `dequantize_row_iq2_xxs` in evaluation order, with no additions that a
/// compiler could contract, so the output is bit-exact.
fn dequantize_iq2_xxs(data: &[u8], output: &mut [f32]) -> Result<()> {
    use crate::quant::iq_tables::{IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    const BLOCK_BYTES: usize = 66;
    const BLOCK_ELEMS: usize = 256;

    if data.len() % BLOCK_BYTES != 0 {
        return Err(MlxError::GgufParseError(format!(
            "IQ2_XXS data length {} not divisible by block size {BLOCK_BYTES}",
            data.len()
        )));
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    if output.len() < num_blocks * BLOCK_ELEMS {
        return Err(MlxError::GgufParseError(
            "IQ2_XXS output buffer too small".into(),
        ));
    }

    for block_index in 0..num_blocks {
        let block = &data[block_index * BLOCK_BYTES..(block_index + 1) * BLOCK_BYTES];
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..];
        let out = &mut output[block_index * BLOCK_ELEMS..(block_index + 1) * BLOCK_ELEMS];

        for ib32 in 0..8 {
            let words = &qs[8 * ib32..8 * ib32 + 8];
            let grid_indices = [words[0], words[1], words[2], words[3]];
            let aux1 = u32::from_le_bytes([words[4], words[5], words[6], words[7]]);
            let db = d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[grid_indices[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let y = &mut out[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                for j in 0..8 {
                    let sign = if signs & KMASK_IQ2XS[j] != 0 {
                        -1.0f32
                    } else {
                        1.0f32
                    };
                    y[j] = db * grid[j] as f32 * sign;
                }
            }
        }
    }

    Ok(())
}

/// Test-only export of `dequantize_q5_1` for ADR-022 parity tests in
/// `/opt/mlx-native/tests/adr_022_phase1_dequant_parity.rs`. Hidden
/// behind a doc(hidden) marker so it's not part of the public API but
/// is accessible from integration tests via crate::gguf.
#[doc(hidden)]
pub fn test_only_dequantize_q5_1(data: &[u8], output: &mut [f32]) -> Result<()> {
    dequantize_q5_1(data, output)
}

/// Test-only export of `dequantize_iq4_xs` for ADR-033 §Pi parity tests.
#[doc(hidden)]
pub fn test_only_dequantize_iq4_xs(data: &[u8], output: &mut [f32]) -> Result<()> {
    dequantize_iq4_xs(data, output)
}

/// Test-only export of `dequantize_iq4_nl` for ADR-022 parity tests.
#[doc(hidden)]
pub fn test_only_dequantize_iq4_nl(data: &[u8], output: &mut [f32]) -> Result<()> {
    dequantize_iq4_nl(data, output)
}

/// Test-only accessor for `KVALUES_IQ4_NL` so parity tests can pin the
/// codebook bytes against the reference source of truth.
#[doc(hidden)]
pub fn test_only_kvalues_iq4_nl() -> [i8; 16] {
    KVALUES_IQ4_NL
}

/// Test-only export of `dequantize_to_f32` for ADR-022 Phase-2 Q5_K
/// dense parity tests. Routes through the same dispatch as the
/// production load path. Hidden from rustdoc.
#[doc(hidden)]
pub fn test_only_dequantize(data: &[u8], ggml_type: GgmlType, output: &mut [f32]) -> Result<()> {
    dequantize_to_f32(data, ggml_type, output)
}

/// Test-only export for pinning GGUF type-ID and byte-sizing contracts.
#[doc(hidden)]
pub fn test_only_ggml_type_from_u32(id: u32) -> Result<GgmlType> {
    ggml_type_from_u32(id)
}

/// Test-only export for pinning quantized tensor byte sizing.
#[doc(hidden)]
pub fn test_only_compute_byte_len(shape: &[usize], ggml_type: GgmlType) -> Result<usize> {
    compute_byte_len(shape, ggml_type)
}

/// Decode whole blocks of one GGML type into F32 without allocating.
///
/// This is the decoder [`GgufFile::load_tensor_f32`] uses. `data` must be a
/// non-zero number of complete blocks and `out` exactly their values, so any
/// row or run of rows can be decoded on its own. NVFP4 also needs its outer
/// factor and is refused here; read it with [`GgufFile::nvfp4_rows`].
pub fn decode_ggml_to_f32(data: &[u8], kind: GgmlType, out: &mut [f32]) -> Result<()> {
    let block_bytes = kind.block_bytes() as usize;
    let values = (data.len() / block_bytes).checked_mul(kind.block_values() as usize);
    if data.is_empty() || data.len() % block_bytes != 0 || values != Some(out.len()) {
        return Err(MlxError::InvalidArgument(format!(
            "{kind:?} decode needs complete {block_bytes}-byte blocks of {} values, got {} bytes for {} values",
            kind.block_values(),
            data.len(),
            out.len()
        )));
    }
    dequantize_to_f32(data, kind, out)
}

/// Dequantize raw GGML block data to f32.
fn dequantize_to_f32(data: &[u8], ggml_type: GgmlType, output: &mut [f32]) -> Result<()> {
    match ggml_type {
        GgmlType::F32 => copy_f32(data, output),
        GgmlType::F16 => dequantize_f16(data, output),
        GgmlType::BF16 => dequantize_bf16(data, output),
        GgmlType::Q4_0 => dequantize_q4_0(data, output),
        GgmlType::Q5_0 => dequantize_q5_0(data, output),
        GgmlType::Q8_0 => dequantize_q8_0(data, output),
        GgmlType::Q2_K => dequantize_q2_k(data, output),
        GgmlType::Q3_K => dequantize_q3_k(data, output),
        GgmlType::Q4_K => dequantize_q4_k(data, output),
        GgmlType::Q6_K => dequantize_q6_k(data, output),
        GgmlType::Q5_K => dequantize_q5_k(data, output),
        GgmlType::I16 => dequantize_i16(data, output),
        GgmlType::I32 => dequantize_i32(data, output),
        GgmlType::Q4_1 => iq::decode_q4_1(data, output),
        GgmlType::Q5_1 => dequantize_q5_1(data, output),
        GgmlType::IQ4_NL => dequantize_iq4_nl(data, output),
        GgmlType::IQ4_XS => dequantize_iq4_xs(data, output),
        GgmlType::IQ2_XXS => dequantize_iq2_xxs(data, output),
        GgmlType::IQ3_XXS => iq::decode_iq3_xxs(data, output),
        GgmlType::IQ2_S => iq::decode_iq2_s(data, output),
        GgmlType::IQ2_XS => iq::decode_iq2_xs(data, output),
        GgmlType::IQ1_S => iq::decode_iq1_s(data, output),
        GgmlType::IQ1_M => iq::decode_iq1_m(data, output),
        GgmlType::Q1_0 => iq::decode_q1_0(data, output),
        GgmlType::Q2_0 => iq::decode_q2_0(data, output),
        GgmlType::IQ3_S => iq::decode_iq3_s(data, output),
        GgmlType::NVFP4 => Err(MlxError::GgufParseError("NVFP4 requires per-expert outer factors".into())),
        GgmlType::MXFP4 | GgmlType::MXFP8 | GgmlType::F8_E4M3 => microscaling::decode(data, ggml_type, output),
    }
}

// ---------------------------------------------------------------------------
// GgufFile implementation
// ---------------------------------------------------------------------------

impl GgufFile {
    /// Open and parse a GGUF v3 file.
    ///
    /// This reads the full header (magic, version, tensor count, metadata KV
    /// pairs, tensor info entries) but does **not** read any tensor data.
    /// Tensor data is loaded lazily via [`load_tensor`](Self::load_tensor) or
    /// [`load_tensor_f32`](Self::load_tensor_f32).
    ///
    /// # Errors
    ///
    /// Returns `MlxError::IoError` if the file cannot be opened.
    /// Returns `MlxError::GgufParseError` if the file is not valid GGUF v3.
    pub fn open(path: &Path) -> Result<Self> {
        shards::open(path)
    }

    /// Parse a GGUF v3 file from an already-open file handle.
    ///
    /// This is the identity-preserving counterpart to [`Self::open`] for
    /// provenance code that has already created, synced, or authenticated an
    /// exact inode and must not reopen a mutable pathname between directory
    /// and payload verification. The file cursor may be at any position; the
    /// parser seeks to the start before reading.
    pub fn from_file(mut file: std::fs::File) -> Result<Self> {
        file.seek(SeekFrom::Start(0))
            .map_err(|e| MlxError::IoError(format!("seek GGUF file start: {e}")))?;
        let parsed = header::parse(std::io::BufReader::new(file), None)?;
        Ok(shards::from_buffered(parsed, None))
    }

    /// Parse the same retained FD with explicit aggregate header budgets.
    /// Header reads are unbuffered/exact: this entry never prefetches payload.
    /// Declared reservations are not an allocator/physical-memory hard upper.
    pub fn from_file_with_limits(mut file:std::fs::File, limits:GgufHeaderLimits)->Result<Self> {
        file.seek(SeekFrom::Start(0))
            .map_err(|e|MlxError::IoError(format!("seek GGUF file start: {e}")))?;
        let parsed=header::parse(file,Some(limits))?;
        Ok(shards::from_parsed(parsed, None, true))
    }

    /// Actual bounded-parser counters; None for the unchanged legacy entry.
    pub fn bounded_header_usage(&self)->Option<GgufHeaderUsage>{self.bounded_header_usage}

    // -----------------------------------------------------------------------
    // Metadata accessors
    // -----------------------------------------------------------------------

    /// Look up a metadata value by key.
    pub fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    /// Look up a metadata string value by key.
    pub fn metadata_string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    /// Look up a metadata u32 value by key.
    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }

    /// Look up a metadata f32 value by key.
    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    // -----------------------------------------------------------------------
    // Tensor info accessors
    // -----------------------------------------------------------------------

    /// Return the names of all tensors in the file.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(|s| s.as_str()).collect()
    }

    /// Look up info for a specific tensor by name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Original wire identity and extent to the next tensor offset or EOF.
    /// This is header-only bookkeeping: no tensor is read, mapped or made resident.
    pub fn tensor_storage_info(&self, name: &str) -> Result<Option<GgufTensorStorageInfo>> {
        let Some(info) = self.tensors.get(name) else { return Ok(None); };
        let source = &self.sources[info.shard_index].info;
        let data_len = source.file_len.checked_sub(source.tensor_data_offset)
            .ok_or_else(|| MlxError::GgufParseError("tensor data starts past EOF".into()))?;
        let end = self.tensors.values().filter(|next| next.shard_index == info.shard_index && next.offset > info.offset)
            .map(|next| next.offset).min().unwrap_or(data_len);
        let extent_bytes = end.checked_sub(info.offset).filter(|_| end <= data_len)
            .ok_or_else(|| MlxError::GgufParseError(format!("tensor '{}' extent exceeds EOF", info.name)))?;
        Ok(Some(GgufTensorStorageInfo {
            wire_type_id: microscaling::wire_type_id(info.ggml_type),
            extent_bytes,
            alignment: source.alignment,
        }))
    }

    /// Number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Number of metadata key-value pairs.
    pub fn metadata_count(&self) -> usize {
        self.metadata.len()
    }

    /// Data section offset of physical shard zero (unchanged for single files).
    /// For a merged tensor use tensor_source(name).range() or its shard_info.
    pub fn tensor_data_offset(&self) -> u64 {
        self.sources[0].info.tensor_data_offset
    }

    // -----------------------------------------------------------------------
    // Tensor loading
    // -----------------------------------------------------------------------

    /// Read raw tensor bytes from the file.
    ///
    /// This is a private helper that seeks to the tensor's location and reads
    /// `byte_len` bytes.
    fn read_tensor_bytes(&self, info: &TensorInfo) -> Result<Vec<u8>> {
        let source = self.tensor_source(&info.name)?;
        let mut buf = vec![0u8; info.byte_len];
        source.read_exact_at(source.range().start, &mut buf).map_err(|e| {
            MlxError::IoError(format!("read tensor '{}': {e}", info.name))
        })?;

        Ok(buf)
    }

    /// The stored bytes for the duration of a conversion. The allocator would
    /// keep up to a gigabyte of such large blocks after a model has loaded; a
    /// mapping returns to the system when it is dropped.
    fn stored_bytes(&self, info: &TensorInfo) -> Result<memmap2::MmapMut> {
        let source = self.tensor_source(&info.name)?;
        let failed = |e| MlxError::IoError(format!("read tensor '{}': {e}", info.name));
        let mut bytes = memmap2::MmapMut::map_anon(info.byte_len.max(1)).map_err(failed)?;
        source
            .read_exact_at(source.range().start, &mut bytes[..info.byte_len])
            .map_err(failed)?;
        Ok(bytes)
    }

    /// Read one tensor's exact packed payload bytes without allocating a Metal
    /// buffer.
    ///
    /// The returned bytes exclude GGUF alignment padding and are read from the
    /// checked tensor region described by [`TensorInfo`]. This is intended for
    /// artifact verification, conversion receipts, and other host-side
    /// provenance work that must bind the bytes actually stored on disk.
    pub fn read_tensor_bytes_host(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        self.read_tensor_bytes(info)
    }

    /// Decode one tensor to host-resident F32 values without requiring Metal.
    ///
    /// This uses the same GGML decoder as [`Self::load_tensor_f32`], but
    /// returns an owned vector. It is the canonical device-free path for
    /// computing logical tensor hashes from finalized GGUF payload bytes.
    pub fn read_tensor_f32_host(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        let total_elements = info
            .shape
            .iter()
            .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
            .ok_or_else(|| {
                MlxError::GgufParseError(format!("tensor '{}' element count overflow", info.name))
            })?;
        if total_elements == 0 {
            return Err(MlxError::GgufParseError(format!(
                "tensor '{}' has zero elements",
                info.name
            )));
        }
        if self.is_packed_expert(info) || info.ggml_type == GgmlType::NVFP4 {
            let rows = if self.is_packed_expert(info) {
                self.inkling_expert_rows(name)?
            } else {
                self.nvfp4_rows(name)?
            };
            let mut values = Vec::new();
            values.try_reserve_exact(total_elements)
                .map_err(|_| MlxError::GgufParseError("expert output too large".into()))?;
            values.resize(total_elements, 0.);
            rows.expand(&mut values)?;
            return Ok(values);
        }
        let data = self.read_tensor_bytes(info)?;
        let mut values = vec![0.0_f32; total_elements];
        dequantize_to_f32(&data, info.ggml_type, &mut values)?;
        Ok(values)
    }

    /// Map one tensor through its own virtual-address range.
    ///
    /// Metal resources must not overlap in virtual memory. Multiple tensors
    /// commonly share one file page, so reusing a whole-file mapping for every
    /// tensor would create aliased `MTLBuffer` resources. Independent mmap
    /// views retain file-backed paging while giving each resource a distinct
    /// address range.
    fn tensor_mapping(&self, shard_index: usize, abs_offset: usize, byte_len: usize) -> Result<(Arc<Mmap>, usize)> {
        let page_size = host_page_size()?;
        let abs_end = abs_offset
            .checked_add(byte_len)
            .ok_or_else(|| MlxError::InvalidArgument("GGUF tensor file range overflow".into()))?;
        let aligned_start = abs_offset / page_size * page_size;
        let offset_in_mapping = abs_offset - aligned_start;
        let mapping_len = offset_in_mapping.checked_add(byte_len).ok_or_else(|| {
            MlxError::InvalidArgument("GGUF tensor mapping length overflow".into())
        })?;
        let source = &self.sources[shard_index];
        let file_len = source.file.metadata()
            .map_err(|e| MlxError::IoError(format!("stat GGUF before mapping: {e}")))?
            .len();
        if u64::try_from(abs_end).map_or(true, |end| end > file_len || end > source.info.file_len) {
            return Err(MlxError::GgufParseError(format!(
                "GGUF tensor range [{abs_offset}, {abs_end}) exceeds file length {file_len}"
            )));
        }
        // SAFETY: `aligned_start` is page-aligned, the complete logical range
        // was checked against the current file length above, and the read-only
        // mapping owns its virtual range independently of the file descriptor.
        let mapping = unsafe {
            MmapOptions::new()
                .offset(aligned_start as u64)
                .len(mapping_len)
                .map(&source.file)
        }
        .map_err(|e| MlxError::IoError(format!("map GGUF tensor range: {e}")))?;
        Ok((Arc::new(mapping), offset_in_mapping))
    }


    /// Pure exact coalesced plan under caller-supplied geometry, no Device/mmap.
    /// These limits are assumptions, not observed hardware capability. Returned
    /// file ranges do not certify unchanged FD identity or physical residency.
    pub fn mapped_tensor_storage_plan_with_limits(&self,page_size:usize,max_buffer_len:usize)->Result<GgufMappedTensorPlan<'_>> {
        map_plan::build(self,page_size,max_buffer_len)
    }

    /// Plan the exact physical storage used by [`Self::map_tensor_data`].
    ///
    /// This metadata-only operation creates no mmap or Metal resources, so a
    /// caller can fail memory admission before taking ownership of pages.
    pub fn mapped_tensor_storage_plan(
        &self,
        device: &metal::DeviceRef,
    ) -> Result<GgufMappedTensorStoragePlan> {
        let page_size = host_page_size()?;
        let max_buffer_len = usize::try_from(device.max_buffer_length())
            .map_err(|_| MlxError::InvalidArgument("Metal buffer limit exceeds usize".into()))?;
        let ranges = self.mapped_ranges(page_size, max_buffer_len)?;
        self.storage_summary(&ranges)
    }

    /// Map all GGUF tensor payloads into the minimum practical number of
    /// no-copy Metal resources for this device.
    ///
    /// The returned buffers are read-only weight views. Callers must not bind
    /// them as kernel outputs or otherwise request GPU writes to the mapped
    /// file pages.
    pub fn map_tensor_data<'a>(&'a self, device: &MlxDevice) -> Result<GgufMappedTensorSet<'a>> {
        let page_size = host_page_size()?;
        let max_buffer_len = usize::try_from(device.metal_device().max_buffer_length())
            .map_err(|_| MlxError::InvalidArgument("Metal buffer limit exceeds usize".into()))?;
        let ranges = self.mapped_ranges(page_size, max_buffer_len)?;
        let storage_plan = self.storage_summary(&ranges)?;

        let mut segments = Vec::with_capacity(ranges.len());
        for range in ranges {
            let data_len = range.file_end - range.file_start;
            let (mapping, offset_in_mapping) = self.tensor_mapping(range.shard_index, range.file_start, data_len)?;
            let buffer = device.map_file_buffer(
                mapping,
                offset_in_mapping,
                data_len,
                DType::U8,
                vec![data_len],
            )?;
            if buffer.byte_len() != range.physical_byte_len {
                return Err(MlxError::InvalidArgument(format!(
                    "Mapped GGUF segment physical length {} differs from planned length {}",
                    buffer.byte_len(),
                    range.physical_byte_len
                )));
            }
            segments.push(MappedTensorSegment {
                shard_index: range.shard_index,
                file_start: range.file_start,
                file_end: range.file_end,
                buffer,
            });
        }
        Ok(GgufMappedTensorSet {
            gguf: self,
            segments,
            storage_plan,
        })
    }

    /// Load a tensor as a raw buffer on the Metal device.
    ///
    /// For quantized types (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) the buffer contains raw
    /// GGML blocks with dtype `U8` — these are consumed directly by
    /// `quantized_matmul_ggml` kernels.
    ///
    /// F32, F16, BF16, and I32 tensors retain their corresponding typed dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor name is not found, or if reading fails.
    pub fn load_tensor(&self, name: &str, device: &MlxDevice) -> Result<MlxBuffer> {
        self.require_included(name)?;
        let info = self.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;

        let data = self.stored_bytes(info)?;
        let data = &data[..info.byte_len];

        match info.ggml_type {
            GgmlType::F32 => {
                let mut buf =
                    device.alloc_buffer(info.byte_len, DType::F32, info.shape.clone())?;
                {
                    let slice: &mut [u8] = buf.as_mut_slice()?;
                    slice.copy_from_slice(&data);
                }
                Ok(buf)
            }
            GgmlType::F16 => {
                let mut buf =
                    device.alloc_buffer(info.byte_len, DType::F16, info.shape.clone())?;
                {
                    let slice: &mut [u8] = buf.as_mut_slice()?;
                    slice.copy_from_slice(&data);
                }
                Ok(buf)
            }
            GgmlType::BF16 => {
                let mut buf =
                    device.alloc_buffer(info.byte_len, DType::BF16, info.shape.clone())?;
                {
                    let slice: &mut [u8] = buf.as_mut_slice()?;
                    slice.copy_from_slice(&data);
                }
                Ok(buf)
            }
            GgmlType::I32 => {
                let mut buf =
                    device.alloc_buffer(info.byte_len, DType::I32, info.shape.clone())?;
                {
                    let slice: &mut [u8] = buf.as_mut_slice()?;
                    slice.copy_from_slice(&data);
                }
                Ok(buf)
            }
            GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::I16
            | GgmlType::Q4_1
            | GgmlType::Q5_1
            | GgmlType::IQ4_NL
            | GgmlType::MXFP4
            | GgmlType::NVFP4
            | GgmlType::MXFP8
            | GgmlType::F8_E4M3
            // ADR-033 §Pi 2026-05-22 — IQ4_XS uses the same opaque-U8
            // on-device storage as the other quantized blocks; the
            // Metal matmul kernel reads them directly. (Kernel port:
            // Task #16. Until then, hf2q's runtime will surface a
            // typed "unsupported" at the dispatch site.)
            | GgmlType::IQ4_XS
            // ADR-066 N-IQ2XXS — opaque U8 blocks for the expert kernels.
            | GgmlType::IQ2_XXS
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ1_S
            | GgmlType::IQ1_M
            | GgmlType::Q1_0
            | GgmlType::Q2_0
            | GgmlType::IQ3_S
            | GgmlType::IQ2_S => {
                // Store raw GGML blocks as a U8 buffer. Where a Metal
                // quantized-matmul kernel exists for the type, it consumes
                // these blocks directly without an explicit dequant pass on
                // the GPU; otherwise the U8 view is opaque on-device storage
                // pending either a kernel port or a host-side dequant.
                //
                // Coverage status (ADR-022 in-flight; see ADR for the live
                // matrix). Per-type Metal kernel coverage is owned by
                // `quantized_matmul_ggml.rs` `kernel_name` / `mm_kernel_name`
                // / `mm_tensor_kernel_name` and the matmul-id counterparts;
                // host-side dequant for parity / no-kernel-yet paths is
                // wired into `dequantize_to_f32` directly above.
                let mut buf =
                    device.alloc_buffer(info.byte_len, DType::U8, info.shape.clone())?;
                {
                    let slice: &mut [u8] = buf.as_mut_slice()?;
                    slice.copy_from_slice(&data);
                }
                Ok(buf)
            }
        }
    }

    /// Load a raw tensor as a read-only, file-backed Metal buffer.
    ///
    /// This avoids copying GGUF weights into anonymous memory. Quantized
    /// tensors retain their packed GGML bytes as `U8`; F32, F16, BF16, and I32
    /// keep their native dtype. The returned buffer owns a shared mapping reference
    /// and remains valid after `GgufFile` and the on-disk directory entry are
    /// dropped. It must only be bound as a kernel input; GPU writes to the
    /// read-only mapped pages are unsupported.
    pub fn load_tensor_mapped(&self, name: &str, device: &MlxDevice) -> Result<MlxBuffer> {
        self.require_included(name)?;
        let info = self.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;
        let dtype = raw_tensor_dtype(info.ggml_type);
        let abs_offset = self.sources[info.shard_index].info.tensor_data_offset
            .checked_add(info.offset).and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| MlxError::InvalidArgument(format!("tensor '{}' file offset does not fit this host", info.name)))?;

        let (mapping, offset_in_mapping) = self.tensor_mapping(info.shard_index, abs_offset, info.byte_len)?;
        device.map_file_buffer(
            mapping,
            offset_in_mapping,
            info.byte_len,
            dtype,
            info.shape.clone(),
        )
    }

    /// Load a tensor, dequantizing to F32 on the CPU, then upload to the
    /// Metal device.
    ///
    /// This is used for norm weights, embedding tables, and other tensors
    /// where the inference kernels operate on F32 directly.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor name is not found, reading fails, or
    /// dequantization encounters malformed data.
    pub fn load_tensor_f32(&self, name: &str, device: &MlxDevice) -> Result<MlxBuffer> {
        self.require_included(name)?;
        let info = self.tensors.get(name).ok_or_else(|| {
            MlxError::GgufParseError(format!("tensor '{name}' not found in GGUF file"))
        })?;

        if self.is_packed_expert(info) || info.ggml_type == GgmlType::NVFP4 {
            let rows = if self.is_packed_expert(info) {
                self.inkling_expert_rows(name)?
            } else {
                self.nvfp4_rows(name)?
            };
            let bytes = info.shape.iter().try_fold(4usize, |size, dim| size.checked_mul(*dim))
                .ok_or_else(|| MlxError::GgufParseError("expert F32 length overflow".into()))?;
            let mut buf = device.alloc_buffer(bytes, DType::F32, info.shape.clone())?;
            rows.expand(buf.as_mut_slice()?)?;
            return Ok(buf);
        }
        let data = self.stored_bytes(info)?;
        let data = &data[..info.byte_len];
        let total_elements: usize = info.shape.iter().product();

        if total_elements == 0 {
            return Err(MlxError::GgufParseError(format!(
                "tensor '{name}' has zero elements"
            )));
        }

        let f32_byte_len = total_elements * 4;
        let mut buf = device.alloc_buffer(f32_byte_len, DType::F32, info.shape.clone())?;

        {
            let out_slice: &mut [f32] = buf.as_mut_slice()?;
            dequantize_to_f32(&data, info.ggml_type, out_slice)?;
        }

        Ok(buf)
    }

    /// Load a tensor and register its underlying Metal buffer with `pool`'s
    /// residency set, returning the [`MlxBuffer`] to the caller.
    ///
    /// This is functionally equivalent to:
    ///
    /// ```ignore
    /// let buf = gguf.load_tensor(name, device)?;
    /// pool.register_existing(device, &buf)?;
    /// ```
    ///
    /// but exists as a single call so callers don't need to reach for the
    /// underlying [`MlxBufferPool::register_existing`] API directly.  See
    /// that method's docs for the residency-set ownership contract.
    ///
    /// # Why a separate method instead of a `pool` parameter on `load_tensor`
    ///
    /// `load_tensor` has stable callers across the codebase that pass only
    /// `&MlxDevice`; making the pool registration optional via a new method
    /// keeps the existing signature wire-compatible.
    ///
    /// # Note on bucket-rounding
    ///
    /// The buffer is allocated at exactly `info.byte_len` via
    /// [`MlxDevice::alloc_buffer`](crate::MlxDevice::alloc_buffer) (no
    /// bucket-rounding) and added to the pool's residency set only —
    /// it is not placed in the recycling free list.  This is the path
    /// hf2q's static weight loader uses to gain MTLResidencySet hints
    /// without paying the 48% bucket-rounding tax that would have
    /// inflated 17 GB of weights to 25 GB.
    ///
    /// # Errors
    ///
    /// Same as [`load_tensor`](Self::load_tensor), plus any
    /// [`MlxError::InvalidArgument`] from
    /// [`MlxBufferPool::register_existing`].
    pub fn load_tensor_into_pool(
        &self,
        name: &str,
        device: &MlxDevice,
        pool: &mut MlxBufferPool,
    ) -> Result<MlxBuffer> {
        let buf = self.load_tensor(name, device)?;
        pool.register_existing(device, &buf)?;
        Ok(buf)
    }
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

fn plan_mapped_tensor_ranges(
    tensor_data_offset: u64,
    mut infos: Vec<&TensorInfo>,
    page_size: usize,
    max_buffer_len: usize,
) -> Result<Vec<MappedTensorRange>> {
    if page_size == 0 {
        return Err(MlxError::InvalidArgument(
            "Mapped tensor page size must be > 0".into(),
        ));
    }
    let minimum_buffer_len = page_size.checked_mul(2).ok_or_else(|| {
        MlxError::InvalidArgument("Mapped tensor page-size threshold overflow".into())
    })?;
    if max_buffer_len <= minimum_buffer_len {
        return Err(MlxError::BufferAllocationError {
            bytes: max_buffer_len,
        });
    }

    infos.sort_by_key(|info| info.offset);
    if infos.is_empty() {
        return Err(MlxError::GgufParseError(
            "cannot map a GGUF with no tensors".into(),
        ));
    }

    let absolute_range = |info: &TensorInfo| -> Result<(usize, usize)> {
        let start = tensor_data_offset
            .checked_add(info.offset)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| {
                MlxError::InvalidArgument(format!(
                    "tensor '{}' file offset does not fit this host",
                    info.name
                ))
            })?;
        let end = start.checked_add(info.byte_len).ok_or_else(|| {
            MlxError::InvalidArgument(format!("tensor '{}' file range overflow", info.name))
        })?;
        Ok((start, end))
    };
    let metal_span = |start: usize, end: usize| -> Result<usize> {
        let aligned_start = start / page_size * page_size;
        let aligned_end_blocks = end
            .checked_add(page_size - 1)
            .ok_or_else(|| MlxError::InvalidArgument("Mapped range overflow".into()))?
            / page_size;
        let aligned_end = aligned_end_blocks
            .checked_mul(page_size)
            .ok_or_else(|| MlxError::InvalidArgument("Mapped range alignment overflow".into()))?;
        Ok(aligned_end - aligned_start)
    };

    let (mut range_start, mut range_end) = absolute_range(infos[0])?;
    let mut range_physical_byte_len = metal_span(range_start, range_end)?;
    if range_physical_byte_len > max_buffer_len {
        return Err(MlxError::BufferAllocationError {
            bytes: range_end - range_start,
        });
    }
    let mut ranges = Vec::new();
    for info in infos.into_iter().skip(1) {
        let (tensor_start, tensor_end) = absolute_range(info)?;
        let merged_end = range_end.max(tensor_end);
        let merged_physical_byte_len = metal_span(range_start, merged_end)?;
        if merged_physical_byte_len <= max_buffer_len {
            range_end = merged_end;
            range_physical_byte_len = merged_physical_byte_len;
        } else {
            ranges.push(MappedTensorRange {
                shard_index: 0,
                file_start: range_start,
                file_end: range_end,
                physical_byte_len: range_physical_byte_len,
            });
            range_start = tensor_start;
            range_end = tensor_end;
            range_physical_byte_len = metal_span(range_start, range_end)?;
            if range_physical_byte_len > max_buffer_len {
                return Err(MlxError::BufferAllocationError {
                    bytes: range_end - range_start,
                });
            }
        }
    }
    ranges.push(MappedTensorRange {
        shard_index: 0,
        file_start: range_start,
        file_end: range_end,
        physical_byte_len: range_physical_byte_len,
    });
    Ok(ranges)
}

fn raw_tensor_dtype(ggml_type: GgmlType) -> DType {
    match ggml_type {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::BF16 => DType::BF16,
        GgmlType::I32 => DType::I32,
        GgmlType::Q4_0
        | GgmlType::Q5_0
        | GgmlType::Q8_0
        | GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::I16
        | GgmlType::Q4_1
        | GgmlType::Q5_1
        | GgmlType::IQ4_NL
        | GgmlType::MXFP4
        | GgmlType::NVFP4
        | GgmlType::MXFP8
        | GgmlType::F8_E4M3
        | GgmlType::IQ4_XS
        | GgmlType::IQ2_XXS
        | GgmlType::IQ3_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ1_S
        | GgmlType::IQ1_M
        | GgmlType::Q1_0
        | GgmlType::Q2_0
        | GgmlType::IQ3_S
        | GgmlType::IQ2_S => DType::U8,
    }
}

/// Test-only export for pinning native GGUF scalar storage.
#[doc(hidden)]
pub fn test_only_raw_tensor_dtype(ggml_type: GgmlType) -> DType {
    raw_tensor_dtype(ggml_type)
}

fn host_page_size() -> Result<usize> {
    extern "C" {
        fn getpagesize() -> std::ffi::c_int;
    }

    // SAFETY: `getpagesize` has no arguments or side effects and is available
    // on every macOS version supported by mlx-native.
    let size = unsafe { getpagesize() };
    if size <= 0 {
        return Err(MlxError::InvalidArgument(
            "Operating system reported an invalid page size".into(),
        ));
    }
    Ok(size as usize)
}

#[cfg(test)]
mod mapped_storage_plan_tests {
    use super::*;

    fn tensor(name: &str, offset: u64, byte_len: usize) -> TensorInfo {
        TensorInfo {
            name: name.to_owned(),
            shape: vec![byte_len],
            ggml_type: GgmlType::F32,
            offset,
            byte_len,
            shard_index: 0,
        }
    }

    fn plan(
        tensor_data_offset: u64,
        infos: &[TensorInfo],
        page_size: usize,
        max_buffer_len: usize,
    ) -> Result<Vec<MappedTensorRange>> {
        plan_mapped_tensor_ranges(
            tensor_data_offset,
            infos.iter().collect(),
            page_size,
            max_buffer_len,
        )
    }

    #[test]
    fn plan_counts_page_padding_shared_pages_and_file_gaps_once() {
        let infos = [
            tensor("tail", 5_000, 100),
            tensor("head", 0, 100),
            tensor("shared-page", 200, 100),
        ];
        let ranges = plan(100, &infos, 4_096, 16_384).expect("plan mapped ranges");
        assert_eq!(
            ranges,
            [MappedTensorRange {
                shard_index: 0,
                file_start: 100,
                file_end: 5_200,
                physical_byte_len: 8_192,
            }]
        );
        let storage = GgufMappedTensorStoragePlan::from_ranges(&ranges).expect("summarize ranges");
        assert_eq!(storage.segment_count(), 1);
        assert_eq!(storage.segment_physical_byte_lens(), &[8_192]);
        assert_eq!(storage.physical_byte_len(), 8_192);
    }

    #[test]
    fn plan_splits_only_when_page_rounded_span_exceeds_device_limit() {
        let infos = [
            tensor("third", 12_288, 100),
            tensor("first", 0, 100),
            tensor("second", 8_192, 100),
        ];
        let ranges = plan(100, &infos, 4_096, 12_288).expect("plan split ranges");
        assert_eq!(
            ranges,
            [
                MappedTensorRange {
                    shard_index: 0,
                    file_start: 100,
                    file_end: 8_392,
                    physical_byte_len: 12_288,
                },
                MappedTensorRange {
                    shard_index: 0,
                    file_start: 12_388,
                    file_end: 12_488,
                    physical_byte_len: 4_096,
                },
            ]
        );
        let storage =
            GgufMappedTensorStoragePlan::from_ranges(&ranges).expect("summarize split ranges");
        assert_eq!(storage.segment_physical_byte_lens(), &[12_288, 4_096]);
        assert_eq!(storage.physical_byte_len(), 16_384);
    }

    #[test]
    fn plan_uses_absolute_tensor_offset_for_page_ownership() {
        let infos = [tensor("cross-page", 0, 2)];
        let cross_page = plan(4_095, &infos, 4_096, 16_384).expect("cross-page plan");
        let aligned = plan(4_096, &infos, 4_096, 16_384).expect("aligned plan");
        assert_eq!(cross_page[0].physical_byte_len, 8_192);
        assert_eq!(aligned[0].physical_byte_len, 4_096);
    }

    #[test]
    fn plan_rejects_overflow_and_single_segment_over_device_limit() {
        let oversized = [tensor("oversized", 0, 12_289)];
        assert!(matches!(
            plan(0, &oversized, 4_096, 12_288),
            Err(MlxError::BufferAllocationError { bytes: 12_289 })
        ));

        let overflow = [tensor("overflow", 1, 1)];
        let error = plan(u64::MAX, &overflow, 4_096, 16_384)
            .expect_err("absolute offset overflow must fail closed");
        assert!(error.to_string().contains("does not fit this host"));
    }
}

#[cfg(test)]
#[path = "k1_existing_route_shape_tests.rs"]
mod k1_existing_route_shape_tests;
