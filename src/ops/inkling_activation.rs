//! Per-token activation planes for the candidate binary32 expert arithmetic.
//!
//! NVFP4 compares two rounded E4M3 scales per block by a fixed adjacent-pair
//! error tree and uses a separate per-row factor. The KV-only block quantizer
//! has no such decision. MXFP8 has no minimum-amplitude floor; even a zero
//! block gets exponent byte zero, not the exponent of a floored maximum.
//! Neither contract is the GGUF storage layout or a claim of training parity.

use crate::device::metal_device_registry_id;
use crate::encoder::{CapturedOpKind, CommandEncoder, KernelArg, MemRange};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use metal::MTLSize;

const NV: &str = "inkling_activation_nvfp4";
const RECONSTRUCT: &str = "inkling_activation_reconstruct";
const DIRECT_SWIGLU: &str = "inkling_activation_direct_swiglu";
const SWIGLU_NV: &str = "inkling_activation_swiglu_nvfp4";
const MX: &str = "inkling_activation_mxfp8";
pub(crate) const KERNELS: &[&str] = &[
    NV,
    RECONSTRUCT,
    DIRECT_SWIGLU,
    MX,
    SWIGLU_NV,
    "inkling_activation_nvfp4_control",
    "inkling_activation_mxfp8_control",
];
pub(crate) const SOURCE: &str = concat!(
    include_str!("../shaders/inkling_expert.h"),
    include_str!("../shaders/inkling_activation.metal"),
);

/// Caller-owned, contiguous output planes. `outer` determines the contract;
/// all shapes below refer to the logical `[R,K]` BF16 activation.
#[derive(Clone, Copy)]
pub struct Planes<'a> {
    /// U8 `[R,K/2]` for NVFP4 (even low, odd high), `[R,K]` for MXFP8.
    /// For a single NVFP4 token, F32 `[1,2304]` (W13) or `[8,1152]`
    /// (fused SwiGLU) instead stores the selected signed values in K order.
    pub codes: &'a MlxBuffer,
    /// U8 `[R,K/16]` E4M3 for NVFP4 or `[R,K/32]` UE8M0 for MXFP8.
    pub scales: &'a MlxBuffer,
    /// NVFP4: F32 `[R]`, row maximum magnitude times the F32 reciprocal
    /// of 1536. MXFP8: `None`.
    pub outer: Option<&'a MlxBuffer>,
}

/// Lane-major decode, prefill or verification chunk.
#[derive(Debug, Clone, Copy)]
pub struct Batch {
    stride: u32,
    tokens: u32,
    valid: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    stride: u32,
    width: u32,
    rows: u32,
    valid: [u32; 4],
}

fn invalid(s: &str) -> MlxError {
    MlxError::InvalidArgument(format!("inkling_activation: {s}"))
}

fn range(
    buf: &MlxBuffer,
    ty: DType,
    shape: &[usize],
    write: bool,
    device: &MlxDevice,
) -> Result<MemRange> {
    // Shapes come only from the bounded batch and the two physical widths.
    let bytes = shape.iter().product::<usize>() * ty.size_of();
    let offset = usize::try_from(buf.byte_offset()).map_err(|_| invalid("offset overflow"))?;
    let base = buf.contents_ptr() as usize;
    if buf.dtype() != ty
        || buf.shape() != shape
        || buf.data_byte_len() != bytes
        || base == 0
        || base % ty.size_of() != 0
        || offset % ty.size_of() != 0
        || offset
            .checked_add(bytes)
            .is_none_or(|end| end > buf.byte_len())
        || write && (buf.is_file_backed() || !buf.is_cpu_writable())
        || metal_device_registry_id(buf.metal_buffer().device()) != device.registry_id()
    {
        return Err(invalid(&format!(
            "expected {} {ty} {shape:?} with exact aligned device extent, got {} {:?}",
            if write { "writable" } else { "readable" },
            buf.dtype(),
            buf.shape()
        )));
    }
    let start = base
        .checked_add(offset)
        .ok_or_else(|| invalid("address overflow"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| invalid("end overflow"))?;
    Ok((start, end))
}

impl Batch {
    /// One to four lanes, each reserving `stride` tokens (1..=4096).
    /// `valid` supplies a prefix length per lane. A lane can be inactive;
    /// the entire batch cannot be empty.
    pub fn new(stride: u32, valid: &[u32]) -> Result<Self> {
        if !(1..=4).contains(&valid.len())
            || !(1..=4096).contains(&stride)
            || valid.iter().any(|&n| n > stride)
            || valid.iter().all(|&n| n == 0)
        {
            return Err(invalid("invalid lane count, stride or valid prefix"));
        }
        let mut batch = Self {
            stride,
            tokens: stride * valid.len() as u32,
            valid: [0; 4],
        };
        batch.valid[..valid.len()].copy_from_slice(valid);
        Ok(batch)
    }

    /// Encode one BF16 `[tokens,2304]` broadcast input or `[tokens*8,1152]`
    /// slotted input (eight consecutive rows per token). `tokens` includes
    /// padding. Padded rows are not read; their output planes are zeroed.
    ///
    /// All bindings must be disjoint. `status` is a caller-zeroed U32 `[1]`;
    /// nonfinite input or selected reconstruction atomically ORs bit 0. Check
    /// it after checked command completion and discard results on error.
    /// This operation only inspects metadata, encodes one dispatch and adds
    /// its output barrier. Order producers and retain buffers until completion.
    pub fn dispatch(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        input: &MlxBuffer,
        out: Planes<'_>,
        status: &MlxBuffer,
    ) -> Result<()> {
        let op = self.prepare(encoder, device, input, out, status, &[], false)?;
        let pipe = op.pipeline(registry, device)?;
        op.encode(encoder, pipe);
        Ok(())
    }

    /// Pack slotted interleaved BF16 gate/up pairs `[tokens*8,2304]` into
    /// NVFP4 planes for `[tokens*8,1152]`. Cap and round the SwiGLU result
    /// to BF16 before either scale trial, without writing it to device memory.
    /// Padding, status and ordering follow [Self::dispatch].
    pub fn dispatch_swiglu_nvfp4(
        &self,
        encoder: &mut CommandEncoder,
        registry: &mut KernelRegistry,
        device: &MlxDevice,
        w13: &MlxBuffer,
        out: Planes<'_>,
        status: &MlxBuffer,
    ) -> Result<()> {
        let op = self.prepare(encoder, device, w13, out, status, &[], true)?;
        let pipe = op.pipeline(registry, device)?;
        op.encode(encoder, pipe);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare<'a>(
        &self,
        encoder: &CommandEncoder,
        device: &MlxDevice,
        input: &'a MlxBuffer,
        out: Planes<'a>,
        status: &'a MlxBuffer,
        siblings: &[MemRange],
        swiglu: bool,
    ) -> Result<Prepared<'a>> {
        if encoder.device_registry_id() != device.registry_id() {
            return Err(invalid("encoder device mismatch"));
        }
        let (slots, width) = match input.shape() {
            [_, 2304] if swiglu && out.outer.is_some() => (8, 1152),
            _ if swiglu => return Err(invalid("expected [tokens*8,2304] W13 and NVFP4 planes")),
            [_, 2304] => (1, 2304),
            [_, 1152] => (8, 1152),
            _ => return Err(invalid("expected [tokens,2304] or [tokens*8,1152]")),
        };
        let p = Params {
            stride: self.stride * slots,
            width: width as u32,
            rows: self.tokens * slots,
            valid: self.valid.map(|n| n * slots),
        };
        let rows = p.rows as usize;
        let direct = out.codes.dtype() == DType::F32;
        let (name, code_width, group, threads, grid) = if direct {
            if out.outer.is_none() || self.tokens != 1 || (!swiglu && width != 2304) {
                return Err(invalid("reconstruction requires a live NVFP4 singleton"));
            }
            let name = if swiglu { DIRECT_SWIGLU } else { RECONSTRUCT };
            (name, width, 16, 256, MTLSize::new(rows as u64, 1, 1))
        } else if out.outer.is_some() {
            let name = if swiglu { SWIGLU_NV } else { NV };
            (name, width / 2, 16, 256, MTLSize::new(rows as u64, 1, 1))
        } else {
            (
                MX,
                width,
                32,
                32,
                MTLSize::new((width / 32) as u64, rows as u64, 1),
            )
        };
        let mut ranges = [(0, 0); 5];
        let input_width = if swiglu { 2304 } else { width };
        ranges[0] = range(input, DType::BF16, &[rows, input_width], false, device)?;
        let ty = if direct { DType::F32 } else { DType::U8 };
        ranges[1] = range(out.codes, ty, &[rows, code_width], true, device)?;
        ranges[2] = range(out.scales, DType::U8, &[rows, width / group], true, device)?;
        ranges[3] = range(status, DType::U32, &[1], true, device)?;
        let count = if let Some(outer) = out.outer {
            ranges[4] = range(outer, DType::F32, &[rows], true, device)?;
            5
        } else {
            4
        };
        for (i, &(lo, hi)) in ranges[..count].iter().enumerate() {
            if ranges[..i]
                .iter()
                .chain(siblings)
                .any(|&(a, b)| a < hi && lo < b)
            {
                return Err(invalid("overlapping activation bindings"));
            }
        }
        Ok(Prepared {
            p,
            input,
            out,
            status,
            name,
            ranges,
            count,
            threads,
            grid,
        })
    }
}

// Check all bindings and both pipelines before encoding a concurrent pair.
pub(super) struct Prepared<'a> {
    p: Params,
    input: &'a MlxBuffer,
    out: Planes<'a>,
    status: &'a MlxBuffer,
    name: &'static str,
    ranges: [MemRange; 5],
    count: usize,
    threads: u64,
    grid: MTLSize,
}

impl Prepared<'_> {
    pub(super) fn pipeline<'r>(
        &self,
        registry: &'r mut KernelRegistry,
        device: &MlxDevice,
    ) -> Result<&'r metal::ComputePipelineState> {
        let (name, threads) = (self.name, self.threads);
        let metal = device.metal_device();
        let pipeline = registry.get_pipeline(name, metal)?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < threads
            || pipeline.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
        {
            return Err(invalid(
                "requires SIMD32 and sufficient threadgroup resources",
            ));
        }
        Ok(pipeline)
    }

    pub(super) fn encode(
        self,
        encoder: &mut CommandEncoder,
        pipeline: &metal::ComputePipelineState,
    ) {
        let Self {
            p,
            input,
            out,
            status,
            ranges,
            count,
            threads,
            grid,
            ..
        } = self;
        let mut args = [
            (0, KernelArg::Bytes(bytemuck::bytes_of(&p))),
            (1, KernelArg::Buffer(input)),
            (2, KernelArg::Buffer(out.codes)),
            (3, KernelArg::Buffer(out.scales)),
            (4, KernelArg::Buffer(status)),
            (5, KernelArg::Bytes(&[])),
        ];
        if let Some(outer) = out.outer {
            args[5].1 = KernelArg::Buffer(outer);
        }
        // One group owns a row. Spread short NV batches over more SIMDs;
        // the slotted down input already has eight rows per token.
        let preferred = match (p.width, p.rows) {
            (2304, ..=32) => 768,
            (2304, _) | (1152, ..=32) => 512,
            _ => threads,
        };
        let threads = if out.outer.is_some()
            && preferred > threads
            && pipeline.max_total_threads_per_threadgroup() >= preferred
        {
            preferred
        } else {
            threads
        };
        encoder.set_op_kind(CapturedOpKind::Other);
        if encoder.is_capturing() {
            encoder
                .set_pending_buffer_ranges(vec![ranges[0], ranges[3]], ranges[1..count].to_vec());
        }
        encoder.encode_threadgroups_with_args(
            pipeline,
            &args[..=count],
            grid,
            MTLSize::new(threads, 1, 1),
        );
        encoder.memory_barrier();
    }
}
