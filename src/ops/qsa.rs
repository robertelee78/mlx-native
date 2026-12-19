//! Ratio-four sparse grouped-query attention (QSA). The indexer has its own
//! projection; its pooled keys are never used as attention keys or values.
//!
//! Build one immutable [`QsaPlan`] per batch, reusable across layers. Keep it
//! and all buffers alive through command completion. The caller orders input
//! producers, owns cache publication/rollback and supplies disjoint writable
//! views. Each dispatch includes its output barrier. No readback or temporary
//! GPU allocation occurs during encoding. Activations and weights are BF16;
//! scores and softmax reductions are F32. Inputs must be finite.

use crate::device::metal_device_registry_id;
use crate::encoder::{CapturedOpKind, CommandEncoder, KernelArg};
use crate::error::{MlxError, Result};
use crate::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use metal::{ComputePipelineState, MTLSize};
use std::sync::LazyLock;

pub const KERNELS: [&str; 7] = [
    "qsa_project",
    "qsa_prepare",
    "qsa_pool",
    "qsa_scores",
    "qsa_select",
    "qsa_logits",
    "qsa_reduce",
];
/// Pipelines used to prepare split heads and read an immutable prefix.
pub const APPEND_KERNELS: [&str; 5] = [
    "qsa_append_logits",
    "qsa_append_reduce",
    "qsa_heads",
    "qsa_append_pool",
    "qsa_append_scores",
];
pub const CONTEXT: usize = 1 << 20;
pub const SELECTION_WIDTH: usize = 2048 + 3;

fn invalid(reason: &str) -> MlxError {
    MlxError::InvalidArgument(format!("qsa: {reason}"))
}

/// Absolute position and independent temporal, height and width coordinates.
/// Neither is a physical KV column or a valid-token count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct QsaPosition {
    pub absolute: u32,
    pub thw: [u32; 3],
}

/// Physical columns for the sequence's valid tokens, including the prefix.
/// Contiguous sequences (including left padding) cost O(1) per sequence.
#[derive(Clone, Copy)]
pub enum QsaColumns<'a> {
    Contiguous(u32),
    Mapped(&'a [u32]),
}

/// One independent sequence in a flattened batch. Split packed inputs into
/// separate sequences. The physical and pool ranges must be disjoint between
/// sequences. `None` denotes a padded query and consumes no KV or pool rank.
#[derive(Clone, Copy)]
pub struct QsaSequence<'a> {
    pub columns: QsaColumns<'a>,
    pub pool_start: u32,
    pub prefix: usize,
    pub queries: &'a [Option<QsaPosition>],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Row {
    first: u32,
    map: u32,
    pool: u32,
    count: u32,
    raw: u32,
    blocks: u32,
    slots: u32,
    kv_rows: u32,
    position: QsaPosition,
}

/// Immutable device table. Each query carries its own causal limit, including
/// when a later query in the same dispatch will complete its open group.
pub struct QsaPlan {
    table: MlxBuffer,
    rows: usize,
    raw: usize,
    kv: usize,
    pools: usize,
    blocks: usize,
    slots: usize,
    completes_block: bool,
    contiguous_prefix: Option<usize>,
}

// Compute frequencies once, not a device pow() per coordinate. The same
// first 64 rotary dimensions are used for the 128- and 256-wide heads.
static INVERSE_FREQUENCIES: LazyLock<[u32; 32]> = LazyLock::new(|| {
    std::array::from_fn(|i| (1.0 / 10_000_000f32.powf(i as f32 / 32.0)).to_bits())
});

impl QsaPlan {
    /// `kv_rows` and `pool_rows` are capacities of the flattened banks. Both
    /// need at least one addressable row even for a completely padded batch.
    /// Append plans describe occupied rows, not allocation slack: use the
    /// exact prefix plus suffix for KV and max(1, floor(total / 4)) pools
    /// for index append. Prefix buffers may have additional capacity.
    pub fn new(
        device: &MlxDevice,
        kv_rows: usize,
        pool_rows: usize,
        sequences: &[QsaSequence<'_>],
    ) -> Result<Self> {
        if !(1..=i32::MAX as usize).contains(&kv_rows)
            || !(1..=u32::MAX as usize).contains(&pool_rows)
            || sequences.is_empty()
        {
            return Err(invalid("empty or unaddressable banks/batch"));
        }
        let (mut rows, mut raw, mut mapped, mut longest) = (0usize, 0usize, 0usize, 0usize);
        let mut completes_block = false;
        let mut contiguous_prefix = None;
        let mut spans = Vec::with_capacity(sequences.len());
        for seq in sequences {
            if seq.queries.is_empty()
                || seq.prefix > CONTEXT
                || seq.queries.len() > CONTEXT
                || rows + seq.queries.len() > CONTEXT
            {
                return Err(invalid("invalid prefix or query count"));
            }
            let mut valid = 0;
            for pos in seq.queries.iter().flatten() {
                if pos.absolute as usize >= CONTEXT
                    || pos.thw.iter().any(|&x| x as usize >= CONTEXT)
                {
                    return Err(invalid("position exceeds context"));
                }
                valid += 1;
            }
            let count = seq.prefix + valid;
            if sequences.len() == 1
                && matches!(seq.columns, QsaColumns::Contiguous(0))
                && valid == seq.queries.len()
                && count == kv_rows
                && seq.prefix != 0
            {
                contiguous_prefix = Some(seq.prefix);
            }
            let pool = seq.pool_start as usize;
            if count > CONTEXT || pool + count / 4 > pool_rows {
                return Err(invalid("sequence exceeds context or pool bank"));
            }
            let columns = match seq.columns {
                QsaColumns::Contiguous(first) => first as usize..first as usize + count,
                QsaColumns::Mapped(cols) => {
                    if cols.len() != count || cols.windows(2).any(|w| w[0] >= w[1]) {
                        return Err(invalid("physical columns must be strictly increasing and cover all valid ranks"));
                    }
                    mapped += count;
                    cols.first().copied().unwrap_or(0) as usize
                        ..cols.last().map_or(0, |&x| x as usize + 1)
                }
            };
            if columns.end > kv_rows {
                return Err(invalid("physical column outside KV bank"));
            }
            spans.push((columns, pool..pool + count / 4));
            rows += seq.queries.len();
            raw += seq.prefix % 4 + valid;
            completes_block |= count / 4 > seq.prefix / 4;
            if valid != 0 {
                longest = longest.max(count);
            }
        }
        spans.sort_unstable_by_key(|s| s.0.start);
        let mut end = 0;
        for (span, _) in &spans {
            if !span.is_empty() {
                if span.start < end {
                    return Err(invalid("overlapping KV sequences"));
                }
                end = span.end;
            }
        }
        spans.sort_unstable_by_key(|s| s.1.start);
        end = 0;
        for (_, span) in &spans {
            if !span.is_empty() {
                if span.start < end {
                    return Err(invalid("overlapping pool sequences"));
                }
                end = span.end;
            }
        }
        let blocks = (longest / 4).max(1);
        let slots = longest.clamp(1, SELECTION_WIDTH);
        let header = 32 + rows * (std::mem::size_of::<Row>() / 4);
        if header + mapped > u32::MAX as usize {
            return Err(invalid("column map overflow"));
        }
        let mut table =
            device.alloc_buffer((header + mapped) * 4, DType::U32, vec![header + mapped])?;
        let (fixed, maps) = table.as_logical_mut_slice::<u32>()?.split_at_mut(header);
        fixed[..32].copy_from_slice(&*INVERSE_FREQUENCIES);
        let descriptors = bytemuck::cast_slice_mut::<u32, Row>(&mut fixed[32..]);
        let (mut row, mut tail, mut offset) = (0, 0, 0);
        for seq in sequences {
            let (first, map) = match seq.columns {
                QsaColumns::Contiguous(first) => (first, 0),
                QsaColumns::Mapped(cols) => {
                    maps[offset..offset + cols.len()].copy_from_slice(cols);
                    let start = header + offset;
                    offset += cols.len();
                    (0, start as u32)
                }
            };
            let mut count = seq.prefix;
            tail += seq.prefix % 4;
            for &position in seq.queries {
                if let Some(position) = position {
                    count += 1;
                    descriptors[row] = Row {
                        first,
                        map,
                        pool: seq.pool_start,
                        count: count as u32,
                        raw: tail as u32,
                        blocks: blocks as u32,
                        slots: slots as u32,
                        kv_rows: kv_rows as u32,
                        position,
                    };
                    tail += 1;
                } else {
                    // The allocation is zeroed; count zero is a fully masked row.
                    descriptors[row].blocks = blocks as u32;
                    descriptors[row].slots = slots as u32;
                }
                row += 1;
            }
        }
        Ok(Self {
            table,
            rows,
            raw: raw.max(1),
            kv: kv_rows,
            pools: pool_rows,
            blocks,
            slots,
            completes_block,
            contiguous_prefix,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn raw_rows(&self) -> usize {
        self.raw
    }
    pub fn score_width(&self) -> usize {
        self.blocks
    }
    pub fn probability_width(&self) -> usize {
        self.slots
    }
    pub fn metadata_bytes(&self) -> usize {
        self.table.data_byte_len()
    }

    /// Metal-reported allocation size; not a residency or process high-water metric.
    pub fn metadata_allocated_bytes(&self) -> u64 {
        self.table.metal_buffer().allocated_size() as u64
    }

    /// Exact unmodified input position, including nonmonotonic media coordinates.
    pub fn position(&self, row: usize) -> Result<Option<QsaPosition>> {
        if row >= self.rows {
            return Err(invalid("query outside plan"));
        }
        let data = self.table.as_logical_slice::<u32>()?;
        let words = std::mem::size_of::<Row>() / 4;
        let descriptor = &bytemuck::cast_slice::<u32, Row>(&data[32..32 + self.rows * words])[row];
        Ok((descriptor.count != 0).then_some(descriptor.position))
    }
}

/// Immutable slot planes `[capacity,512]` holding the first `rows` physical
/// K and V records. No mutable views or slot slack are exposed to the caller.
pub struct QsaPrefix<'a> {
    keys: &'a MlxBuffer,
    values: &'a MlxBuffer,
    rows: usize,
}

impl<'a> QsaPrefix<'a> {
    pub fn new(keys: &'a MlxBuffer, values: &'a MlxBuffer, rows: usize) -> Self {
        Self { keys, values, rows }
    }
}

/// Read-only committed pool capacity. The open group, if present, is not
/// a score candidate and is recomputed from the carried raw rows.
pub struct QsaPoolPrefix<'a> {
    pools: &'a MlxBuffer,
    tokens: usize,
}

impl<'a> QsaPoolPrefix<'a> {
    pub fn new(pools: &'a MlxBuffer, tokens: usize) -> Self {
        Self { pools, tokens }
    }
}

/// Preflight all pipelines once, before encoding or mutating a cache.
pub struct QsaKernels {
    device: u64,
    project: ComputePipelineState,
    prepare: ComputePipelineState,
    pool: ComputePipelineState,
    scores: ComputePipelineState,
    select: ComputePipelineState,
    logits: ComputePipelineState,
    reduce: ComputePipelineState,
    append_logits: ComputePipelineState,
    append_reduce: ComputePipelineState,
    heads: ComputePipelineState,
    append_pool: ComputePipelineState,
    append_scores: ComputePipelineState,
}

impl QsaKernels {
    pub fn new(device: &MlxDevice, registry: &mut KernelRegistry) -> Result<Self> {
        let metal = device.metal_device();
        let mut pipeline = |name| -> Result<ComputePipelineState> {
            let pass = registry.get_pipeline(name, metal)?;
            if pass.thread_execution_width() != 32
                || pass.max_total_threads_per_threadgroup() < 256
                || pass.static_threadgroup_memory_length() > metal.max_threadgroup_memory_length()
            {
                return Err(MlxError::Unavailable {
                    feature: "QSA",
                    reason: "requires SIMD32 and 256-thread groups",
                });
            }
            Ok(pass.clone())
        };
        let [project, prepare, pool, scores, select, logits, reduce] = KERNELS;
        let [append_logits, append_reduce, heads, append_pool, append_scores] = APPEND_KERNELS;
        Ok(Self {
            device: metal_device_registry_id(metal),
            project: pipeline(project)?,
            prepare: pipeline(prepare)?,
            pool: pipeline(pool)?,
            scores: pipeline(scores)?,
            select: pipeline(select)?,
            logits: pipeline(logits)?,
            reduce: pipeline(reduce)?,
            append_logits: pipeline(append_logits)?,
            append_reduce: pipeline(append_reduce)?,
            heads: pipeline(heads)?,
            append_pool: pipeline(append_pool)?,
            append_scores: pipeline(append_scores)?,
        })
    }

    /// Normalize split GQA projections and join index Q/K without crossing
    /// the CPU. Append only the new K/V suffix; the calling graph owns both
    /// the old planes and any rounded phase table used by these rows.
    #[allow(clippy::too_many_arguments)]
    pub fn heads(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        projected: &[MlxBuffer; 5],
        q_norm: &MlxBuffer,
        k_norm: &MlxBuffer,
        phase: &MlxBuffer,
        q: &MlxBuffer,
        k: &MlxBuffer,
        v: &MlxBuffer,
        index: &MlxBuffer,
    ) -> Result<()> {
        let r = plan.rows;
        let [q_gate, key, value, iq, ik] = projected;
        self.validate(
            enc,
            plan,
            &[
                (q_gate, DType::BF16, &[r, 8192]),
                (key, DType::BF16, &[r, 512]),
                (value, DType::BF16, &[r, 512]),
                (iq, DType::BF16, &[r, 512]),
                (ik, DType::BF16, &[r, 128]),
                (q_norm, DType::BF16, &[256]),
                (k_norm, DType::BF16, &[256]),
                (phase, DType::BF16, &[r, 128]),
                (q, DType::BF16, &[r, 16, 256]),
                (k, DType::BF16, &[r, 2, 256]),
                (v, DType::BF16, &[r, 2, 256]),
                (index, DType::BF16, &[r, 640]),
            ],
            8,
        )?;
        run(
            enc,
            &self.heads,
            [
                q_gate, key, value, iq, ik, q_norm, k_norm, phase, q, k, v, index,
            ],
            4,
            23,
            r,
            32,
        );
        Ok(())
    }
    fn validate(
        &self,
        enc: &CommandEncoder,
        plan: &QsaPlan,
        args: &[(&MlxBuffer, DType, &[usize])],
        inputs: usize,
    ) -> Result<()> {
        if self.device != enc.device_registry_id()
            || self.device != metal_device_registry_id(plan.table.metal_buffer().device())
        {
            return Err(invalid("plan, encoder and pipeline device mismatch"));
        }
        for (i, &(b, ty, shape)) in args.iter().enumerate() {
            if b.dtype() != ty {
                return Err(MlxError::UnsupportedDtype(format!(
                    "qsa argument {i}: expected {ty}, got {}",
                    b.dtype()
                )));
            }
            // All dimensions come from the checked plan or fixed kernel geometry.
            let bytes = ty.size_of() * shape.iter().product::<usize>();
            let base = b.contents_ptr() as usize;
            let offset = b.byte_offset() as usize;
            if b.shape() != shape
                || b.data_byte_len() != bytes
                || base == 0
                || base % ty.size_of() != 0
                || offset % ty.size_of() != 0
                || b.metal_buffer().storage_mode() != metal::MTLStorageMode::Shared
                || offset
                    .checked_add(bytes)
                    .is_none_or(|end| end > b.byte_len())
                || metal_device_registry_id(b.metal_buffer().device()) != self.device
            {
                return Err(invalid(&format!(
                    "argument {i}: expected contiguous {shape:?} on pipeline device"
                )));
            }
            if i >= inputs {
                if !b.is_cpu_writable() || b.is_file_backed() {
                    return Err(invalid("read-only destination"));
                }
                let start = base + offset;
                for &(other, _, _) in &args[..i] {
                    let a = other.contents_ptr() as usize + other.byte_offset() as usize;
                    if start < a + other.data_byte_len() && a < start + bytes {
                        return Err(invalid("overlapping destination"));
                    }
                }
            }
        }
        Ok(())
    }

    /// Separate `[640,2048]` index QK projection of `[rows,2048]` into `[rows,640]`.
    pub fn project(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        x: &MlxBuffer,
        weights: &MlxBuffer,
        projected: &MlxBuffer,
    ) -> Result<()> {
        let r = plan.rows;
        self.validate(
            enc,
            plan,
            &[
                (x, DType::BF16, &[r, 2048]),
                (weights, DType::BF16, &[640, 2048]),
                (projected, DType::BF16, &[r, 640]),
            ],
            2,
        )?;
        run(enc, &self.project, [x, weights, projected], 1, 80, r, 256);
        Ok(())
    }

    /// Zero-centered RMS norms `[128]`, first-64 M-RoPE and incremental pooling.
    /// `index_q` is `[rows,4,128]`. `raw` is `[plan.raw_rows(),256]` packed by
    /// sequence: seed `prefix % 4` prior `[raw K, cos, sin]` rows, followed by
    /// space for each valid query. Only new records and newly completed entries
    /// of `pools[pool_rows,128]` are written. Keep the last incomplete records
    /// (including group-start phases) on continuation, not the pooled keys.
    /// After rollback, restore the raw rows at the accepted cut. If absent,
    /// rewind to the preceding group boundary and replay up to three rows.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        projected: &MlxBuffer,
        q_norm: &MlxBuffer,
        k_norm: &MlxBuffer,
        index_q: &MlxBuffer,
        raw: &MlxBuffer,
        pools: &MlxBuffer,
    ) -> Result<()> {
        let r = plan.rows;
        self.validate(
            enc,
            plan,
            &[
                (projected, DType::BF16, &[r, 640]),
                (q_norm, DType::BF16, &[128]),
                (k_norm, DType::BF16, &[128]),
                (index_q, DType::BF16, &[r, 4, 128]),
                (raw, DType::BF16, &[plan.raw, 256]),
                (pools, DType::BF16, &[plan.pools, 128]),
            ],
            3,
        )?;
        run(
            enc,
            &self.prepare,
            [&plan.table, projected, q_norm, index_q, raw],
            2,
            1,
            r,
            128,
        );
        if plan.completes_block {
            run(
                enc,
                &self.pool,
                [&plan.table, raw, k_norm, pools],
                1,
                1,
                r,
                32,
            );
        }
        Ok(())
    }

    /// Prepare and score a single contiguous suffix without copying any
    /// already completed pools. Only `floor(end/4) - floor(prefix/4)` rows
    /// of `suffix` are written. Supply one unused row if that count is zero.
    /// Seed the open group in `raw` as for [`Self::prepare`]. For prefixes of
    /// one to three tokens the prior pool has one unused row or more.
    #[allow(clippy::too_many_arguments)]
    pub fn index_append(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        projected: &MlxBuffer,
        q_norm: &MlxBuffer,
        k_norm: &MlxBuffer,
        prior: QsaPoolPrefix<'_>,
        index_q: &MlxBuffer,
        raw: &MlxBuffer,
        suffix: &MlxBuffer,
        scores: &MlxBuffer,
    ) -> Result<()> {
        let r = plan.rows;
        let cap = prior.pools.shape().first().copied().unwrap_or(0);
        let old = prior.tokens / 4;
        // Exact occupancy forces pool_start == 0 whenever a block is read.
        if plan.contiguous_prefix != Some(prior.tokens)
            || plan.pools != (plan.kv / 4).max(1)
            || !(old.max(1)..=CONTEXT / 4).contains(&cap)
        {
            return Err(invalid(
                "pool append requires a contiguous prefix and exact KV and pool occupancy",
            ));
        }
        self.validate(
            enc,
            plan,
            &[
                (projected, DType::BF16, &[r, 640]),
                (q_norm, DType::BF16, &[128]),
                (k_norm, DType::BF16, &[128]),
                (prior.pools, DType::BF16, &[cap, 128]),
                (index_q, DType::BF16, &[r, 4, 128]),
                (raw, DType::BF16, &[plan.raw, 256]),
                (suffix, DType::BF16, &[(plan.pools - old).max(1), 128]),
                (scores, DType::F32, &[r, plan.blocks]),
            ],
            4,
        )?;
        run(
            enc,
            &self.prepare,
            [&plan.table, projected, q_norm, index_q, raw],
            2,
            1,
            r,
            128,
        );
        if plan.completes_block {
            run(
                enc,
                &self.append_pool,
                [&plan.table, raw, k_norm, suffix],
                1,
                1,
                r,
                32,
            );
        }
        run(
            enc,
            &self.append_scores,
            [&plan.table, index_q, prior.pools, suffix, scores],
            1,
            plan.blocks.div_ceil(8),
            r,
            256,
        );
        Ok(())
    }

    /// F32 `[rows,plan.score_width()]`, sequence-relative block order. Only
    /// complete groups as of each query are read. Ineligible scores are −∞.
    pub fn score(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        index_q: &MlxBuffer,
        pools: &MlxBuffer,
        scores: &MlxBuffer,
    ) -> Result<()> {
        self.validate(
            enc,
            plan,
            &[
                (index_q, DType::BF16, &[plan.rows, 4, 128]),
                (pools, DType::BF16, &[plan.pools, 128]),
                (scores, DType::F32, &[plan.rows, plan.blocks]),
            ],
            2,
        )?;
        run(
            enc,
            &self.scores,
            [&plan.table, index_q, pools, scores],
            1,
            plan.blocks.div_ceil(8),
            plan.rows,
            256,
        );
        Ok(())
    }

    /// Select top 512 complete groups by descending score and ascending rank.
    /// I32 `[rows,2051]`: physical columns, -1 for unused slots, tail at 2048.
    /// A nonfinite or negative eligible score invalidates the row (-2).
    pub fn select(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        scores: &MlxBuffer,
        indices: &MlxBuffer,
    ) -> Result<()> {
        self.validate(
            enc,
            plan,
            &[
                (scores, DType::F32, &[plan.rows, plan.blocks]),
                (indices, DType::I32, &[plan.rows, SELECTION_WIDTH]),
            ],
            1,
        )?;
        run(
            enc,
            &self.select,
            [&plan.table, scores, indices],
            1,
            1,
            plan.rows,
            256,
        );
        Ok(())
    }

    /// Select and attend in one encoder. No externally mutable index stream is
    /// trusted as a cache address. Post-RoPE Q and ungated output are BF16
    /// `[rows,16,256]`, post-RoPE K and V are `[kv_rows,2,256]`. `indices` has
    /// the [`Self::select`] layout. Reusable F32 `[rows,16,plan.probability_width()]`
    /// scratch ends with BF16-rounded probabilities in selection order with
    /// -1 slots removed and zero-filled suffix. Padding produces zero output;
    /// invalid scores poison the row. Apply the separate per-head gate downstream.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        scores: &MlxBuffer,
        q: &MlxBuffer,
        k: &MlxBuffer,
        v: &MlxBuffer,
        indices: &MlxBuffer,
        probabilities: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        let r = plan.rows;
        self.validate(
            enc,
            plan,
            &[
                (scores, DType::F32, &[r, plan.blocks]),
                (q, DType::BF16, &[r, 16, 256]),
                (k, DType::BF16, &[plan.kv, 2, 256]),
                (v, DType::BF16, &[plan.kv, 2, 256]),
                (indices, DType::I32, &[r, SELECTION_WIDTH]),
                (probabilities, DType::F32, &[r, 16, plan.slots]),
                (output, DType::BF16, &[r, 16, 256]),
            ],
            4,
        )?;
        run(
            enc,
            &self.select,
            [&plan.table, scores, indices],
            1,
            1,
            r,
            256,
        );
        run(
            enc,
            &self.logits,
            [&plan.table, q, k, indices, probabilities],
            1,
            plan.slots.div_ceil(8),
            r * 16,
            256,
        );
        run(
            enc,
            &self.reduce,
            [&plan.table, v, indices, probabilities, output],
            2,
            1,
            r * 16,
            256,
        );
        Ok(())
    }

    /// Like `attention`, but for a single unpadded contiguous sequence with
    /// physical column zero as its origin. Only `[rows,2,256]` new records
    /// are staged. Neither slot plane is written, including beyond the cut.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_append(
        &self,
        enc: &mut CommandEncoder,
        plan: &QsaPlan,
        scores: &MlxBuffer,
        q: &MlxBuffer,
        prefix: QsaPrefix<'_>,
        k: &MlxBuffer,
        v: &MlxBuffer,
        indices: &MlxBuffer,
        probabilities: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        let r = plan.rows;
        let cap = prefix.keys.shape().first().copied().unwrap_or(0);
        if plan.contiguous_prefix != Some(prefix.rows) || !(prefix.rows..=CONTEXT).contains(&cap) {
            return Err(invalid(
                "split banks require a contiguous prefix and exact KV occupancy",
            ));
        }
        self.validate(
            enc,
            plan,
            &[
                (scores, DType::F32, &[r, plan.blocks]),
                (q, DType::BF16, &[r, 16, 256]),
                (prefix.keys, DType::BF16, &[cap, 512]),
                (prefix.values, DType::BF16, &[cap, 512]),
                (k, DType::BF16, &[r, 2, 256]),
                (v, DType::BF16, &[r, 2, 256]),
                (indices, DType::I32, &[r, SELECTION_WIDTH]),
                (probabilities, DType::F32, &[r, 16, plan.slots]),
                (output, DType::BF16, &[r, 16, 256]),
            ],
            6,
        )?;
        run(
            enc,
            &self.select,
            [&plan.table, scores, indices],
            1,
            1,
            r,
            256,
        );
        run(
            enc,
            &self.append_logits,
            [&plan.table, q, prefix.keys, k, indices, probabilities],
            1,
            plan.slots.div_ceil(8),
            r * 16,
            256,
        );
        run(
            enc,
            &self.append_reduce,
            [
                &plan.table,
                prefix.values,
                v,
                indices,
                probabilities,
                output,
            ],
            2,
            1,
            r * 16,
            256,
        );
        Ok(())
    }
}

fn run<const N: usize>(
    enc: &mut CommandEncoder,
    pipeline: &ComputePipelineState,
    buffers: [&MlxBuffer; N],
    outputs: usize,
    width: usize,
    height: usize,
    threads: u64,
) {
    let args: [_; N] = std::array::from_fn(|i| (i as u64, KernelArg::Buffer(buffers[i])));
    let (inputs, outputs) = buffers.split_at(N - outputs);
    enc.set_op_kind(CapturedOpKind::Sdpa);
    enc.dispatch_tracked_threadgroups_with_args(
        pipeline,
        &args,
        inputs,
        outputs,
        MTLSize::new(width as u64, height as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
    enc.memory_barrier();
}
