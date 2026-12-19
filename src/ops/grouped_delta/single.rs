//! Single-row BF16 projections and ordered grouped experts. All dispatches
//! are asynchronous. Keep bindings alive until completion. Compare the
//! returned routing decisions to the caller's authoritative softmax before
//! publishing the result: Metal and host exp need not round identically.
use super::{
    check, invalid, CommandEncoder, KernelArg, KernelRegistry, MlxBuffer as B, MlxDevice, Result,
};
use crate::DType::{BF16, I32};
use metal::{ComputePipelineState, MTLSize};

mod exact;
pub(crate) use exact::EXACT_NAMES;
pub use exact::{ExactExperts, ExactProjection};
mod packed;
pub use packed::Packed;

#[cfg(test)]
mod tests;

pub(crate) const NAMES: [&str; 17] = [
    "grouped_delta_single_project",
    "grouped_delta_single_route",
    "grouped_delta_single_swiglu",
    "grouped_delta_packed_gather",
    "grouped_delta_packed_sum",
    "grouped_delta_single_attention_gate",
    "grouped_delta_rows_project",
    "grouped_delta_rows_shared_sum",
    "grouped_delta_panel_project",
    "grouped_delta_panel_rows",
    "grouped_delta_projection_ahead",
    "grouped_delta_panel_full",
    "grouped_delta_broadcast",
    "grouped_delta_fused_writer",
    "grouped_delta_pack_panels",
    "grouped_delta_broadcast_four",
    "grouped_delta_scale_four",
];

/// The single-row paths retain the same ordered K32 products. Ahead loads
/// two consecutive panel strips; broadcast repeats just the input row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    Standard,
    Ahead,
    BroadcastTwo,
    BroadcastFour,
}

pub struct Kernels {
    device: u64,
    project: ComputePipelineState,
    route: ComputePipelineState,
    swiglu: ComputePipelineState,
    gather: ComputePipelineState,
    sum: ComputePipelineState,
    attention_gate: ComputePipelineState,
    rows_project: ComputePipelineState,
    shared_sum: ComputePipelineState,
    panel_project: ComputePipelineState,
    panel_rows: ComputePipelineState,
    projection_ahead: ComputePipelineState,
    panel_full: ComputePipelineState,
    broadcast: ComputePipelineState,
    fused_writer: ComputePipelineState,
    panel_pack: ComputePipelineState,
    broadcast_four: ComputePipelineState,
    scale_four: ComputePipelineState,
}

/// 16 adjacent outputs, each contributing one contiguous 128-byte K strip.
/// No conversion, rescaling, transpose of the logical matrix or row padding.
pub const PANEL_N: usize = 16;
pub const PANEL_K: usize = 64;

/// Return storage dimensions for a BF16 dense matrix or expert bank.
pub fn panel_shape(shape: &[usize]) -> Result<Vec<usize>> {
    let (outer, n, k) = match shape {
        &[n, k] => (None, n, k),
        &[256, n, k] if matches!((n, k), (1024, 2048) | (2048, 512)) => (Some(256), n, k),
        _ => return Err(invalid("expected dense matrix or Qwen4 expert bank")),
    };
    if !(1..=248320).contains(&n)
        || !(64..=8192).contains(&k)
        || n % PANEL_N != 0
        || k % PANEL_K != 0
    {
        return Err(invalid("incomplete weight panel"));
    }
    Ok(outer
        .into_iter()
        .chain([n / PANEL_N, k / PANEL_K, PANEL_N, PANEL_K])
        .collect())
}

pub struct FeedForward<'a> {
    pub input: &'a B,
    pub router: &'a B,
    pub shared_gate: &'a B,
    pub shared_up: &'a B,
    pub shared_down: &'a B,
    pub shared_scale: &'a B,
    pub gate_up_bank: &'a ExactExperts,
    pub down_bank: &'a B,
    pub silu: &'a B,
    pub sigmoid: &'a B,
    pub logits: &'a B,
    pub ids: &'a B,
    pub weights: &'a B,
    pub order: &'a B,
    pub gate: &'a B,
    pub up: &'a B,
    pub scale: &'a B,
    pub hidden: &'a B,
    pub shared: &'a B,
    pub activated: &'a B,
    pub output: &'a B,
}

fn encode<const N: usize>(
    enc: &mut CommandEncoder,
    pipeline: &ComputePipelineState,
    args: [KernelArg<'_>; N],
    groups: usize,
    rows: usize,
    threads: u64,
) {
    let bindings = args.into_iter().enumerate();
    let mut bindings = bindings.map(|(i, a)| (i as u64, a));
    let indexed: [_; N] = std::array::from_fn(|_| bindings.next().unwrap());
    enc.encode_threadgroups_with_args(
        pipeline,
        &indexed,
        MTLSize::new(groups as u64, rows as u64, 1),
        MTLSize::new(threads, 1, 1),
    );
}

impl Kernels {
    pub fn new(dev: &MlxDevice, reg: &mut KernelRegistry) -> Result<Self> {
        let mut op = |index: usize, threads: u64| -> Result<ComputePipelineState> {
            let p = reg.get_pipeline(NAMES[index], dev.metal_device())?;
            if p.thread_execution_width() != 32
                || p.max_total_threads_per_threadgroup() < threads
                || p.static_threadgroup_memory_length()
                    > dev.metal_device().max_threadgroup_memory_length()
            {
                return Err(invalid("single-row kernel device limits"));
            }
            Ok(p.clone())
        };
        Ok(Self {
            device: dev.registry_id(),
            project: op(0, 32)?,
            route: op(1, 32)?,
            swiglu: op(2, 256)?,
            gather: op(3, 256)?,
            sum: op(4, 256)?,
            attention_gate: op(5, 256)?,
            rows_project: op(6, 32)?,
            shared_sum: op(7, 256)?,
            panel_project: op(8, 32)?,
            panel_rows: op(9, 32)?,
            projection_ahead: op(10, 32)?,
            panel_full: op(11, 32)?,
            broadcast: op(12, 32)?,
            fused_writer: op(13, 256)?,
            panel_pack: op(14, 256)?,
            broadcast_four: op(15, 32)?,
            scale_four: op(16, 32)?,
        })
    }

    fn product(&self, enc: &mut CommandEncoder, w: &B, x: &B, out: &B, n: usize, k: usize) {
        use KernelArg::{Buffer, Bytes};
        let nk = [n as u32, k as u32];
        encode(
            enc,
            &self.project,
            [
                Bytes(bytemuck::bytes_of(&nk)),
                Buffer(w),
                Buffer(x),
                Buffer(out),
            ],
            n.div_ceil(16),
            1,
            32,
        );
    }

    /// Pack a flat chunk of whole output tiles. Both views must stay live
    /// until completion; do not refill the source while the command runs.
    pub fn pack_panels(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        src: &B,
        dst: &B,
        k: usize,
    ) -> Result<()> {
        use KernelArg::{Buffer, Bytes};
        let words = src.data_byte_len() / 2;
        if self.device != dev.registry_id()
            || !(64..=8192).contains(&k)
            || k % PANEL_K != 0
            || words == 0
            || words > u32::MAX as usize
            || words % (PANEL_N * k) != 0
            || src.byte_offset() % 8 != 0
            || dst.byte_offset() % 8 != 0
        {
            return Err(invalid("invalid panel chunk"));
        }
        check(
            enc,
            dev,
            BF16,
            [(src, BF16, &[words], false), (dst, BF16, &[words], true)],
        )?;
        let dims = [(k / 4) as u32, (PANEL_K / 4) as u32];
        encode(
            enc,
            &self.panel_pack,
            [Buffer(src), Buffer(dst), Bytes(bytemuck::bytes_of(&dims))],
            words / (4 * 256),
            1,
            256,
        );
        Ok(())
    }

    /// BF16 [N,K] or physical [N/16,K/64,16,64] times [M,K] into [M,N].
    pub fn project(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        w: &B,
        x: &B,
        out: &B,
    ) -> Result<()> {
        self.project_ordered(enc, dev, w, x, out, Projection::Standard)
    }

    pub fn project_ordered(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        w: &B,
        x: &B,
        out: &B,
        mode: Projection,
    ) -> Result<()> {
        use Projection::*;
        let (n, k, panel) = match w.shape() {
            &[n, k] => (n, k, false),
            &[tiles, strips, 16, 64] if tiles <= 248320 / 16 && strips <= 8192 / 64 => {
                (tiles * 16, strips * 64, true)
            }
            _ => return Err(invalid("invalid Qwen4 weight shape")),
        };
        let [rows, _] = *x.shape() else {
            return Err(invalid("expected [M,K] input"));
        };
        if self.device != dev.registry_id()
            || !(1..=super::MAX_ROWS as usize).contains(&rows)
            || !(1..=248320).contains(&n)
            || !(32..=8192).contains(&k)
            || k % 32 != 0
        {
            return Err(invalid("invalid grouped projection"));
        }
        check(
            enc,
            dev,
            BF16,
            [
                (w, BF16, w.shape(), false),
                (x, BF16, &[rows, k], false),
                (out, BF16, &[rows, n], true),
            ],
        )?;
        use KernelArg::{Buffer, Bytes};
        let pipeline = match mode {
            BroadcastTwo | BroadcastFour => {
                if rows != 1 || n % 16 != 0 || !matches!(k, 512 | 2048 | 4096) {
                    return Err(invalid(
                        "broadcast requires one row, full tiles and K=512/2048/4096",
                    ));
                }
                if mode == BroadcastTwo {
                    &self.broadcast
                } else {
                    &self.broadcast_four
                }
            }
            Ahead if panel && rows == 1 => &self.projection_ahead,
            Ahead => {
                return Err(invalid(
                    "ahead projection requires one row and packed panels",
                ))
            }
            Standard if panel => &self.panel_project,
            Standard if rows == 1 => {
                self.product(enc, w, x, out, n, k);
                return Ok(());
            }
            Standard => &self.rows_project,
        };
        let dims = [n as u32, k as u32, rows as u32, u32::from(panel)];
        encode(
            enc,
            pipeline,
            [
                Bytes(bytemuck::bytes_of(&dims)),
                Buffer(w),
                Buffer(x),
                Buffer(out),
            ],
            n.div_ceil(16),
            rows.div_ceil(16),
            32,
        );
        Ok(())
    }

    /// Apply the second half of each interleaved Q/gate projection with a
    /// host-supplied BF16 sigmoid table. Barrier before the output projection.
    pub fn attention_gate(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        attended: &B,
        q_gate: &B,
        sigmoid: &B,
        output: &B,
    ) -> Result<()> {
        use KernelArg::Buffer;
        let rows = attended.shape().first().copied().unwrap_or_default();
        if self.device != dev.registry_id() || !(1..=super::MAX_ROWS as usize).contains(&rows) {
            return Err(invalid("attention gate rows or device"));
        }
        check(
            enc,
            dev,
            BF16,
            [
                (attended, BF16, &[rows, 16, 256], false),
                (q_gate, BF16, &[rows, 8192], false),
                (sigmoid, BF16, &[65536], false),
                (output, BF16, &[rows, 4096], true),
            ],
        )?;
        encode(
            enc,
            &self.attention_gate,
            [
                Buffer(attended),
                Buffer(q_gate),
                Buffer(sigmoid),
                Buffer(output),
            ],
            1,
            16 * rows,
            256,
        );
        enc.memory_barrier();
        Ok(())
    }

    /// Activate separate [M,512] shared expert planes. A flat grid with
    /// y=0 uses the contiguous half of the interleaved activation kernel.
    pub fn activate_shared(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        gate: &B,
        up: &B,
        silu: &B,
        output: &B,
    ) -> Result<()> {
        use KernelArg::Buffer;
        let rows = gate.shape().first().copied().unwrap_or_default();
        if self.device != dev.registry_id() || !(1..=super::MAX_ROWS as usize).contains(&rows) {
            return Err(invalid("shared activation rows or device"));
        }
        check(
            enc,
            dev,
            BF16,
            [
                (gate, BF16, &[rows, 512], false),
                (up, BF16, &[rows, 512], false),
                (silu, BF16, &[65536], false),
                (output, BF16, &[rows, 512], true),
            ],
        )?;
        encode(
            enc,
            &self.swiglu,
            [Buffer(gate), Buffer(up), Buffer(silu), Buffer(output)],
            2 * rows,
            1,
            256,
        );
        Ok(())
    }

    /// Add a BF16-scaled shared expert to an already rounded routed sum
    /// in place. No reads of other output indices.
    pub fn add_shared(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        shared: &B,
        gate: &B,
        sigmoid: &B,
        routed: &B,
    ) -> Result<()> {
        use KernelArg::Buffer;
        let rows = shared.shape().first().copied().unwrap_or_default();
        if self.device != dev.registry_id() || !(1..=super::MAX_ROWS as usize).contains(&rows) {
            return Err(invalid("shared sum rows or device"));
        }
        check(
            enc,
            dev,
            BF16,
            [
                (shared, BF16, &[rows, 2048], false),
                (gate, BF16, &[rows, 1], false),
                (sigmoid, BF16, &[65536], false),
                (routed, BF16, &[rows, 2048], true),
            ],
        )?;
        encode(
            enc,
            &self.shared_sum,
            [
                Buffer(shared),
                Buffer(gate),
                Buffer(sigmoid),
                Buffer(routed),
            ],
            8,
            rows,
            256,
        );
        Ok(())
    }

    /// Exactly 8 of 256 experts. The ordered reduction rounds after every
    /// multiplication and addition, in ascending expert ID order.
    pub fn feed_forward(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        a: FeedForward<'_>,
    ) -> Result<()> {
        use KernelArg::Buffer;
        if self.device != dev.registry_id() {
            return Err(invalid("wrong single-row kernel device"));
        }
        a.gate_up_bank.validate(dev, a.down_bank)?;
        check(
            enc,
            dev,
            BF16,
            [
                (a.input, BF16, &[1, 2048], false),
                (a.router, BF16, &[256, 2048], false),
                (a.shared_gate, BF16, &[512, 2048], false),
                (a.shared_up, BF16, &[512, 2048], false),
                (a.shared_down, BF16, &[2048, 512], false),
                (a.shared_scale, BF16, &[1, 2048], false),
                a.gate_up_bank.binding(),
                (a.down_bank, BF16, a.down_bank.shape(), false),
                (a.silu, BF16, &[65536], false),
                (a.sigmoid, BF16, &[65536], false),
                (a.logits, BF16, &[1, 256], true),
                (a.ids, I32, &[8], true),
                (a.weights, BF16, &[8], true),
                (a.order, I32, &[8], true),
                (a.gate, BF16, &[1, 512], true),
                (a.up, BF16, &[1, 512], true),
                (a.scale, BF16, &[1, 1], true),
                (a.hidden, BF16, &[1, 512], true),
                (a.shared, BF16, &[1, 2048], true),
                (a.activated, BF16, &[8, 512], true),
                (a.output, BF16, &[1, 2048], true),
            ],
        )?;
        encode(
            enc,
            &self.scale_four,
            [
                Buffer(a.input),
                Buffer(a.router),
                Buffer(a.shared_gate),
                Buffer(a.shared_up),
                Buffer(a.shared_scale),
                Buffer(a.logits),
                Buffer(a.gate),
                Buffer(a.up),
                Buffer(a.scale),
            ],
            81,
            1,
            32,
        );
        enc.memory_barrier();
        encode(
            enc,
            &self.route,
            [
                Buffer(a.logits),
                Buffer(a.ids),
                Buffer(a.weights),
                Buffer(a.order),
            ],
            1,
            1,
            32,
        );
        encode(
            enc,
            &self.swiglu,
            [
                Buffer(a.gate),
                Buffer(a.up),
                Buffer(a.silu),
                Buffer(a.hidden),
            ],
            2,
            1,
            256,
        );
        enc.memory_barrier();
        let dims = [2048u32, 512, 1, 0];
        encode(
            enc,
            &self.broadcast,
            [
                KernelArg::Bytes(bytemuck::bytes_of(&dims)),
                Buffer(a.shared_down),
                Buffer(a.hidden),
                Buffer(a.shared),
            ],
            128,
            1,
            32,
        );
        a.gate_up_bank
            .encode_split(enc, a.input, a.ids, a.activated, a.silu);
        enc.memory_barrier();
        encode(
            enc,
            &self.fused_writer,
            [
                Buffer(a.down_bank),
                Buffer(a.activated),
                Buffer(a.ids),
                Buffer(a.order),
                Buffer(a.weights),
                Buffer(a.shared),
                Buffer(a.scale),
                Buffer(a.sigmoid),
                Buffer(a.output),
            ],
            128,
            1,
            256,
        );
        Ok(())
    }
}
