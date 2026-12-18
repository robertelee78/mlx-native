//! Ordered rank-64 message gates. All rows are live. Retain buffers and
//! tables until completion and validate finite results before publishing
//! state. No dispatch submits work or reads device results on the host.
use super::*;

pub(in crate::ops::inkling_state) const PAIR: &str = "inkling_state_gate_pair";
pub(in crate::ops::inkling_state) const FINISH: &str = "inkling_state_gate_finish";
pub(in crate::ops::inkling_state) const DOWN: &str = "inkling_state_gate_down";
pub(in crate::ops::inkling_state) const PACK: &str = "inkling_state_gate_norm";
pub(in crate::ops::inkling_state) const CHAIN_SCORES: &str = "inkling_state_chain_scores";
pub(in crate::ops::inkling_state) const CHAIN_MIX: &str = "inkling_state_chain_mix";
pub(in crate::ops::inkling_state) const CHAIN_FOLD: &str = "inkling_state_chain_fold";
pub(in crate::ops::inkling_state) const CHAIN_NORM: &str = "inkling_state_chain_norm";

pub(in crate::ops::inkling_state) const CHECK: &str = "inkling_state_gate_check";

const NORM_THREADS: u64 = 512;

// Below 2^-13 tanh(x) rounds to x; at and above 16 it rounds to one.
// Store the first word and two bit planes of 31 successive increments.
const TANH_FIRST: u32 = 114 << 23;
const TANH_LAST: u32 = 131 << 23;
const TANH_WORDS: usize = ((TANH_LAST - TANH_FIRST) / 32 * 3) as usize;

/// Immutable, device-local host exp and tanh maps. Share across submissions.
pub struct Controller {
    pub depth: Depth,
    table: MlxBuffer,
}

/// Four message queries sharing a frozen two-plane bank. Statistics
/// and output live in the receiving visit's own scratch until validation.
pub struct Messages<'a> {
    pub query: &'a MlxBuffer,
    pub stats: MlxBuffer,
    pub output: MlxBuffer,
}

/// A single-row instance of [`Controller::tile`]. Inputs and weights may
/// be shared across paths. Each owned scratch/output view must be disjoint
/// from all other bindings, including those of other paths.
pub struct Path<'a> {
    pub x: &'a MlxBuffer,
    pub msg: &'a MlxBuffer,
    pub gamma: &'a MlxBuffer,
    pub down: &'a MlxBuffer,
    pub forget_w: &'a MlxBuffer,
    pub gain_w: &'a MlxBuffer,
    pub pair: MlxBuffer,
    pub mid: MlxBuffer,
    pub forget: MlxBuffer,
    pub gain: MlxBuffer,
    pub output: MlxBuffer,
}

// One binding per logical buffer, marked writable if any stage writes it.
// Read-after-write transitions are annotated separately during encoding.
type Bindings<'a> = [Arg<'a>; 11];

#[allow(clippy::too_many_arguments)]
fn bindings<'a>(
    rows: usize,
    x: &'a MlxBuffer,
    msg: &'a MlxBuffer,
    pair: &'a MlxBuffer,
    mid: &'a MlxBuffer,
    forget: &'a MlxBuffer,
    gain: &'a MlxBuffer,
    gamma: &'a MlxBuffer,
    down: &'a MlxBuffer,
    forget_w: &'a MlxBuffer,
    gain_w: &'a MlxBuffer,
    output: &'a MlxBuffer,
) -> Result<Bindings<'a>> {
    let shape = [rows, W];
    Ok([
        f(x, &shape)?,
        f(msg, &shape)?,
        out(pair, &[rows, 2 * W])?.aligned(16)?,
        out(mid, &[rows, 64])?.aligned(16)?,
        out(forget, &shape)?,
        out(gain, &shape)?,
        b(gamma, &[W])?,
        b(down, &[64, 2 * W])?.aligned(8)?,
        b(forget_w, &[W, 64])?.aligned(8)?,
        b(gain_w, &[W, 64])?.aligned(8)?,
        bout(output, &shape)?,
    ])
}

impl Path<'_> {
    fn bindings(&self) -> Result<Bindings<'_>> {
        bindings(
            1,
            self.x,
            self.msg,
            &self.pair,
            &self.mid,
            &self.forget,
            &self.gain,
            self.gamma,
            self.down,
            self.forget_w,
            self.gain_w,
            &self.output,
        )
    }
}

// Hold the preflighted pipeline handles across registry lookups. After
// the first write, scheduling the rest of the group is infallible.
struct GatePipelines {
    down: metal::ComputePipelineState,
    up: Option<metal::ComputePipelineState>,
    finish: metal::ComputePipelineState,
    threads: u64,
}

impl GatePipelines {
    fn new(r: &mut KernelRegistry, d: &MlxDevice, rows: usize) -> Result<Self> {
        let down = if rows == 1 {
            pipeline(r, d, DOWN, 128, 0)?
        } else {
            pipeline(r, d, PROJECT1, 256, 0)?
        }
        .clone();
        let (name, _, threads) = projection_grid(rows, W, 64, false);
        let up = if rows != 1 && name == PROJECT1 {
            None
        } else {
            Some(pipeline(r, d, name, threads, 0)?.clone())
        };
        // Short tiles need more parallel lanes per row for the tanh gathers.
        let threads = if rows <= 32 { 768 } else { 256 };
        let finish = pipeline(r, d, FINISH, threads, 0)?.clone();
        Ok(Self {
            down,
            up,
            finish,
            threads,
        })
    }

    fn encode(&self, e: &mut CommandEncoder, group: &[Bindings<'_>], table: Arg<'_>, rows: usize) {
        for &[_, _, pair, mid, _, _, _, down, ..] in group {
            let args = [pair.input(), down, mid];
            if rows == 1 {
                encode_part(e, &self.down, &args, &1u32, MTLSize::new(16, 1, 1), 128);
            } else {
                project_part(e, &self.down, &args);
            }
        }
        e.memory_barrier();
        let up = self.up.as_ref().unwrap_or(&self.down);
        for &[_, _, _, mid, forget, gain, _, _, fw, gw, _] in group {
            project_part(e, up, &[mid.input(), fw, forget]);
            project_part(e, up, &[mid.input(), gw, gain]);
        }
        e.memory_barrier();
        for &[x, msg, _, _, forget, gain, gamma, _, _, _, output] in group {
            encode_part(
                e,
                &self.finish,
                &[
                    x.input(),
                    msg,
                    forget.input(),
                    gain.input(),
                    table,
                    gamma,
                    output,
                ],
                &(rows as u32),
                MTLSize::new(rows as u64, 1, 1),
                self.threads,
            );
        }
        e.memory_barrier();
    }
}

impl Controller {
    /// Size of the tanh allocation alone. The other allocation is [`Depth::TABLE_BYTES`].
    pub const GATE_TABLE_BYTES: usize = TANH_WORDS * 4;
    /// Combined table footprint, excluding scratch.
    pub const TABLE_BYTES: usize = Depth::TABLE_BYTES + Self::GATE_TABLE_BYTES;

    pub fn new(d: &MlxDevice) -> Result<Self> {
        let mut table = d.alloc_buffer(Self::GATE_TABLE_BYTES, DType::U32, vec![TANH_WORDS])?;
        for (block, dst) in table.as_mut_slice::<u32>()?.chunks_exact_mut(3).enumerate() {
            let i = TANH_FIRST + block as u32 * 32;
            let y = f32::from_bits(i).tanh().to_bits();
            let mut prev = y;
            let mut lo = 0;
            let mut hi = 0;
            for j in 1..32 {
                let next = f32::from_bits(i + j).tanh().to_bits();
                let delta = next.wrapping_sub(prev);
                if delta > 3 {
                    return Err(error("host tanh map increment out of range"));
                }
                lo |= (delta & 1) << (j - 1);
                hi |= (delta >> 1) << (j - 1);
                prev = next;
            }
            dst.copy_from_slice(&[y, lo, hi]);
        }
        Ok(Self {
            depth: Depth::new(d)?,
            table,
        })
    }

    fn tanh_table(&self) -> Result<Arg<'_>> {
        arg(&self.table, DType::U32, &[TANH_WORDS], false)
    }

    fn run(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        group: &[Bindings<'_>],
        rows: usize,
    ) -> Result<()> {
        let table = self.tanh_table()?;
        let args = group.as_flattened();
        check(e, d, args)?;
        check_more(e, d, &[table], args)?;
        let gate = GatePipelines::new(r, d, rows)?;
        let pack = pipeline(r, d, PACK, NORM_THREADS, 0)?;
        for args in group {
            encode_part(
                e,
                pack,
                &args[..3],
                &(rows as u32),
                MTLSize::new(2 * rows as u64, 1, 1),
                NORM_THREADS,
            );
        }
        e.memory_barrier();
        gate.encode(e, group, table, rows);
        Ok(())
    }

    /// Schedule one or three independent single-row gates, with one barrier
    /// per dependent stage rather than one per projection or path.
    pub fn paths(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        paths: &[Path<'_>],
    ) -> Result<()> {
        match paths {
            [p] => self.run(e, r, d, &[p.bindings()?], 1),
            [p, q, v] => self.run(e, r, d, &[p.bindings()?, q.bindings()?, v.bindings()?], 1),
            _ => Err(error("expected one or three message paths")),
        }
    }

    /// Gate `R` live rows (1..=128). State, message, forget and gain are
    /// F32 `[R,2304]`; pair and mid are F32 `[R,4608]` and `[R,64]`.
    /// Gamma, down and both up weights are BF16 `[2304]`, `[64,4608]` and
    /// `[2304,64]`. Pair/mid require 16-byte and matrix weights 8-byte
    /// alignment. Only the learned RMS output `[R,2304]` rounds to BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn tile(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        msg: &MlxBuffer,
        pair: &MlxBuffer,
        mid: &MlxBuffer,
        forget: &MlxBuffer,
        gain: &MlxBuffer,
        gamma: &MlxBuffer,
        down_w: &MlxBuffer,
        forget_w: &MlxBuffer,
        gain_w: &MlxBuffer,
        dest: &MlxBuffer,
    ) -> Result<()> {
        let &[rows @ 1..=128, W] = x.shape() else {
            return Err(error("invalid gate tile"));
        };
        let args = bindings(
            rows, x, msg, pair, mid, forget, gain, gamma, down_w, forget_w, gain_w, dest,
        )?;
        self.run(e, r, d, &[args], rows)
    }

    /// Evaluate the independent message mixes in a submission window. All
    /// F32 queries and outputs are [4,2304], statistics are [4,4]. Validate
    /// across visits before writing any scratch. The bank is read-only.
    pub fn chain_messages(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        bank: [&MlxBuffer; 2],
        jobs: &[Messages<'_>],
    ) -> Result<()> {
        if !(1..=12).contains(&jobs.len()) {
            return Err(error("expected one to twelve message sets"));
        }
        let a = f(bank[0], &[1, W])?;
        let b = f(bank[1], &[1, W])?;
        let table = arg(&self.depth.table, DType::U32, &[WORDS], false)?;
        let mut args = [[a; 3]; 12];
        let args = &mut args[..jobs.len()];
        for (dst, j) in args.iter_mut().zip(jobs) {
            *dst = [
                f(j.query, &[4, W])?,
                out(&j.stats, &[4, 4])?.aligned(8)?,
                out(&j.output, &[4, W])?,
            ];
        }
        check(e, d, args.as_flattened())?;
        check_more(e, d, &[a, b, table], args.as_flattened())?;
        let mix = pipeline(r, d, CHAIN_MIX, THREADS, 0)?.clone();
        let scores = pipeline(r, d, CHAIN_SCORES, THREADS, 0)?;
        let dims = [2u32, 4];
        for &[q, st, _] in args.iter() {
            encode_part(
                e,
                scores,
                &[a, b, a, a, a, q, st],
                &dims,
                MTLSize::new(2, 4, 1),
                THREADS,
            );
        }
        e.memory_barrier();
        for &[_, st, dst] in args.iter() {
            encode_part(
                e,
                &mix,
                &[a, b, a, a, a, st.input(), table, dst],
                &dims,
                MTLSize::new(4, 1, 1),
                THREADS,
            );
        }
        e.memory_barrier();
        Ok(())
    }

    /// Mix 2..=5 separate F32 `[T,2304]` planes, 1..=128 tokens. A `[2304]` query
    /// contracts 64 ordered chains; 2..=4 queries `[M,2304]` each use the
    /// sequential contraction. F32 stats `[M*T,2*planes]` require 8-byte
    /// alignment; F32 destination `[M*T,2304]` is query-major and unnormalized.
    #[allow(clippy::too_many_arguments)]
    pub fn chain_mix(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &[&MlxBuffer],
        query: &MlxBuffer,
        stats: &MlxBuffer,
        dest: &MlxBuffer,
    ) -> Result<()> {
        let n = x.len();
        if !(2..=5).contains(&n) {
            return Err(error("invalid chain plane count"));
        }
        let m = match query.shape() {
            &[W] => 1,
            &[m @ 2..=4, W] => m,
            _ => return Err(error("invalid chain query shape")),
        };
        // Unused Metal slots need valid read-only bindings, not extra planes.
        let &[rows @ 1..=128, W] = x[0].shape() else {
            return Err(error("invalid chain token count"));
        };
        let mut planes = [f(x[0], &[rows, W])?; 5];
        for (slot, src) in planes[1..].iter_mut().zip(&x[1..]) {
            *slot = f(src, &[rows, W])?;
        }
        let [a, b, c, h, i] = planes;
        let q = f(query, query.shape())?;
        let st = out(stats, &[m * rows, n * 2])?.aligned(8)?;
        let table = arg(&self.depth.table, DType::U32, &[WORDS], false)?;
        let dst = out(dest, &[m * rows, W])?;
        check(e, d, &[a, b, c, h, i, q, st, table, dst])?;
        let dims = [n as u32, m as u32];
        if m == 1 && rows == 1 {
            // Five SIMD groups per source. On narrower devices keep the
            // original per-source grid, including its exact contraction.
            let threads = 160 * n as u64;
            let fold = pipeline(r, d, CHAIN_FOLD, 32, 0)?;
            if threads <= fold.max_total_threads_per_threadgroup() {
                encode(
                    e,
                    fold,
                    &[a, b, c, h, i, q, st, table, dst],
                    &dims,
                    MTLSize::new(1, 1, 1),
                    threads,
                );
                return Ok(());
            }
        }
        let mix = pipeline(r, d, CHAIN_MIX, THREADS, 0)?.clone();
        encode(
            e,
            pipeline(r, d, CHAIN_SCORES, THREADS, 0)?,
            &[a, b, c, h, i, q, st],
            &dims,
            MTLSize::new(n as u64, m as u64, rows as u64),
            THREADS,
        );
        encode(
            e,
            &mix,
            &[a, b, c, h, i, st.input(), table, dst],
            &dims,
            MTLSize::new(m as u64, rows as u64, 1),
            THREADS,
        );
        Ok(())
    }

    /// Learned RMS on 1..=128 F32 rows with BF16 `[2304]` gamma to BF16 rows.
    pub fn chain_norm(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        gamma: &MlxBuffer,
        dest: &MlxBuffer,
    ) -> Result<()> {
        let &[rows @ 1..=128, W] = x.shape() else {
            return Err(error("invalid norm token count"));
        };
        let args = [f(x, &[rows, W])?, b(gamma, &[W])?, bout(dest, &[rows, W])?];
        check(e, d, &args)?;
        encode(
            e,
            pipeline(r, d, CHAIN_NORM, NORM_THREADS, 0)?,
            &args,
            &(rows as u32),
            MTLSize::new(rows as u64, 1, 1),
            NORM_THREADS,
        );
        Ok(())
    }
}

/// Reusable single-row depth and message scratch. Do not update or inspect
/// the host-visible buffers while an encoded use is outstanding.
pub struct Work {
    raw: MlxBuffer,
    pair: MlxBuffer,
    msg: MlxBuffer,
    mid: MlxBuffer,
    forget: MlxBuffer,
    gain: MlxBuffer,
    ready: bool,
}

impl Work {
    pub fn new(d: &MlxDevice) -> Result<Self> {
        let buf = |n| d.alloc_buffer(n * 4, DType::F32, vec![1, n]);
        Ok(Self {
            raw: buf(W)?,
            pair: buf(2 * W)?,
            msg: buf(W)?,
            mid: buf(64)?,
            forget: buf(W)?,
            gain: buf(W)?,
            ready: false,
        })
    }

    /// Supply exactly 2304 raw and normalized message values. A failed
    /// update invalidates the message, so a stale tail cannot be consumed.
    pub fn message(&mut self, raw: &[f32], mut norm: impl Iterator<Item = f32>) -> Result<()> {
        self.ready = false;
        if raw.len() != W {
            return Err(error("invalid raw message width"));
        }
        for dst in &mut self.pair.as_logical_mut_slice::<f32>()?[W..] {
            *dst = norm
                .next()
                .ok_or_else(|| error("short normalized message"))?;
        }
        if norm.next().is_some() {
            return Err(error("long normalized message"));
        }
        self.msg.as_logical_mut_slice::<f32>()?.copy_from_slice(raw);
        self.ready = true;
        Ok(())
    }

    /// Mix a F32 `[blocks,1,2304]` bank and `[1,2304]` residual with a
    /// `[2304]` query, then apply the gate using the prepared message.
    /// Scratch is float2-aligned F32 `[1,blocks+1,2]`; output and weights
    /// follow [`Controller::tile`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        ctl: &Controller,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        bank: &MlxBuffer,
        residual: &MlxBuffer,
        q: &MlxBuffer,
        gamma: &MlxBuffer,
        stats: &MlxBuffer,
        output: &MlxBuffer,
        down: &MlxBuffer,
        forget: &MlxBuffer,
        gain: &MlxBuffer,
    ) -> Result<()> {
        if !self.ready {
            return Err(error("missing controller message"));
        }
        let &[blocks @ 1..=4, 1, W] = bank.shape() else {
            return Err(error("invalid controller depth bank"));
        };
        let n = blocks + 1;
        let bank = f(bank, &[blocks, 1, W])?;
        let residual = f(residual, &[1, W])?;
        let query = f(q, &[W])?;
        let stat = out(stats, &[1, n, 2])?.aligned(8)?;
        let table = arg(&ctl.depth.table, DType::U32, &[WORDS], false)?;
        let lut = ctl.tanh_table()?;
        let mut args = bindings(
            1,
            &self.raw,
            &self.msg,
            &self.pair,
            &self.mid,
            &self.forget,
            &self.gain,
            gamma,
            down,
            forget,
            gain,
            output,
        )?;
        args[0] = out(&self.raw, &[1, W])?;
        check(e, d, &args)?;
        check_more(e, d, &[bank, residual, query, stat, table, lut], &args)?;
        let gate = GatePipelines::new(r, d, 1)?;
        let pair = pipeline(r, d, PAIR, THREADS, 0)?.clone();
        let dims = [n as u32, 1];
        encode(
            e,
            pipeline(r, d, SCORE, THREADS, 0)?,
            &[bank, residual, query, stat],
            &dims,
            MTLSize::new(n as u64, 1, 1),
            THREADS,
        );
        encode(
            e,
            &pair,
            &[bank, residual, args[0], stat.input(), table, args[2]],
            &dims,
            MTLSize::new(1, 1, 1),
            THREADS,
        );
        gate.encode(e, &[args], lut, 1);
        Ok(())
    }

    /// Inspect all internal F32 intermediates after command completion.
    pub fn validate(&self) -> Result<()> {
        if !self.ready {
            return Err(error("missing controller message"));
        }
        for buf in [
            &self.raw,
            &self.pair,
            &self.msg,
            &self.mid,
            &self.forget,
            &self.gain,
        ] {
            if !buf.as_logical_slice::<f32>()?.iter().all(|v| v.is_finite()) {
                return Err(error("nonfinite controller intermediate"));
            }
        }
        Ok(())
    }
}

/// Check all live message-gate intermediates under one output barrier.
/// F32 planes are [T,4608], [T,64], [T,2304] and [T,2304]; the result
/// is BF16 [T,2304]. Nonfinite values atomically set bit 0 of the caller's
/// sticky U32 [1] status. Order the gate first and inspect after completion.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_gate_check(
    e: &mut CommandEncoder,
    r: &mut KernelRegistry,
    d: &MlxDevice,
    pair: &MlxBuffer,
    mid: &MlxBuffer,
    forget: &MlxBuffer,
    gain: &MlxBuffer,
    result: &MlxBuffer,
    status: &MlxBuffer,
) -> Result<()> {
    let &[rows @ 1..=128, W] = result.shape() else {
        return Err(error("invalid gate result dimensions"));
    };
    let mut flag = arg(status, DType::U32, &[1], true)?;
    flag.read = true;
    let args = [
        f(pair, &[rows, W * 2])?,
        f(mid, &[rows, 64])?,
        f(forget, &[rows, W])?,
        f(gain, &[rows, W])?,
        b(result, &[rows, W])?,
        flag,
    ];
    check(e, d, &args)?;
    encode(
        e,
        pipeline(r, d, CHECK, 256, 0)?,
        &args,
        &(rows as u32),
        MTLSize::new((rows * W / 256) as u64, 1, 1),
        256,
    );
    Ok(())
}
