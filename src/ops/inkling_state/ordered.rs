//! Ordered single-query depth mix and learned normalization, without a
//! message controller. All rows are live. The residual may be the output
//! of an earlier writer in the same encoder. This is not the multi-query
//! contraction or a replacement for its reduction tree.
use super::*;

pub(super) const SCORE: &str = "inkling_state_ordered_scores";
pub(super) const BLEND: &str = "inkling_state_ordered_blend";
const THREADS: u64 = 160;

// For x < 2^-26, exp(-x) rounds to 1. For x >= 128 it rounds to zero.
// In between, each run covers 64 consecutive F32 magnitudes. Store the
// first result word and a lower decrement + one extra bit per step.
// A change of exponent can break that bound: keep those runs verbatim.
const FIRST: u32 = 101 << 23;
const LAST: u32 = 134 << 23;
const RUNS: usize = ((LAST - FIRST) / 64) as usize;
const HEADERS: usize = RUNS * 4;
const WORDS: usize = HEADERS + 1024 * 64;

/// Per-device immutable host exponential map. Share it across lanes;
/// do not rebuild per sequence, tile or submission. Contents follow the
/// local host's F32 exp, not a portable checkpoint format.
pub struct Depth {
    table: MlxBuffer,
}

impl Depth {
    /// Charge once per map, before allocation. Does not include caller scratch.
    pub const TABLE_BYTES: usize = WORDS * 4;

    pub fn new(d: &MlxDevice) -> Result<Self> {
        let mut table = d.alloc_buffer(Self::TABLE_BYTES, DType::U32, vec![WORDS])?;
        let (headers, literals) = table.as_mut_slice::<u32>()?.split_at_mut(HEADERS);
        let mut tail = 0;
        for (block, header) in headers.chunks_exact_mut(4).enumerate() {
            let start = FIRST + (block * 64) as u32;
            let words: [u32; 64] =
                std::array::from_fn(|i| (-f32::from_bits(start + i as u32)).exp().to_bits());
            let mut lo = u32::MAX;
            let mut hi = 0;
            for pair in words.windows(2) {
                let step = pair[0].wrapping_sub(pair[1]);
                lo = lo.min(step);
                hi = hi.max(step);
            }
            if hi - lo > 1 {
                let dst = literals
                    .get_mut(tail..tail + 64)
                    .ok_or_else(|| error("host exponential map exceeds literal capacity"))?;
                dst.copy_from_slice(&words);
                header.copy_from_slice(&[u32::MAX, (HEADERS + tail) as u32, 0, 0]);
                tail += 64;
            } else {
                let mut bits = 0u64;
                for (i, pair) in words.windows(2).enumerate() {
                    bits |= u64::from(pair[0].wrapping_sub(pair[1]) - lo) << i;
                }
                header.copy_from_slice(&[words[0], lo, bits as u32, (bits >> 32) as u32]);
            }
        }
        Ok(Self { table })
    }

    /// F32 bank [blocks, rows, 2304] followed by F32 residual [rows, 2304].
    /// 1..=4 blocks and 1..=4096 rows. One F32 query and BF16 gamma of
    /// width 2304. Caller owns disjoint F32 scratch [rows, blocks+1, 2]
    /// and BF16 output [rows, 2304]. Validate finite inputs/results before
    /// publishing state. No intermediate BF16 rounding or host readback.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        bank: &MlxBuffer,
        residual: &MlxBuffer,
        query: &MlxBuffer,
        gamma: &MlxBuffer,
        scratch: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        let &[blocks, rows, W] = bank.shape() else {
            return Err(error("invalid ordered depth bank"));
        };
        if !(1..=4).contains(&blocks) || !(1..=4096).contains(&rows) {
            return Err(error("invalid ordered depth extent"));
        }
        let n = blocks + 1;
        let shape = [rows, n, 2];
        let bank = f(bank, &[blocks, rows, W])?;
        let residual = f(residual, &[rows, W])?;
        let query = f(query, &[W])?;
        let gamma = b(gamma, &[W])?;
        let table = arg(&self.table, DType::U32, &[WORDS], false)?;
        let stats = out(scratch, &shape)?;
        if stats.range.0 % 8 != 0 {
            return Err(error("unaligned ordered float2 scratch"));
        }
        let read = f(scratch, &shape)?;
        let output = bout(output, &[rows, W])?;
        check(e, d, &[bank, residual, query, gamma, table, stats, output])?;
        // Never encode a scratch write if the consumer cannot be scheduled.
        pipeline(r, d, BLEND, THREADS, 0)?;
        let dims = [n as u32, rows as u32];
        encode(
            e,
            pipeline(r, d, SCORE, THREADS, 0)?,
            &[bank, residual, query, stats],
            &dims,
            MTLSize::new(n as u64, rows as u64, 1),
            THREADS,
        );
        encode(
            e,
            pipeline(r, d, BLEND, THREADS, 0)?,
            &[bank, residual, gamma, read, table, output],
            &dims,
            MTLSize::new(rows as u64, 1, 1),
            THREADS,
        );
        Ok(())
    }
}
