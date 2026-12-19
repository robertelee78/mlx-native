//! Project all active experts in one grid per bank. Each tile belongs to
//! exactly one expert. Route order is independent of the physical packing.
use super::*;
use half::bf16;

const ROWS: usize = super::super::MAX_ROWS as usize;
const SLOTS: usize = ROWS * 8;
// One partial tile per expert plus the number of whole tiles.
const TILES: usize = 256 + SLOTS / 16;
const _: () = assert!(TILES * 8 <= 4096 && SLOTS * 2 <= 4096);

struct Packing {
    tiles: [[u16; 4]; TILES],
    count: usize,
    tokens: [u16; SLOTS],
    order: [u16; SLOTS],
    coefficients: [u16; SLOTS],
}

impl Packing {
    fn new(ids: &[i64], weights: &[f32]) -> Result<Self> {
        if !(8..=SLOTS).contains(&ids.len()) || ids.len() % 8 != 0 || ids.len() != weights.len() {
            return Err(invalid("packed expert count"));
        }
        let mut cursors = [0usize; 256];
        for (&id, &w) in ids.iter().zip(weights) {
            if !(0..256).contains(&id) || !(0.0..=1.0).contains(&w) || w.to_bits() & 0xffff != 0 {
                return Err(invalid("invalid BF16 route"));
            }
            cursors[id as usize] += 1;
        }
        let mut p = Self {
            tiles: [[0; 4]; TILES],
            count: 0,
            tokens: [0; SLOTS],
            order: [0; SLOTS],
            coefficients: [0; SLOTS],
        };
        let mut base = 0;
        for (id, cursor) in cursors.iter_mut().enumerate() {
            let n = std::mem::replace(cursor, base);
            for start in (0..n).step_by(16) {
                p.tiles[p.count] = [
                    id as u16,
                    (base + start) as u16,
                    (n - start).min(16) as u16,
                    ids.len() as u16,
                ];
                p.count += 1;
            }
            base += n;
        }
        // Visit rank then token within each expert. Restore ascending ID
        // order for each destination before the rounded accumulation.
        let mut offsets = [0u16; SLOTS];
        for rank in 0..8 {
            for slot in (rank..ids.len()).step_by(8) {
                let cursor = &mut cursors[ids[slot] as usize];
                offsets[slot] = *cursor as u16;
                p.tokens[*cursor] = (slot / 8) as u16;
                *cursor += 1;
            }
        }
        for (row, choice) in ids.chunks_exact(8).enumerate() {
            let mut ranks = [0, 1, 2, 3, 4, 5, 6, 7];
            ranks.sort_unstable_by_key(|&r| choice[r]);
            for (j, &rank) in ranks.iter().enumerate() {
                if j != 0 && choice[rank] == choice[ranks[j - 1]] {
                    return Err(invalid("duplicate expert"));
                }
                p.order[8 * row + j] = offsets[8 * row + rank];
                p.coefficients[8 * row + j] = bf16::from_f32(weights[8 * row + rank]).to_bits();
            }
        }
        Ok(p)
    }
}

/// BF16 planes. `packed` holds gathered inputs, then projected down rows.
/// `slots = 8 * rows`. Keep all planes alive through command completion.
pub struct Packed<'a> {
    pub input: &'a B,
    pub gate_up_bank: &'a ExactExperts,
    pub down_bank: &'a B,
    pub silu: &'a B,
    pub packed: &'a B,
    pub pair: &'a B,
    pub activated: &'a B,
    pub output: &'a B,
}

impl Kernels {
    /// The host supplies top-eight IDs and BF16-normalized weights per row.
    /// The encoder copies all schedule data; no table staging outlives this call.
    pub fn routed(
        &self,
        enc: &mut CommandEncoder,
        dev: &MlxDevice,
        ids: &[i64],
        weights: &[f32],
        a: Packed<'_>,
    ) -> Result<()> {
        use KernelArg::{Buffer, Bytes};
        if self.device != dev.registry_id() {
            return Err(invalid("wrong packed kernel device"));
        }
        let p = Packing::new(ids, weights)?;
        let slots = ids.len();
        let rows = slots / 8;
        a.gate_up_bank.validate(dev, a.down_bank)?;
        check(
            enc,
            dev,
            BF16,
            [
                (a.input, BF16, &[rows, 2048], false),
                a.gate_up_bank.binding(),
                (a.down_bank, BF16, a.down_bank.shape(), false),
                (a.silu, BF16, &[65536], false),
                (a.packed, BF16, &[slots, 2048], true),
                (a.pair, BF16, &[slots, 1024], true),
                (a.activated, BF16, &[slots, 512], true),
                (a.output, BF16, &[rows, 2048], true),
            ],
        )?;
        let tiles = bytemuck::cast_slice(&p.tiles[..p.count]);
        encode(
            enc,
            &self.gather,
            [
                Buffer(a.input),
                Bytes(bytemuck::cast_slice(&p.tokens[..slots])),
                Buffer(a.packed),
            ],
            8,
            slots,
            256,
        );
        enc.memory_barrier();
        a.gate_up_bank.encode_rows(enc, a.packed, tiles, a.pair);
        enc.memory_barrier();
        let up = a.pair.slice_view(1024, slots * 1024 - 512);
        encode(
            enc,
            &self.swiglu,
            [
                Buffer(a.pair),
                Buffer(&up),
                Buffer(a.silu),
                Buffer(a.activated),
            ],
            2,
            slots,
            256,
        );
        enc.memory_barrier();
        encode(
            enc,
            if slots >= 16 {
                &self.panel_full
            } else {
                &self.panel_rows
            },
            [
                Buffer(a.down_bank),
                Buffer(a.activated),
                Bytes(tiles),
                Buffer(a.packed),
                Bytes(&[1]),
            ],
            128,
            p.count,
            32,
        );
        enc.memory_barrier();
        encode(
            enc,
            &self.sum,
            [
                Buffer(a.packed),
                Bytes(bytemuck::cast_slice(&p.order[..slots])),
                Bytes(bytemuck::cast_slice(&p.coefficients[..slots])),
                Buffer(a.output),
            ],
            8,
            rows,
            256,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn maximum_route_table_restores_tokens_and_rank_weights() -> Result<()> {
        // All three inline buffers are exactly 4096 bytes. Round-trip a
        // different signed BF16 row per token through the real permutation.
        use KernelArg::{Buffer, Bytes};
        let dev = MlxDevice::new()?;
        let kernels = Kernels::new(&dev, &mut KernelRegistry::new())?;
        let ids: Vec<i64> = (0..SLOTS)
            .map(|i| ((i / 8 + 31 * (i % 8)) % 256) as i64)
            .collect();
        let weights: Vec<f32> = (0..SLOTS)
            .map(|i| ((i * 13) % 31 + 1) as f32 / 128.)
            .collect();
        let p = Packing::new(&ids, &weights)?;
        let mut x = dev.alloc_buffer(ROWS * 4096, BF16, vec![ROWS, 2048])?;
        let slots = dev.alloc_buffer(SLOTS * 4096, BF16, vec![SLOTS, 2048])?;
        let out = dev.alloc_buffer(ROWS * 4096, BF16, vec![ROWS, 2048])?;
        for (i, v) in x.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
            *v = bf16::from_f32(((i * 37 % 509) as f32 - 254.) / 128.);
        }
        let mut enc = dev.command_encoder()?;
        encode(
            &mut enc,
            &kernels.gather,
            [
                Buffer(&x),
                Bytes(bytemuck::cast_slice(&p.tokens)),
                Buffer(&slots),
            ],
            8,
            SLOTS,
            256,
        );
        enc.memory_barrier();
        encode(
            &mut enc,
            &kernels.sum,
            [
                Buffer(&slots),
                Bytes(bytemuck::cast_slice(&p.order)),
                Bytes(bytemuck::cast_slice(&p.coefficients)),
                Buffer(&out),
            ],
            8,
            ROWS,
            256,
        );
        enc.commit_and_wait()?;
        let input = x.as_logical_slice::<bf16>()?;
        let result = out.as_logical_slice::<u16>()?;
        for row in 0..ROWS {
            let mut ranks = std::array::from_fn::<_, 8, _>(|i| row * 8 + i);
            ranks.sort_unstable_by_key(|&i| ids[i]);
            for col in [0, 1, 1023, 2047] {
                let i = row * 2048 + col;
                let mut expected = bf16::ZERO;
                for j in ranks {
                    let term = bf16::from_f32(input[i].to_f32() * weights[j]);
                    expected = bf16::from_f32(expected.to_f32() + term.to_f32());
                }
                assert_eq!(result[i], expected.to_bits(), "row={row} col={col}");
            }
        }
        Ok(())
    }

    #[test]
    fn tile_tail_and_rank_order() -> Result<()> {
        for n in [1, 4, 15, 16, 17, 120, 128, 256] {
            let ids: Vec<i64> = (0..n * 8)
                .map(|i| [255, 18, 7, 0, 4, 23, 43 + (i / 8) % 210, 3][i % 8] as i64)
                .collect();
            let w: Vec<f32> = (0..n * 8).map(|i| (i % 8 + 1) as f32 / 64.).collect();
            let p = Packing::new(&ids, &w)?;
            let mut a = Vec::new();
            for &[id, start, len, _] in &p.tiles[..p.count] {
                assert_eq!(start as usize, a.len());
                assert!((1..=16).contains(&len));
                a.extend(std::iter::repeat_n(id, len as usize));
            }
            assert_eq!(a.len(), 8 * n);
            let mut seen = vec![false; 8 * n];
            for row in 0..n {
                let mut slots: Vec<_> = (8 * row..8 * row + 8).collect();
                slots.sort_by_key(|&s| ids[s]);
                for (j, slot) in slots.into_iter().enumerate() {
                    let idx = p.order[8 * row + j] as usize;
                    assert!(!std::mem::replace(&mut seen[idx], true));
                    assert_eq!(a[idx] as i64, ids[slot]);
                    assert_eq!(p.tokens[idx] as usize, row);
                    assert_eq!(
                        bf16::from_bits(p.coefficients[8 * row + j]).to_f32(),
                        w[slot]
                    );
                }
            }
        }
        assert!(Packing::new(&[0; 8], &[0.125; 8]).is_err());
        assert!(Packing::new(&[0, 1, 2, 3, 4, 5, 6, 256], &[0.125; 8]).is_err());
        Ok(())
    }
}
