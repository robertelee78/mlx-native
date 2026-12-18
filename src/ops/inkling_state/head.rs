//! Lossless target classifier. The input and the reduction stay F32, exactly
//! as in the wide ordered projection. No persistent expanded weight plane.
use super::*;

pub(super) const KERNEL: &str = "inkling_state_packed_head";
const STRIP: usize = 128;
const PACKED: usize = W * 3 / 4;
const BASE: u16 = 108 << 7;

/// Shared, read-only BF16 vocabulary rows and their original output indices.
pub struct PackedHead {
    bank: MlxBuffer,
    ids: MlxBuffer,
    packed: usize,
}

fn fits(row: &[u16]) -> bool {
    row.iter().all(|&v| (v & 0x7fff).wrapping_sub(BASE) < 2048)
}

// Each SIMD consumes four consecutive 64-element stripes. Store three
// stripes of sign/exponent-delta/mantissa; bits 11..14 in each carry one
// nibble of the fourth. Called only after checking every word in the row.
fn pack(row: &[u16], dst: &mut [u16]) {
    for (src, dst) in row.chunks_exact(256).zip(dst.chunks_exact_mut(192)) {
        for i in 0..64 {
            let v = src[192 + i] - BASE;
            let tail = (v & 0x7ff) | ((v >> 4) & 0x800);
            for j in 0..3 {
                let k = 64 * j + i;
                dst[k] = (src[k] - BASE) | (((tail >> (4 * j)) & 15) << 11);
            }
        }
    }
}

impl PackedHead {
    /// Maximum temporary storage during load. Reserve the original BF16
    /// extent plus one u32 per vocabulary row for the two retained roots.
    pub const STAGING_BYTES: usize = STRIP * W * 2;

    /// Read a stable [columns, 2304] BF16 matrix twice, first to size the
    /// allocation and then to fill it. `read` receives the first row number
    /// and a whole number of rows of raw BF16 words, including the last strip.
    pub fn load(
        d: &MlxDevice,
        columns: usize,
        mut read: impl FnMut(usize, &mut [u16]) -> std::io::Result<()>,
    ) -> Result<Self> {
        if !(1..=u32::MAX as usize / W).contains(&columns) {
            return Err(error("invalid packed vocabulary extent"));
        }
        let mut strip = vec![0u16; STRIP * W];
        let mut scan = |visit: &mut dyn FnMut(usize, &[u16]) -> Result<()>| -> Result<()> {
            for first in (0..columns).step_by(STRIP) {
                let chunk = &mut strip[..(columns - first).min(STRIP) * W];
                read(first, chunk)
                    .map_err(|e| error(&format!("reading classifier row {first}: {e}")))?;
                for (i, row) in chunk.chunks_exact(W).enumerate() {
                    visit(first + i, row)?;
                }
            }
            Ok(())
        };
        let mut packed = 0;
        scan(&mut |_, row| {
            packed += usize::from(fits(row));
            Ok(())
        })?;
        let words = packed * PACKED + (columns - packed) * W;
        let mut bank = d.alloc_buffer(words * 2, DType::U32, vec![words / 2])?;
        let mut ids = d.alloc_buffer(columns * 4, DType::U32, vec![columns])?;
        let data = bytemuck::cast_slice_mut::<u32, u16>(bank.as_mut_slice()?);
        let (small, full) = data.split_at_mut(packed * PACKED);
        let mut small = small.chunks_exact_mut(PACKED);
        let mut full = full.chunks_exact_mut(W);
        let indices = ids.as_mut_slice::<u32>()?;
        let (mut a, mut b) = (0, packed);
        let changed = || error("classifier changed during packing");
        scan(&mut |i, row| {
            if fits(row) {
                pack(row, small.next().ok_or_else(changed)?);
                indices[a] = i as u32;
                a += 1;
            } else {
                full.next().ok_or_else(changed)?.copy_from_slice(row);
                indices[b] = i as u32;
                b += 1;
            }
            Ok(())
        })?;
        Ok(Self { bank, ids, packed })
    }

    /// Original vocabulary width, including padding.
    pub fn columns(&self) -> usize {
        self.ids.element_count()
    }

    /// Project one to four F32 rows, restoring the original vocabulary order.
    pub fn dispatch(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        let &[rows, W] = x.shape() else {
            return Err(error("invalid classifier input"));
        };
        if !(1..=4).contains(&rows) || x.byte_offset() % 8 != 0 {
            return Err(error("invalid classifier rows or alignment"));
        }
        let n = self.columns();
        let args = [
            f(x, &[rows, W])?,
            arg(&self.bank, DType::U32, self.bank.shape(), false)?,
            out(output, &[rows, n])?,
            arg(&self.ids, DType::U32, &[n], false)?,
        ];
        check(e, d, &args)?;
        let pipe = pipeline(r, d, KERNEL, 256, 0)?;
        e.set_op_kind(crate::encoder::CapturedOpKind::Other);
        encode(
            e,
            pipe,
            &args,
            &[rows as u32, n as u32, self.packed as u32],
            MTLSize::new(n.div_ceil(8) as u64, 1, 1),
            256,
        );
        Ok(())
    }
}
