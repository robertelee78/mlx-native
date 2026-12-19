//! Lossless BF16 classifier and attention projections. Keep a single bank
//! with a compressed prefix and a literal suffix. Never expand a weight plane.
use super::*;

pub(super) const KERNEL: &str = "inkling_state_packed_head";
pub(super) const INPUT: &str = "inkling_state_packed_input";
pub(super) const INPUT_BF: &str = "inkling_state_packed_input_bf";
pub(super) const TILE: &str = "inkling_state_packed_tile";
pub(super) const OUTPUT: &str = "inkling_state_packed_output";
pub(super) const OUTPUT_SHORT: &str = "inkling_state_packed_output_short";
pub(super) const OUTPUT_TILE: &str = "inkling_state_packed_output_tile";
const N: usize = 3072;
const STRIP: usize = 128;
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
        read: impl FnMut(usize, &mut [u16]) -> std::io::Result<()>,
    ) -> Result<Self> {
        Self::load_rows::<W>(d, columns, 1, read)
    }

    fn load_rows<const WIDTH: usize>(
        d: &MlxDevice,
        columns: usize,
        tile: usize,
        mut read: impl FnMut(usize, &mut [u16]) -> std::io::Result<()>,
    ) -> Result<Self> {
        if !(1..=u32::MAX as usize / WIDTH).contains(&columns) {
            return Err(error("invalid packed matrix extent"));
        }
        let mut strip = vec![0u16; STRIP * WIDTH];
        let mut scan = |visit: &mut dyn FnMut(usize, &[u16]) -> Result<()>| -> Result<()> {
            for first in (0..columns).step_by(STRIP) {
                let chunk = &mut strip[..(columns - first).min(STRIP) * WIDTH];
                read(first, chunk).map_err(|e| error(&format!("reading BF16 row {first}: {e}")))?;
                for (i, row) in chunk.chunks_exact(WIDTH).enumerate() {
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
        // No SIMD tile may straddle the two formats. Leave up to three
        // additional rows literal without relaxing the two-pass count check.
        let expected = packed;
        let packed = packed / tile * tile;
        let stride = WIDTH * 3 / 4;
        let words = packed * stride + (columns - packed) * WIDTH;
        let mut bank = d.alloc_buffer(words * 2, DType::U32, vec![words / 2])?;
        let mut ids = d.alloc_buffer(columns * 4, DType::U32, vec![columns])?;
        let data = bytemuck::cast_slice_mut::<u32, u16>(bank.as_mut_slice()?);
        let (small, full) = data.split_at_mut(packed * stride);
        let mut small = small.chunks_exact_mut(stride);
        let mut full = full.chunks_exact_mut(WIDTH);
        let indices = ids.as_mut_slice::<u32>()?;
        let (mut a, mut b) = (0, packed);
        let changed = || error("BF16 matrix changed during packing");
        let mut seen = 0;
        scan(&mut |i, row| {
            let fits = fits(row);
            seen += usize::from(fits);
            if fits && a < packed {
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
        if seen != expected {
            return Err(changed());
        }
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

/// Read-only attention output projection with one lossless BF16 bank.
pub struct PackedOutput(PackedHead);

impl PackedOutput {
    /// Largest temporary read strip during construction.
    pub const STAGING_BYTES: usize = STRIP * N * 2;

    /// Read stable BF16 [2304,3072] rows as in [PackedHead::load].
    pub fn load(
        d: &MlxDevice,
        read: impl FnMut(usize, &mut [u16]) -> std::io::Result<()>,
    ) -> Result<Self> {
        PackedHead::load_rows::<N>(d, W, 4, read).map(Self)
    }

    /// Ordered F32 [rows,3072] to F32 [rows,2304].
    pub fn dispatch(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        y: &MlxBuffer,
    ) -> Result<()> {
        let &[rows, N] = x.shape() else {
            return Err(error("invalid attention output input"));
        };
        if !(1..=16384).contains(&rows) {
            return Err(error("invalid attention row count"));
        }
        let args = [
            f(x, &[rows, N])?.aligned(16)?,
            arg(&self.0.bank, DType::U32, self.0.bank.shape(), false)?,
            out(y, &[rows, W])?,
            arg(&self.0.ids, DType::U32, &[W], false)?,
        ];
        check(e, d, &args)?;
        // A single four-row tile needs more independent column groups.
        let (name, columns) = match rows {
            1 => (OUTPUT, 1),
            2..=4 => (OUTPUT_SHORT, 1),
            _ => (OUTPUT_TILE, 4),
        };
        encode(
            e,
            pipeline(r, d, name, 128, 0)?,
            &args,
            &[rows as u32, W as u32, self.0.packed as u32],
            MTLSize::new((W / (4 * columns)) as u64, rows.div_ceil(4) as u64, 1),
            128,
        );
        Ok(())
    }
}

/// Read-only Q or gate projection. The four-column tile uses one format per SIMD.
pub struct PackedInput(PackedHead);

impl PackedInput {
    /// Read stable BF16 [3072,2304] rows as in [PackedHead::load].
    pub fn load(
        d: &MlxDevice,
        read: impl FnMut(usize, &mut [u16]) -> std::io::Result<()>,
    ) -> Result<Self> {
        PackedHead::load_rows::<W>(d, N, 4, read).map(Self)
    }

    fn args<'a>(&'a self, x: &'a MlxBuffer, y: &'a MlxBuffer) -> Result<[Arg<'a>; 4]> {
        let &[rows, W] = x.shape() else {
            return Err(error("invalid attention input"));
        };
        if !(1..=16384).contains(&rows) {
            return Err(error("invalid attention row count"));
        }
        let input = if x.dtype() == DType::BF16 {
            b(x, &[rows, W])?.aligned(8)?
        } else {
            f(x, &[rows, W])?.aligned(16)?
        };
        let output = match y.shape() {
            [1, 24, 128] if rows == 1 => out(y, &[1, 24, 128])?,
            _ => out(y, &[rows, N])?,
        };
        Ok([
            input,
            arg(&self.0.bank, DType::U32, self.0.bank.shape(), false)?,
            output,
            arg(&self.0.ids, DType::U32, &[N], false)?,
        ])
    }

    fn encode_input(
        &self,
        e: &mut CommandEncoder,
        pipe: &metal::ComputePipelineState,
        args: &[Arg<'_>; 4],
    ) {
        let x = args[0].buf;
        let rows = x.shape()[0];
        let tile = if rows > 1 && x.dtype() == DType::BF16 {
            4
        } else {
            1
        };
        encode_part(
            e,
            pipe,
            args,
            &[rows as u32, N as u32, self.0.packed as u32],
            MTLSize::new((N / (4 * tile)) as u64, rows.div_ceil(tile) as u64, 1),
            128,
        );
    }

    /// Ordered BF16 or F32 [rows,2304] to F32 [rows,3072].
    pub fn dispatch(
        &self,
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        y: &MlxBuffer,
    ) -> Result<()> {
        let args = self.args(x, y)?;
        check(e, d, &args)?;
        let name = match (x.dtype(), x.shape()[0]) {
            (DType::BF16, 1) => INPUT_BF,
            (DType::BF16, _) => TILE,
            _ => INPUT,
        };
        self.encode_input(e, pipeline(r, d, name, 128, 0)?, &args);
        e.memory_barrier();
        Ok(())
    }

    /// One BF16 query row feeds Q and gate; the other independent BF16
    /// projections use [dispatch_row_group] triples with K=2304. Validate
    /// the entire set before encoding, then fence all outputs together.
    pub fn dispatch_group(
        e: &mut CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        pair: [(&Self, &MlxBuffer); 2],
        dense: &[(&MlxBuffer, &MlxBuffer, &MlxBuffer)],
    ) -> Result<()> {
        if x.dtype() != DType::BF16
            || x.shape() != [1, W]
            || dense
                .iter()
                .any(|(v, _, _)| v.dtype() != DType::BF16 || v.shape() != [1, W])
        {
            return Err(error("expected BF16 attention rows"));
        }
        let [(q, query), (g, gate)] = pair;
        let packed = [q.args(x, query)?, g.args(x, gate)?];
        check(e, d, packed.as_flattened())?;
        let group = prepare_rows::<6>(dense)?;
        let group = &group[..dense.len()];
        check_more(e, d, group.as_flattened(), packed.as_flattened())?;
        pipeline(r, d, ROW_INPUT, 128, 0)?;
        let pipe = pipeline(r, d, INPUT_BF, 128, 0)?;
        q.encode_input(e, pipe, &packed[0]);
        g.encode_input(e, pipe, &packed[1]);
        project_rows(e, r, d, group)
    }
}
