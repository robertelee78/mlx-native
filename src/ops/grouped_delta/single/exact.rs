//! Ephemeral, lossless BF16 projections. Packing is synchronous;
//! consumption is asynchronous on the same device. This is not a disk ABI.
use super::*;
use KernelArg::Buffer;

pub(crate) const EXACT_NAMES: [&str; 7] = [
    "grouped_delta_exact_census",
    "grouped_delta_exact_store",
    "grouped_delta_exact_check",
    "grouped_delta_exact_project",
    "grouped_delta_exact_rows",
    "grouped_delta_exact_gate_split",
    "grouped_delta_exact_gate_rows",
];

/// Offsets and payload are never exposed separately or accepted from a file.
/// The descriptor's high byte is the exponent origin (zero means literal);
/// low 24 bits address 128-byte units, relative to this matrix only.
pub struct ExactProjection {
    device: u64,
    groups: usize,
    tags: B,
    body: B,
    project: ComputePipelineState,
    wide: ComputePipelineState,
}

fn pipeline(
    dev: &MlxDevice,
    reg: &mut KernelRegistry,
    index: usize,
    threads: u64,
) -> Result<ComputePipelineState> {
    let p = reg.get_pipeline(EXACT_NAMES[index], dev.metal_device())?;
    if p.thread_execution_width() != 32
        || p.max_total_threads_per_threadgroup() < threads
        || p.static_threadgroup_memory_length() > dev.metal_device().max_threadgroup_memory_length()
    {
        return Err(invalid("unsupported exact SIMD layout"));
    }
    Ok(p.clone())
}

impl ExactProjection {
    /// Prepare from complete 16x64 panels, after all producer writes have settled.
    /// Refuse unsupported lane layouts and check every reconstructed operand.
    pub fn prepare(dev: &MlxDevice, reg: &mut KernelRegistry, panel: &B) -> Result<Self> {
        let &[groups, 32, 16, 64] = panel.shape() else {
            return Err(invalid("expected K=2048 BF16 panels"));
        };
        if !(1..=248320 / 16).contains(&groups) {
            return Err(invalid("invalid exact projection extent"));
        }
        Self::pack(dev, reg, panel, groups)
    }
    fn pack(dev: &MlxDevice, reg: &mut KernelRegistry, panel: &B, groups: usize) -> Result<Self> {
        let census = pipeline(dev, reg, 0, 32)?;
        let store = pipeline(dev, reg, 1, 32)?;
        let verify = pipeline(dev, reg, 2, 32)?;
        let project = pipeline(dev, reg, 3, 32)?;
        let wide = pipeline(dev, reg, 4, 32)?;
        let tiles = groups * 64;
        let mut enc = dev.command_encoder()?;
        check(&enc, dev, BF16, [(panel, BF16, panel.shape(), false)])?;
        let mut tags = dev.alloc_buffer(tiles * 4, I32, vec![tiles])?;
        encode(
            &mut enc,
            &census,
            [Buffer(panel), Buffer(&tags)],
            tiles,
            1,
            32,
        );
        enc.commit_and_wait()?;
        // Each 512-word tile takes six units if all its normal exponents
        // fit, eight otherwise. Even the largest all-literal head fits u24.
        let mut units = 0u32;
        for entry in tags.as_logical_mut_slice::<u32>()? {
            let lo = *entry & 255;
            let hi = (*entry >> 8) & 255;
            if *entry >> 16 != 0x1010 || hi < lo {
                return Err(invalid("unsupported MPP operand layout"));
            }
            let compact = lo > 0 && hi < 255 && hi - lo <= 15;
            *entry = units | if compact { lo << 24 } else { 0 };
            units += if compact { 6 } else { 8 };
        }
        let bytes = units as usize * 128;
        let body = dev.alloc_buffer(bytes, I32, vec![bytes / 4])?;
        let diff = dev.alloc_buffer(tiles * 4, I32, vec![tiles])?;
        let mut enc = dev.command_encoder()?;
        encode(
            &mut enc,
            &store,
            [Buffer(panel), Buffer(&tags), Buffer(&body)],
            tiles,
            1,
            32,
        );
        enc.memory_barrier();
        encode(
            &mut enc,
            &verify,
            [Buffer(panel), Buffer(&tags), Buffer(&body), Buffer(&diff)],
            tiles,
            1,
            32,
        );
        enc.commit_and_wait()?;
        if diff.as_logical_slice::<u32>()?.iter().any(|&n| n != 0) {
            return Err(invalid("exact projection operand mismatch"));
        }
        Ok(Self {
            device: dev.registry_id(),
            groups,
            tags,
            body,
            project,
            wide,
        })
    }

    pub fn outputs(&self) -> usize {
        self.groups * 16
    }

    pub fn storage_bytes(&self) -> usize {
        self.tags.data_byte_len() + self.body.data_byte_len()
    }

    /// Keep the projection and both bindings alive until the command completes.
    pub fn project(&self, enc: &mut CommandEncoder, dev: &MlxDevice, x: &B, out: &B) -> Result<()> {
        if dev.registry_id() != self.device {
            return Err(invalid("exact projection device mismatch"));
        }
        let &[rows, 2048] = x.shape() else {
            return Err(invalid("expected [M,2048] input"));
        };
        if !(1..=super::super::MAX_ROWS as usize).contains(&rows) {
            return Err(invalid("invalid exact row count"));
        }
        check(
            enc,
            dev,
            BF16,
            [
                (x, BF16, &[rows, 2048], false),
                (out, BF16, &[rows, self.outputs()], true),
            ],
        )?;
        if rows == 1 {
            encode(
                enc,
                &self.project,
                [
                    Buffer(&self.tags),
                    Buffer(&self.body),
                    Buffer(x),
                    Buffer(out),
                ],
                self.groups,
                1,
                32,
            );
        } else {
            let dims = [self.outputs() as u32, rows as u32];
            encode(
                enc,
                &self.wide,
                [
                    Buffer(&self.tags),
                    Buffer(&self.body),
                    Buffer(x),
                    Buffer(out),
                    KernelArg::Bytes(bytemuck::bytes_of(&dims)),
                ],
                self.groups,
                rows.div_ceil(16),
                32,
            );
        }
        Ok(())
    }
}

/// All 256 [gate | up] matrices use offsets relative to one private payload.
/// A host-corrected route can project an expert without unpacking its bank.
pub struct ExactExperts {
    bank: ExactProjection,
    split: ComputePipelineState,
    packed: ComputePipelineState,
}
impl ExactExperts {
    pub fn prepare(dev: &MlxDevice, reg: &mut KernelRegistry, panel: &B) -> Result<Self> {
        if panel.shape() != [256, 64, 32, 16, 64] {
            return Err(invalid("expected complete gate/up panels"));
        }
        Self::pack(dev, reg, panel)
    }
    fn pack(dev: &MlxDevice, reg: &mut KernelRegistry, panel: &B) -> Result<Self> {
        let bank = ExactProjection::pack(dev, reg, panel, panel.shape()[0] * 64)?;
        Ok(Self {
            bank,
            split: pipeline(dev, reg, 5, 64)?,
            packed: pipeline(dev, reg, 6, 32)?,
        })
    }
    pub fn storage_bytes(&self) -> usize {
        self.bank.storage_bytes()
    }
    pub(super) fn validate(&self, dev: &MlxDevice, down: &B) -> Result<()> {
        if self.bank.device != dev.registry_id() || down.shape() != [256, 128, 8, 16, 64] {
            return Err(invalid("incompatible exact expert bank"));
        }
        Ok(())
    }
    pub(super) fn binding(&self) -> (&B, crate::DType, &[usize], bool) {
        let b = &self.bank.body;
        (b, I32, b.shape(), false)
    }
    pub fn select(&self, expert: usize) -> Result<ExactProjection> {
        if expert >= self.bank.groups / 64 {
            return Err(invalid("invalid exact expert index"));
        }
        // Narrow only the descriptors. The embedded offsets still name the
        // original payload, so selecting a route copies no operand data.
        let bank = &self.bank;
        Ok(ExactProjection {
            device: bank.device,
            groups: 64,
            tags: bank.tags.slice_view((expert * 4096 * 4) as u64, 4096),
            body: bank.body.slice_view(0, bank.body.element_count()),
            project: bank.project.clone(),
            wide: bank.wide.clone(),
        })
    }
    pub(super) fn encode_split(&self, enc: &mut CommandEncoder, x: &B, ids: &B, out: &B, silu: &B) {
        encode(
            enc,
            &self.split,
            [
                Buffer(&self.bank.body),
                Buffer(x),
                Buffer(ids),
                Buffer(out),
                Buffer(silu),
                Buffer(&self.bank.tags),
            ],
            32,
            8,
            64,
        );
    }
    pub(super) fn encode_rows(&self, enc: &mut CommandEncoder, x: &B, tiles: &[u8], out: &B) {
        encode(
            enc,
            &self.packed,
            [
                Buffer(&self.bank.tags),
                Buffer(&self.bank.body),
                Buffer(x),
                Buffer(out),
                KernelArg::Bytes(tiles),
            ],
            64,
            tiles.len() / 8,
            32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_escapes_and_k32_product() -> Result<()> {
        let dev = MlxDevice::new()?;
        let mut reg = KernelRegistry::new();
        let kernels = Kernels::new(&dev, &mut reg)?;
        let mut panel = dev.alloc_buffer(131072, BF16, vec![2, 32, 16, 64])?;
        // Every bit pattern, including both zero signs, infinities and NaNs.
        for (i, w) in panel.as_logical_mut_slice::<u16>()?.iter_mut().enumerate() {
            *w = i as u16;
        }
        ExactProjection::prepare(&dev, &mut reg, &panel)?;
        // One literal tile beside compact tiles spanning exactly 16 exponents.
        let words = panel.as_logical_mut_slice::<u16>()?;
        for (i, w) in words.iter_mut().enumerate() {
            *w = (((i * 13 + i / 23) & 1) << 15
                | ((105 + (i * 3 + i / 7) % 16) << 7)
                | ((i * 37 + i / 137) % 128)) as u16;
        }
        words[31] = 0x8000;
        let packed = ExactProjection::prepare(&dev, &mut reg, &panel)?;
        assert_eq!(packed.storage_bytes(), 128 * 4 + 127 * 768 + 1024);
        assert_eq!(packed.outputs(), 32);
        for rows in [1, 15, 16, 17, 120, 128, 256] {
            let mut x = dev.alloc_buffer(rows * 4096, BF16, vec![rows, 2048])?;
            let a = dev.alloc_buffer(rows * 64, BF16, vec![rows, 32])?;
            let mut backing = dev.alloc_buffer((rows + 16) * 64, BF16, vec![rows + 16, 32])?;
            backing.as_logical_mut_slice::<u16>()?.fill(0x5678);
            let b = backing
                .slice_view(0, rows * 32)
                .with_shape(vec![rows, 32])?;
            for seed in [3, 17, 131] {
                for (i, w) in x.as_logical_mut_slice::<u16>()?.iter_mut().enumerate() {
                    *w = half::bf16::from_f32(((i * seed) % 499) as f32 - 249.).to_bits();
                }
                let mut enc = dev.command_encoder()?;
                let mode = if rows == 1 {
                    Projection::Ahead
                } else {
                    Projection::Standard
                };
                kernels.project_ordered(&mut enc, &dev, &panel, &x, &a, mode)?;
                packed.project(&mut enc, &dev, &x, &b)?;
                enc.commit_and_wait()?;
                assert_eq!(a.as_logical_slice::<u16>()?, b.as_logical_slice::<u16>()?);
            }
            assert!(backing.as_logical_slice::<u16>()?[rows * 32..]
                .iter()
                .all(|&x| x == 0x5678));
            let mut enc = dev.command_encoder()?;
            assert!(packed.project(&mut enc, &dev, &x, &x).is_err());
            assert!(ExactProjection::prepare(&dev, &mut reg, &x).is_err());
        }
        let mut enc = dev.command_encoder()?;
        for (rows, k) in [(1, 1024), (257, 2048)] {
            let x = dev.alloc_buffer(rows * k * 2, BF16, vec![rows, k])?;
            let out = dev.alloc_buffer(rows * 64, BF16, vec![rows, 32])?;
            assert!(packed.project(&mut enc, &dev, &x, &out).is_err());
        }
        Ok(())
    }
    #[test]
    fn expert_slices_and_ragged_packing_match_panels() -> Result<()> {
        use KernelArg::Bytes;
        let dev = MlxDevice::new()?;
        let mut reg = KernelRegistry::new();
        let k = Kernels::new(&dev, &mut reg)?;
        let mut panel = dev.alloc_buffer(8 * 1024 * 4096, BF16, vec![8, 64, 32, 16, 64])?;
        for (i, w) in panel.as_logical_mut_slice::<u16>()?.iter_mut().enumerate() {
            *w =
                half::bf16::from_f32(((i * 43 + i / 101 + 19) % 1013) as f32 / 512. - 1.).to_bits();
        }
        assert!(ExactExperts::prepare(&dev, &mut reg, &panel).is_err());
        let bank = ExactExperts::pack(&dev, &mut reg, &panel)?;
        assert!(bank.select(8).is_err());
        let mut x = dev.alloc_buffer(24 * 4096, BF16, vec![24, 2048])?;
        for (i, w) in x.as_logical_mut_slice::<u16>()?.iter_mut().enumerate() {
            *w = half::bf16::from_f32(((i * 73 + 17) % 1031) as f32 / 512. - 1.).to_bits();
        }
        let tiles = [[0u16, 0, 16, 24], [4, 16, 7, 24], [7, 23, 1, 24]];
        let schedule = bytemuck::cast_slice(&tiles);
        let expected = dev.alloc_buffer(24 * 2048, BF16, vec![24, 1024])?;
        let actual = dev.alloc_buffer(24 * 2048, BF16, vec![24, 1024])?;
        let last = x.slice_view(23 * 4096, 2048).with_shape(vec![1, 2048])?;
        let last_out = dev.alloc_buffer(2048, BF16, vec![1, 1024])?;
        let selected = bank.select(7)?;
        let mut enc = dev.command_encoder()?;
        encode(
            &mut enc,
            &k.panel_rows,
            [
                Buffer(&panel),
                Buffer(&x),
                Bytes(schedule),
                Buffer(&expected),
                Bytes(&[0]),
            ],
            64,
            3,
            32,
        );
        bank.encode_rows(&mut enc, &x, schedule, &actual);
        selected.project(&mut enc, &dev, &last, &last_out)?;
        enc.commit_and_wait()?;
        assert_eq!(
            expected.as_logical_slice::<u16>()?,
            actual.as_logical_slice::<u16>()?
        );
        assert_eq!(
            &expected.as_logical_slice::<u16>()?[23 * 1024..],
            last_out.as_logical_slice::<u16>()?
        );
        let mut ids = dev.alloc_buffer(32, I32, vec![8])?;
        ids.as_logical_mut_slice::<u32>()?
            .copy_from_slice(&[7, 0, 3, 5, 1, 6, 4, 2]);
        let mut silu = dev.alloc_buffer(131072, BF16, vec![65536])?;
        for (i, v) in silu.as_logical_mut_slice::<u16>()?.iter_mut().enumerate() {
            let x = half::bf16::from_bits(i as u16).to_f32();
            *v = half::bf16::from_f32(x / (1. + (-x).exp())).to_bits();
        }
        // Compare the fused activation with independently projected gate/up
        // pairs and a host lookup, including the last expert in the allocation.
        let activated = dev.alloc_buffer(8192, BF16, vec![8, 512])?;
        let mut enc = dev.command_encoder()?;
        bank.encode_split(&mut enc, &last, &ids, &activated, &silu);
        enc.commit_and_wait()?;
        let table = silu.as_logical_slice::<half::bf16>()?;
        for (rank, &id) in ids.as_logical_slice::<u32>()?.iter().enumerate() {
            let selected = bank.select(id as usize)?;
            let mut enc = dev.command_encoder()?;
            selected.project(&mut enc, &dev, &last, &last_out)?;
            enc.commit_and_wait()?;
            let pair = last_out.as_logical_slice::<half::bf16>()?;
            for i in 0..512 {
                let gate = table[pair[i].to_bits() as usize].to_f32();
                let expected = half::bf16::from_f32(gate * pair[512 + i].to_f32());
                assert_eq!(
                    activated.as_logical_slice::<u16>()?[rank * 512 + i],
                    expected.to_bits()
                );
            }
        }
        Ok(())
    }
}
