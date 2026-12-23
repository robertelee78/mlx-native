//! Scalar IQ codecs following the reference implementation's F32 operation order.
use super::f16_from_le_bytes;
use crate::quant::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
};
use crate::{GgmlType, MlxError, Result};

fn blocks<'a>(
    data: &'a [u8],
    output: &'a mut [f32],
    kind: GgmlType,
) -> Result<impl Iterator<Item = (&'a [u8], &'a mut [f32])>> {
    let block_bytes = kind.block_bytes() as usize;
    let block_values = kind.block_values() as usize;
    if data.len() % block_bytes != 0 {
        return Err(MlxError::GgufParseError(format!(
            "{kind:?} data length {} not divisible by block size {block_bytes}",
            data.len()
        )));
    }
    // Division avoids overflowing when expanding a valid byte count to F32 values.
    if data.len() / block_bytes > output.len() / block_values {
        return Err(MlxError::GgufParseError(format!(
            "{kind:?} output buffer too small"
        )));
    }
    Ok(data
        .chunks_exact(block_bytes)
        .zip(output.chunks_exact_mut(block_values)))
}

fn write_signed_grid<const N: usize>(out: &mut [f32], db: f32, grid: [u8; N], signs: u8) {
    for j in 0..N {
        out[j] = db * grid[j] as f32 * if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
    }
}

fn iq2_scales(d: f32, packed: u8) -> [f32; 2] {
    [
        d * (0.5 + (packed & 15) as f32) * 0.25,
        d * (0.5 + (packed >> 4) as f32) * 0.25,
    ]
}

/// 98-byte blocks: fp16 d, 64 grid indices, 32 packed scale/sign bytes.
pub(super) fn decode_iq3_xxs(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::IQ3_XXS)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..66];
        let scales_and_signs = &block[66..98];
        for ib32 in 0..8 {
            let word = &scales_and_signs[4 * ib32..4 * ib32 + 4];
            let aux = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            let db = d * (0.5f32 + (aux >> 28) as f32) * 0.5f32;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                let y = &mut out[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                write_signed_grid(&mut y[..4], db, grid1, signs);
                write_signed_grid(&mut y[4..], db, grid2, signs >> 4);
            }
        }
    }
    Ok(())
}

/// 82-byte blocks: fp16 d, 32 low indices, 32 signs, 8 high indices, 8 scales.
pub(super) fn decode_iq2_s(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::IQ2_S)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..34];
        let signs = &block[34..66];
        let qh = &block[66..74];
        let scales = &block[74..82];
        for ib32 in 0..8 {
            let db = iq2_scales(d, scales[ib32]);
            for l in 0..4 {
                let index = qs[4 * ib32 + l] as usize
                    | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[index].to_le_bytes();
                let sign_bits = signs[4 * ib32 + l];
                let y = &mut out[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                write_signed_grid(y, db[l / 2], grid, sign_bits);
            }
        }
    }
    Ok(())
}

/// 110-byte blocks: fp16 d, 64 low indices, 8 high bytes, 32 signs, 4 scales.
pub(super) fn decode_iq3_s(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::IQ3_S)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..66];
        let qh = &block[66..74];
        let signs = &block[74..106];
        let scales = &block[106..110];
        for (ib, group) in out.chunks_exact_mut(32).enumerate() {
            let scale = (scales[ib / 2] >> (4 * (ib % 2))) & 15;
            let db = d * (1 + 2 * scale) as f32;
            for (l, y) in group.chunks_exact_mut(4).enumerate() {
                let index = qs[8 * ib + l] as usize | (((qh[ib] >> l) & 1) as usize) << 8;
                let sign_bits = signs[4 * ib + l / 2] >> (4 * (l % 2));
                write_signed_grid(y, db, IQ3S_GRID[index].to_le_bytes(), sign_bits);
            }
        }
    }
    Ok(())
}

/// 74-byte blocks: fp16 d, 32 little-endian grid/sign words, 8 scales.
pub(super) fn decode_iq2_xs(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::IQ2_XS)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..66];
        let scales = &block[66..74];
        for (ib, group) in out.chunks_exact_mut(32).enumerate() {
            let db = iq2_scales(d, scales[ib]);
            for (l, y) in group.chunks_exact_mut(8).enumerate() {
                let i = 8 * ib + 2 * l;
                let word = u16::from_le_bytes([qs[i], qs[i + 1]]) as usize;
                let grid = IQ2XS_GRID[word & 511].to_le_bytes();
                write_signed_grid(y, db[l / 2], grid, KSIGNS_IQ2XS[word >> 9]);
            }
        }
    }
    Ok(())
}

/// 50-byte blocks: fp16 d, 32 low indices, 8 high-index/scale/delta words.
pub(super) fn decode_iq1_s(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::IQ1_S)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..34];
        let qh = &block[34..50];
        for (ib, group) in out.chunks_exact_mut(32).enumerate() {
            let word = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]) as usize;
            let db = d * (1 + 2 * ((word >> 12) & 7)) as f32;
            let delta = if word & 0x8000 != 0 { -0.125 } else { 0.125 };
            for (l, y) in group.chunks_exact_mut(8).enumerate() {
                let index = qs[4 * ib + l] as usize | (((word >> (3 * l)) & 7) << 8);
                let grid = IQ1S_GRID[index].to_le_bytes();
                for j in 0..8 {
                    y[j] = db * (grid[j] as i8 as f32 + delta);
                }
            }
        }
    }
    Ok(())
}

/// 56-byte blocks: 32 low indices, 16 index-high/delta bytes, 4 scale words.
/// The top nibble of each scale word holds one nibble of the fp16 block scale.
pub(super) fn decode_iq1_m(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::IQ1_M)? {
        let qs = &block[..32];
        let qh = &block[32..48];
        let sc: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes([block[48 + 2 * i], block[49 + 2 * i]]));
        let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16_from_le_bytes(bits.to_le_bytes());
        for (l, y) in out.chunks_exact_mut(8).enumerate() {
            // Two grids share a scale; four share one 32-value group.
            let shift = 6 * ((l / 4) % 2) + 3 * ((l / 2) % 2);
            let db = d * (2 * ((sc[l / 8] >> shift) & 7) + 1) as f32;
            let high = qh[l / 2] >> (4 * (l % 2));
            let index = qs[l] as usize | ((high & 7) as usize) << 8;
            let delta = if high & 8 != 0 { -0.125 } else { 0.125 };
            let grid = IQ1S_GRID[index].to_le_bytes();
            for j in 0..8 {
                y[j] = db * (grid[j] as i8 as f32 + delta);
            }
        }
    }
    Ok(())
}

/// 18-byte blocks: fp16 d and 128 sign bits, set for plus d.
pub(super) fn decode_q1_0(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::Q1_0)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        for (y, &bits) in out.chunks_exact_mut(8).zip(&block[2..]) {
            for (j, value) in y.iter_mut().enumerate() {
                *value = if (bits >> j) & 1 != 0 { d } else { -d };
            }
        }
    }
    Ok(())
}

/// 18-byte blocks: fp16 d and 64 two-bit codes for -1, 0, 1 and 2 times d.
pub(super) fn decode_q2_0(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::Q2_0)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        for (y, &codes) in out.chunks_exact_mut(4).zip(&block[2..]) {
            for (j, value) in y.iter_mut().enumerate() {
                *value = (((codes >> (2 * j)) & 3) as i32 - 1) as f32 * d;
            }
        }
    }
    Ok(())
}

/// 20-byte blocks: fp16 d, fp16 m and 32 four-bit codes, low nibbles first.
pub(super) fn decode_q4_1(data: &[u8], output: &mut [f32]) -> Result<()> {
    for (block, out) in blocks(data, output, GgmlType::Q4_1)? {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let m = f16_from_le_bytes([block[2], block[3]]);
        let (low, high) = out.split_at_mut(16);
        for ((l, h), &codes) in low.iter_mut().zip(high).zip(&block[4..]) {
            *l = (codes & 15) as f32 * d + m;
            *h = (codes >> 4) as f32 * d + m;
        }
    }
    Ok(())
}
