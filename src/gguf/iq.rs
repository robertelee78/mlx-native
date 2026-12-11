//! Scalar IQ codecs following the reference implementation's F32 operation order.
use super::f16_from_le_bytes;
use crate::quant::iq_tables::{IQ2S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use crate::{GgmlType, MlxError, Result};

const BLOCK_VALUES: usize = 256;

fn validate(data: &[u8], output: &[f32], kind: GgmlType) -> Result<()> {
    let block_bytes = kind.block_bytes() as usize;
    if data.len() % block_bytes != 0 {
        return Err(MlxError::GgufParseError(format!(
            "{kind:?} data length {} not divisible by block size {block_bytes}",
            data.len()
        )));
    }
    // Division avoids overflowing when expanding a valid byte count to F32 values.
    if data.len() / block_bytes > output.len() / BLOCK_VALUES {
        return Err(MlxError::GgufParseError(format!(
            "{kind:?} output buffer too small"
        )));
    }
    Ok(())
}

/// 98-byte blocks: fp16 d, 64 grid indices, 32 packed scale/sign bytes.
pub(super) fn decode_iq3_xxs(data: &[u8], output: &mut [f32]) -> Result<()> {
    let kind = GgmlType::IQ3_XXS;
    validate(data, output, kind)?;
    for (block, out) in data
        .chunks_exact(kind.block_bytes() as usize)
        .zip(output.chunks_exact_mut(BLOCK_VALUES))
    {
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
                for j in 0..4 {
                    y[j] = db * grid1[j] as f32
                        * if signs & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0f32 };
                    y[j + 4] = db * grid2[j] as f32
                        * if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0f32 } else { 1.0f32 };
                }
            }
        }
    }
    Ok(())
}

/// 82-byte blocks: fp16 d, 32 low indices, 32 signs, 8 high indices, 8 scales.
pub(super) fn decode_iq2_s(data: &[u8], output: &mut [f32]) -> Result<()> {
    let kind = GgmlType::IQ2_S;
    validate(data, output, kind)?;
    for (block, out) in data
        .chunks_exact(kind.block_bytes() as usize)
        .zip(output.chunks_exact_mut(BLOCK_VALUES))
    {
        let d = f16_from_le_bytes([block[0], block[1]]);
        let qs = &block[2..34];
        let signs = &block[34..66];
        let qh = &block[66..74];
        let scales = &block[74..82];
        for ib32 in 0..8 {
            let db = [
                d * (0.5f32 + (scales[ib32] & 15) as f32) * 0.25f32,
                d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32,
            ];
            for l in 0..4 {
                let index = qs[4 * ib32 + l] as usize
                    | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[index].to_le_bytes();
                let sign_bits = signs[4 * ib32 + l];
                let y = &mut out[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                for j in 0..8 {
                    y[j] = db[l / 2] * grid[j] as f32
                        * if sign_bits & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0f32 };
                }
            }
        }
    }
    Ok(())
}
