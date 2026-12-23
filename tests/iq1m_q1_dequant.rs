//! IQ1_M, Q1_0 and Q2_0 decode exactly like the unmodified reference C code.
//! Regenerate the fixture with tests/fixtures/gen_iq1m_q1_dequant.c.
use half::bf16;
use mlx_native::gguf::{
    test_only_dequantize, test_only_ggml_type_from_u32, GgufRowDecoder, GgufRowWorkspace,
};
use mlx_native::GgmlType;

const FIXTURE: &[u8] = include_bytes!("fixtures/iq1m_q1_dequant_v1.bin");

fn u32_at(offset: usize) -> u32 {
    u32::from_le_bytes(FIXTURE[offset..offset + 4].try_into().unwrap())
}

#[test]
fn iq1_m_q1_0_and_q2_0_match_the_reference_bit_for_bit() {
    let mut offset = 0;
    for kind in [GgmlType::IQ1_M, GgmlType::Q1_0, GgmlType::Q2_0] {
        assert_eq!(test_only_ggml_type_from_u32(u32_at(offset)).unwrap(), kind);
        assert_eq!(kind.block_bytes(), u32_at(offset + 4));
        assert_eq!(kind.block_values(), u32_at(offset + 8));
        let values = kind.block_values() as usize;
        let count = u32_at(offset + 12) as usize;
        offset += 16;
        let blocks = &FIXTURE[offset..offset + count * kind.block_bytes() as usize];
        offset += blocks.len();
        let expected: Vec<f32> =
            (0..count * values).map(|i| f32::from_bits(u32_at(offset + 4 * i))).collect();
        offset += 4 * expected.len();

        let mut actual = vec![0.0; expected.len()];
        test_only_dequantize(blocks, kind, &mut actual).unwrap();
        for (i, (got, want)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "{kind:?} value {i}");
        }

        // Single rows out of a larger table, as the Engram reader asks for them.
        let count = (expected.len() / 256) as u64;
        let table = GgufRowDecoder::new(kind, count, 0, blocks.len() as u64).unwrap();
        let rows = [count - 1, 3, count / 2, 3];
        let mut out = vec![bf16::ZERO; rows.len() * 256];
        table
            .decode_bytes_bf16(blocks, 0, &rows, &mut out, &mut GgufRowWorkspace::default())
            .unwrap();
        for (row, got) in rows.iter().zip(out.chunks_exact(256)) {
            let start = *row as usize * 256;
            for (got, want) in got.iter().zip(&expected[start..start + 256]) {
                let want = bf16::from_f32(*want);
                assert!(*got == want || (got.is_nan() && want.is_nan()), "{kind:?} row {row}");
            }
        }
    }
    assert_eq!(offset, FIXTURE.len());
}
