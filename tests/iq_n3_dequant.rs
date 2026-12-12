//! CPU-only contracts against unmodified, pinned scalar-C dequantizers.
//! Regenerate the N3 and N4/N5 fixtures with tests/fixtures/gen_iq_n3_dequant.c.
use half::bf16;
use mlx_native::gguf::{
    test_only_compute_byte_len, test_only_dequantize, test_only_ggml_type_from_u32,
    test_only_raw_tensor_dtype, GgufRowDecoder, GgufRowWorkspace,
};
use mlx_native::{ggml_packed_row_bytes, DType, GgmlType, GgufFile};
use sha2::{Digest, Sha256};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};

const N3: &[u8] = include_bytes!("fixtures/iq_n3_dequant_v1.bin");
const N4_N5: &[u8] = include_bytes!("fixtures/iq_n4_n5_dequant_v1.bin");
const SENTINEL: f32 = 12345.0;
const BF16_SENTINEL: bf16 = bf16::from_bits(0x42f7);

struct Fixture<'a> {
    kind: GgmlType,
    wire: u32,
    block_bytes: usize,
    blocks: &'a [u8],
    expected: &'a [u8],
}
impl Fixture<'_> {
    fn count(&self) -> usize { self.blocks.len() / self.block_bytes }
    fn expected_bits(&self, value: usize) -> u32 { u32_at(self.expected, 4 * value) }
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn sections<const N: usize>(
    bytes: &'static [u8],
    magic: &[u8; 8],
    kinds: [GgmlType; N],
) -> [Fixture<'static>; N] {
    assert_eq!(&bytes[..8], magic);
    let mut offset = 12 + u32_at(bytes, 8) as usize;
    let sections = kinds.map(|kind| {
        let wire = u32_at(bytes, offset);
        let block_bytes = u32_at(bytes, offset + 4) as usize;
        let count = u32_at(bytes, offset + 8) as usize;
        offset += 12;
        let blocks = &bytes[offset..offset + count * block_bytes];
        offset += blocks.len();
        let expected = &bytes[offset..offset + count * 256 * 4];
        offset += expected.len();
        Fixture { kind, wire, block_bytes, blocks, expected }
    });
    assert_eq!(offset, bytes.len());
    sections
}
fn fixtures() -> impl Iterator<Item = Fixture<'static>> {
    sections(N3, b"N3IQD001", [GgmlType::IQ3_XXS, GgmlType::IQ2_S])
        .into_iter()
        .chain(sections(
            N4_N5,
            b"N45IQ001",
            [GgmlType::IQ3_S, GgmlType::IQ2_XS, GgmlType::IQ1_S],
        ))
}
fn assert_f32(got: f32, bits: u32, kind: GgmlType, value: usize) {
    if f32::from_bits(bits).is_nan() {
        // NaN class is portable; compiler-dependent NaN sign/payload is not.
        assert!(got.is_nan(), "{kind:?} value {value}: expected NaN, got {got:?}");
    } else {
        assert_eq!(got.to_bits(), bits, "{kind:?} value {value}");
    }
}
fn assert_bf16(actual: &[bf16], f: &Fixture<'_>, rows: &[u64]) {
    for (out, &row) in actual.chunks_exact(256).zip(rows) {
        for (j, got) in out.iter().enumerate() {
            let bits = f.expected_bits(row as usize * 256 + j);
            if f32::from_bits(bits).is_nan() {
                assert!(got.is_nan(), "{:?} row {row} value {j}", f.kind);
            } else {
                // Independent integer RN-even conversion of the C oracle's F32 bits.
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                assert_eq!(got.to_bits(), (rounded >> 16) as u16,
                    "{:?} row {row} value {j}", f.kind);
            }
        }
    }
}

fn assert_provenance(bytes: &[u8], digest: &str, structured: &str) {
    assert_eq!(hex::encode(Sha256::digest(bytes)), digest);
    let header = std::str::from_utf8(&bytes[12..12 + u32_at(bytes, 8) as usize]).unwrap();
    for line in [
        "reference_revision=3c809f44383bcebc318b8cddd8c6d11aaa861e9b",
        "ggml_common_h_sha256=0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
        "ggml_quants_c_sha256=bcda33625707fdfcb1367cdd2bb1a2f017430162ec9623abc84ad17459698f73",
        structured, "random_blocks=16", "edge_blocks=16", "seed=0x6633a25b",
        "oracle=unmodified_scalar_c_dequantizers",
        "fp_flags=-fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize",
    ] {
        assert!(header.lines().any(|actual| actual == line), "missing provenance: {line}");
    }
}

#[test]
fn fixture_provenance_and_packed_field_coverage_are_frozen() {
    assert_provenance(
        N3,
        "59ceeca0fe21dc0bd68eaa856face5901b7916c2b45dfc0fb7bc49fd0099dd32",
        "structured_blocks=32",
    );
    assert_provenance(
        N4_N5,
        "b293ccee68edaa5d457d01ea9c88a9f9e807ac090fa84bf0348ce3041c640465",
        "structured_blocks=64",
    );
    for f in fixtures() {
        let (structured, grid_count, sign_count) = match f.kind {
            GgmlType::IQ3_XXS => (32, 256, 128),
            GgmlType::IQ2_S => (32, 1024, 256),
            GgmlType::IQ3_S => (64, 512, 256),
            GgmlType::IQ2_XS => (64, 512, 128),
            GgmlType::IQ1_S => (64, 2048, 2),
            _ => unreachable!(),
        };
        assert_eq!(f.count(), structured + 16 + 16);
        let mut indices = vec![false; grid_count];
        let mut signs = vec![false; sign_count];
        let mut scales = [false; 16];
        for block in f.blocks[..structured * f.block_bytes].chunks_exact(f.block_bytes) {
            if f.kind == GgmlType::IQ2_S {
                for ib in 0..8 {
                    let scale = block[74 + ib];
                    scales[(scale & 15) as usize] = true;
                    scales[(scale >> 4) as usize] = true;
                    for l in 0..4 {
                        let index = block[2 + 4 * ib + l] as usize
                            | (((block[66 + ib] as usize) >> (2 * l)) & 3) << 8;
                        indices[index] = true;
                        signs[block[34 + 4 * ib + l] as usize] = true;
                    }
                }
            } else if f.kind == GgmlType::IQ3_S {
                for j in 0..64 {
                    let high = (block[66 + j / 8] >> (j % 8)) & 1;
                    indices[block[2 + j] as usize + 256 * high as usize] = true;
                }
                for &sign in &block[74..106] { signs[sign as usize] = true; }
                for &scale in &block[106..110] {
                    scales[(scale & 15) as usize] = true;
                    scales[(scale >> 4) as usize] = true;
                }
            } else if f.kind == GgmlType::IQ2_XS {
                for pair in block[2..66].chunks_exact(2) {
                    let packed = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                    indices[packed & 511] = true;
                    signs[packed >> 9] = true;
                }
                for &scale in &block[66..74] {
                    scales[(scale & 15) as usize] = true;
                    scales[(scale >> 4) as usize] = true;
                }
            } else if f.kind == GgmlType::IQ1_S {
                for (ib, pair) in block[34..50].chunks_exact(2).enumerate() {
                    let high = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                    // All eight odd scales paired with both delta signs.
                    scales[high >> 12] = true;
                    signs[high >> 15] = true;
                    for l in 0..4 {
                        let index = block[2 + 4 * ib + l] as usize + 256 * ((high >> (3 * l)) & 7);
                        indices[index] = true;
                    }
                }
            } else {
                for &index in &block[2..66] { indices[index as usize] = true; }
                for ib in 0..8 {
                    let packed = u32_at(block, 66 + 4 * ib);
                    scales[(packed >> 28) as usize] = true;
                    for l in 0..4 { signs[((packed >> (7 * l)) & 127) as usize] = true; }
                }
            }
        }
        assert!(indices.into_iter().all(|seen| seen), "{:?} missing grid index", f.kind);
        assert!(signs.into_iter().all(|seen| seen), "{:?} missing sign pattern", f.kind);
        assert!(scales.into_iter().all(|seen| seen), "{:?} missing scale", f.kind);
        let edge_scales: Vec<_> = f.blocks[(structured + 16) * f.block_bytes..]
            .chunks_exact(f.block_bytes).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(edge_scales, [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff,
            0x0400, 0x8400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e35, 0xfe35, 0x7c01, 0xfc01]);
    }
}

#[test]
fn canonical_f32_matches_scalar_c_with_unaligned_input_and_output_tails() {
    for f in fixtures() {
        let mut unaligned = vec![0xa5];
        unaligned.extend_from_slice(f.blocks);
        let mut actual = vec![SENTINEL; f.count() * 256 + 3];
        test_only_dequantize(&unaligned[1..], f.kind, &mut actual).unwrap();
        for (i, &got) in actual[..f.count() * 256].iter().enumerate() {
            assert_f32(got, f.expected_bits(i), f.kind, i);
        }
        assert_eq!(&actual[f.count() * 256..], &[SENTINEL; 3]);
        for (block, bytes) in f.blocks.chunks_exact(f.block_bytes).enumerate() {
            let mut row = [SENTINEL; 256];
            test_only_dequantize(bytes, f.kind, &mut row).unwrap();
            for (j, got) in row.into_iter().enumerate() {
                assert_f32(got, f.expected_bits(block * 256 + j), f.kind, block * 256 + j);
            }
        }
    }
}

#[test]
fn wire_ids_geometry_serde_and_raw_storage_are_canonical() {
    for (wire, kind, name, bytes, expert_bytes) in [
        (18, GgmlType::IQ3_XXS, "iq3_xxs", 98, 1_734_082_560usize),
        (22, GgmlType::IQ2_S, "iq2_s", 82, 1_450_967_040usize),
        (21, GgmlType::IQ3_S, "iq3_s", 110, 1_946_419_200usize),
        (17, GgmlType::IQ2_XS, "iq2_xs", 74, 1_309_409_280usize),
        (19, GgmlType::IQ1_S, "iq1_s", 50, 884_736_000usize),
    ] {
        assert_eq!(test_only_ggml_type_from_u32(wire).unwrap(), kind);
        assert_eq!(kind.block_values(), 256);
        assert_eq!(kind.block_bytes(), bytes);
        assert_eq!(test_only_raw_tensor_dtype(kind), DType::U8);
        assert_eq!(serde_json::to_value(kind).unwrap(), name);
        assert_eq!(serde_json::from_value::<GgmlType>(name.into()).unwrap(), kind);
        assert_eq!(ggml_packed_row_bytes(kind, 512).unwrap(), u64::from(2 * bytes));
        assert_eq!(test_only_compute_byte_len(&[384, 2304, 5120], kind).unwrap(), expert_bytes);
        assert_eq!(test_only_compute_byte_len(&[3, 512], kind).unwrap(), 6 * bytes as usize);
        for shape in [&[][..], &[0, 256], &[1, 255], &[2, 128], &[usize::MAX, 2, 256], &[usize::MAX, 256]] {
            assert!(test_only_compute_byte_len(shape, kind).is_err(), "{kind:?}: {shape:?}");
        }
        assert!(ggml_packed_row_bytes(kind, 255).is_err());
    }
}

#[test]
fn malformed_payloads_and_short_outputs_fail_before_writing() {
    for f in fixtures() {
        let two = &f.blocks[..2 * f.block_bytes];
        for length in [1, f.block_bytes - 1, f.block_bytes + 1, two.len() - 1] {
            let mut out = [SENTINEL; 512];
            assert!(test_only_dequantize(&two[..length], f.kind, &mut out).is_err());
            assert_eq!(out, [SENTINEL; 512]);
        }
        for length in [0, 255, 256, 511] {
            let mut out = [SENTINEL; 512];
            assert!(test_only_dequantize(two, f.kind, &mut out[..length]).is_err());
            assert_eq!(out, [SENTINEL; 512]);
        }
        let mut empty_tail = [SENTINEL; 3];
        test_only_dequantize(&[], f.kind, &mut empty_tail).unwrap();
        assert_eq!(empty_tail, [SENTINEL; 3]);
    }
}

#[test]
fn selected_rows_decode_only_bounded_windows_in_requested_order() {
    let base = (1u64 << 40) + 3;
    let mut workspace = GgufRowWorkspace::default();
    for f in fixtures() {
        let table = GgufRowDecoder::new(f.kind, f.count() as u64, base, f.blocks.len() as u64).unwrap();
        assert_eq!(table.row_bytes(), f.block_bytes);
        let window = &f.blocks[7 * f.block_bytes..12 * f.block_bytes];
        let selection = [11, 7, 11, 9];
        let mut actual = vec![BF16_SENTINEL; selection.len() * 256 + 17];
        table.decode_bytes_bf16(window, base + 7 * f.block_bytes as u64,
            &selection, &mut actual, &mut workspace).unwrap();
        assert_bf16(&actual, &f, &selection);
        assert_eq!(&actual[selection.len() * 256..], &[BF16_SENTINEL; 17]);
        let last = f.count() as u64 - 1;
        let edges = [last - 14, last - 15, last - 3, last];
        table.decode_bytes_bf16(f.blocks, base, &edges, &mut actual, &mut workspace).unwrap();
        assert_bf16(&actual, &f, &edges);
        let mut empty = [BF16_SENTINEL; 1];
        table.decode_bytes_bf16(&[], base, &[], &mut empty, &mut workspace).unwrap();
        assert_eq!(empty, [BF16_SENTINEL; 1]);
    }
}

#[test]
fn selected_rows_reject_partial_ranges_and_short_output_before_writing_or_io() {
    let base = 4099u64;
    for f in fixtures() {
        let bytes = f.block_bytes as u64;
        let table = GgufRowDecoder::new(f.kind, f.count() as u64, base, f.blocks.len() as u64).unwrap();
        let mut workspace = GgufRowWorkspace::default();
        let outside = [0, f.count() as u64];
        for (window, offset, rows, length) in [
            (&f.blocks[..2 * f.block_bytes - 1], base, &[0, 1][..], 512),
            (&f.blocks[1..2 * f.block_bytes], base + 1, &[1, 0][..], 512),
            (f.blocks, base, &outside[..], 512),
            (f.blocks, base, &[1, 0][..], 511),
        ] {
            let mut out = [BF16_SENTINEL; 512];
            assert!(table.decode_bytes_bf16(window, offset, rows, &mut out[..length], &mut workspace).is_err());
            assert_eq!(out, [BF16_SENTINEL; 512]);
        }
        let mut out = [BF16_SENTINEL; 512];
        let mut reads = 0;
        assert!(table.read_at_bf16(base..base + 2 * bytes - 1,
            |_, _| { reads += 1; Ok(()) }, &[0, 1], &mut out, &mut workspace).is_err());
        assert_eq!(reads, 0);
        assert_eq!(out, [BF16_SENTINEL; 512]);
        for (rows, offset, extent) in [(0, base, 0), (2, base, 2 * bytes - 1),
            (2, u64::MAX - bytes, 2 * bytes), (u64::MAX, 0, u64::MAX)] {
            assert!(GgufRowDecoder::new(f.kind, rows, offset, extent).is_err());
        }
    }
}

#[test]
fn read_at_selection_never_expands_the_bank_and_preserves_failed_row_output() {
    let base = 1u64 << 40;
    for f in fixtures() {
        let table = GgufRowDecoder::new(f.kind, f.count() as u64, base, f.blocks.len() as u64).unwrap();
        let selected = [f.count() as u64 - 1, 4, f.count() as u64 - 16, 4];
        let mut reads = Vec::new();
        let mut out = [BF16_SENTINEL; 4 * 256];
        let mut workspace = GgufRowWorkspace::default();
        table.read_at_bf16(base..base + f.blocks.len() as u64,
            |offset, dst| {
                reads.push((offset, dst.len()));
                let start = (offset - base) as usize;
                dst.copy_from_slice(&f.blocks[start..start + dst.len()]);
                Ok(())
            }, &selected, &mut out, &mut workspace).unwrap();
        assert_bf16(&out, &f, &selected);
        assert_eq!(reads, selected.map(|row| (base + row * f.block_bytes as u64, f.block_bytes)));
        out.fill(BF16_SENTINEL);
        let mut calls = 0;
        assert!(table.read_at_bf16(base..base + f.blocks.len() as u64,
            |offset, dst| {
                calls += 1;
                if calls == 2 { return Err(io::ErrorKind::UnexpectedEof.into()); }
                let start = (offset - base) as usize;
                dst.copy_from_slice(&f.blocks[start..start + dst.len()]);
                Ok(())
            }, &selected, &mut out, &mut workspace).is_err());
        assert_eq!(calls, 2);
        assert_bf16(&out[..256], &f, &selected[..1]);
        assert!(out[256..].iter().all(|v| *v == BF16_SENTINEL));
    }
}

fn gguf_with_payload(f: &Fixture<'_>) -> GgufFile {
    fn string(bytes: &mut Vec<u8>, text: &str) {
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend(text.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes()); // one tensor, no metadata
    bytes.extend(0u64.to_le_bytes());
    string(&mut bytes, "weight");
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(256u64.to_le_bytes());
    bytes.extend((f.count() as u64).to_le_bytes());
    bytes.extend(f.wire.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    while bytes.len() % 32 != 0 { bytes.push(0); }
    bytes.extend(f.blocks);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!("native-iq-n3-{}-{}.gguf",
        std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let mut file = OpenOptions::new().create_new(true).read(true).write(true).open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    file.write_all(&bytes).unwrap();
    GgufFile::from_file(file).unwrap()
}

#[test]
fn public_gguf_reader_keeps_wire_identity_and_decodes_the_canonical_payload() {
    for f in fixtures() {
        let gguf = gguf_with_payload(&f);
        let info = gguf.tensor_info("weight").unwrap();
        assert_eq!(info.ggml_type, f.kind);
        assert_eq!(info.shape, [f.count(), 256]);
        assert_eq!(info.byte_len, f.blocks.len());
        assert_eq!(gguf.tensor_storage_info("weight").unwrap().unwrap().wire_type_id, f.wire);
        let actual = gguf.read_tensor_f32_host("weight").unwrap();
        assert_eq!(actual.len(), f.count() * 256);
        for (i, got) in actual.into_iter().enumerate() {
            assert_f32(got, f.expected_bits(i), f.kind, i);
        }
    }
}
