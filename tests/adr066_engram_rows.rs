//! CPU-only row contracts: no Metal device, model, or reference runtime.
use half::bf16;
use mlx_native::gguf::{test_only_dequantize, GgufRowDecoder, GgufRowWorkspace};
use mlx_native::{GgmlType, MlxError};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    LazyLock,
};

const KINDS: [GgmlType; 7] = [
    GgmlType::MXFP8,
    GgmlType::F8_E4M3,
    GgmlType::Q8_0,
    GgmlType::Q6_K,
    GgmlType::Q5_K,
    GgmlType::IQ4_NL,
    GgmlType::BF16,
];
const SENTINEL: bf16 = bf16::from_bits(0x42f7);

#[derive(Default)]
struct Fixture {
    bytes: Vec<u8>,
    bf16: Vec<u16>,
    f32: Vec<u32>,
}
fn hex_values(text: &str, width: usize) -> Vec<u32> {
    assert_eq!(text.len() % width, 0);
    text.as_bytes()
        .chunks_exact(width)
        .map(|word| u32::from_str_radix(std::str::from_utf8(word).unwrap(), 16).unwrap())
        .collect()
}
fn fixtures() -> &'static HashMap<GgmlType, Fixture> {
    static FIXTURES: LazyLock<HashMap<GgmlType, Fixture>> = LazyLock::new(|| {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/adr066_engram_rows.txt");
        let text = std::fs::read_to_string(path).expect(
            "generate the frozen CPU oracle fixture with tests/support/engram_rows_reference.c before running this target"
        );
        let mut fixtures = HashMap::<GgmlType, Fixture>::new();
        for line in text.lines() {
            let mut fields = line.split_whitespace();
            // C fixture labels are format names, not the legacy Serde spellings.
            let kind = match fields.next().unwrap() {
                "mxfp8" => GgmlType::MXFP8,
                "f8_e4m3" => GgmlType::F8_E4M3,
                "q8_0" => GgmlType::Q8_0,
                "q6_k" => GgmlType::Q6_K,
                "q5_k" => GgmlType::Q5_K,
                "iq4_nl" => GgmlType::IQ4_NL,
                "bf16" => GgmlType::BF16,
                label => panic!("unknown C fixture format {label}"),
            };
            let fixture = fixtures.entry(kind).or_default();
            fixture.bytes.extend(
                hex_values(fields.next().unwrap(), 2)
                    .into_iter()
                    .map(|v| v as u8),
            );
            let expected_bf16 = hex_values(fields.next().unwrap(), 4);
            let expected_f32 = hex_values(fields.next().unwrap(), 8);
            assert_eq!(expected_bf16.len(), 256);
            assert_eq!(expected_f32.len(), 256);
            fixture
                .bf16
                .extend(expected_bf16.into_iter().map(|v| v as u16));
            fixture.f32.extend(expected_f32);
            assert!(fields.next().is_none());
        }
        for kind in KINDS {
            assert!(fixtures.contains_key(&kind), "missing {kind:?}");
        }
        fixtures
    });
    &FIXTURES
}
fn decoder(kind: GgmlType, fixture: &Fixture, offset: u64) -> GgufRowDecoder {
    GgufRowDecoder::new(
        kind,
        (fixture.bf16.len() / 256) as u64,
        offset,
        fixture.bytes.len() as u64,
    )
    .unwrap()
}
fn assert_values(kind: GgmlType, actual: &[bf16], expected: &[u16]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &bits)) in actual.iter().zip(expected).enumerate() {
        if kind != GgmlType::BF16 && bf16::from_bits(bits).is_nan() {
            assert!(actual.is_nan(), "{kind:?} value {i}: expected NaN");
        } else {
            assert_eq!(actual.to_bits(), bits, "{kind:?} value {i}");
        }
    }
}
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn all_formats_match_pinned_c_rows_for_random_noncontiguous_duplicate_selections() {
    let mut workspace = GgufRowWorkspace::default();
    for kind in KINDS {
        let fixture = &fixtures()[&kind];
        let offset = (1u64 << 40) + 37;
        let table = decoder(kind, fixture, offset);
        let mut rows: Vec<u64> = (0..table.row_count()).collect();
        let mut seed = 0x0661017;
        for i in (1..rows.len()).rev() {
            let j = (next(&mut seed) % (i as u64 + 1)) as usize;
            rows.swap(i, j);
        }
        rows.extend_from_slice(&[
            table.row_count() - 1,
            0,
            table.row_count() / 2,
            0,
            table.row_count() - 1,
        ]);
        for _ in 0..64 {
            rows.push(next(&mut seed) % table.row_count());
        }
        let expected: Vec<u16> = rows
            .iter()
            .flat_map(|&row| {
                fixture.bf16[row as usize * 256..(row as usize + 1) * 256]
                    .iter()
                    .copied()
            })
            .collect();
        let mut actual = vec![SENTINEL; expected.len() + 3];
        table
            .decode_bytes_bf16(&fixture.bytes, offset, &rows, &mut actual, &mut workspace)
            .unwrap();
        assert_values(kind, &actual[..expected.len()], &expected);
        assert_eq!(&actual[expected.len()..], &[SENTINEL; 3]);

        actual.fill(SENTINEL);
        let mut reads = Vec::new();
        table
            .read_at_bf16(
                offset..offset + fixture.bytes.len() as u64,
                |at, out| {
                    reads.push((at, out.len()));
                    let start = (at - offset) as usize;
                    out.copy_from_slice(&fixture.bytes[start..start + out.len()]);
                    Ok(())
                },
                &rows,
                &mut actual,
                &mut workspace,
            )
            .unwrap();
        assert_values(kind, &actual[..expected.len()], &expected);
        assert_eq!(&actual[expected.len()..], &[SENTINEL; 3]);
        let expected_reads: Vec<_> = rows
            .iter()
            .map(|&row| (table.row_range(row).unwrap().start, table.row_bytes()))
            .collect();
        assert_eq!(
            reads, expected_reads,
            "must read exactly the selected row ranges, not the table"
        );
    }
}

#[test]
fn existing_f32_decoders_keep_canonical_arithmetic_and_written_extent() {
    for kind in KINDS {
        let fixture = &fixtures()[&kind];
        let mut actual = vec![12345.0; fixture.f32.len() + 2];
        test_only_dequantize(&fixture.bytes, kind, &mut actual).unwrap();
        for (i, (&actual, &bits)) in actual.iter().zip(&fixture.f32).enumerate() {
            if f32::from_bits(bits).is_nan() {
                assert!(actual.is_nan(), "{kind:?} F32 value {i}");
            } else {
                assert_eq!(actual.to_bits(), bits, "{kind:?} F32 value {i}");
            }
        }
        assert_eq!(&actual[fixture.f32.len()..], &[12345.0; 2]);
    }
}

fn round_bf16(bits: u32) -> u16 {
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        (bits >> 16) as u16 | 0x40
    } else {
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
}

#[test]
fn n1_frozen_fp8_blocks_keep_their_nan_and_scale_contracts() {
    let mut workspace = GgufRowWorkspace::default();
    for line in include_str!("fixtures/adr066_storage.txt").lines() {
        let mut fields = line.split_whitespace();
        let kind = match fields.next().unwrap() {
            "mxfp8" => GgmlType::MXFP8,
            "f8_e4m3" => GgmlType::F8_E4M3,
            _ => continue,
        };
        let bytes: Vec<u8> = hex_values(fields.next().unwrap(), 2)
            .into_iter()
            .map(|v| v as u8)
            .collect();
        let expected: Vec<u16> = hex_values(fields.next().unwrap(), 8)
            .into_iter()
            .map(round_bf16)
            .collect();
        let repeat = 256 / expected.len();
        let bytes = bytes.repeat(repeat);
        let expected = expected.repeat(repeat);
        let table = GgufRowDecoder::new(kind, 1, 0, bytes.len() as u64).unwrap();
        let mut actual = [SENTINEL; 256];
        table
            .decode_bytes_bf16(&bytes, 0, &[0], &mut actual, &mut workspace)
            .unwrap();
        assert_values(kind, &actual, &expected);
    }
}

#[test]
fn bf16_ties_subnormals_and_signed_zero_follow_rn_even_without_flushing() {
    let mut workspace = GgufRowWorkspace::default();
    let mut q8 = [0u8; 272];
    for (block, scale) in q8
        .chunks_exact_mut(34)
        .zip([0x3c04u16, 0x3c0c, 0xbc04, 0xbc0c, 0, 0x8000, 1, 0x8001])
    {
        block[..2].copy_from_slice(&scale.to_le_bytes());
        block[2] = 1;
        block[3] = 255; // -1
    }
    let table = GgufRowDecoder::new(GgmlType::Q8_0, 1, 0, 272).unwrap();
    let mut actual = [SENTINEL; 256];
    table
        .decode_bytes_bf16(&q8, 0, &[0], &mut actual, &mut workspace)
        .unwrap();
    for (block, expected) in [
        [0x3f80, 0xbf80],
        [0x3f82, 0xbf82],
        [0xbf80, 0x3f80],
        [0xbf82, 0x3f82],
        [0, 0x8000],
        [0x8000, 0],
        [0x3380, 0xb380],
        [0xb380, 0x3380],
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            [
                actual[32 * block].to_bits(),
                actual[32 * block + 1].to_bits()
            ],
            expected
        );
    }
    let mut mxfp8 = [0u8; 264];
    // E8M0=0 scales by 2^-127. Codes 4 and 12 are even-rounding ties at
    // zero/min-subnormal and first/second BF16 subnormal respectively.
    for block in mxfp8.chunks_exact_mut(33) {
        block[1..9].copy_from_slice(&[4, 5, 8, 12, 0x84, 0x85, 0x88, 0x8c]);
    }
    let table = GgufRowDecoder::new(GgmlType::MXFP8, 1, 0, 264).unwrap();
    table
        .decode_bytes_bf16(&mxfp8, 0, &[0], &mut actual, &mut workspace)
        .unwrap();
    assert_eq!(
        actual[..8].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0, 1, 1, 2, 0x8000, 0x8001, 0x8001, 0x8002]
    );
}

#[test]
fn bounded_byte_windows_need_only_selected_rows_even_above_pointer_sized_table_indices() {
    let base = 1u64 << 40;
    let table = GgufRowDecoder::new(GgmlType::BF16, 4, base, 2048).unwrap();
    let bytes: Vec<u8> = [0x7f81u16, 0x8000]
        .into_iter()
        .flat_map(|bits| bits.to_le_bytes().repeat(256))
        .collect();
    let mut actual = [SENTINEL; 768];
    table
        .decode_bytes_bf16(
            &bytes,
            base + 1024,
            &[3, 2, 3],
            &mut actual,
            &mut GgufRowWorkspace::default(),
        )
        .unwrap();
    for (row, expected) in actual.chunks_exact(256).zip([0x8000, 0x7f81, 0x8000]) {
        assert!(row.iter().all(|v| v.to_bits() == expected));
    }
}

fn assert_parse_error<T: std::fmt::Debug>(result: mlx_native::Result<T>, message: &str) {
    match result.unwrap_err() {
        MlxError::GgufParseError(actual) => assert!(actual.contains(message), "{actual}"),
        other => panic!("expected malformed range/extent, got {other:?}"),
    }
}

#[test]
fn unsupported_types_malformed_extents_and_u64_overflows_are_precise() {
    for kind in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::MXFP4,
        GgmlType::IQ2_XXS,
        GgmlType::I32,
    ] {
        assert!(matches!(
            GgufRowDecoder::new(kind, 1, 0, 512),
            Err(MlxError::UnsupportedDtype(_))
        ));
    }
    assert_parse_error(GgufRowDecoder::new(GgmlType::BF16, 0, 0, 0), "non-zero");
    assert_parse_error(
        GgufRowDecoder::new(GgmlType::Q8_0, 2, 0, 543),
        "2 complete 272-byte rows",
    );
    assert_parse_error(
        GgufRowDecoder::new(GgmlType::BF16, u64::MAX / 512 + 1, 0, 0),
        "byte length overflows u64",
    );
    assert_parse_error(
        GgufRowDecoder::new(GgmlType::BF16, 1, u64::MAX - 511, 512),
        "table end overflows u64",
    );
    let table = GgufRowDecoder::new(GgmlType::BF16, 1, u64::MAX - 512, 512).unwrap();
    assert_eq!(table.row_range(0).unwrap(), u64::MAX - 512..u64::MAX);
}

#[test]
fn invalid_batches_fail_before_io_or_any_output_write_and_empty_batches_do_no_work() {
    let table = GgufRowDecoder::new(GgmlType::BF16, 4, 64, 2048).unwrap();
    let mut output = [SENTINEL; 512];
    let mut workspace = GgufRowWorkspace::default();
    for (source, rows, output_len, message) in [
        (64..2112, vec![0, 4], 512, "row 4"),
        (64..2112, vec![0, u64::MAX], 512, "row 18446744073709551615"),
        (
            64..2111,
            vec![0, 3],
            512,
            "selection 1 row 3 range 1600..2112",
        ),
        (65..2112, vec![0], 512, "selection 0 row 0 range 64..576"),
        (2112..64, vec![], 512, "reversed"),
        (64..2112, vec![0, 1], 511, "require 512"),
    ] {
        let result = table.read_at_bf16(
            source,
            |_, _| panic!("invalid batch performed I/O"),
            &rows,
            &mut output[..output_len],
            &mut workspace,
        );
        assert!(result.unwrap_err().to_string().contains(message));
        assert_eq!(output, [SENTINEL; 512]);
    }
    assert_parse_error(
        table.decode_bytes_bf16(&[0; 512], u64::MAX - 255, &[0], &mut output, &mut workspace),
        "byte-window end overflows u64",
    );
    assert_parse_error(
        table.decode_bytes_bf16(&[0; 511], 64, &[0], &mut output, &mut workspace),
        "outside source range",
    );
    assert_eq!(output, [SENTINEL; 512]);
    table
        .read_at_bf16(
            0..0,
            |_, _| panic!("empty batch performed I/O"),
            &[],
            &mut output,
            &mut workspace,
        )
        .unwrap();
    table
        .decode_bytes_bf16(&[], 0, &[], &mut output, &mut workspace)
        .unwrap();
    assert_eq!(output, [SENTINEL; 512]);
}

struct SparseFixture {
    file: File,
    path: PathBuf,
}
impl SparseFixture {
    fn new() -> Self {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "mlx-engram-rows-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        Self { file, path }
    }
}
impl Drop for SparseFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[test]
fn sparse_file_really_reads_row_indices_above_u32_and_does_not_move_the_shared_cursor() {
    let row = (1u64 << 32) + 3;
    let offset = 64;
    let table = GgufRowDecoder::new(GgmlType::BF16, row + 1, offset, (row + 1) * 512).unwrap();
    let mut fixture = SparseFixture::new();
    for (index, bits) in [(0, 0x3f80u16), (row, 0x8001)] {
        fixture
            .file
            .seek(SeekFrom::Start(table.row_range(index).unwrap().start))
            .unwrap();
        fixture
            .file
            .write_all(&bits.to_le_bytes().repeat(256))
            .unwrap();
    }
    fixture.file.seek(SeekFrom::Start(19)).unwrap();
    let mut actual = [SENTINEL; 768];
    let mut reads = Vec::new();
    table
        .read_at_bf16(
            0..fixture.file.metadata().unwrap().len(),
            |at, bytes| {
                reads.push((at, bytes.len()));
                fixture.file.read_exact_at(bytes, at)
            },
            &[row, 0, row],
            &mut actual,
            &mut GgufRowWorkspace::default(),
        )
        .unwrap();
    assert_eq!(fixture.file.stream_position().unwrap(), 19);
    assert_eq!(
        reads,
        vec![
            (offset + row * 512, 512),
            (offset, 512),
            (offset + row * 512, 512)
        ]
    );
    for (actual, bits) in actual.chunks_exact(256).zip([0x8001, 0x3f80, 0x8001]) {
        assert!(actual.iter().all(|value| value.to_bits() == bits));
    }
}

#[test]
fn read_errors_identify_the_row_and_preserve_the_failing_output_row() {
    let table = GgufRowDecoder::new(GgmlType::BF16, 2, 0, 1024).unwrap();
    let mut actual = [SENTINEL; 512];
    let error = table
        .read_at_bf16(
            0..1024,
            |at, bytes| {
                if at == 512 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated source",
                    ));
                }
                for value in bytes.chunks_exact_mut(2) {
                    value.copy_from_slice(&0x3f80u16.to_le_bytes());
                }
                Ok(())
            },
            &[0, 1],
            &mut actual,
            &mut GgufRowWorkspace::default(),
        )
        .unwrap_err();
    match error {
        MlxError::IoError(message) => {
            assert!(message.contains("row 1 read at 512..1024: truncated source"))
        }
        other => panic!("expected I/O error, got {other:?}"),
    }
    assert!(actual[..256].iter().all(|v| v.to_bits() == 0x3f80));
    assert_eq!(&actual[256..], &[SENTINEL; 256]);
}

#[test]
fn deepseek_e4m3_times_e8m0_lookup_matches_all_codes_and_scales() {
    // The pinned source lookup gathers FP8 values and scales, multiplies in
    // F32, then casts to BF16. Binary64 expresses each finite dyadic product
    // exactly, independently of either native or C block decoder; its one
    // F32 rounding reproduces that multiplication, including overflow/ties.
    let table = GgufRowDecoder::new(GgmlType::MXFP8, 1, 0, 264).unwrap();
    let mut workspace = GgufRowWorkspace::default();
    let mut encoded = [0u8; 264];
    let mut actual = [SENTINEL; 256];
    for scale in 0..=255u8 {
        for (block, bytes) in encoded.chunks_exact_mut(33).enumerate() {
            bytes[0] = scale;
            for (j, code) in bytes[1..].iter_mut().enumerate() {
                *code = (block * 32 + j) as u8;
            }
        }
        table
            .decode_bytes_bf16(&encoded, 0, &[0], &mut actual, &mut workspace)
            .unwrap();
        let multiplier = 2.0f64.powi(i32::from(scale) - 127);
        for (code, &actual) in actual.iter().enumerate() {
            if scale == 255 || code & 127 == 127 {
                assert!(actual.is_nan(), "scale {scale}, code {code}");
                continue;
            }
            let exponent = ((code & 127) >> 3) as i32;
            let mantissa = code & 7;
            let magnitude = if exponent == 0 {
                mantissa as f64 * 2.0f64.powi(-9)
            } else {
                (8 + mantissa) as f64 * 2.0f64.powi(exponent - 10)
            };
            let value = if code & 128 != 0 {
                -magnitude
            } else {
                magnitude
            };
            let product = (value * multiplier) as f32;
            assert_eq!(
                actual.to_bits(),
                round_bf16(product.to_bits()),
                "scale {scale}, code {code}"
            );
        }
    }
}
