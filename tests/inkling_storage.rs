//! Exact checks of the two expert storage contracts.
use mlx_native::gguf::inkling::{ExpertCodec, ENCODING, ENCODING_KEY};
use mlx_native::gguf::GgufHeaderLimits;
use mlx_native::{GgmlType, GgufFile, Result};
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering};

fn e4(byte: u8) -> f32 {
    let exponent = i32::from((byte >> 3) & 15);
    let fraction = f32::from(byte & 7) / 8.;
    let sign = if byte < 128 { 1. } else { -1. };
    sign * if exponent == 0 {
        fraction / 64.
    } else {
        (1. + fraction) * 2.0f32.powi(exponent - 7)
    }
}

#[test]
fn every_lane_and_scale_preserve_signed_values() {
    let nv = ExpertCodec::nvfp4(13., 71.).unwrap();
    let codes = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe].repeat(4);
    let expected = [
        0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    let mut wire = [0; 36];
    let mut out = [0.; 64];
    for scale in 0..=255 {
        let scales = [scale, 0, 1, 126];
        let result = nv.pack_row(&codes, &scales, &mut wire);
        if scale >= 127 {
            assert!(result.is_err());
            wire[0] = scale;
            assert!(nv.decode_row(&wire, &mut out).is_err());
            continue;
        }
        result.unwrap();
        assert_eq!(&wire[..4], &scales);
        assert_eq!(
            &wire[4..],
            &[0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7].repeat(4)
        );
        nv.decode_row(&wire, &mut out).unwrap();
        for (i, value) in out.iter().enumerate() {
            let oracle = expected[i % 16] * e4(scales[i / 16]) * (13.0f32 / 71.);
            assert_eq!(value.to_bits(), oracle.to_bits());
        }
    }
    let mx = ExpertCodec::MXFP8;
    for code in 0..=255 {
        let result = mx.pack_row(&[code; 32], &[127], &mut wire[..33]);
        if code & 127 == 127 {
            assert!(result.is_err());
            continue;
        }
        result.unwrap();
        mx.decode_row(&wire[..33], &mut out[..32]).unwrap();
        assert_eq!(out[0].to_bits(), e4(code).to_bits());
    }
    mx.pack_row(&[0x38; 32], &[0], &mut wire[..33]).unwrap();
    mx.decode_row(&wire[..33], &mut out[..32]).unwrap();
    assert_eq!(out[0].to_bits(), 0x0040_0000);
    assert!(mx.pack_row(&[0; 32], &[255], &mut wire[..33]).is_err());
    assert!(mx.pack_row(&[126; 32], &[254], &mut wire[..33]).is_err());
}

#[test]
fn invalid_source_extents_and_multipliers_refuse() {
    for (a, d) in [
        (-1., 1.),
        (1., -1.),
        (1., 0.),
        (f32::INFINITY, 1.),
        (1., f32::NAN),
        (f32::MAX, 0.5),
    ] {
        assert!(ExpertCodec::nvfp4(a, d).is_err());
    }
    let nv = ExpertCodec::nvfp4(f32::MAX, 1.).unwrap();
    assert!(nv.pack_row(&[0x77; 32], &[126; 4], &mut [0; 36]).is_err());
    for (codes, scales, bytes) in [
        (0, 0, 0),
        (31, 4, 36),
        (32, 3, 36),
        (32, 4, 37),
        (16, 2, 18),
    ] {
        assert!(nv
            .pack_row(&vec![0; codes], &vec![0; scales], &mut vec![0; bytes])
            .is_err());
    }
    assert!(nv.decode_row(&[0; 35], &mut [0.; 64]).is_err());
    assert!(nv.decode_row(&[0; 36], &mut [0.; 63]).is_err());
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

const WEIGHT: &str = "blk.0.ffn_gate_up_exps.weight";
type Entry = (&'static str, u32, Vec<u64>, Vec<u8>);
fn fixture() -> Vec<Entry> {
    let mut block = vec![56; 4];
    block.extend([0x82; 32]);
    vec![
        (WEIGHT, 40, vec![64, 2, 2], block.repeat(4)),
        (
            "blk.0.ffn_gate_up_exps.amax",
            0,
            vec![2],
            [3.0f32, 1.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
        (
            "blk.0.ffn_gate_up_exps.outer_scale_denominator",
            0,
            vec![1],
            7.0f32.to_le_bytes().to_vec(),
        ),
        (
            "blk.0.ffn_gate_up_exps.scale",
            0,
            vec![2],
            [3.0f32 / 7., 1. / 7.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
    ]
}

fn open(entries: &[Entry], extra: &[(&str, &str)], bounded: bool) -> Result<GgufFile> {
    static ID: AtomicU32 = AtomicU32::new(0);
    let path = std::env::temp_dir().join(format!(
        "inkling-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut fd = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let mut data = b"GGUF\x03\0\0\0".to_vec();
    data.extend((entries.len() as u64).to_le_bytes());
    data.extend((1 + extra.len() as u64).to_le_bytes());
    for &(key, value) in [("general.architecture", "inkling2_loop")]
        .iter()
        .chain(extra)
    {
        string(&mut data, key);
        data.extend(8u32.to_le_bytes());
        string(&mut data, value);
    }
    let mut payload = vec![];
    for (name, kind, shape, bytes) in entries {
        string(&mut data, name);
        data.extend((shape.len() as u32).to_le_bytes());
        for dim in shape {
            data.extend(dim.to_le_bytes());
        }
        data.extend(kind.to_le_bytes());
        payload.resize(payload.len().next_multiple_of(32), 0);
        data.extend((payload.len() as u64).to_le_bytes());
        payload.extend(bytes);
    }
    data.resize(data.len().next_multiple_of(32), 0);
    fd.write_all(&data).unwrap();
    fd.write_all(&payload).unwrap();
    if bounded {
        GgufFile::from_file_with_limits(
            fd,
            GgufHeaderLimits {
                max_read_bytes: 4096,
                max_declared_allocation_bytes: 32768,
                max_metadata_entries: 8,
                max_tensors: 8,
                max_string_bytes: 128,
                max_total_array_elements: 8,
                max_nesting_depth: 2,
            },
        )
    } else {
        GgufFile::from_file(fd)
    }
}

#[test]
fn zero_dimensions_fail_during_admission_before_any_consumer() {
    for bounded in [false, true] {
        for axis in 0..3 {
            for mut entries in [fixture(), vec![(WEIGHT, 43, vec![32, 2, 2], vec![])]] {
                entries[0].2[axis] = 0;
                entries[0].3.clear();
                let error = open(&entries, &[(ENCODING_KEY, ENCODING)], bounded)
                    .err()
                    .expect("zero dimension admitted");
                assert!(
                    error.to_string().contains("dimensions must be non-zero"),
                    "{error}"
                );
            }
        }
    }
}

#[test]
fn random_rows_match_chunked_host_and_device_expansion() {
    let device = mlx_native::MlxDevice::new().unwrap();
    for bounded in [false, true] {
        for mut entries in [
            fixture(),
            vec![(WEIGHT, 43, vec![32, 2, 2], vec![127; 132])],
        ] {
            let width = entries[0].2[0] as usize;
            let block = entries[0].3.len() / 4;
            let rows = 8001;
            entries[0].2[1] = rows as u64;
            let mut payload = entries[0].3[..block].repeat(2 * rows);
            payload[(rows - 1) * block] = 1;
            payload[(2 * rows - 1) * block] = 2;
            if width == 32 {
                for bytes in payload.chunks_exact_mut(block) {
                    bytes[1..].fill(56);
                }
            }
            entries[0].3 = payload;
            let file = open(&entries, &[(ENCODING_KEY, ENCODING)], bounded).unwrap();
            let matrix = file.inkling_expert_rows(WEIGHT).unwrap();
            let host = file.read_tensor_f32_host(WEIGHT).unwrap();
            let buffer = file.load_tensor_f32(WEIGHT, &device).unwrap();
            assert_eq!(buffer.as_slice::<f32>().unwrap(), host);
            let mut wire = vec![0; matrix.row_bytes()];
            let mut out = vec![0.; width];
            for expert in 0..2 {
                for row in [0, rows - 1] {
                    matrix.read_row(expert, row, &mut wire, &mut out).unwrap();
                    let start = (expert * rows + row) * width;
                    assert_eq!(&host[start..start + width], out);
                }
            }
            assert!(matrix.read_row(2, 0, &mut wire, &mut out).is_err());
            assert!(matrix.read_row(0, rows, &mut wire, &mut out).is_err());
        }
    }
}

#[test]
fn same_fd_decoding_uses_the_correct_expert_and_rejects_corrupt_companions() {
    let marker = [(ENCODING_KEY, ENCODING)];
    for bounded in [false, true] {
        let file = open(&fixture(), &marker, bounded).unwrap();
        assert_eq!(file.tensor_info(WEIGHT).unwrap().ggml_type, GgmlType::NVFP4);
        assert_eq!(
            file.tensor_storage_info(WEIGHT)
                .unwrap()
                .unwrap()
                .wire_type_id,
            40
        );
        let v = file.read_tensor_f32_host(WEIGHT).unwrap();
        assert_eq!(v[64], 3. / 7.);
        assert_eq!(v[128], 1. / 7.);
        assert_eq!(v[136].to_bits(), (-0.0f32).to_bits());
        for i in 1..4 {
            let mut entries = fixture();
            entries.remove(i);
            assert!(open(&entries, &marker, bounded).is_err());
            let mut entries = fixture();
            entries[i].1 = 1;
            assert!(open(&entries, &marker, bounded).is_err());
            let mut entries = fixture();
            entries[i].2.push(1);
            assert!(open(&entries, &marker, bounded).is_err());
            for bad in [-1., f32::INFINITY, f32::NAN, 0.125] {
                let mut entries = fixture();
                entries[i].3[..4].copy_from_slice(&bad.to_le_bytes());
                let file = open(&entries, &marker, bounded).unwrap();
                assert!(file.read_tensor_f32_host(WEIGHT).is_err());
            }
        }
        for dims in [vec![32, 4, 2], vec![64, 1, 2], vec![64, 2, u64::MAX]] {
            let mut entries = fixture();
            entries[0].2 = dims;
            assert!(open(&entries, &marker, bounded).is_err());
        }
        let mut entries = fixture();
        entries[0].1 = 39;
        assert!(open(&entries, &marker, bounded).is_err());
        // Without the marker the bank is an ordinary public one: `.scale` is
        // the multiplier, and it is one where the file has none.
        let mut entries = vec![fixture().remove(0), fixture().remove(3)];
        let file = open(&entries, &[], bounded).unwrap();
        assert!(file.inkling_expert_rows(WEIGHT).is_err());
        assert_eq!(file.nvfp4_scale(WEIGHT).unwrap(), [3. / 7., 1. / 7.]);
        assert_eq!(file.read_tensor_f32_host(WEIGHT).unwrap(), v);
        entries.pop();
        let file = open(&entries, &[], bounded).unwrap();
        assert_eq!(file.read_tensor_f32_host(WEIGHT).unwrap()[128], 1.);
        assert!(open(&fixture(), &[(ENCODING_KEY, "nvfp4")], bounded).is_err());
        assert!(open(&fixture(), &[marker[0], marker[0]], bounded).is_err());
    }
}

#[test]
fn explicit_mx_identity_with_no_outer_scale_is_mandatory() {
    let marker = (ENCODING_KEY, ENCODING);
    let mut bytes = vec![127];
    bytes.extend([56; 32]);
    let mut entries = vec![(WEIGHT, 43, vec![32, 2, 1], bytes.repeat(2))];
    for bounded in [false, true] {
        let file = open(&entries, &[marker], bounded).unwrap();
        assert_eq!(file.read_tensor_f32_host(WEIGHT).unwrap(), [1.; 64]);
        assert!(open(&entries, &[], bounded).is_err());
        assert!(open(
            &entries,
            &[marker, ("deepseek41.engram.encoding", "mxfp8")],
            bounded
        )
        .is_err());
        entries[0].3[0] = 255;
        assert!(open(&entries, &[marker], bounded)
            .unwrap()
            .read_tensor_f32_host(WEIGHT)
            .is_err());
        entries[0].3[0] = 127;
        entries.push(fixture().remove(1));
        assert!(open(&entries, &[marker], bounded).is_err());
        entries.pop();
        entries[0].3.pop();
        assert!(open(&entries, &[marker], bounded).is_err());
        entries[0].3.push(56);
    }
}
