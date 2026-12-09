//! Exact public-consumer gates for the three independent activation formats.
//! Run in separate processes with MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_activation_quant::DEEPSEEK41_ACTIVATION_QUANT_SHADER_SOURCE;
use mlx_native::{
    dispatch_deepseek41_activation_fake_quant_bf16, dispatch_deepseek41_activation_quant_bf16,
    DType, DeepSeek41ActivationFormat as Format, DeepSeek41ActivationQuantLayout as Layout,
    GgufFile, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice,
};
use sha2::{Digest, Sha256};

const FIXTURE: &str = include_str!("fixtures/deepseek41_activation_quant.txt");
const FIXTURE_SHA256: &str = "190bcde77eb880f67c7a2e0a65c27b3f46d95f74516c511962584206a5c1bb9f";
const FORMATS: [Format; 3] = [
    Format::Fp8E4m3E8m0Block32,
    Format::Mxfp4E2m1E8m0Block32,
    Format::KvFp4E2m1E4m3Block16,
];

struct Block {
    name: String,
    input: Vec<u8>,
    values: Vec<u8>,
    scale: u8,
    fake: Vec<u8>,
}

fn fixtures(format: Format) -> Vec<Block> {
    assert_eq!(
        hex::encode(Sha256::digest(FIXTURE.as_bytes())),
        FIXTURE_SHA256
    );
    let header: serde_json::Value =
        serde_json::from_str(FIXTURE.lines().next().unwrap().strip_prefix("# ").unwrap()).unwrap();
    assert_eq!(
        header["input_sha256"],
        "99f8444eb3d36fcc242b6f99b894a413174e4c1fff43fd0677ee951ef1c139a4"
    );
    assert_eq!(
        header["kernel_sha256"],
        "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"
    );
    assert_eq!(
        header["standin_sha256"],
        "46e52cec20a566d2f312475c81eccf44758e2eb6ad0e98d41923060bb2d78df3"
    );
    let tag = match format {
        Format::Fp8E4m3E8m0Block32 => "fp8",
        Format::Mxfp4E2m1E8m0Block32 => "mxfp4",
        Format::KvFp4E2m1E4m3Block16 => "kvfp4",
    };
    FIXTURE
        .lines()
        .skip(1)
        .filter_map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields[0] != tag {
                return None;
            }
            Some(Block {
                name: fields[1].to_owned(),
                input: hex::decode(fields[2]).unwrap(),
                values: hex::decode(fields[3]).unwrap(),
                scale: hex::decode(fields[4]).unwrap()[0],
                fake: hex::decode(fields[5]).unwrap(),
            })
        })
        .collect()
}

fn read(buffer: &MlxBuffer) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            (buffer.contents_ptr() as *const u8).add(buffer.byte_offset() as usize),
            buffer.data_byte_len(),
        )
    }
}

fn write(buffer: &MlxBuffer, bytes: &[u8]) {
    assert_eq!(buffer.data_byte_len(), bytes.len());
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (buffer.contents_ptr() as *mut u8).add(buffer.byte_offset() as usize),
            bytes.len(),
        );
    }
}

struct Guarded {
    root: MlxBuffer,
    view: MlxBuffer,
}

impl Guarded {
    fn new(device: &MlxDevice, dtype: DType, shape: Vec<usize>) -> Self {
        let bytes = shape.iter().product::<usize>() * dtype.size_of();
        let root = device
            .alloc_buffer(bytes + 64, dtype, vec![(bytes + 64) / dtype.size_of()])
            .unwrap();
        write(&root, &vec![0xa5; bytes + 64]);
        let view = root
            .slice_view(32, bytes / dtype.size_of())
            .with_shape(shape)
            .unwrap();
        Self { root, view }
    }

    fn assert_guards(&self) {
        let bytes = read(&self.root);
        assert_eq!(&bytes[..32], &[0xa5; 32]);
        assert_eq!(&bytes[bytes.len() - 32..], &[0xa5; 32]);
    }
}

fn row_slice(buffer: &MlxBuffer, start: usize, rows: usize, width: usize) -> MlxBuffer {
    buffer
        .slice_view(
            (start * width * buffer.dtype().size_of()) as u64,
            rows * width,
        )
        .with_shape(vec![rows, width])
        .unwrap()
}

fn identity(registry: &KernelRegistry, format: Format, fake: bool) {
    let name = format.kernel_name(fake);
    let identity = registry.pipeline_identity(name).unwrap();
    let runtime = matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    );
    assert_eq!(identity.pipeline_label, name);
    assert_eq!(identity.kernel_name, name);
    assert!(
        identity.precise_fp32_math,
        "{name}: exact format conversion requires precise math"
    );
    if runtime {
        assert_eq!(identity.origin, KernelPipelineOrigin::RuntimeSource);
        assert_eq!(
            identity.runtime_source_sha256,
            Some(hex::encode(Sha256::digest(
                DEEPSEEK41_ACTIVATION_QUANT_SHADER_SOURCE.as_bytes()
            )))
        );
        assert_eq!(identity.embedded_metallib_sha256, None);
    } else {
        // Refuse a silently missing AIR/metallib entry falling back to source.
        assert_eq!(identity.origin, KernelPipelineOrigin::PrecompiledMetallib);
        assert_eq!(identity.runtime_source_sha256, None);
        assert_eq!(
            identity.embedded_metallib_sha256.as_ref().unwrap().len(),
            64
        );
    }
    println!("{}", serde_json::to_string(&identity).unwrap());
}

// Independent consumer of the physical code/scale planes. Consecutive FP4
// values live in low/high nibbles, not the split-half GGUF arrangement.
fn e4m3(code: u8) -> f32 {
    let e = (code >> 3) & 15;
    let m = code & 7;
    let value = if e == 0 {
        m as f32 * 2f32.powi(-9)
    } else {
        (1. + m as f32 / 8.) * 2f32.powi(e as i32 - 7)
    };
    if code & 128 == 0 {
        value
    } else {
        -value
    }
}

fn consume(format: Format, values: &[u8], scales: &[u8], width: usize) -> Vec<u8> {
    let block = format.block_size();
    let mut out = Vec::with_capacity(width * 2);
    for index in 0..width {
        let scale = match format {
            Format::KvFp4E2m1E4m3Block16 => e4m3(scales[index / block]),
            _ => f32::from_bits((scales[index / block] as u32) << 23),
        };
        let q = match format {
            Format::Fp8E4m3E8m0Block32 => e4m3(values[index]),
            _ => {
                let code = (values[index / 2] >> ((index % 2) * 4)) & 15;
                let level = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(code & 7) as usize];
                if code & 8 == 0 {
                    level
                } else {
                    -level
                }
            }
        };
        out.extend_from_slice(&bf16::from_f32(q * scale).to_bits().to_le_bytes());
    }
    out
}

fn exact_consumers(format: Format, width: usize) {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let fixtures = fixtures(format);
    let groups = width / format.block_size();
    let rows = fixtures.len().div_ceil(groups) + 3;
    let layout = Layout::new(format, rows, width).unwrap();
    let encoded_width = format.encoded_width(width);
    let input = Guarded::new(&device, DType::BF16, vec![rows, width]);
    let values = Guarded::new(&device, DType::U8, vec![rows, encoded_width]);
    let scales = Guarded::new(&device, DType::U8, vec![rows, groups]);
    let fake = Guarded::new(&device, DType::BF16, vec![rows, width]);
    let chunked = Guarded::new(&device, DType::BF16, vec![rows, width]);
    let status = Guarded::new(&device, DType::U32, vec![1]);
    write(&status.view, &[0; 4]);
    let mut x = Vec::new();
    let mut want_values = Vec::new();
    let mut want_scales = Vec::new();
    let mut want_fake = Vec::new();
    for group in 0..rows * groups {
        let block = &fixtures[(group * 37) % fixtures.len()];
        assert_eq!(block.input.len(), format.block_size() * 2, "{}", block.name);
        x.extend_from_slice(&block.input);
        want_values.extend_from_slice(&block.values);
        want_scales.push(block.scale);
        want_fake.extend_from_slice(&block.fake);
    }
    for buffer in [&input.view, &fake.view, &chunked.view] {
        write(buffer, &x);
    }
    let mut encoder = device.command_encoder().unwrap();
    dispatch_deepseek41_activation_quant_bf16(
        &mut encoder,
        &mut registry,
        &device,
        &input.view,
        &values.view,
        &scales.view,
        &status.view,
        layout,
    )
    .unwrap();
    dispatch_deepseek41_activation_fake_quant_bf16(
        &mut encoder,
        &mut registry,
        &device,
        &fake.view,
        &status.view,
        layout,
    )
    .unwrap();
    encoder
        .commit_and_wait()
        .expect("exact quantizers completed, not merely submitted");
    assert_eq!(read(&status.view), &[0; 4]);
    assert_eq!(read(&input.view), x);
    assert_eq!(
        read(&values.view),
        want_values,
        "{format:?}/{width}: code bytes"
    );
    assert_eq!(
        read(&scales.view),
        want_scales,
        "{format:?}/{width}: scale bytes"
    );
    assert_eq!(
        read(&fake.view),
        want_fake,
        "{format:?}/{width}: BF16 bytes"
    );
    for row in 0..rows {
        assert_eq!(
            consume(
                format,
                &read(&values.view)[row * encoded_width..(row + 1) * encoded_width],
                &read(&scales.view)[row * groups..(row + 1) * groups],
                width
            ),
            want_fake[row * width * 2..(row + 1) * width * 2],
            "{format:?}/{width}: consumer row {row}"
        );
    }
    identity(&registry, format, false);
    identity(&registry, format, true);

    // Uneven caller-owned row views exercise chunk boundaries, nonzero binding
    // offsets and independent code/scale row strides without copying inputs.
    write(&values.view, &vec![0x5a; rows * encoded_width]);
    write(&scales.view, &vec![0x5a; rows * groups]);
    let mut encoder = device.command_encoder().unwrap();
    let mut start = 0;
    while start < rows {
        let count = [1, 3, 2][start % 3].min(rows - start);
        let chunk_layout = Layout::new(format, count, width).unwrap();
        let iv = row_slice(&input.view, start, count, width);
        let qv = row_slice(&values.view, start, count, encoded_width);
        let sv = row_slice(&scales.view, start, count, groups);
        let fv = row_slice(&chunked.view, start, count, width);
        dispatch_deepseek41_activation_quant_bf16(
            &mut encoder,
            &mut registry,
            &device,
            &iv,
            &qv,
            &sv,
            &status.view,
            chunk_layout,
        )
        .unwrap();
        dispatch_deepseek41_activation_fake_quant_bf16(
            &mut encoder,
            &mut registry,
            &device,
            &fv,
            &status.view,
            chunk_layout,
        )
        .unwrap();
        start += count;
    }
    encoder
        .commit_and_wait()
        .expect("every row-view quantizer completed");
    assert_eq!(read(&status.view), &[0; 4]);
    assert_eq!(read(&input.view), x);
    assert_eq!(read(&values.view), want_values);
    assert_eq!(read(&scales.view), want_scales);
    assert_eq!(read(&chunked.view), want_fake);
    for guarded in [&input, &values, &scales, &fake, &chunked, &status] {
        guarded.assert_guards();
    }
}

#[test]
fn fp8_all_served_widths_exact_encoded_fake_and_chunked_consumers() {
    for width in [512, 1280, 2304, 4096, 5120, 6144, 8192, 15360] {
        exact_consumers(Format::Fp8E4m3E8m0Block32, width);
    }
}

#[test]
fn indexer_mxfp4_no_hadamard_exact_consumers() {
    exact_consumers(Format::Mxfp4E2m1E8m0Block32, 128);
}

#[test]
fn compressed_kv_fp4_e4m3_scale_exact_consumers() {
    exact_consumers(Format::KvFp4E2m1E4m3Block16, 512);
}

#[test]
fn nonfinite_bf16_sets_sticky_status_and_unaffected_groups_remain_exact() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for format in FORMATS {
        let width = if format == Format::Mxfp4E2m1E8m0Block32 {
            128
        } else {
            512
        };
        let groups = width / format.block_size();
        let layout = Layout::new(format, 2, width).unwrap();
        let block = fixtures(format)
            .into_iter()
            .find(|block| block.name == "fp8_power_0_+0")
            .unwrap();
        let x = block.input.repeat(2 * groups);
        let expected_q = block.values.repeat(2 * groups);
        let expected_fake = block.fake.repeat(2 * groups);
        let expected_s = vec![block.scale; 2 * groups];
        for poison in [0x7f80u16, 0xff80, 0x7fc1, 0xffc1] {
            let input = Guarded::new(&device, DType::BF16, vec![2, width]);
            let fake = Guarded::new(&device, DType::BF16, vec![2, width]);
            let good = Guarded::new(&device, DType::BF16, vec![2, width]);
            let values = Guarded::new(&device, DType::U8, vec![2, format.encoded_width(width)]);
            let scales = Guarded::new(&device, DType::U8, vec![2, groups]);
            let status = Guarded::new(&device, DType::U32, vec![1]);
            let mut bad = x.clone();
            // Last lane of first row tests SIMD and row/block boundaries.
            bad[2 * width - 2..2 * width].copy_from_slice(&poison.to_le_bytes());
            write(&input.view, &bad);
            write(&fake.view, &bad);
            write(&good.view, &x);
            write(&status.view, &0x80u32.to_le_bytes());
            let mut encoder = device.command_encoder().unwrap();
            dispatch_deepseek41_activation_quant_bf16(
                &mut encoder,
                &mut registry,
                &device,
                &input.view,
                &values.view,
                &scales.view,
                &status.view,
                layout,
            )
            .unwrap();
            dispatch_deepseek41_activation_fake_quant_bf16(
                &mut encoder,
                &mut registry,
                &device,
                &fake.view,
                &status.view,
                layout,
            )
            .unwrap();
            encoder.commit_and_wait().unwrap();
            assert_eq!(read(&status.view), &0x81u32.to_le_bytes());
            assert_eq!(&read(&fake.view)[2 * width..], &expected_fake[2 * width..]);
            assert_eq!(
                &read(&values.view)[format.encoded_width(width)..],
                &expected_q[format.encoded_width(width)..]
            );
            assert_eq!(&read(&scales.view)[groups..], &expected_s[groups..]);
            let mut encoder = device.command_encoder().unwrap();
            dispatch_deepseek41_activation_quant_bf16(
                &mut encoder,
                &mut registry,
                &device,
                &good.view,
                &values.view,
                &scales.view,
                &status.view,
                layout,
            )
            .unwrap();
            dispatch_deepseek41_activation_fake_quant_bf16(
                &mut encoder,
                &mut registry,
                &device,
                &good.view,
                &status.view,
                layout,
            )
            .unwrap();
            encoder.commit_and_wait().unwrap();
            assert_eq!(
                read(&status.view),
                &0x81u32.to_le_bytes(),
                "valid work must not clear an earlier failure"
            );
            assert_eq!(read(&good.view), expected_fake);
            assert_eq!(read(&values.view), expected_q);
            assert_eq!(read(&scales.view), expected_s);
            for guarded in [&input, &fake, &good, &values, &scales, &status] {
                guarded.assert_guards();
            }
        }
    }
}

#[test]
fn quantizers_refuse_invalid_metadata_and_aliases_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for format in FORMATS {
        let width = if format == Format::Mxfp4E2m1E8m0Block32 {
            128
        } else {
            512
        };
        assert!(Layout::new(format, 0, width).is_err());
        assert!(Layout::new(format, u32::MAX as usize + 1, width).is_err());
        for wrong_width in [0, 16, 31, 64, 127, 448, 513, usize::MAX] {
            assert!(Layout::new(format, 1, wrong_width).is_err());
        }
        let layout = Layout::new(format, 1, width).unwrap();
        let input = Guarded::new(&device, DType::BF16, vec![1, width]);
        let values = Guarded::new(&device, DType::U8, vec![1, format.encoded_width(width)]);
        let scales = Guarded::new(&device, DType::U8, vec![1, width / format.block_size()]);
        let status = Guarded::new(&device, DType::U32, vec![1]);
        let mut encoder = device.command_encoder().unwrap();
        for (slot, correct) in [
            (0, &input.view),
            (1, &values.view),
            (2, &scales.view),
            (3, &status.view),
        ] {
            let wrong_type = if correct.dtype() == DType::U8 {
                DType::F16
            } else {
                DType::U8
            };
            let bad_type = device
                .alloc_buffer(
                    correct.data_byte_len() * 2,
                    wrong_type,
                    correct.shape().to_vec(),
                )
                .unwrap();
            let bad_shape = correct.with_shape(vec![correct.element_count()]).unwrap();
            let short = device
                .alloc_buffer(1, correct.dtype(), correct.shape().to_vec())
                .unwrap();
            let candidates = if slot == 3 {
                vec![bad_type, short]
            } else {
                vec![bad_type, bad_shape, short]
            };
            for bad in candidates {
                let args = [
                    if slot == 0 { &bad } else { &input.view },
                    if slot == 1 { &bad } else { &values.view },
                    if slot == 2 { &bad } else { &scales.view },
                    if slot == 3 { &bad } else { &status.view },
                ];
                assert!(dispatch_deepseek41_activation_quant_bf16(
                    &mut encoder,
                    &mut registry,
                    &device,
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    layout
                )
                .is_err());
                if slot == 0 || slot == 3 {
                    assert!(dispatch_deepseek41_activation_fake_quant_bf16(
                        &mut encoder,
                        &mut registry,
                        &device,
                        if slot == 0 { &bad } else { &input.view },
                        if slot == 3 { &bad } else { &status.view },
                        layout
                    )
                    .is_err());
                }
            }
        }
        let misaligned = input
            .root
            .slice_view(1, width)
            .with_shape(vec![1, width])
            .unwrap();
        assert!(dispatch_deepseek41_activation_fake_quant_bf16(
            &mut encoder,
            &mut registry,
            &device,
            &misaligned,
            &status.view,
            layout
        )
        .is_err());
        let alias_values = MlxBuffer::from_raw(
            input.view.metal_buffer().clone(),
            DType::U8,
            vec![1, format.encoded_width(width)],
        );
        let alias_status =
            MlxBuffer::from_raw(input.view.metal_buffer().clone(), DType::U32, vec![1]);
        let alias_scales = MlxBuffer::from_raw(
            values.view.metal_buffer().clone(),
            DType::U8,
            vec![1, width / format.block_size()],
        );
        assert!(dispatch_deepseek41_activation_quant_bf16(
            &mut encoder,
            &mut registry,
            &device,
            &input.view,
            &alias_values,
            &scales.view,
            &status.view,
            layout
        )
        .is_err());
        assert!(dispatch_deepseek41_activation_quant_bf16(
            &mut encoder,
            &mut registry,
            &device,
            &input.view,
            &values.view,
            &alias_scales,
            &status.view,
            layout
        )
        .is_err());
        assert!(dispatch_deepseek41_activation_fake_quant_bf16(
            &mut encoder,
            &mut registry,
            &device,
            &input.view,
            &alias_status,
            layout
        )
        .is_err());
        // Refusals must not encode a partial producer or mutate caller storage.
        assert!(!registry.is_cached(format.kernel_name(false)));
        assert!(!registry.is_cached(format.kernel_name(true)));
        encoder.commit_and_wait().unwrap();
        for guarded in [&input, &values, &scales, &status] {
            assert!(read(&guarded.view).iter().all(|&byte| byte == 0xa5));
            guarded.assert_guards();
        }
    }
}

#[test]
fn readonly_mapped_bf16_is_valid_input_but_never_an_inplace_destination() {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let device = MlxDevice::new().unwrap();
    let block = fixtures(Format::Fp8E4m3E8m0Block32)
        .into_iter()
        .find(|block| block.name == "fp8_power_0_+0")
        .unwrap();
    let x = block.input.repeat(16);
    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    file.extend_from_slice(&3u32.to_le_bytes());
    file.extend_from_slice(&1u64.to_le_bytes());
    file.extend_from_slice(&0u64.to_le_bytes());
    file.extend_from_slice(&1u64.to_le_bytes());
    file.extend_from_slice(b"x");
    file.extend_from_slice(&2u32.to_le_bytes());
    file.extend_from_slice(&512u64.to_le_bytes());
    file.extend_from_slice(&1u64.to_le_bytes());
    file.extend_from_slice(&30u32.to_le_bytes()); // BF16 wire type
    file.extend_from_slice(&0u64.to_le_bytes());
    while file.len() % 32 != 0 {
        file.push(0);
    }
    file.extend_from_slice(&x);
    let path = std::env::temp_dir().join(format!(
        "activation_quant_{}_{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    output.write_all(&file).unwrap();
    drop(output);
    let gguf = GgufFile::open(&path).unwrap();
    let input = gguf.load_tensor_mapped("x", &device).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut registry = KernelRegistry::new();
    let values = Guarded::new(&device, DType::U8, vec![1, 512]);
    let scales = Guarded::new(&device, DType::U8, vec![1, 16]);
    let status = Guarded::new(&device, DType::U32, vec![1]);
    write(&status.view, &[0; 4]);
    let layout = Layout::new(Format::Fp8E4m3E8m0Block32, 1, 512).unwrap();
    let mut encoder = device.command_encoder().unwrap();
    assert!(dispatch_deepseek41_activation_fake_quant_bf16(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &status.view,
        layout
    )
    .is_err());
    dispatch_deepseek41_activation_quant_bf16(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &values.view,
        &scales.view,
        &status.view,
        layout,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    assert_eq!(read(&input), x);
    assert_eq!(read(&status.view), &[0; 4]);
    assert_eq!(read(&values.view), block.values.repeat(16));
    assert_eq!(read(&scales.view), vec![block.scale; 16]);
}
