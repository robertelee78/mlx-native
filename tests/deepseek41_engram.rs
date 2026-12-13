//! Run this consumer in separate processes with MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_engram::{
    dispatch_deepseek41_engram_gate_bf16, DEEPSEEK41_ENGRAM_GATE_KERNEL,
    DEEPSEEK41_ENGRAM_SHADER_SOURCE,
};
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice, MlxError};
use sha2::{Digest, Sha256};

const EPS: f32 = 1e-20;

fn assert_origin(registry: &KernelRegistry) {
    let identity = registry.pipeline_identity(DEEPSEEK41_ENGRAM_GATE_KERNEL).unwrap();
    assert!(identity.precise_fp32_math);
    if matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0" | "false" | "off")
    ) {
        assert_eq!(identity.origin, KernelPipelineOrigin::RuntimeSource);
        assert_eq!(
            identity.runtime_source_sha256,
            Some(hex::encode(Sha256::digest(DEEPSEEK41_ENGRAM_SHADER_SOURCE)))
        );
    } else {
        assert_eq!(identity.origin, KernelPipelineOrigin::PrecompiledMetallib);
    }
    println!("{}", serde_json::to_string(&identity).unwrap());
}

// Scalar, in column order, independent of Metal stripes or lane shuffles.
// Dyadic fixtures keep the reductions exact in F32 even at width 5120.
fn oracle_gate(h: &[bf16], key: &[bf16], weight: &[f32]) -> f32 {
    let dim = h.len() as f32;
    let inverse_rms = |row: &[bf16]| {
        let sum: f32 = row.iter().map(|x| x.to_f32().powi(2)).sum();
        (sum / dim + EPS).sqrt().recip()
    };
    let dot: f32 = h
        .iter()
        .zip(weight)
        .zip(key)
        .map(|((x, w), k)| x.to_f32() * w * k.to_f32())
        .sum();
    let normalized = dot * (inverse_rms(h) * inverse_rms(key)) * (f64::from(dim).powf(-0.5) as f32);
    let magnitude = normalized.abs().max(1e-6).sqrt();
    let signed = if normalized.is_sign_negative() { -magnitude } else { magnitude };
    (1.0 + (-signed).exp()).recip()
}

// Offset every binding, including the optional byte mask.
fn upload<T: bytemuck::Pod>(
    device: &MlxDevice,
    dtype: DType,
    shape: Vec<usize>,
    values: &[T],
) -> MlxBuffer {
    let prefix = 32 / dtype.size_of();
    let n = values.len() + prefix;
    let mut root = device.alloc_buffer(n * dtype.size_of(), dtype, vec![n]).unwrap();
    root.as_mut_slice::<T>().unwrap()[prefix..].copy_from_slice(values);
    root.slice_view(32, values.len()).with_shape(shape).unwrap()
}

struct Case {
    batch: usize,
    length: usize,
    width: usize,
    stream: Vec<bf16>,
    kv: Vec<bf16>,
    weight: Vec<f32>,
}

impl Case {
    fn new(batch: usize, length: usize, width: usize) -> Self {
        Self {
            batch,
            length,
            width,
            stream: vec![bf16::ZERO; batch * length * 4 * width],
            kv: vec![bf16::ZERO; batch * length * 5 * width],
            weight: vec![0.0; 4 * width],
        }
    }

    fn check(&self, mask: Option<&[u8]>) {
        self.check_path(mask, false);
    }

    fn check_path(&self, mask: Option<&[u8]>, served: bool) {
        let (b, l, d) = (self.batch, self.length, self.width);
        let device = MlxDevice::new().unwrap();
        let mut registry = KernelRegistry::new();
        let stream = upload(&device, DType::BF16, vec![b, l, 4, d], &self.stream);
        let kv = upload(&device, DType::BF16, vec![b, l, 5 * d], &self.kv);
        let weight = upload(&device, DType::F32, vec![4, d], &self.weight);
        let token_mask = mask.map(|m| upload(&device, DType::U8, vec![b, l], m));
        let n = self.stream.len();
        let mut root = device.alloc_buffer((n + 32) * 2, DType::BF16, vec![n + 32]).unwrap();
        root.as_mut_slice::<u16>().unwrap().fill(0x7fc1);
        let output = root.slice_view(32, n).with_shape(vec![b, l, 4, d]).unwrap();
        let mut encoder = device.command_encoder().unwrap();
        let dispatch = if served {
            mlx_native::ops::deepseek41_engram::dispatch_deepseek41_engram_served
        } else {
            dispatch_deepseek41_engram_gate_bf16
        };
        dispatch(
            &mut encoder,
            &mut registry,
            &device,
            &stream,
            &kv,
            &weight,
            token_mask.as_ref(),
            &output,
            EPS,
        )
        .unwrap();
        encoder.commit_and_wait().unwrap();
        if !served {
            assert_origin(&registry);
        }
        let guarded = root.as_slice::<u16>().unwrap();
        assert_eq!(&guarded[..16], &[0x7fc1; 16]);
        assert_eq!(&guarded[16 + n..], &[0x7fc1; 16]);
        let actual = output.as_slice::<u16>().unwrap();
        for row in 0..b * l {
            let kv = &self.kv[row * 5 * d..][..5 * d];
            let value = &kv[4 * d..];
            let enabled = mask.is_none_or(|m| m[row] != 0);
            for lane in 0..4 {
                let start = (row * 4 + lane) * d;
                let h = &self.stream[start..][..d];
                let key = &kv[lane * d..][..d];
                let gate = oracle_gate(h, key, &self.weight[lane * d..][..d]);
                for i in 0..d {
                    let expected = if enabled {
                        bf16::from_f32(h[i].to_f32() + gate * value[i].to_f32())
                    } else {
                        h[i]
                    };
                    assert_eq!(
                        actual[start + i], expected.to_bits(),
                        "width={d} row={row} lane={lane} column={i} gate={gate} enabled={enabled}"
                    );
                }
            }
        }
    }
}

#[test]
fn exact_four_lane_add_with_image_mask_and_signed_floor() {
    for d in [1024, 5120] {
        let mut case = Case::new(2, 3, d);
        for i in 0..d {
            case.weight[i] = (1 + i % 3) as f32 / 64.0;
            case.weight[d + i] = -(1.0 + (i % 5) as f32) / 128.0;
            case.weight[2 * d + i] = 2.0f32.powi(-32);
            // Lane three has a zero dot with a nonzero key. In both last
            // lanes h=-0.5, v=1 exposes the clamp instead of rounding it away.
            for row in 0..6 {
                let h = &mut case.stream[row * 4 * d..][..4 * d];
                let kv = &mut case.kv[row * 5 * d..][..5 * d];
                let sign = if row % 2 == 0 { 1.0 } else { -1.0 };
                h[i] = bf16::from_f32((1 + (i + row) % 4) as f32 / 4.0);
                h[d + i] = bf16::from_f32((1 + i % 3) as f32 / 16.0);
                h[2 * d + i] = bf16::from_f32(-0.5);
                h[3 * d + i] = bf16::from_f32(-0.5);
                if row == 1 && i == 0 {
                    h[i] = bf16::NEG_ZERO;
                }
                kv[i] = bf16::from_f32(sign * (1 + i % 5) as f32 / 8.0);
                kv[d + i] = bf16::from_f32(sign * (1 + (i + row) % 3) as f32);
                kv[2 * d + i] = bf16::from_f32(sign * 0.25);
                kv[3 * d + i] = bf16::from_f32(-2.0);
                kv[4 * d + i] = bf16::from_f32([1.0, -0.375, 0.625, -1.5][i % 4]);
            }
        }
        case.check(Some(&[1, 0, 1, 1, 255, 0]));
        case.check_path(Some(&[1, 0, 1, 1, 255, 0]), true);
    }
}

#[test]
fn cancellation_exposes_one_ulp_in_the_gate_exponential() {
    let d = 1024;
    let mut case = Case::new(1, 1, d);
    // Unit inputs make both norms exact. The signed dot is -5/128;
    // one ULP in exp(sqrt(5/128)) changes the final BF16 at column 0.
    case.stream[..d].fill(bf16::from_f32(-1.0));
    case.kv[..d].fill(bf16::ONE);
    case.weight[..d].fill(5.0 / 4096.0);
    case.kv[4 * d] = bf16::from_f32(2.21875);
    case.check(None);
}

#[test]
fn text_decode_keeps_fused_weights_and_update_in_f32_until_final_rne() {
    let d = 1024;
    let mut case = Case::new(1, 1, d);
    for i in 0..d {
        // Product of two BF16 factors is not BF16. Cancellation makes both
        // rounding the weight and rounding the gated value observable.
        case.weight[i] = (1.0625 / 32.0) * 1.0546875;
        case.stream[i] = bf16::from_f32(-0.75);
        case.kv[i] = bf16::from_f32(-1.0);
        // Sigmoid saturates at exactly one. Columns 1 and 2 put the final
        // sum on opposite parity ties, so truncation or ties-up both fail.
        case.weight[d + i] = 128.0;
        case.stream[d + i] = bf16::from_bits(0x3f80 + (i % 2) as u16);
        case.kv[d + i] = bf16::ONE;
        // Both mean squares are comparable to epsilon, not the dot floor.
        case.weight[2 * d + i] = 1.0 / 8.0;
        case.stream[2 * d + i] = bf16::from_f32(2.0f32.powi(-33));
        case.kv[2 * d + i] = bf16::from_f32(-2.0f32.powi(-34));
        // The remaining lane has zero stream and key, including both norms.
        case.kv[4 * d + i] = bf16::from_f32(if i == 0 { 1.0 } else { 1.0 / 256.0 });
    }
    case.check(None);
}

#[test]
fn rejects_partial_output_alias_bad_mask_layout_and_invalid_epsilon_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let root = device.alloc_buffer(320, DType::BF16, vec![160]).unwrap();
    let stream = root.slice_view(0, 128).with_shape(vec![1, 1, 4, 32]).unwrap();
    let alias = root.slice_view(32, 128).with_shape(vec![1, 1, 4, 32]).unwrap();
    let kv = device.alloc_buffer(320, DType::BF16, vec![1, 1, 160]).unwrap();
    let weight = device.alloc_buffer(512, DType::F32, vec![4, 32]).unwrap();
    let bad_mask = device.alloc_buffer(4, DType::U32, vec![1, 1]).unwrap();
    let out = device.alloc_buffer(256, DType::BF16, vec![1, 1, 4, 32]).unwrap();
    for (output, mask, eps) in [
        (&alias, None, EPS),
        (&out, Some(&bad_mask), EPS),
        (&out, None, f32::NAN),
        (&out, None, 0.0),
    ] {
        let result = dispatch_deepseek41_engram_gate_bf16(
            &mut encoder, &mut registry, &device, &stream, &kv, &weight, mask, output, eps,
        );
        assert!(matches!(result, Err(MlxError::InvalidArgument(_))));
    }
}

/// Replay the pinned synthetic forward trace, not a recomputed scalar gate.
/// Each variant and layer has five tensors: stream (preceding block output),
/// kv (rounded projection), weight (F32 product), mask and expected (next
/// block input). Fold the eight independent serial positions into one batch.
#[test]
#[ignore = "set MLX_DEEPSEEK41_ENGRAM_TRACE to the extracted reference safetensors file"]
fn exact_post_add_from_reference_trace() {
    use safetensors::{Dtype, SafeTensors};
    use std::io::Read;

    const TRACE_BYTES: usize = 1_378_976;
    const TRACE_SHA256: &str = "35d504c144220186edc3c79f574bd23b870cb5f4e42840f2e2c94adaa38c8f72";
    let path = std::env::var_os("MLX_DEEPSEEK41_ENGRAM_TRACE").expect("missing trace path");
    let mut bytes = Vec::with_capacity(TRACE_BYTES + 1);
    std::fs::File::open(path)
        .unwrap()
        .take((TRACE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .unwrap();
    assert_eq!(bytes.len(), TRACE_BYTES);
    assert_eq!(hex::encode(Sha256::digest(&bytes)), TRACE_SHA256);
    let trace = SafeTensors::deserialize(&bytes).unwrap();
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let shape = [1, 8, 4, 1024];
    let mut differences = 0;
    for variant in ["main", "vision", "dspark"] {
        for layer in [1, 5] {
            let tensor = |field: &str, dtype: Dtype, dims: &[usize]| {
                let t = trace.tensor(&format!("{variant}.{layer}.{field}")).unwrap();
                assert_eq!(t.dtype(), dtype);
                assert_eq!(t.shape(), dims);
                t
            };
            let stream = tensor("stream", Dtype::BF16, &shape);
            let kv = tensor("kv", Dtype::BF16, &[1, 8, 5120]);
            let weight = tensor("weight", Dtype::F32, &[4, 1024]);
            let mask = tensor("mask", Dtype::U8, &[1, 8]);
            let expected = tensor("expected", Dtype::BF16, &shape);
            let stream = upload::<u16>(
                &device,
                DType::BF16,
                shape.to_vec(),
                bytemuck::cast_slice(stream.data()),
            );
            let kv = upload::<u16>(
                &device,
                DType::BF16,
                kv.shape().to_vec(),
                bytemuck::cast_slice(kv.data()),
            );
            let weight = upload::<f32>(
                &device,
                DType::F32,
                weight.shape().to_vec(),
                bytemuck::cast_slice(weight.data()),
            );
            let mask = upload(&device, DType::U8, mask.shape().to_vec(), mask.data());
            let output = device
                .alloc_buffer(expected.data().len(), DType::BF16, shape.to_vec())
                .unwrap();
            let mut encoder = device.command_encoder().unwrap();
            dispatch_deepseek41_engram_gate_bf16(
                &mut encoder,
                &mut registry,
                &device,
                &stream,
                &kv,
                &weight,
                Some(&mask),
                &output,
                EPS,
            )
            .unwrap();
            encoder.commit_and_wait().unwrap();
            let want: &[u16] = bytemuck::cast_slice(expected.data());
            let got = output.as_slice::<u16>().unwrap();
            assert_eq!(got.len(), want.len());
            let mut per_lane = [0usize; 4];
            for (i, (&actual, &reference)) in got.iter().zip(want).enumerate() {
                if actual != reference {
                    let lane = i / 1024 % 4;
                    if per_lane[lane] == 0 {
                        eprintln!(
                            "{variant}.{layer} row={} lane={lane} col={} got={actual:04x} expected={reference:04x}",
                            i / 4096, i % 1024
                        );
                    }
                    per_lane[lane] += 1;
                    differences += 1;
                }
            }
            println!("{variant}.{layer}: 8 rows, BF16 differences by lane {per_lane:?}");
        }
    }
    println!("reference trace SHA-256 {TRACE_SHA256}");
    assert_origin(&registry);
    assert_eq!(differences, 0, "BF16 post-add drift in trace {TRACE_SHA256}");
}
