//! Frozen official CPU oracles; no candidate GPU output influenced these values.
//! Run each origin in a separate process, without manual source registration:
//! MLX_PRECOMPILED_METALLIB=1 cargo test --test deepseek41_vision -- --nocapture
//! MLX_PRECOMPILED_METALLIB=0 cargo test --test deepseek41_vision -- --nocapture
#![cfg(target_vendor = "apple")]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use half::bf16;
use mlx_native::ops::deepseek41_vision::*;
use mlx_native::ops::ActivationPrecision;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};
use serde_json::Value;
use sha2::{Digest, Sha256};

const FIXTURE: &str = include_str!("fixtures/deepseek41_vision.json");
const FIXTURE_SHA: &str = "6954739f60e157f2751a6d4989c449fc68a718651bcb373694b29d57e68093fe";
const RECIPE: &str = include_str!("fixtures/deepseek41_vision_oracle.py");
const RECIPE_SHA: &str = "4884f70237e87a733d1e8e2c61832488280a6d5d952c8ecb1397f12db215ecb7";

fn fixture() -> Value {
    assert_eq!(hex::encode(Sha256::digest(FIXTURE.as_bytes())), FIXTURE_SHA);
    assert_eq!(hex::encode(Sha256::digest(RECIPE.as_bytes())), RECIPE_SHA);
    let value: Value = serde_json::from_str(FIXTURE).unwrap();
    assert_eq!(
        value["revision"],
        "08c8657f02291e11b6f6b63e0e16014f8e748518"
    );
    assert_eq!(
        value["vision_sha256"],
        "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c"
    );
    assert_eq!(value["torch"], "2.15.0");
    value
}

fn values(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

fn input(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 % 257) as i32 - 128) as f32 / 64.)
        .collect()
}

fn rounded(data: &[f32]) -> Vec<f32> {
    data.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
}

fn alloc(device: &MlxDevice, data: &[f32]) -> MlxBuffer {
    let mut buf = device
        .alloc_buffer(data.len() * 4, DType::F32, vec![data.len()])
        .unwrap();
    buf.as_mut_slice::<f32>().unwrap().copy_from_slice(data);
    buf
}

struct Guarded {
    root: MlxBuffer,
    view: MlxBuffer,
    n: usize,
}

impl Guarded {
    fn new(device: &MlxDevice, n: usize) -> Self {
        let mut root = device
            .alloc_buffer((n + 8) * 4, DType::F32, vec![n + 8])
            .unwrap();
        root.as_mut_slice::<f32>()
            .unwrap()
            .fill(f32::from_bits(0x7fa51234));
        let view = root.slice_view(16, n);
        Self { root, view, n }
    }

    fn read(&self) -> &[f32] {
        let data = self.root.as_slice::<f32>().unwrap();
        for &v in data[..4].iter().chain(data[self.n + 4..].iter()) {
            assert_eq!(
                v.to_bits(),
                0x7fa51234,
                "kernel wrote outside logical output view"
            );
        }
        self.view.as_logical_slice::<f32>().unwrap()
    }
}

fn identity(registry: &KernelRegistry, name: &str, source: &str, precise: bool) {
    let witness = registry.pipeline_identity(name).unwrap();
    let runtime = matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    );
    assert_eq!(witness.precise_fp32_math, precise);
    if runtime {
        assert_eq!(witness.origin, KernelPipelineOrigin::RuntimeSource);
        assert_eq!(
            witness.runtime_source_sha256,
            Some(hex::encode(Sha256::digest(source.as_bytes())))
        );
        assert_eq!(witness.embedded_metallib_sha256, None);
    } else {
        assert_eq!(
            witness.origin,
            KernelPipelineOrigin::PrecompiledMetallib,
            "missing AIR must not masquerade as precompiled proof"
        );
        assert_eq!(witness.runtime_source_sha256, None);
        assert_eq!(witness.embedded_metallib_sha256.as_ref().unwrap().len(), 64);
    }
    println!("{}", serde_json::to_string(&witness).unwrap());
}

// Frozen pre-GPU error budget: F32 trig receives a 1e-3 absolute envelope
// only at extreme dynamic coordinates (up to 3062), covering FP32 frequency
// range-reduction error; small-grid F32 is 2e-6. BF16 adds one output ULP.
// This does not permit a different pairing/layout or omitted producer rounding.
fn rope_close(actual: &[f32], expected: &[f32], bf: bool, extreme: bool) {
    assert_eq!(actual.len(), expected.len());
    let arithmetic = if extreme { 1e-3 } else { 2e-6 };
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let ulp = if bf {
            let bits = bf16::from_f32(e.abs()).to_bits();
            bf16::from_bits(bits + 1).to_f32() - e.abs()
        } else {
            0.0
        };
        assert!(
            a.is_finite() && (a - e).abs() <= arithmetic + ulp,
            "RoPE {i}: {a} != {e}"
        );
        if bf {
            assert_eq!(a.to_bits(), bf16::from_f32(a).to_f32().to_bits());
        }
    }
}

fn rope_case(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    h: u32,
    w: u32,
    start: u32,
    patches: u32,
    expected: &Value,
    bf: bool,
) {
    let original = input(patches as usize * 1024);
    let data = if bf { rounded(&original) } else { original };
    let x = alloc(device, &data);
    let y = Guarded::new(device, data.len());
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_vision_rope(
        &mut enc,
        registry,
        device.metal_device(),
        &x,
        &y.view,
        &DeepSeek41VisionRopeParams {
            grid_height: h,
            grid_width: w,
            heads: 16,
            head_dim: 64,
            patch_start: start,
            patch_count: patches,
            theta: 10000.,
        },
        if bf {
            ActivationPrecision::Bf16
        } else {
            ActivationPrecision::F32
        },
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    rope_close(y.read(), &values(expected), bf, h.max(w) > 48);
}

#[test]
fn official_split_head_rope_real_heads_and_dynamic_corners() {
    let f = fixture();
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (mode, bf) in [("f32", false), ("bf16", true)] {
        rope_case(&device, &mut registry, 2, 3, 0, 6, &f["rope"][mode], bf);
        for edge in f["rope_edges"].as_array().unwrap() {
            rope_case(
                &device,
                &mut registry,
                edge["h"].as_u64().unwrap() as u32,
                edge["w"].as_u64().unwrap() as u32,
                edge["patch"].as_u64().unwrap() as u32,
                1,
                &edge[mode],
                bf,
            );
        }
    }
    identity(
        &registry,
        "deepseek41_vision_rope_f32",
        DEEPSEEK41_VISION_SHADER_SOURCE,
        true,
    );
}

// Independent CPU transcription of the official CHW-pad-unfold-transpose
// composition: build complete channel planes first, then enumerate windows.
fn cpu_unfold(h: usize, w: usize, c: usize, x: &[f32]) -> Vec<f32> {
    let ph = h.div_ceil(3) * 3;
    let pw = w.div_ceil(3) * 3;
    let mut chw = vec![0.; c * ph * pw];
    for channel in 0..c {
        for y in 0..h {
            for xx in 0..w {
                chw[(channel * ph + y) * pw + xx] = x[(y * w + xx) * c + channel];
            }
        }
    }
    let mut result = Vec::with_capacity(ph * pw * c);
    for y in (0..ph).step_by(3) {
        for xx in (0..pw).step_by(3) {
            for channel in 0..c {
                for dy in 0..3 {
                    result.extend_from_slice(
                        &chw[(channel * ph + y + dy) * pw + xx
                            ..(channel * ph + y + dy) * pw + xx + 3],
                    );
                }
            }
        }
    }
    result
}

fn f32_sha(data: &[f32]) -> String {
    let mut hash = Sha256::new();
    for value in data {
        hash.update(value.to_le_bytes());
    }
    hex::encode(hash.finalize())
}

#[test]
fn frozen_cpu_unfold_hashes_include_both_padding_axes() {
    let f = fixture();
    for case in f["unfold"].as_array().unwrap() {
        let h = case["h"].as_u64().unwrap() as usize;
        let w = case["w"].as_u64().unwrap() as usize;
        let x = rounded(&input(h * w * 1024));
        let expected = cpu_unfold(h, w, 1024, &x);
        assert_eq!(f32_sha(&expected), case["sha256"].as_str().unwrap());
    }
}

#[test]
fn padded_unfold_c1024_matches_official_bytes() {
    let f = fixture();
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for case in f["unfold"].as_array().unwrap() {
        let h = case["h"].as_u64().unwrap() as usize;
        let w = case["w"].as_u64().unwrap() as usize;
        let data = rounded(&input(h * w * 1024));
        let x = alloc(&device, &data);
        let y = Guarded::new(&device, h.div_ceil(3) * w.div_ceil(3) * 9216);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_vision_unfold3x3(
            &mut enc,
            &mut registry,
            device.metal_device(),
            &x,
            &y.view,
            h as u32,
            w as u32,
            1024,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(f32_sha(y.read()), case["sha256"].as_str().unwrap());
        assert_eq!(y.read(), cpu_unfold(h, w, 1024, &data));
    }
    identity(
        &registry,
        "deepseek41_vision_unfold3x3_f32",
        DEEPSEEK41_VISION_SHADER_SOURCE,
        true,
    );
}

#[test]
fn erf_gelu_5120_and_swiglu_2816_preserve_bf16_boundaries() {
    let f = fixture();
    let edge = values(&f["edge"]);
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (mode, bf) in [("f32", false), ("bf16", true)] {
        let edge = if bf { rounded(&edge) } else { edge.clone() };
        let data: Vec<_> = (0..5120).map(|i| edge[i % edge.len()]).collect();
        let x = alloc(&device, &data);
        let y = Guarded::new(&device, data.len());
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_vision_gelu(
            &mut enc,
            &mut registry,
            device.metal_device(),
            &x,
            &y.view,
            if bf {
                ActivationPrecision::Bf16
            } else {
                ActivationPrecision::F32
            },
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let expected = values(&f[format!("gelu_{mode}")]);
        for (i, &a) in y.read().iter().enumerate() {
            let e = expected[i % edge.len()];
            if bf {
                assert_eq!(a.to_bits(), e.to_bits(), "BF16 GELU {i}: {a} != {e}");
            } else {
                assert!(
                    a.is_finite() && (a - e).abs() <= 2e-6,
                    "F32 GELU {i}: {a} != {e}"
                );
            }
        }
    }
    let edge = rounded(&edge);
    let gate: Vec<_> = (0..2816).map(|i| edge[i % edge.len()]).collect();
    let up: Vec<_> = (0..2816)
        .map(|i| edge[(i + edge.len() - 7) % edge.len()])
        .collect();
    let g = alloc(&device, &gate);
    let u = alloc(&device, &up);
    let y = Guarded::new(&device, gate.len());
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_vision_swiglu_bf16(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &g,
        &u,
        &y.view,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let expected = values(&f["swiglu_bf16"]);
    for (i, &a) in y.read().iter().enumerate() {
        assert_eq!(
            a.to_bits(),
            expected[i % edge.len()].to_bits(),
            "BF16 SwiGLU {i}: {a}"
        );
    }
    identity(
        &registry,
        "deepseek41_vision_gelu_erf_f32",
        DEEPSEEK41_VISION_SHADER_SOURCE,
        true,
    );
    identity(
        &registry,
        "deepseek41_vision_swiglu_bf16_f32",
        DEEPSEEK41_VISION_SHADER_SOURCE,
        true,
    );
}

fn attention_case(causal: bool) {
    let f = fixture();
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let q = rounded(&input(16 * 5 * 64));
    let mut k = vec![0.; q.len()];
    let mut v = k.clone();
    for head in 0..16 {
        for pos in 0..5 {
            for d in 0..64 {
                k[(head * 5 + pos) * 64 + d] = q[(head * 5 + pos) * 64 + (d + 64 - 19) % 64];
                v[(head * 5 + pos) * 64 + d] = q[(head * 5 + (pos + 5 - 2) % 5) * 64 + d];
            }
        }
    }
    let to_bf16 = |data: &[f32]| {
        let mut b = device
            .alloc_buffer(data.len() * 2, DType::BF16, vec![data.len()])
            .unwrap();
        for (dst, &src) in b.as_mut_slice::<bf16>().unwrap().iter_mut().zip(data) {
            *dst = bf16::from_f32(src);
        }
        b
    };
    let qb = to_bf16(&q);
    let kb = to_bf16(&k);
    let vb = to_bf16(&v);
    let output = to_bf16(&vec![0.; q.len()]);
    let params = mlx_native::ops::flash_attn_prefill::FlashAttnPrefillParams {
        n_heads: 16,
        n_kv_heads: 16,
        head_dim: 64,
        seq_len_q: 5,
        seq_len_k: 5,
        batch: 1,
        scale: 0.125,
        do_causal: causal,
    };
    let mut enc = device.command_encoder().unwrap();
    mlx_native::ops::flash_attn_prefill::dispatch_flash_attn_prefill_bf16_d64_postscale(
        &mut enc,
        &device,
        &mut registry,
        &qb,
        &kb,
        &vb,
        None,
        &output,
        &params,
        mlx_native::ops::flash_attn_prefill::FlashAttnPrefillLayout::HeadMajor,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let expected = values(&f["attention"][if causal { "causal" } else { "full" }]);
    for (i, (&a, &e)) in output
        .as_slice::<bf16>()
        .unwrap()
        .iter()
        .zip(&expected)
        .enumerate()
    {
        // Frozen one-BF16-ULP allowance for reduction/softmax ordering;
        // compare quantized output, not a differently rounded score matrix.
        let ea = bf16::from_f32(e);
        assert!(
            a.is_finite() && a.to_bits().abs_diff(ea.to_bits()) <= 1,
            "SDPA causal={causal} {i}: {a} != {e}"
        );
    }
    let pipeline = registry
        .cached_pipeline_identities()
        .map(|(_, identity)| identity.unwrap())
        .find(|identity| identity.kernel_name == "flash_attn_prefill_bf16_d64_postscale")
        .unwrap();
    let expected_origin = if std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() == Ok("0") {
        KernelPipelineOrigin::RuntimeSource
    } else {
        KernelPipelineOrigin::PrecompiledMetallib
    };
    assert_eq!(pipeline.origin, expected_origin);
    assert!(!pipeline.precise_fp32_math);
    println!("{}", serde_json::to_string(pipeline).unwrap());
}

#[test]
fn bf16_attention_full_16_heads_d64_matches_official_sdpa() {
    attention_case(false);
}

#[test]
fn bf16_attention_causal_16_heads_d64_matches_official_sdpa() {
    attention_case(true);
}

#[test]
fn invalid_views_dimensions_and_overlap_fail_before_dispatch() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let x = alloc(&device, &vec![0.; 1024]);
    let y = Guarded::new(&device, 1024);
    let mut enc = device.command_encoder().unwrap();
    let mut p = DeepSeek41VisionRopeParams {
        grid_height: 1,
        grid_width: 1,
        heads: 16,
        head_dim: 64,
        patch_start: 0,
        patch_count: 1,
        theta: 10000.,
    };
    p.patch_start = 1;
    assert!(dispatch_deepseek41_vision_rope(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &y.view,
        &p,
        ActivationPrecision::F32
    )
    .is_err());
    p.patch_start = 0;
    p.grid_height = u32::MAX;
    p.grid_width = u32::MAX;
    assert!(dispatch_deepseek41_vision_rope(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &y.view,
        &p,
        ActivationPrecision::F32
    )
    .is_err());
    assert!(dispatch_deepseek41_vision_gelu(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &x,
        ActivationPrecision::Bf16
    )
    .is_err());
    assert!(dispatch_deepseek41_vision_swiglu_bf16(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &y.view,
        &y.view
    )
    .is_err());
    assert!(dispatch_deepseek41_vision_unfold3x3(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &y.view,
        1,
        1,
        1024
    )
    .is_err());
    let half_output = device
        .alloc_buffer(1024 * 2, DType::F16, vec![1024])
        .unwrap();
    assert!(dispatch_deepseek41_vision_gelu(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &half_output,
        ActivationPrecision::F32
    )
    .is_err());
}

#[test]
fn reused_f16_projector_matvec_preserves_bf16_activation_exponent_range() {
    // Real mm.1 geometry. An F16-staged activation matmul would overflow
    // these legal BF16 values; the existing F16-weight/F32-I/O API must not.
    use half::f16;
    use mlx_native::ops::dense_gemm::{dispatch_dense_matvec_f16w_f32io, DenseGemmF16Params};
    const K: usize = 9216;
    const N: usize = 5120;
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let data = rounded(
        &(0..K)
            .map(|i| 65536.0 + i as f32 * 512.0)
            .collect::<Vec<_>>(),
    );
    let x = alloc(&device, &data);
    let mut weights = device
        .alloc_buffer(N * K * 2, DType::F16, vec![N, K])
        .unwrap();
    let w = weights.as_mut_slice::<f16>().unwrap();
    w.fill(f16::ZERO);
    let mut expected = Vec::with_capacity(N);
    for row in 0..N {
        let column = row * 37 % K;
        let scale = if row % 2 == 0 { 0.5 } else { -0.25 };
        w[row * K + column] = f16::from_f32(scale);
        expected.push(data[column] * scale);
    }
    let y = Guarded::new(&device, N);
    let mut enc = device.command_encoder().unwrap();
    dispatch_dense_matvec_f16w_f32io(
        &mut enc,
        &mut registry,
        device.metal_device(),
        &x,
        &weights,
        &y.view,
        &DenseGemmF16Params {
            m: 1,
            n: N as u32,
            k: K as u32,
        },
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    assert_eq!(y.read(), expected);
    identity(
        &registry,
        "dense_matvec_f16w_f32io",
        include_str!("../src/shaders/dense_gemm.metal"),
        false,
    );
}
