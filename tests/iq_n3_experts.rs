//! N3 routed IQ parity and bounded V4.1 projection measurements.
//! CPU decoding is independently pinned by iq_n3_dequant; the dot oracle
//! accumulates selected rows in F64, never expands the encoded expert bank.
//! Fixed bounds: MV 3.5e-4, half-staged MM 2e-3 times sum(abs(w*x)).

#[path = "support/deepseek_expert.rs"]
mod support;
#[path = "support/expert_source_inputs.rs"]
mod source_inputs;

use mlx_native::{
    barrier_count, commit_count, dispatch_count, quantized_matmul_id_ggml_mv_with_policy,
    quantized_matmul_id_ggml_pooled_slotted_with_policy,
    quantized_matmul_id_ggml_pooled_with_policy, sync_count, CommandEncoder, DType,
    ExpertMmSchedule, GgmlQuantizedMatmulIdParams, GgmlRoutingPolicy,
    GgmlTensorMmPreference, GgmlType, IdMmScratch, KernelPipelineOrigin, KernelRegistry,
    MlxBuffer, MlxDevice,
};
use sha2::{Digest, Sha256};
use std::time::Instant;
use support::Rng;

const TYPES: [GgmlType; 2] = [GgmlType::IQ3_XXS, GgmlType::IQ2_S];
const MAX_BANK_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_PROCESS_BYTES: usize = 8 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct Shape {
    kind: GgmlType,
    n: usize,
    k: usize,
    experts: usize,
    padding: usize,
}

impl Shape {
    fn row_bytes(self) -> usize { self.k / 256 * self.kind.block_bytes() as usize }
    fn matrix_bytes(self) -> usize { self.n * self.row_bytes() }
    fn stride(self) -> usize { self.matrix_bytes() + self.padding }
    fn bank_bytes(self) -> usize { (self.experts - 1) * self.stride() + self.matrix_bytes() }
}

fn check_residency_budget(extra: usize) {
    let result = std::process::Command::new("/bin/ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output().expect("read own process RSS");
    assert!(result.status.success());
    let rss = std::str::from_utf8(&result.stdout).unwrap().trim().parse::<usize>().unwrap() * 1024;
    assert!(rss.checked_add(extra).unwrap() <= MAX_PROCESS_BYTES,
        "N3 process budget: current RSS {rss}, planned extra {extra}, limit {MAX_PROCESS_BYTES}");
    eprintln!("N3 residency current_rss_bytes={rss} planned_extra_bytes={extra}");
}

fn bank(device: &MlxDevice, shape: Shape) -> MlxBuffer {
    let bytes = shape.bank_bytes();
    assert!(bytes <= MAX_BANK_BYTES);
    check_residency_budget(bytes + 64 * 1024 * 1024);
    let mut buffer = device.alloc_buffer(bytes, DType::U8, vec![bytes]).expect("encoded bank");
    let raw = buffer.as_mut_slice::<u8>().unwrap();
    let mut rng = Rng::new(0x0663_0000 + shape.kind.block_bytes() as u64);
    for chunk in raw.chunks_mut(8) {
        let word = rng.next_u64().to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
    for expert in 0..shape.experts {
        let start = expert * shape.stride();
        for block in raw[start..start + shape.matrix_bytes()].chunks_exact_mut(shape.kind.block_bytes() as usize) {
            block[..2].copy_from_slice(&rng.scale_f16_bits(true).to_le_bytes());
        }
    }
    check_residency_budget(0);
    buffer
}

#[derive(Clone, Copy, Debug)]
enum Route { Mv, Simd, Tensor }

impl Route {
    fn kernel(self, kind: GgmlType, compact: bool) -> String {
        let suffix = match kind {
            GgmlType::IQ3_XXS => "iq3_xxs",
            GgmlType::IQ2_S => "iq2_s",
            _ => unreachable!(),
        };
        match self {
            Self::Mv => format!("kernel_mul_mv_id_{suffix}_f32"),
            Self::Simd => format!("kernel_mul_mm_id_{suffix}_f32{}", if compact { "_c" } else { "" }),
            Self::Tensor => format!("kernel_mul_mm_id_{suffix}_tensor_f32{}", if compact { "_c" } else { "" }),
        }
    }
    fn bound(self) -> f64 { if matches!(self, Self::Mv) { 3.5e-4 } else { 2e-3 } }
}

struct Case {
    shape: Shape,
    top: usize,
    slotted: bool,
    input: MlxBuffer,
    ids: MlxBuffer,
    output: MlxBuffer,
    scratch: IdMmScratch,
    params: GgmlQuantizedMatmulIdParams,
}

impl Case {
    fn new(device: &MlxDevice, shape: Shape, tokens: usize, slotted: bool) -> Self {
        let top = 8;
        let rows = tokens * if slotted { top } else { 1 };
        let mut input = device.alloc_buffer(rows * shape.k * 4, DType::F32, vec![rows * shape.k]).unwrap();
        let mut rng = Rng::new(0x0663_5eed + tokens as u64);
        for value in input.as_mut_slice::<f32>().unwrap() { *value = rng.input_value(); }
        let mut ids = device.alloc_buffer(tokens * top * 4, DType::U32, vec![tokens * top]).unwrap();
        let routing = ids.as_mut_slice::<u32>().unwrap();
        for token in 0..tokens {
            let selected = &mut routing[token * top..(token + 1) * top];
            selected[0] = (shape.experts - 1) as u32;
            let mut next = token * 37;
            for slot in 1..top {
                loop {
                    let expert = (next % shape.experts) as u32;
                    next += 47;
                    if !selected[..slot].contains(&expert) { selected[slot] = expert; break; }
                }
            }
        }
        let output = device.alloc_buffer(tokens * top * shape.n * 4, DType::F32, vec![tokens * top * shape.n]).unwrap();
        Self {
            shape, top, slotted, input, ids, output,
            scratch: IdMmScratch::alloc(device, shape.experts as u32, tokens as u32).unwrap(),
            params: GgmlQuantizedMatmulIdParams {
                n_tokens: tokens as u32, top_k: top as u32, n: shape.n as u32,
                k: shape.k as u32, n_experts: shape.experts as u32,
                expert_stride: shape.stride() as u64, ggml_type: shape.kind,
            },
        }
    }

    fn encode(&mut self, encoder: &mut CommandEncoder, registry: &mut KernelRegistry,
              device: &MlxDevice, weight: &MlxBuffer, route: Route, compact: bool) {
        let policy = GgmlRoutingPolicy {
            expert_tensor_mm: if matches!(route, Route::Tensor) {
                GgmlTensorMmPreference::AutoProbe
            } else { GgmlTensorMmPreference::ForceSimd },
            expert_mm_threshold: 1,
            expert_mm_schedule: if compact { ExpertMmSchedule::CompactTiles } else { ExpertMmSchedule::UniformGrid },
            ..GgmlRoutingPolicy::default()
        };
        match route {
            Route::Mv => {
                assert!(!self.slotted);
                quantized_matmul_id_ggml_mv_with_policy(encoder, registry, device,
                    &self.input, weight, &self.ids, &self.output, &self.params, &policy)
            }
            _ if self.slotted => quantized_matmul_id_ggml_pooled_slotted_with_policy(
                encoder, registry, device, &self.input, weight, &self.ids,
                &self.output, &mut self.scratch, &self.params, &policy),
            _ => quantized_matmul_id_ggml_pooled_with_policy(encoder, registry, device,
                &self.input, weight, &self.ids, &self.output, &mut self.scratch,
                &self.params, &policy),
        }.expect("N3 expert dispatch");
    }

    fn check_oracle(&self, weight: &MlxBuffer, route: Route, all: bool) {
        let raw = weight.as_slice::<u8>().unwrap();
        let input = self.input.as_slice::<f32>().unwrap();
        let ids = self.ids.as_slice::<u32>().unwrap();
        let output = self.output.as_slice::<f32>().unwrap();
        let rows = support::sample_rows(ids.len(), if all { usize::MAX } else { 16 }, 0x0663);
        let columns = if all { (0..self.shape.n).collect() } else { support::sample_columns(self.shape.n, 16) };
        let mut decoded = vec![0.0f32; self.shape.k];
        let mut worst = 0.0f64;
        for row in rows {
            let input_row = if self.slotted { row } else { row / self.top };
            let x = &input[input_row * self.shape.k..(input_row + 1) * self.shape.k];
            for &column in &columns {
                let offset = ids[row] as usize * self.shape.stride() + column * self.shape.row_bytes();
                mlx_native::gguf::test_only_dequantize(
                    &raw[offset..offset + self.shape.row_bytes()], self.shape.kind, &mut decoded).unwrap();
                let mut want = 0.0f64;
                let mut magnitude = 0.0f64;
                for (&w, &x) in decoded.iter().zip(x) {
                    let product = f64::from(w) * f64::from(x);
                    want += product;
                    magnitude += product.abs();
                }
                let value = output[row * self.shape.n + column];
                assert!(value.is_finite(), "{route:?} {:?} row {row} column {column}: {value}", self.shape);
                let error = (f64::from(value) - want).abs();
                assert!(error <= route.bound() * magnitude,
                    "{route:?} {:?} slotted={} row {row} expert {} column {column}: {value} vs {want}, error {error:e}, bound {} * {magnitude:e}",
                    self.shape, self.slotted, ids[row], route.bound());
                if magnitude > 0. { worst = worst.max(error / magnitude); }
            }
        }
        eprintln!("N3 oracle {:?} {route:?} tokens={} slotted={} worst_normalized_error={worst:e}",
            self.shape, self.params.n_tokens, self.slotted);
    }

    fn digest(&self) -> String {
        hex::encode(Sha256::digest(bytemuck::cast_slice(self.output.as_slice::<f32>().unwrap())))
    }
}

fn check_origin(registry: &KernelRegistry, name: &str, route: Route) {
    let expected = match std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() {
        Ok("0" | "false" | "off") => KernelPipelineOrigin::RuntimeSource,
        _ => KernelPipelineOrigin::PrecompiledMetallib,
    };
    let source = match route {
        Route::Mv => source_inputs::EXPERT_MV_SOURCE,
        Route::Simd => source_inputs::EXPERT_MM_SOURCE,
        Route::Tensor => source_inputs::EXPERT_TENSOR_MM_SOURCE,
    };
    let source_digest = hex::encode(Sha256::digest(source.as_bytes()));
    let mut found = false;
    for (_, identity) in registry.cached_pipeline_identities() {
        let identity = identity.unwrap();
        if identity.kernel_name != name { continue; }
        found = true;
        assert_eq!(identity.origin, expected, "{name} actual execution origin");
        if expected == KernelPipelineOrigin::RuntimeSource {
            assert_eq!(identity.runtime_source_sha256.as_deref(), Some(source_digest.as_str()));
            assert!(identity.embedded_metallib_sha256.is_none());
        } else {
            assert!(identity.embedded_metallib_sha256.is_some());
            assert!(identity.runtime_source_sha256.is_none());
        }
        eprintln!("N3 pipeline {}", serde_json::to_string(identity).unwrap());
    }
    assert!(found, "dispatch did not compile the required consumer {name}; tensor fallback cannot satisfy tensor parity");
}

fn completed_case(case: &mut Case, registry: &mut KernelRegistry, device: &MlxDevice,
                  weight: &MlxBuffer, route: Route, compact: bool, all: bool) {
    case.output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    let mut encoder = device.command_encoder().unwrap();
    case.encode(&mut encoder, registry, device, weight, route, compact);
    encoder.commit_and_wait().expect("N3 GPU completion");
    check_origin(registry, &route.kernel(case.shape.kind, compact), route);
    case.check_oracle(weight, route, all);
}

#[test]
fn iq_n3_tail_stride_and_slotted_parity() {
    objc::rc::autoreleasepool(|| {
        let device = MlxDevice::new().expect("Metal device");
        let mut registry = KernelRegistry::new();
        for kind in TYPES {
            for n in [1, 7, 67] {
                let shape = Shape { kind, n, k: 768, experts: 11, padding: 64 };
                let weight = bank(&device, shape);
                let mut mv = Case::new(&device, shape, 2, false);
                completed_case(&mut mv, &mut registry, &device, &weight, Route::Mv, false, true);
                for slotted in [false, true] {
                    let mut mm = Case::new(&device, shape, 3, slotted);
                    completed_case(&mut mm, &mut registry, &device, &weight, Route::Simd, false, true);
                    let uniform = mm.digest();
                    completed_case(&mut mm, &mut registry, &device, &weight, Route::Simd, true, true);
                    assert_eq!(mm.digest(), uniform, "compact schedule changed output bits");
                }
            }
        }
    });
}

#[test]
#[ignore = "serialized literal 384-expert banks; run with --test-threads=1 and measure peak RSS"]
fn iq_n3_v41_expert_parity() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    for kind in TYPES {
        for (k, n) in [(5120, 2304), (2304, 5120)] {
            objc::rc::autoreleasepool(|| {
                let shape = Shape { kind, n, k, experts: 384, padding: 0 };
                let weight = bank(&device, shape);
                for tokens in [1, 4] {
                    let mut mv = Case::new(&device, shape, tokens, false);
                    completed_case(&mut mv, &mut registry, &device, &weight, Route::Mv, false, false);
                }
                for slotted in [false, true] {
                    let mut mm = Case::new(&device, shape, 33, slotted);
                    for route in [Route::Simd, Route::Tensor] {
                        completed_case(&mut mm, &mut registry, &device, &weight, route, false, false);
                        let uniform = mm.digest();
                        completed_case(&mut mm, &mut registry, &device, &weight, route, true, false);
                        assert_eq!(mm.digest(), uniform, "compact schedule changed output bits");
                    }
                }
                check_residency_budget(0);
            });
        }
    }
}

#[test]
#[ignore = "bounded synthetic benchmark, serialized with literal expert-shape parity"]
fn iq_n3_v41_microbench() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    for kind in TYPES {
        for (k, n) in [(5120, 2304), (2304, 5120)] {
            objc::rc::autoreleasepool(|| {
                let shape = Shape { kind, n, k, experts: 384, padding: 0 };
                let weight = bank(&device, shape);
                for route in [Route::Mv, Route::Simd, Route::Tensor] {
                    let compact = !matches!(route, Route::Mv);
                    let mut case = Case::new(&device, shape,
                        if matches!(route, Route::Mv) { 1 } else { 33 }, false);
                    completed_case(&mut case, &mut registry, &device, &weight, route, compact, false);
                    for _ in 0..3 {
                        let mut encoder = device.command_encoder().unwrap();
                        case.encode(&mut encoder, &mut registry, &device, &weight, route, compact);
                        encoder.commit_and_wait().unwrap();
                    }
                    let before = (dispatch_count(), commit_count(), sync_count(), barrier_count());
                    let mut wall = Vec::with_capacity(7);
                    let mut gpu = Vec::with_capacity(7);
                    for _ in 0..7 {
                        let mut encoder = device.command_encoder().unwrap();
                        let start = Instant::now();
                        case.encode(&mut encoder, &mut registry, &device, &weight, route, compact);
                        let (begin, end) = encoder.commit_wait_with_gpu_time().unwrap();
                        wall.push(start.elapsed().as_secs_f64() * 1e6);
                        assert!(end > begin && begin > 0., "missing GPU timestamps");
                        gpu.push((end - begin) * 1e6);
                    }
                    wall.sort_by(f64::total_cmp);
                    gpu.sort_by(f64::total_cmp);
                    println!("N3_BENCH {}", serde_json::json!({
                        "type": kind, "n": n, "k": k, "experts": 384, "top_k": 8,
                        "tokens": case.params.n_tokens, "route": format!("{route:?}"),
                        "compact": compact, "encoded_bank_bytes": shape.bank_bytes(),
                        "samples": 7, "warmups": 3,
                        "wall_us_median": wall[3], "wall_us_p10": wall[0], "wall_us_p90": wall[6],
                        "gpu_us_median": gpu[3], "gpu_us_p10": gpu[0], "gpu_us_p90": gpu[6],
                        "dispatches": dispatch_count() - before.0, "commits": commit_count() - before.1,
                        "syncs": sync_count() - before.2, "barriers": barrier_count() - before.3,
                    }));
                    case.check_oracle(&weight, route, false);
                    check_residency_budget(0);
                }
            });
        }
    }
}
