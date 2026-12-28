//! Routed IQ parity and bounded V4.1 main-model projection measurements.
//! CPU decoding is independently pinned by the dequant fixtures; the dot oracle
//! accumulates selected rows in F64, never expands the encoded expert bank.
//! Fixed bounds: MV 3.5e-4, half-staged MM 2e-3 times sum(abs(w*x)).
//! Example: `cargo test --release --locked --test iq_n3_experts iq_n4_v41_ -- --ignored --nocapture --test-threads=1`.
//! Substitute `iq_n5_v41_` for the IQ1_S gate.

#[path = "support/deepseek_expert.rs"]
mod support;
#[path = "support/expert_source_inputs.rs"]
mod source_inputs;

use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::{
    barrier_count, commit_count, dispatch_count, quantized_matmul_id_ggml_mv_with_policy,
    quantized_matmul_id_ggml_pooled_slotted_with_policy,
    quantized_matmul_id_ggml_pooled_with_policy, sync_count, CapturedNode, CommandEncoder,
    ComputeGraph, DType,
    ExpertMmSchedule, GgmlQuantizedMatmulIdParams, GgmlRoutingPolicy,
    GgmlTensorMmPreference, GgmlType, IdMmScratch, KernelPipelineOrigin, KernelRegistry,
    MlxBuffer, MlxDevice,
};
use sha2::{Digest, Sha256};
use std::time::Instant;
use support::Rng;

const N3: &[GgmlType] = &[GgmlType::IQ3_XXS, GgmlType::IQ2_S];
const N4: &[GgmlType] = &[GgmlType::IQ3_S, GgmlType::IQ2_XS, GgmlType::IQ2_XXS];
const N5: &[GgmlType] = &[GgmlType::IQ1_S, GgmlType::IQ1_M, GgmlType::Q1_0, GgmlType::Q2_0];
const MAIN: DeepSeek41Shape = DeepSeek41Shape::Main;
// Only one bank at a time, even with --include-ignored. Encoder counters are
// process-wide, so tail cases must not overlap the timed interval either.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
const MAX_BANK_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_PROCESS_BYTES: usize = 8 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct Shape {
    kind: GgmlType,
    n: usize,
    k: usize,
    experts: usize,
    top: usize,
    padding: usize,
}

impl Shape {
    fn row_bytes(self) -> usize { self.k / self.kind.block_values() as usize * self.kind.block_bytes() as usize }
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
        "IQ process budget: current RSS {rss}, planned extra {extra}, limit {MAX_PROCESS_BYTES}");
    eprintln!("IQ residency current_rss_bytes={rss} planned_extra_bytes={extra}");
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
            let mut scale = rng.scale_f16_bits(true);
            // IQ1_S has magnitudes as small as d/8. Keep those normal in
            // half staging by raising the lowest exponent from -12 to -11.
            if matches!(shape.kind, GgmlType::IQ1_S | GgmlType::IQ1_M) && scale & 0x7c00 == 3 << 10 {
                scale += 1 << 10;
            }
            if shape.kind == GgmlType::IQ1_M {
                // The scale occupies the top nibble of each of the four scale words.
                for word in 0..4 {
                    let high = &mut block[49 + 2 * word];
                    *high = (*high & 15) | (((scale >> (4 * word)) & 15) as u8) << 4;
                }
                continue;
            }
            block[..2].copy_from_slice(&scale.to_le_bytes());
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
            GgmlType::IQ3_S => "iq3_s",
            GgmlType::IQ2_XS => "iq2_xs",
            GgmlType::IQ2_XXS => "iq2_xxs",
            GgmlType::IQ1_S => "iq1_s",
            GgmlType::IQ1_M => "iq1_m",
            GgmlType::Q1_0 => "q1_0",
            GgmlType::Q2_0 => "q2_0",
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
    slotted: bool,
    input: MlxBuffer,
    ids: MlxBuffer,
    output: MlxBuffer,
    scratch: IdMmScratch,
    params: GgmlQuantizedMatmulIdParams,
}

impl Case {
    fn new(device: &MlxDevice, shape: Shape, tokens: usize, slotted: bool) -> Self {
        let top = shape.top;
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
        // A full MM tile of guard words also catches stores past a short MV tail.
        let len = tokens * top * shape.n + 64;
        let output = device.alloc_buffer(len * 4, DType::F32, vec![len]).unwrap();
        Self {
            shape, slotted, input, ids, output,
            scratch: IdMmScratch::alloc(device, shape.experts as u32, tokens as u32).unwrap(),
            params: GgmlQuantizedMatmulIdParams {
                n_tokens: tokens as u32, top_k: top as u32, n: shape.n as u32,
                k: shape.k as u32, n_experts: shape.experts as u32,
                expert_stride: shape.stride() as u64, ggml_type: shape.kind,
            },
        }
    }

    // A down-projection MV consumes one input per slot. Flatten only the
    // dispatch; keep the original top-k routes and oracle indexing intact.
    fn dispatch_params(&self, route: Route) -> GgmlQuantizedMatmulIdParams {
        if self.slotted && matches!(route, Route::Mv) {
            GgmlQuantizedMatmulIdParams {
                n_tokens: self.params.n_tokens * self.params.top_k,
                top_k: 1,
                ..self.params
            }
        } else {
            self.params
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
            Route::Mv => quantized_matmul_id_ggml_mv_with_policy(encoder, registry, device,
                &self.input, weight, &self.ids, &self.output, &self.dispatch_params(route), &policy),
            _ if self.slotted => quantized_matmul_id_ggml_pooled_slotted_with_policy(
                encoder, registry, device, &self.input, weight, &self.ids,
                &self.output, &mut self.scratch, &self.params, &policy),
            _ => quantized_matmul_id_ggml_pooled_with_policy(encoder, registry, device,
                &self.input, weight, &self.ids, &self.output, &mut self.scratch,
                &self.params, &policy),
        }.expect("IQ expert dispatch");
    }

    fn check_oracle(&self, weight: &MlxBuffer, route: Route, all: bool) {
        let raw = weight.as_slice::<u8>().unwrap();
        let input = self.input.as_slice::<f32>().unwrap();
        let ids = self.ids.as_slice::<u32>().unwrap();
        let (output, guard) = self.output.as_slice::<f32>().unwrap().split_at(ids.len() * self.shape.n);
        assert!(guard.iter().all(|v| v.to_bits() == f32::NAN.to_bits()), "output tail overrun");
        assert!(output.iter().all(|v| v.is_finite()), "{route:?} {:?}: non-finite or unwritten output", self.shape);
        let mut rows = support::sample_rows(ids.len(), if all { usize::MAX } else { 16 }, 0x0663);
        // Slot zero always uses the last expert. Token 33 starts its second tile.
        let last_shared = ids.len() - self.shape.top;
        if !rows.contains(&last_shared) {
            rows.push(last_shared);
        }
        let columns = if all { (0..self.shape.n).collect() } else { support::sample_columns(self.shape.n, 64) };
        let mut decoded = vec![0.0f32; self.shape.k];
        let mut worst = 0.0f64;
        for row in rows {
            let input_row = if self.slotted { row } else { row / self.shape.top };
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
                let error = (f64::from(value) - want).abs();
                assert!(error <= route.bound() * magnitude,
                    "{route:?} {:?} slotted={} row {row} expert {} column {column}: {value} vs {want}, error {error:e}, bound {} * {magnitude:e}",
                    self.shape, self.slotted, ids[row], route.bound());
                if magnitude > 0. { worst = worst.max(error / magnitude); }
            }
        }
        eprintln!("IQ oracle {:?} {route:?} tokens={} slotted={} worst_normalized_error={worst:e}",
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
    let identity = registry.pipeline_identity(name).expect("encoded pipeline identity");
    assert_eq!(identity.kernel_name, name);
    assert_eq!(identity.origin, expected, "{name} actual execution origin");
    if expected == KernelPipelineOrigin::RuntimeSource {
        let source = match route {
            Route::Mv => source_inputs::EXPERT_MV_SOURCE,
            Route::Simd => source_inputs::EXPERT_MM_SOURCE,
            Route::Tensor => source_inputs::EXPERT_TENSOR_MM_SOURCE,
        };
        let digest = hex::encode(Sha256::digest(source.as_bytes()));
        assert_eq!(identity.runtime_source_sha256.as_deref(), Some(digest.as_str()));
        assert!(identity.embedded_metallib_sha256.is_none());
    } else {
        assert!(identity.embedded_metallib_sha256.is_some());
        assert!(identity.runtime_source_sha256.is_none());
    }
    eprintln!("IQ pipeline {}", serde_json::to_string(&identity).unwrap());
}

fn completed_case(case: &mut Case, registry: &mut KernelRegistry, device: &MlxDevice,
                  weight: &MlxBuffer, route: Route, compact: bool, all: bool) {
    case.output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    let mut encoder = device.command_encoder().unwrap();
    // A cached tensor pipeline doesn't prove it was selected for this call.
    // Check the actual ordered map + consumer and execute those same nodes.
    encoder.start_capture();
    case.encode(&mut encoder, registry, device, weight, route, compact);
    let nodes = encoder.take_capture().expect("captured expert operation");
    let mut labels = nodes.iter().filter_map(|node| match node {
        CapturedNode::Dispatch { pipeline, .. } => Some(pipeline.label()),
        CapturedNode::Barrier => None,
    });
    if !matches!(route, Route::Mv) {
        let suffix = if compact { "c" } else { "" };
        let map = format!("kernel_mul_mm_id_map0{suffix}_ne20_{}", case.shape.top);
        assert_eq!(labels.next(), Some(map.as_str()), "expert schedule");
        check_origin(registry, &map, Route::Simd);
    }
    let kernel = route.kernel(case.shape.kind, compact);
    assert_eq!(labels.next(), Some(kernel.as_str()), "wrong expert consumer or fallback");
    assert_eq!(labels.next(), None, "unexpected extra dispatch");
    check_origin(registry, &kernel, route);
    ComputeGraph::from_nodes(nodes).encode_sequential(&mut encoder);
    encoder.commit_and_wait().expect("IQ GPU completion");
    case.check_oracle(weight, route, all);
}

fn tail_stride_and_slotted_parity(types: &[GgmlType], top: usize, route: Route) {
    let _guard = SERIAL.lock().unwrap();
    objc::rc::autoreleasepool(|| {
        let device = MlxDevice::new().expect("Metal device");
        let mut registry = KernelRegistry::new();
        for &kind in types {
            for n in [1, 7, 67] {
                let shape = Shape { kind, n, k: 768, experts: 11, top, padding: 64 };
                let weight = bank(&device, shape);
                let mut mv = Case::new(&device, shape, 2, false);
                completed_case(&mut mv, &mut registry, &device, &weight, Route::Mv, false, true);
                for slotted in [false, true] {
                    let mut mm = Case::new(&device, shape, 3, slotted);
                    completed_case(&mut mm, &mut registry, &device, &weight, route, false, true);
                    let uniform = mm.digest();
                    completed_case(&mut mm, &mut registry, &device, &weight, route, true, true);
                    assert_eq!(mm.digest(), uniform, "compact schedule changed output bits");
                }
            }
        }
    });
}

#[test]
fn iq_n3_tail_stride_and_slotted_parity() {
    tail_stride_and_slotted_parity(N3, 8, Route::Simd);
}

#[test]
fn iq_n4_tail_stride_and_slotted_parity() {
    tail_stride_and_slotted_parity(N4, MAIN.top_k(), Route::Simd);
}

#[test]
fn iq_n5_tail_stride_and_slotted_parity() {
    tail_stride_and_slotted_parity(N5, MAIN.top_k(), Route::Simd);
}

fn v41_projections(
    types: &[GgmlType],
    mut run: impl FnMut(&MlxDevice, &mut KernelRegistry, Shape, &MlxBuffer, bool),
) {
    let _guard = SERIAL.lock().unwrap();
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    for &kind in types {
        for down in [false, true] {
            objc::rc::autoreleasepool(|| {
                let hidden = MAIN.hidden_dim();
                let intermediate = MAIN.intermediate_dim();
                let (k, n) = if down { (intermediate, hidden) } else { (hidden, intermediate) };
                let shape = Shape { kind, n, k, experts: MAIN.experts(), top: MAIN.top_k(), padding: 0 };
                let weight = bank(&device, shape);
                run(&device, &mut registry, shape, &weight, down);
                check_residency_budget(0);
            });
        }
    }
}

fn v41_parity(types: &[GgmlType]) {
    // Tensor support is mandatory for the opt-in closure gate only.
    tail_stride_and_slotted_parity(types, MAIN.top_k(), Route::Tensor);
    v41_projections(types, |device, registry, shape, weight, down| {
        for tokens in [1, 4] {
            // Keep the shared-row MV on both matrix shapes and also exercise
            // the actual per-slot input layout for down projections.
            for slotted in [false, true].into_iter().filter(|&slotted| !slotted || down) {
                let mut mv = Case::new(device, shape, tokens, slotted);
                completed_case(&mut mv, registry, device, weight, Route::Mv, false, false);
            }
        }
        for slotted in [false, true] {
            let mut mm = Case::new(device, shape, 33, slotted);
            for route in [Route::Simd, Route::Tensor] {
                completed_case(&mut mm, registry, device, weight, route, false, false);
                let uniform = mm.digest();
                completed_case(&mut mm, registry, device, weight, route, true, false);
                assert_eq!(mm.digest(), uniform, "compact schedule changed output bits");
            }
        }
    });
}

#[test]
#[ignore = "serialized literal 384-expert banks; run with --test-threads=1 and measure peak RSS"]
fn iq_n3_v41_expert_parity() {
    v41_parity(N3);
}

#[test]
#[ignore = "literal V4.1 banks and tensor MM; measure peak RSS"]
fn iq_n4_v41_expert_parity() {
    v41_parity(N4);
}

#[test]
#[ignore = "literal V4.1 banks and tensor MM; measure peak RSS"]
fn iq_n5_v41_expert_parity() {
    v41_parity(N5);
}

fn v41_microbench(stage: &str, types: &[GgmlType]) {
    const WARMUPS: usize = 3;
    const SAMPLES: usize = 7;
    v41_projections(types, |device, registry, shape, weight, down| {
        for route in [Route::Mv, Route::Simd, Route::Tensor] {
            let compact = !matches!(route, Route::Mv);
            let tokens = if compact { 33 } else { 1 };
            let mut case = Case::new(device, shape, tokens, down);
            completed_case(&mut case, registry, device, weight, route, compact, false);
            for _ in 0..WARMUPS {
                let mut encoder = device.command_encoder().unwrap();
                case.encode(&mut encoder, registry, device, weight, route, compact);
                encoder.commit_and_wait().unwrap();
            }
            let before = (dispatch_count(), commit_count(), sync_count(), barrier_count());
            let mut wall = [0.0; SAMPLES];
            let mut gpu = [0.0; SAMPLES];
            for i in 0..SAMPLES {
                let start = Instant::now();
                let mut encoder = device.command_encoder().unwrap();
                case.encode(&mut encoder, registry, device, weight, route, compact);
                let (begin, end) = encoder.commit_wait_with_gpu_time().unwrap();
                wall[i] = start.elapsed().as_secs_f64() * 1e6;
                assert!(end.is_finite() && end > begin && begin > 0., "missing GPU timestamps");
                gpu[i] = (end - begin) * 1e6;
            }
            let dispatches = dispatch_count() - before.0;
            let commits = commit_count() - before.1;
            let syncs = sync_count() - before.2;
            let barriers = barrier_count() - before.3;
            assert_eq!(dispatches, SAMPLES as u64 * if compact { 2 } else { 1 });
            assert_eq!(commits, SAMPLES as u64);
            assert_eq!(syncs, SAMPLES as u64);
            case.check_oracle(weight, route, false);
            wall.sort_by(f64::total_cmp);
            gpu.sort_by(f64::total_cmp);
            let params = case.dispatch_params(route);
            let kernel = route.kernel(shape.kind, compact);
            // Nearest-rank p10 and p90 are the endpoints for seven samples.
            println!("{stage}_BENCH {}", serde_json::json!({
                "device": device.name(), "registry_id": device.registry_id(),
                "crate_version": env!("CARGO_PKG_VERSION"),
                "type": shape.kind, "n": shape.n, "k": shape.k,
                "experts": shape.experts, "top_k": shape.top, "tokens": tokens,
                "routed_rows": tokens * shape.top, "slotted": down,
                "dispatch_tokens": params.n_tokens, "dispatch_top_k": params.top_k,
                "route": format!("{route:?}"), "compact": compact,
                "kernel_identity": registry.pipeline_identity(&kernel).unwrap(),
                "encoded_bank_bytes": shape.bank_bytes(),
                "samples": SAMPLES, "warmups": WARMUPS,
                "wall_us_median": wall[3], "wall_us_p10": wall[0], "wall_us_p90": wall[6],
                "gpu_us_median": gpu[3], "gpu_us_p10": gpu[0], "gpu_us_p90": gpu[6],
                "dispatches": dispatches, "commits": commits, "syncs": syncs, "barriers": barriers,
            }));
            check_residency_budget(0);
        }
    });
}

#[test]
#[ignore = "bounded synthetic benchmark, serialized with literal expert-shape parity"]
fn iq_n3_v41_microbench() {
    v41_microbench("N3", N3);
}

#[test]
#[ignore = "literal V4.1 projection timings; measure peak RSS"]
fn iq_n4_v41_microbench() {
    v41_microbench("N4", N4);
}

#[test]
#[ignore = "literal V4.1 projection timings; measure peak RSS"]
fn iq_n5_v41_microbench() {
    v41_microbench("N5", N5);
}
