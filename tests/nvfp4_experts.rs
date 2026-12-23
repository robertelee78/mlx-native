//! Ordinary public NVFP4 expert banks against an independent CPU decoder.
//!
//! The first test uses random banks of the Inkling 2 Mini shapes. The other
//! needs a public file and also prints timings:
//! `NVFP4_GGUF=model.gguf cargo test --release --test nvfp4_experts -- --ignored --nocapture`

#[path = "support/deepseek_expert.rs"]
mod support;

use mlx_native::gguf::GgufFile;
use mlx_native::{
    quantized_matmul_id_nvfp4, quantized_matmul_id_nvfp4_pooled, DType,
    GgmlQuantizedMatmulIdParams, GgmlRoutingPolicy, GgmlTensorMmPreference, GgmlType, IdMmScratch,
    KernelRegistry, MlxBuffer, MlxDevice,
};
use support::Rng;

/// Four E4M3 scales, then for each 16 values eight low and eight high nibbles.
fn decode(row: &[u8], outer: f32) -> Vec<f64> {
    const LEVEL: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let mut out = vec![0.; row.len() / 36 * 64];
    for (block, out) in row.chunks_exact(36).zip(out.chunks_exact_mut(64)) {
        for (i, value) in out.iter_mut().enumerate() {
            let (group, j) = (i / 16, i % 16);
            let code = block[4 + group * 8 + j % 8] >> (j / 8 * 4);
            let (e, m) = (i32::from(block[group] >> 3), f64::from(block[group] & 7));
            let scale = if e == 0 { m / 512. } else { (1. + m / 8.) * 2f64.powi(e - 7) };
            let sign = if code & 8 == 0 { 1. } else { -1. };
            *value = sign * LEVEL[usize::from(code & 7)] * scale * f64::from(outer);
        }
    }
    out
}

struct Bank {
    weight: MlxBuffer,
    outer: MlxBuffer,
    n: usize,
    k: usize,
    stride: usize,
}

fn buffer(d: &MlxDevice, ty: DType, len: usize) -> MlxBuffer {
    d.alloc_buffer(len * ty.size_of(), ty, vec![len]).unwrap()
}

/// Time and check `rows` tokens on one route. The down projection has one
/// input per selected expert, so its routes are flattened to top one.
fn run(d: &MlxDevice, r: &mut KernelRegistry, bank: &Bank, rows: usize, route: &str, samples: usize) {
    let down = bank.k == 1152;
    let experts = bank.outer.element_count();
    let mut rng = Rng::new(rows as u64);
    let mut ids = buffer(d, DType::U32, rows * 8);
    for (i, id) in ids.as_mut_slice::<u32>().unwrap().iter_mut().enumerate() {
        // Distinct within a token, in no particular order.
        *id = ((i % 8 * 47 + i / 8 * 13 + experts - 1) % experts) as u32;
    }
    let (tokens, top_k) = if down { (rows * 8, 1) } else { (rows, 8) };
    let mut input = buffer(d, DType::F32, tokens * bank.k);
    for x in input.as_mut_slice::<f32>().unwrap() {
        *x = rng.input_value();
    }
    let mut output = buffer(d, DType::F32, rows * 8 * bank.n + 64);
    output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    let params = GgmlQuantizedMatmulIdParams {
        n_tokens: tokens as u32,
        top_k,
        n: bank.n as u32,
        k: bank.k as u32,
        n_experts: experts as u32,
        expert_stride: bank.stride as u64,
        ggml_type: GgmlType::NVFP4,
    };
    let policy = GgmlRoutingPolicy {
        expert_mm_threshold: if route == "mv" { u32::MAX } else { 1 },
        expert_tensor_mm: if route == "tensor" {
            GgmlTensorMmPreference::AutoProbe
        } else {
            GgmlTensorMmPreference::ForceSimd
        },
        ..GgmlRoutingPolicy::default()
    };
    let mut scratch =
        IdMmScratch::alloc_with_top_k(d, experts as u32, tokens as u32, top_k).unwrap();
    let mut gpu = vec![];
    for _ in 0..samples {
        let mut e = d.command_encoder().unwrap();
        if route == "auto" {
            quantized_matmul_id_nvfp4(
                &mut e, r, d, &input, &bank.weight, &bank.outer, &ids, &output, &params,
            )
        } else {
            quantized_matmul_id_nvfp4_pooled(
                &mut e, r, d, &input, &bank.weight, &bank.outer, &ids, &output, &mut scratch,
                &params, &policy,
            )
        }
        .unwrap();
        let (start, end) = e.commit_wait_with_gpu_time().unwrap();
        gpu.push((end - start) * 1e6);
    }
    let fastest = gpu.into_iter().fold(f64::INFINITY, f64::min);
    let (raw, x) = (bank.weight.as_slice::<u8>().unwrap(), input.as_slice::<f32>().unwrap());
    let (ids, outer) = (ids.as_slice::<u32>().unwrap(), bank.outer.as_slice::<f32>().unwrap());
    let (out, tail) = output.as_slice::<f32>().unwrap().split_at(rows * 8 * bank.n);
    assert!(tail.iter().all(|v| v.is_nan()), "write past the output");
    assert!(out.iter().all(|v| v.is_finite()), "{route}: unwritten output");
    let row_bytes = bank.k / 64 * 36;
    let mut worst = 0f64;
    for row in support::sample_rows(rows * 8, 16, 7) {
        let x = &x[if down { row } else { row / 8 } * bank.k..][..bank.k];
        let expert = ids[row] as usize;
        for column in support::sample_columns(bank.n, 64) {
            let at = expert * bank.stride + column * row_bytes;
            let w = decode(&raw[at..at + row_bytes], outer[expert]);
            let (mut want, mut magnitude) = (0., 0.);
            for (w, &x) in w.iter().zip(x) {
                want += w * f64::from(x);
                magnitude += (w * f64::from(x)).abs();
            }
            let error = (f64::from(out[row * bank.n + column]) - want).abs();
            assert!(error <= if route == "mv" { 1e-6 } else { 2e-3 } * magnitude,
                "{route} rows {rows} row {row} column {column}: error {error:e} of {magnitude:e}");
            if magnitude > 0. { worst = worst.max(error / magnitude); }
        }
    }
    println!("{route:6} n={} k={} rows={rows} worst={worst:.1e} fastest_gpu_us={fastest:.1}", bank.n, bank.k);
}

#[test]
fn random_banks_match_their_decoded_weights_on_every_route() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut rng = Rng::new(40);
    for (n, k) in [(2304, 2304), (2304, 1152)] {
        let matrix = n * k / 64 * 36;
        let mut bank = Bank {
            weight: buffer(&d, DType::U8, 11 * matrix),
            outer: buffer(&d, DType::F32, 11),
            n, k,
            stride: matrix,
        };
        for block in bank.weight.as_mut_slice::<u8>().unwrap().chunks_exact_mut(36) {
            for word in block.chunks_mut(8) {
                word.copy_from_slice(&rng.next_u64().to_le_bytes()[..word.len()]);
            }
            for scale in &mut block[..4] { *scale %= 127; }
        }
        for (i, x) in bank.outer.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *x = 1e-3 * (i + 1) as f32;
        }
        for (rows, route) in [(1, "mv"), (1, "auto"), (4, "mv"), (33, "simd"), (33, "tensor"), (33, "auto")] {
            run(&d, &mut r, &bank, rows, route, 1);
        }
        if k == 2304 {
            // The up half of the joined bank, at its own offset.
            let up = Bank {
                weight: bank.weight.slice_view((matrix / 2) as u64, 11 * matrix - matrix / 2),
                outer: bank.outer.clone(),
                n: n / 2, k,
                stride: matrix,
            };
            run(&d, &mut r, &up, 2, "mv", 1);
            run(&d, &mut r, &up, 33, "tensor", 1);
        }
    }
}

#[test]
#[ignore = "needs a public NVFP4 file in NVFP4_GGUF"]
fn public_file_matches_its_decoded_weights() {
    let file = GgufFile::open(std::path::Path::new(&std::env::var("NVFP4_GGUF").unwrap())).unwrap();
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut names: Vec<_> = file.tensor_names().into_iter()
        .filter(|name| file.tensor_info(name).unwrap().ggml_type == GgmlType::NVFP4)
        .map(str::to_owned).collect();
    names.sort();
    assert!(!names.is_empty());
    println!("{} NVFP4 tensors", names.len());
    for (i, name) in names.iter().enumerate() {
        let info = file.tensor_info(name).unwrap().clone();
        let [experts, n, k] = info.shape[..] else { panic!("{name} {:?}", info.shape) };
        let scale = file.nvfp4_scale(name).unwrap();
        let mut outer = buffer(&d, DType::F32, experts);
        outer.as_mut_slice::<f32>().unwrap().copy_from_slice(&scale);
        let bank = Bank {
            weight: file.load_tensor_mapped(name, &d).unwrap(),
            outer, n, k,
            stride: info.byte_len / experts,
        };
        // The row reader applies the same factor to the same bytes.
        let rows = file.nvfp4_rows(name).unwrap();
        let (mut wire, mut values) = (vec![0; rows.row_bytes()], vec![0f32; k]);
        for (expert, row) in [(0, 0), (77, n / 2), (experts - 1, n - 1)] {
            rows.read_row(expert, row, &mut wire, &mut values).unwrap();
            for (&got, want) in values.iter().zip(decode(&wire, scale[expert])) {
                assert_eq!(got, want as f32, "{name} expert {expert} row {row}");
            }
        }
        // Every bank once; timings and all widths on the first two.
        if i < 2 {
            for rows in [1, 2, 4, 8, 33, 128, 512] {
                for route in ["mv", "simd", "tensor"] {
                    if rows > 1 || route == "mv" { run(&d, &mut r, &bank, rows, route, 9); }
                }
            }
        } else {
            run(&d, &mut r, &bank, 2, "mv", 1);
            run(&d, &mut r, &bank, 33, "tensor", 1);
        }
    }
}
