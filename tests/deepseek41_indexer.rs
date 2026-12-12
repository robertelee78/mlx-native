//! V4.1 32-head score/selection, ratio-one/two causality and tiled parity.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_indexer::*;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};
use sha2::{Digest, Sha256};
const H: usize = 32;
const D: usize = 128;
const K: usize = 512;
fn bf(device: &MlxDevice, values: &[bf16], shape: Vec<usize>) -> MlxBuffer {
    let mut b = device
        .alloc_buffer(values.len() * 2, DType::BF16, shape)
        .unwrap();
    b.as_mut_slice::<u16>()
        .unwrap()
        .iter_mut()
        .zip(values)
        .for_each(|(d, s)| *d = s.to_bits());
    b
}
fn fp(device: &MlxDevice, values: &[f32], shape: Vec<usize>) -> MlxBuffer {
    let mut b = device
        .alloc_buffer(values.len() * 4, DType::F32, shape)
        .unwrap();
    b.as_mut_slice::<f32>().unwrap().copy_from_slice(values);
    b
}
fn params(queries: usize, keys: usize, start: usize, ratio: u32) -> DeepSeek41IndexerParams {
    DeepSeek41IndexerParams {
        batch: 1,
        query_len: queries as u32,
        kv_len: keys as u32,
        start_pos: start as u32,
        ratio,
        heads: 32,
        head_dim: 128,
        top_k: 512,
        offset: 17,
    }
}
#[derive(Clone, Copy)]
enum Route {
    Scalar,
    Bf16,
    Mma,
    Tiled,
}
fn run(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    q: &[bf16],
    kv: &[bf16],
    weights: &[f32],
    p: DeepSeek41IndexerParams,
    route: Route,
) -> (Vec<i32>, Vec<f32>) {
    let queries = p.query_len as usize;
    let keys = p.kv_len as usize;
    let q = bf(device, q, vec![1, queries, H, D]);
    let kv = bf(device, kv, vec![1, keys, D]);
    let weights = fp(device, weights, vec![1, queries, H]);
    let rows = if matches!(route, Route::Tiled) {
        queries.min(256)
    } else {
        queries
    };
    let scratch = fp(device, &vec![0.0; rows * keys], vec![1, rows, keys]);
    let n = deepseek41_indexer_topk_scratch_elements(1, rows, keys).unwrap();
    let top = device
        .alloc_buffer(n * 4, DType::I32, vec![1, rows, n / rows])
        .unwrap();
    let mut out = device
        .alloc_buffer(queries * 520 * 4, DType::I32, vec![1, queries, 520])
        .unwrap();
    out.as_mut_slice::<i32>().unwrap().fill(77);
    let mut encoder = device.command_encoder().unwrap();
    let dispatch = match route {
        Route::Scalar => dispatch_deepseek41_indexer_into,
        Route::Bf16 => dispatch_deepseek41_indexer_into_bf16,
        Route::Mma => dispatch_deepseek41_indexer_into_mma,
        Route::Tiled => dispatch_deepseek41_indexer_into_mma_tiled,
    };
    dispatch(
        &mut encoder,
        registry,
        device,
        &q,
        &kv,
        &weights,
        &scratch,
        &top,
        &out,
        520,
        4,
        &p,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    let mut result = Vec::with_capacity(queries * K);
    for row in out.as_slice::<i32>().unwrap().chunks_exact(520) {
        assert!(row[..4].iter().chain(&row[516..]).all(|&x| x == 77));
        result.extend_from_slice(&row[4..516]);
    }
    (result, scratch.as_slice::<f32>().unwrap().to_vec())
}
fn selected(scores: &[f32], valid: usize) -> Vec<i32> {
    let mut ids = (0..valid)
        .filter(|&k| scores[k].is_finite())
        .collect::<Vec<_>>();
    ids.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    ids.truncate(K);
    ids.sort_unstable();
    let mut result = ids.into_iter().map(|k| k as i32 + 17).collect::<Vec<_>>();
    result.resize(K, -1);
    result
}
#[test]
fn all_32_heads_dense_scores_match_cpu_and_causal_ratio_positions() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let queries = 9;
    let keys = 11;
    let q = (0..queries * H * D)
        .map(|i| bf16::from_f32(((i * 17 % 29) as f32 - 14.0) / 128.0))
        .collect::<Vec<_>>();
    let kv = (0..keys * D)
        .map(|i| bf16::from_f32(((i * 7 % 23) as f32 - 11.0) / 64.0))
        .collect::<Vec<_>>();
    let weights = (0..queries * H)
        .map(|i| ((i % 7) as f32 - 2.0) / 32.0)
        .collect::<Vec<_>>();
    for ratio in [1, 2] {
        let p = params(queries, keys, 2, ratio);
        let (actual, scores) = run(&device, &mut registry, &q, &kv, &weights, p, Route::Scalar);
        for row in 0..queries {
            let valid = (2 + row + 1) / ratio as usize;
            let mut expected = vec![f32::NEG_INFINITY; keys];
            for key in 0..valid {
                let mut total = 0.0;
                for head in 0..H {
                    let mut dot = 0.0f32;
                    for feature in 0..D {
                        dot += q[(row * H + head) * D + feature].to_f32()
                            * kv[key * D + feature].to_f32();
                    }
                    total += dot.max(0.0) * weights[row * H + head];
                }
                expected[key] = total;
                assert!(
                    (scores[row * keys + key] - total).abs() <= 1e-5,
                    "row={row} key={key}"
                );
            }
            assert!(scores[row * keys + valid..(row + 1) * keys]
                .iter()
                .all(|x| *x == f32::NEG_INFINITY));
            assert_eq!(&actual[row * K..(row + 1) * K], selected(&expected, valid));
        }
    }
}

#[test]
fn bf16_dense_scores_survive_selection_and_match_cpu_at_both_ratios() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let queries = 9;
    let keys = 11;
    // Dyadic inputs keep the CPU's serial F32 sums exact, independent of the
    // GPU reduction tree. The dot and weighted products need BF16 rounding.
    let q = (0..queries * H * D)
        .map(|i| bf16::from_f32(((i * 17 % 61) as f32 - 30.0) / 64.0))
        .collect::<Vec<_>>();
    let kv = (0..keys * D)
        .map(|i| bf16::from_f32(((i * 7 % 53) as f32 - 26.0) / 64.0))
        .collect::<Vec<_>>();
    let rne = |x| bf16::from_f32(x).to_f32();
    let weights = (0..queries * H)
        .map(|i| rne(((i * 13 % 97) as f32 - 37.0) / 2048.0))
        .collect::<Vec<_>>();
    for ratio in [1, 2] {
        let p = params(queries, keys, 0, ratio);
        let (actual, scores) = run(&device, &mut registry, &q, &kv, &weights, p, Route::Bf16);
        for row in 0..queries {
            let valid = (row + 1) / ratio as usize;
            let mut expected = vec![f32::NEG_INFINITY; keys];
            for key in 0..valid {
                let mut sum = 0.0;
                for head in 0..H {
                    let h = row * H + head;
                    let dot = (0..D)
                        .map(|d| q[h * D + d].to_f32() * kv[key * D + d].to_f32())
                        .sum::<f32>();
                    sum += rne(rne(dot).max(0.0) * weights[h]);
                }
                expected[key] = rne(sum);
            }
            assert_eq!(&scores[row * keys..(row + 1) * keys], expected);
            assert_eq!(&actual[row * K..(row + 1) * K], selected(&expected, valid));
        }
    }
}

#[test]
fn bf16_rounding_ties_across_topk_blocks_use_lower_index() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let keys = 1025;
    let mut q = vec![bf16::ZERO; H * D];
    q[0] = bf16::ONE;
    q[1] = bf16::ONE;
    q[D + 2] = bf16::ONE;
    q[2 * D + 3] = bf16::ONE;
    q[3 * D + 4] = bf16::ONE;
    let mut weights = vec![0.0; H];
    weights[..4].copy_from_slice(&[1.0, 1.0, 1.0078125, -1.0]);
    let mut kv = vec![bf16::ZERO; keys * D];
    for key in 0..K - 1 {
        kv[key * D] = bf16::from_f32(2.0);
    }
    kv[(K - 1) * D] = bf16::ONE;
    // Exactly halfway: key 1024's dot rounds down to tie key 511.
    kv[1024 * D] = bf16::ONE;
    kv[1024 * D + 1] = bf16::from_f32(1.0 / 256.0);
    // Probe each boundary independently below the selection cutoff.
    // Round the dot up to even before subtracting it back out.
    kv[K * D] = bf16::from_f32(1.0078125);
    kv[K * D + 1] = bf16::from_f32(1.0 / 256.0);
    kv[K * D + 4] = bf16::from_f32(1.015625);
    // (1 + 1/128)^2 rounds to 1 + 2/128 before head cancellation.
    kv[(K + 1) * D + 3] = bf16::from_f32(1.0078125);
    kv[(K + 1) * D + 4] = bf16::from_f32(1.015625);
    // The sum of two exact head contributions rounds down to even.
    kv[(K + 2) * D] = bf16::from_f32(0.5);
    kv[(K + 2) * D + 2] = bf16::from_f32(1.0 / 512.0);
    let p = params(1, keys, keys - 1, 1);
    let (actual, scores) = run(&device, &mut registry, &q, &kv, &weights, p, Route::Bf16);
    assert_eq!(&scores[K..K + 3], &[0.0, 0.0, 0.5]);
    assert_eq!(scores[1024], 1.0);
    assert_eq!(actual, (17..17 + K as i32).collect::<Vec<_>>());
    let (scalar, _) = run(&device, &mut registry, &q, &kv, &weights, p, Route::Scalar);
    assert_eq!(scalar[K - 1], 1024 + p.offset);

    // Run in separate processes with MLX_PRECOMPILED_METALLIB=1 and =0.
    let runtime = matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    );
    for name in [
        DEEPSEEK41_INDEXER_SCORE_RNE_KERNEL,
        DEEPSEEK41_INDEXER_TOPK_BLOCK_KERNEL,
        DEEPSEEK41_INDEXER_TOPK_MERGE_KERNEL,
        DEEPSEEK41_INDEXER_TOPK_FINALIZE_KERNEL,
    ] {
        let identity = registry.pipeline_identity(name).unwrap();
        if runtime {
            assert_eq!(identity.origin, KernelPipelineOrigin::RuntimeSource);
            assert_eq!(
                identity.runtime_source_sha256,
                Some(hex::encode(Sha256::digest(
                    DEEPSEEK41_INDEXER_SHADER_SOURCE.as_bytes()
                )))
            );
        } else {
            assert_eq!(identity.origin, KernelPipelineOrigin::PrecompiledMetallib);
        }
        println!("{}", serde_json::to_string(&identity).unwrap());
    }
}

#[test]
fn topk_block_ties_position_order_and_partial_tiles_match_cpu() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for ratio in [1, 2] {
        for keys in [511, 512, 513, 1023, 1024, 1025] {
            let queries = if keys == 1025 { 257 } else { 1 };
            let start = keys * ratio as usize - queries;
            let mut q = vec![bf16::ZERO; queries * H * D];
            for row in 0..queries {
                for head in 0..H {
                    q[(row * H + head) * D] = bf16::ONE;
                }
            }
            let mut kv = vec![bf16::ZERO; keys * D];
            let values = (0..keys)
                .map(|key| if key == 1024 { 32.0 } else { (key % 16) as f32 })
                .collect::<Vec<_>>();
            for key in 0..keys {
                kv[key * D] = bf16::from_f32(values[key]);
            }
            let weights = vec![1.0 / 32.0; queries * H];
            let p = params(queries, keys, start, ratio);
            let (scalar, _) = run(&device, &mut registry, &q, &kv, &weights, p, Route::Scalar);
            for route in [Route::Mma, Route::Tiled] {
                let (actual, _) = run(&device, &mut registry, &q, &kv, &weights, p, route);
                assert_eq!(actual, scalar);
                for row in 0..queries {
                    assert_eq!(
                        &actual[row * K..(row + 1) * K],
                        selected(&values, (start + row + 1) / ratio as usize)
                    );
                }
            }
            // At the 256/257 tile transition, one-row decode must agree exactly.
            if queries == 257 {
                for row in [0, 255, 256] {
                    let one = params(1, keys, start + row, ratio);
                    let (serial, _) = run(
                        &device,
                        &mut registry,
                        &q[row * H * D..(row + 1) * H * D],
                        &kv,
                        &weights[row * H..(row + 1) * H],
                        one,
                        Route::Scalar,
                    );
                    assert_eq!(&scalar[row * K..(row + 1) * K], serial);
                }
            }
        }
    }
}
#[test]
fn no_causal_key_and_invalid_candidates_emit_sentinels() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let q = vec![bf16::ONE; H * D];
    let mut kv = vec![bf16::ONE; 2 * D];
    kv[0] = bf16::NAN;
    let (empty, _) = run(
        &device,
        &mut registry,
        &q,
        &kv,
        &vec![1.0; H],
        params(1, 2, 0, 2),
        Route::Scalar,
    );
    assert!(empty.iter().all(|&x| x == -1));
    let (out, _) = run(
        &device,
        &mut registry,
        &q,
        &kv,
        &vec![1.0; H],
        params(1, 2, 3, 2),
        Route::Scalar,
    );
    assert_eq!(out[0], 18);
    assert!(out[1..].iter().all(|&x| x == -1));
}
#[test]
fn position_zero_prefill_equals_contiguous_chunks_and_serial_decode() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let queries = 17;
    let keys = 17;
    let mut q = vec![bf16::ZERO; queries * H * D];
    for row in 0..queries {
        for head in 0..H {
            q[(row * H + head) * D] = bf16::from_f32((row % 3 + 1) as f32);
        }
    }
    let mut kv = vec![bf16::ZERO; keys * D];
    for key in 0..keys {
        kv[key * D] = bf16::from_f32((key % 5) as f32);
    }
    let weights = vec![1.0 / 32.0; queries * H];
    for ratio in [1, 2] {
        let (whole, _) = run(
            &device,
            &mut registry,
            &q,
            &kv,
            &weights,
            params(queries, keys, 0, ratio),
            Route::Scalar,
        );
        for chunks in [vec![1; queries], vec![5, 12], vec![8, 1, 8]] {
            let mut start = 0;
            let mut actual = Vec::new();
            for rows in chunks {
                let (chunk, _) = run(
                    &device,
                    &mut registry,
                    &q[start * H * D..(start + rows) * H * D],
                    &kv,
                    &weights[start * H..(start + rows) * H],
                    params(rows, keys, start, ratio),
                    Route::Scalar,
                );
                actual.extend(chunk);
                start += rows;
            }
            assert_eq!(actual, whole);
        }
    }
}

#[test]
fn aliased_topk_workspace_rejects_before_dispatch() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let q = bf(&device, &vec![bf16::ZERO; H * D], vec![1, 1, H, D]);
    let kv = bf(&device, &vec![bf16::ZERO; 1024 * D], vec![1, 1024, D]);
    let weights = fp(&device, &vec![1.0; H], vec![1, 1, H]);
    let scratch = fp(&device, &vec![0.0; 1024], vec![1, 1, 1024]);
    let alias = scratch
        .view_dtype(DType::I32)
        .unwrap()
        .with_shape(vec![1, 1, 1024])
        .unwrap();
    let output = device
        .alloc_buffer(K * 4, DType::I32, vec![1, 1, K])
        .unwrap();
    let mut enc = device.command_encoder().unwrap();
    let error = dispatch_deepseek41_indexer_into(
        &mut enc,
        &mut registry,
        &device,
        &q,
        &kv,
        &weights,
        &scratch,
        &alias,
        &output,
        K,
        0,
        &params(1, 1024, 0, 2),
    )
    .unwrap_err();
    assert!(error.to_string().contains("aliases"));
}

#[test]
fn batch_two_matches_independent_scores_and_selection() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let queries = 2;
    let keys = 513;
    let mut q_values = vec![bf16::ZERO; 2 * queries * H * D];
    let mut kv_values = vec![bf16::ZERO; 2 * keys * D];
    let mut weight_values = vec![0.0; 2 * queries * H];
    for batch in 0..2 {
        for row in 0..queries {
            for head in 0..H {
                q_values[((batch * queries + row) * H + head) * D] =
                    bf16::from_f32(if batch == 0 { 1.0 } else { -1.0 });
                weight_values[(batch * queries + row) * H + head] =
                    if row == 0 { 1.0 / 32.0 } else { -1.0 / 32.0 };
            }
        }
        for key in 0..keys {
            kv_values[(batch * keys + key) * D] =
                bf16::from_f32(((key + batch * 7) % 31) as f32 - 15.0);
        }
    }
    let q = bf(&device, &q_values, vec![2, queries, H, D]);
    let kv = bf(&device, &kv_values, vec![2, keys, D]);
    let weights = fp(&device, &weight_values, vec![2, queries, H]);
    for ratio in [1, 2] {
        let p = DeepSeek41IndexerParams {
            batch: 2,
            ..params(queries, keys, keys * ratio as usize - queries, ratio)
        };
        let scratch = fp(
            &device,
            &vec![0.0; 2 * queries * keys],
            vec![2, queries, keys],
        );
        let n = deepseek41_indexer_topk_scratch_elements(2, queries, keys).unwrap();
        let top = device
            .alloc_buffer(n * 4, DType::I32, vec![2, queries, n / (2 * queries)])
            .unwrap();
        let mut out = device
            .alloc_buffer(2 * queries * 520 * 4, DType::I32, vec![2, queries, 520])
            .unwrap();
        out.as_mut_slice::<i32>().unwrap().fill(77);
        let mut encoder = device.command_encoder().unwrap();
        dispatch_deepseek41_indexer_into(
            &mut encoder,
            &mut registry,
            &device,
            &q,
            &kv,
            &weights,
            &scratch,
            &top,
            &out,
            520,
            4,
            &p,
        )
        .unwrap();
        encoder.commit_and_wait().unwrap();
        for batch in 0..2 {
            let (expected, expected_scores) = run(
                &device,
                &mut registry,
                &q_values[batch * queries * H * D..(batch + 1) * queries * H * D],
                &kv_values[batch * keys * D..(batch + 1) * keys * D],
                &weight_values[batch * queries * H..(batch + 1) * queries * H],
                DeepSeek41IndexerParams { batch: 1, ..p },
                Route::Scalar,
            );
            assert_eq!(
                &scratch.as_slice::<f32>().unwrap()
                    [batch * queries * keys..(batch + 1) * queries * keys],
                expected_scores
            );
            for row in 0..queries {
                let begin = (batch * queries + row) * 520;
                let values = &out.as_slice::<i32>().unwrap()[begin..begin + 520];
                assert!(values[..4].iter().chain(&values[516..]).all(|&x| x == 77));
                assert_eq!(&values[4..516], &expected[row * K..(row + 1) * K]);
            }
        }
    }
}
