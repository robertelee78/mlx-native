//! V4.1 ratio-two no-APE pooling CPU oracle and serial/chunk state equivalence.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_compressor::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
fn fp(device: &MlxDevice, data: &[f32], shape: Vec<usize>) -> MlxBuffer {
    let mut b = device
        .alloc_buffer(data.len() * 4, DType::F32, shape)
        .unwrap();
    b.as_mut_slice::<f32>().unwrap().copy_from_slice(data);
    b
}
fn bf(device: &MlxDevice, n: usize, shape: Vec<usize>, value: bf16) -> MlxBuffer {
    let mut b = device.alloc_buffer(n * 2, DType::BF16, shape).unwrap();
    b.as_mut_slice::<u16>().unwrap().fill(value.to_bits());
    b
}
fn oracle(
    kv: &[f32],
    score: &[f32],
    norm: &[f32],
    batch: usize,
    total: usize,
    dim: usize,
    epsilon: f32,
) -> Vec<bf16> {
    let mut output = Vec::new();
    for b in 0..batch {
        for pair in 0..total / 2 {
            let mut pooled = vec![0.0; dim];
            for f in 0..dim {
                let a = (b * total + pair * 2) * dim + f;
                let c = a + dim;
                let m = score[a].max(score[c]);
                let x = (score[a] - m).exp();
                let y = (score[c] - m).exp();
                pooled[f] = bf16::from_f32(kv[a] * (x / (x + y)) + kv[c] * (y / (x + y))).to_f32();
            }
            let variance = pooled.iter().map(|x| x * x).sum::<f32>() / dim as f32;
            let scale = (variance + epsilon).sqrt().recip();
            output.extend(
                pooled
                    .iter()
                    .zip(norm)
                    .map(|(x, w)| bf16::from_f32(x * scale * w)),
            );
        }
    }
    output
}
struct ResultState {
    cache: Vec<u16>,
    kv: Vec<f32>,
    score: Vec<f32>,
}
#[allow(clippy::too_many_arguments)]
fn execute(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    kv: &[f32],
    score: &[f32],
    norm: &[f32],
    batch: usize,
    dim: usize,
    chunks: &[usize],
) -> ResultState {
    let total: usize = chunks.iter().sum();
    let cache_len = total / 2 + 1;
    let state = fp(device, &vec![7.0; batch * 2 * dim], vec![batch, 2, dim]);
    let gate = fp(device, &vec![7.0; batch * 2 * dim], vec![batch, 2, dim]);
    let cache = bf(
        device,
        batch * cache_len * dim,
        vec![batch, cache_len, dim],
        bf16::from_f32(9.0),
    );
    let norm = fp(device, norm, vec![dim]);
    let mut start = 0;
    for &seq in chunks {
        let mut input = Vec::new();
        let mut scores = Vec::new();
        for b in 0..batch {
            let from = (b * total + start) * dim;
            input.extend_from_slice(&kv[from..from + seq * dim]);
            scores.extend_from_slice(&score[from..from + seq * dim]);
        }
        let input = fp(device, &input, vec![batch, seq, dim]);
        let scores = fp(device, &scores, vec![batch, seq, dim]);
        let p = DeepSeek41CompressorParams {
            batch: batch as u32,
            seq_len: seq as u32,
            start_pos: start as u32,
            ratio: 2,
            head_dim: dim as u32,
            cache_len: cache_len as u32,
            epsilon: 1e-6,
            write_cache: 1,
        };
        let out = bf(
            device,
            batch * p.output_slots() * dim,
            vec![batch, p.output_slots(), dim],
            bf16::from_f32(8.0),
        );
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_compressor(
            &mut enc, registry, device, &input, &scores, &norm, &state, &gate, &out, &cache, &p,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let out = out.as_slice::<u16>().unwrap();
        let cache_values = cache.as_slice::<u16>().unwrap();
        for b in 0..batch {
            if p.output_count() == 0 {
                assert!(out[b * dim..(b + 1) * dim].iter().all(|&v| v == 0));
            } else {
                let first = (b * cache_len + start / 2) * dim;
                assert_eq!(
                    &out[b * p.output_slots() * dim..(b + 1) * p.output_slots() * dim],
                    &cache_values[first..first + p.output_count() * dim]
                );
            }
        }
        // Every state slot is the most recent token with that parity, including
        // inactive slots reset by a new position-zero transaction.
        for b in 0..batch {
            for slot in 0..2 {
                for f in 0..dim {
                    let last = (start + seq - 1) as isize;
                    let row = if last as usize % 2 == slot {
                        last
                    } else {
                        last - 1
                    };
                    let target = (b * 2 + slot) * dim + f;
                    if row < 0 {
                        assert_eq!(state.as_slice::<f32>().unwrap()[target], 0.0);
                        assert_eq!(gate.as_slice::<f32>().unwrap()[target], f32::NEG_INFINITY);
                    } else {
                        let source = (b * total + row as usize) * dim + f;
                        assert_eq!(
                            state.as_slice::<f32>().unwrap()[target].to_bits(),
                            kv[source].to_bits()
                        );
                        assert_eq!(
                            gate.as_slice::<f32>().unwrap()[target].to_bits(),
                            score[source].to_bits()
                        );
                    }
                }
            }
        }
        start += seq;
    }
    ResultState {
        cache: cache.as_slice::<u16>().unwrap().to_vec(),
        kv: state.as_slice::<f32>().unwrap().to_vec(),
        score: gate.as_slice::<f32>().unwrap().to_vec(),
    }
}
#[test]
fn odd_prefill_no_output_and_incremental_pair_transitions_match_cpu() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for dim in [128, 512] {
        for total in [1, 2, 3, 9] {
            let batch = 2;
            let kv = (0..batch * total * dim)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
                .collect::<Vec<_>>();
            let scores = (0..kv.len())
                .map(|i| ((i * 19 % 67) as f32 - 33.0) * 0.021)
                .collect::<Vec<_>>();
            let norm = (0..dim)
                .map(|i| 1.0 + (i % 7) as f32 / 32.0)
                .collect::<Vec<_>>();
            let full = execute(
                &device,
                &mut registry,
                &kv,
                &scores,
                &norm,
                batch,
                dim,
                &[total],
            );
            let serial = execute(
                &device,
                &mut registry,
                &kv,
                &scores,
                &norm,
                batch,
                dim,
                &vec![1; total],
            );
            assert_eq!(full.cache, serial.cache);
            assert_eq!(full.kv, serial.kv);
            assert_eq!(full.score, serial.score);
            if total == 9 {
                for chunks in [&[1, 4, 1, 3][..], &[3, 2, 4][..], &[2, 4, 3][..]] {
                    let chunk = execute(
                        &device,
                        &mut registry,
                        &kv,
                        &scores,
                        &norm,
                        batch,
                        dim,
                        chunks,
                    );
                    assert_eq!(full.cache, chunk.cache);
                    assert_eq!(full.kv, chunk.kv);
                    assert_eq!(full.score, chunk.score);
                }
            }
            let expected = oracle(&kv, &scores, &norm, batch, total, dim, 1e-6);
            let cache_len = total / 2 + 1;
            for b in 0..batch {
                for i in 0..total / 2 * dim {
                    let actual = bf16::from_bits(full.cache[b * cache_len * dim + i]).to_f32();
                    let want = expected[b * (total / 2) * dim + i].to_f32();
                    let unit = want.abs().max(0.125) / 128.0;
                    assert!(
                        (actual - want).abs() <= unit,
                        "dim={dim} total={total} b={b} feature={i}: {actual} != {want}"
                    );
                }
                assert!(
                    full.cache[(b * cache_len + total / 2) * dim..(b + 1) * cache_len * dim]
                        .iter()
                        .all(|&x| x == bf16::from_f32(9.0).to_bits())
                );
            }
        }
    }
}
#[test]
fn pooled_bf16_boundary_precedes_rms_and_disabled_cache_is_untouched() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for dim in [128, 512] {
        // Gate magnitudes exercise stable softmax; pairs pool to values selected
        // around BF16 boundaries rather than already-rounded BF16 inputs.
        let values = (0..2 * dim)
            .map(|i| 0.2511 + (i % 13) as f32 * 0.0817)
            .collect::<Vec<_>>();
        let scores = (0..2 * dim)
            .map(|i| if i < dim { 1000.0 } else { 999.0 })
            .collect::<Vec<_>>();
        let norm_values = vec![1.0; dim];
        let expected = oracle(&values, &scores, &norm_values, 1, 2, dim, 1e-20);
        let input = fp(&device, &values, vec![1, 2, dim]);
        let scores = fp(&device, &scores, vec![1, 2, dim]);
        let norm = fp(&device, &norm_values, vec![dim]);
        let state = fp(&device, &vec![0.0; 2 * dim], vec![1, 2, dim]);
        let gates = fp(&device, &vec![f32::NEG_INFINITY; 2 * dim], vec![1, 2, dim]);
        let out = bf(&device, dim, vec![1, 1, dim], bf16::ZERO);
        // An unrelated one-element buffer is legal when cache writes are disabled.
        let cache = bf(&device, 1, vec![1], bf16::from_f32(7.0));
        let p = DeepSeek41CompressorParams {
            batch: 1,
            seq_len: 2,
            start_pos: 0,
            ratio: 2,
            head_dim: dim as u32,
            cache_len: 0,
            epsilon: 1e-20,
            write_cache: 0,
        };
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_compressor(
            &mut enc,
            &mut registry,
            &device,
            &input,
            &scores,
            &norm,
            &state,
            &gates,
            &out,
            &cache,
            &p,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(
            out.as_slice::<u16>().unwrap(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            cache.as_slice::<u16>().unwrap(),
            &[bf16::from_f32(7.0).to_bits()]
        );
    }
}

#[test]
fn recurrent_state_cannot_alias_projection_input() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let dim = 128;
    let input = fp(&device, &vec![1.0; 2 * dim], vec![1, 2, dim]);
    let scores = fp(&device, &vec![0.0; 2 * dim], vec![1, 2, dim]);
    let norm = fp(&device, &vec![1.0; dim], vec![dim]);
    let gates = fp(&device, &vec![0.0; 2 * dim], vec![1, 2, dim]);
    let out = bf(&device, dim, vec![1, 1, dim], bf16::ZERO);
    let cache = bf(&device, dim, vec![1, 1, dim], bf16::ZERO);
    let p = DeepSeek41CompressorParams {
        batch: 1,
        seq_len: 2,
        start_pos: 0,
        ratio: 2,
        head_dim: dim as u32,
        cache_len: 1,
        epsilon: 1e-20,
        write_cache: 1,
    };
    let mut enc = device.command_encoder().unwrap();
    let error = dispatch_deepseek41_compressor(
        &mut enc,
        &mut registry,
        &device,
        &input,
        &scores,
        &norm,
        &input,
        &gates,
        &out,
        &cache,
        &p,
    )
    .unwrap_err();
    assert!(error.to_string().contains("aliases"));
}

#[test]
fn served_pair_crosses_an_append_and_rounds_before_the_learned_scale() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut a = vec![0f32; 512];
    let mut b = a.clone();
    for j in 0..512 {
        a[j] = if j % 2 == 0 { 1. } else { 3. };
        b[j] = if j % 2 == 0 { 1. } else { 1. };
    }
    let zero = fp(&device, &[0.; 512], vec![1, 1, 512]);
    let weights: Vec<_> = (0..512).map(|j| 1. + (j % 128) as f32 / 128.).collect();
    let norm = fp(&device, &weights, vec![512]);
    let state = fp(&device, &[0.; 1024], vec![1, 2, 512]);
    let scores = fp(&device, &[0.; 1024], vec![1, 2, 512]);
    let out = bf(&device, 512, vec![1, 1, 512], bf16::NAN);
    let cache = bf(&device, 512, vec![1, 1, 512], bf16::NAN);
    for (start, values) in [a, b].iter().enumerate() {
        let kv = fp(&device, values, vec![1, 1, 512]);
        let p = DeepSeek41CompressorParams {
            batch: 1,
            seq_len: 1,
            start_pos: start as u32,
            ratio: 2,
            head_dim: 512,
            cache_len: 1,
            epsilon: 1e-20,
            write_cache: 1,
        };
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_pool(
            &mut enc,
            &mut registry,
            &device,
            &kv,
            &zero,
            &norm,
            &state,
            &scores,
            &out,
            &cache,
            &p,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        if start == 0 {
            assert!(out.as_slice::<u16>().unwrap().iter().all(|&x| x == 0));
            assert!(cache
                .as_slice::<u16>()
                .unwrap()
                .iter()
                .all(|&x| bf16::from_bits(x).is_nan()));
        }
    }
    let want: Vec<_> = weights
        .iter()
        .enumerate()
        .map(|(j, &w)| {
            let value = if j % 2 == 0 { 1. } else { 2. };
            let unit = bf16::from_f32(value / 2.5f32.sqrt());
            bf16::from_f32(unit.to_f32() * w).to_bits()
        })
        .collect();
    assert_eq!(out.as_slice::<u16>().unwrap(), want);
    assert_eq!(cache.as_slice::<u16>().unwrap(), want);
}
