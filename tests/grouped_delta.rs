//! Public-consumer checks. No dependency on production CPU helpers or graph code.
use half::bf16;
use mlx_native::ops::grouped_delta::*;
use mlx_native::{
    CommandEncoder, DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice, MlxError,
};
use DType::{BF16, F32};

#[path = "grouped_delta/measure.rs"]
mod measure;
#[path = "grouped_delta/replay.rs"]
mod replay;

const H: usize = 2048;
const C: usize = 4 * H;
const R: usize = 256;
const D: usize = 128;
const V: usize = 32 * D;
const S: usize = V * D;

fn round(d: DType, x: f32) -> f32 {
    if d == BF16 {
        bf16::from_f32(x).to_f32()
    } else {
        x
    }
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn samples(n: usize, mut seed: u32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            ((seed >> 24) as i32 - 128) as f32 * scale / 128.0
        })
        .collect()
}
fn empty(dev: &MlxDevice, d: DType, shape: &[usize]) -> MlxBuffer {
    dev.alloc_buffer(
        shape.iter().product::<usize>() * d.size_of(),
        d,
        shape.to_vec(),
    )
    .unwrap()
}
fn upload(dev: &MlxDevice, d: DType, shape: &[usize], x: &[f32]) -> MlxBuffer {
    let mut b = empty(dev, d, shape);
    assert_eq!(x.len(), b.element_count());
    match d {
        F32 => b.as_logical_mut_slice::<f32>().unwrap().copy_from_slice(x),
        BF16 => {
            for (dst, &v) in b.as_logical_mut_slice::<bf16>().unwrap().iter_mut().zip(x) {
                *dst = bf16::from_f32(v);
            }
        }
        _ => panic!(),
    }
    b
}
fn read(b: &MlxBuffer) -> Vec<f32> {
    match b.dtype() {
        F32 => b.as_logical_slice::<f32>().unwrap().to_owned(),
        BF16 => b
            .as_logical_slice::<bf16>()
            .unwrap()
            .iter()
            .map(|v| v.to_f32())
            .collect(),
        _ => panic!(),
    }
}
fn view(b: &MlxBuffer, first: usize, shape: &[usize]) -> MlxBuffer {
    let stride = shape[1..].iter().product::<usize>();
    b.slice_view(
        (first * stride * b.dtype().size_of()) as u64,
        stride * shape[0],
    )
    .with_shape(shape.to_vec())
    .unwrap()
}
fn origin(reg: &KernelRegistry, d: DType, stages: &[&str]) {
    for stage in stages {
        let name = format!(
            "grouped_delta_{stage}_{}",
            if d == BF16 { "bf16" } else { "f32" }
        );
        let id = reg.pipeline_identity(&name).unwrap();
        let runtime = matches!(
            std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
            Ok("0" | "off" | "false")
        );
        assert_eq!(
            id.origin,
            if runtime {
                KernelPipelineOrigin::RuntimeSource
            } else {
                KernelPipelineOrigin::PrecompiledMetallib
            }
        );
        assert!(id.precise_fp32_math);
        println!("{}", serde_json::to_string(&id).unwrap());
    }
}
// Frozen same-mode site bounds, plus elementwise controls for wide arithmetic.
fn compare(site: &str, actual: &MlxBuffer, reference: &[f32]) {
    let got = read(actual);
    assert_eq!(got.len(), reference.len());
    let (mut err, mut norm, mut peak, mut scale) = (0f64, 0f64, 0f64, 0f64);
    for (j, (&x, &y)) in got.iter().zip(reference).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "{site}[{j}]: {x} {y}");
        let diff = (x as f64 - y as f64).abs();
        if actual.dtype() == F32 {
            assert!(
                diff <= 2e-6 + 1e-4 * (y as f64).abs(),
                "{site}[{j}]: {x} != {y}"
            );
        }
        err += diff * diff;
        norm += (y as f64).powi(2);
        peak = peak.max(diff);
        scale = scale.max((y as f64).abs());
    }
    let relative = |x: f64, y: f64| {
        if y == 0.0 {
            assert_eq!(x, 0.0);
            0.0
        } else {
            x / y
        }
    };
    let l2 = relative(err.sqrt(), norm.sqrt());
    let inf = relative(peak, scale);
    println!(
        "{site} n={} l2={l2:e} peak={inf:e} max_abs={peak:e}",
        got.len()
    );
    assert!(l2 <= 0.001 && inf <= 0.003, "{site} l2={l2} peak={inf}");
}
fn rms(d: DType, x: &[f32], w: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|&a| (a as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean as f32 + 1e-6).sqrt();
    x.iter()
        .zip(w)
        .map(|(&v, &weight)| round(d, v * inv * (1.0 + weight)))
        .collect()
}
fn linear(d: DType, x: &[f32], weight: &[f32]) -> Vec<f32> {
    weight
        .chunks_exact(x.len())
        .map(|row| {
            round(
                d,
                row.iter()
                    .zip(x)
                    .map(|(&w, &v)| w as f64 * v as f64)
                    .sum::<f64>() as f32,
            )
        })
        .collect()
}

#[test]
fn full_rank_read_write_and_separate_collapse() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for d in [BF16, F32] {
        let mut x = samples(4 * C, 1, 0.5);
        x[C..2 * C].fill(0.0);
        let w = samples(C, 2, 0.25);
        let down = samples(C * R, 3, 1.0 / 64.0);
        let up = samples(C * R, 4, 1.0 / 16.0);
        let coeff = samples(4 * C, 5, 1.0 / 64.0);
        let y = samples(4 * H, 6, 0.5);
        let input = upload(&dev, d, &[4, C], &x);
        let norm = upload(&dev, d, &[C], &w);
        let a = upload(&dev, d, &[R, C], &down);
        let b = upload(&dev, d, &[C, R], &up);
        let c = upload(&dev, d, &[4, C], &coeff);
        let branch = upload(&dev, d, &[4, H], &y);
        let z = empty(&dev, d, &[4, C]);
        let low = empty(&dev, d, &[4, R]);
        let mixed = empty(&dev, d, &[4, H]);
        let inject = empty(&dev, d, &[4, 4]);
        let written = empty(&dev, d, &[4, C]);
        let collapse = empty(&dev, d, &[4, H]);
        let rows = Rows {
            len: 4,
            first: 1,
            valid: 2,
        };
        let read_args = ResidualRead {
            input: &input,
            norm: &norm,
            down: &a,
            up: &b,
            injection: Some((&c, &inject)),
            normalized: &z,
            low: &low,
            mixed: &mixed,
        };
        let mut enc = dev.command_encoder().unwrap();
        dispatch_residual_read(&mut enc, &mut reg, &dev, rows, read_args).unwrap();
        enc.memory_barrier();
        dispatch_residual_write(
            &mut enc, &mut reg, &dev, rows, &input, &inject, &branch, &written,
        )
        .unwrap();
        enc.memory_barrier();
        dispatch_residual_read(
            &mut enc,
            &mut reg,
            &dev,
            rows,
            ResidualRead {
                injection: None,
                mixed: &collapse,
                ..read_args
            },
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        origin(&reg, d, &["norm", "down", "read", "write"]);
        let mut n = vec![0.; 4 * C];
        let mut u = vec![0.; 4 * R];
        let mut m = vec![0.; 4 * H];
        let mut f = vec![0.; 16];
        let mut out = vec![0.; 4 * C];
        for t in 1..=2 {
            let src = &mut n[t * C..(t + 1) * C];
            for s in 0..4 {
                let i = t * C + s * H;
                src[s * H..(s + 1) * H].copy_from_slice(&rms(
                    d,
                    &x[i..i + H],
                    &w[s * H..(s + 1) * H],
                ));
            }
            for (j, v) in linear(d, src, &down).into_iter().enumerate() {
                u[t * R + j] = round(d, v / 4. * sigmoid(v / 4.));
            }
            let gate = linear(d, &u[t * R..(t + 1) * R], &up);
            for (s, v) in linear(d, src, &coeff).into_iter().enumerate() {
                f[t * 4 + s] = 2. * round(d, sigmoid(v / 4.));
            }
            for i in 0..C {
                let j = t * H + i % H;
                m[j] += round(d, round(d, sigmoid(gate[i])) * src[i]) / 4.;
                out[t * C + i] = round(d, x[t * C + i] + round(d, y[j] * f[t * 4 + i / H]));
            }
        }
        m.iter_mut().for_each(|v| *v = round(d, *v));
        for (name, actual, expected) in [
            ("normalized", &z, &n),
            ("silu", &low, &u),
            ("inject", &inject, &f),
            ("mixed", &mixed, &m),
            ("collapse", &collapse, &m),
            ("written", &written, &out),
        ] {
            compare(name, actual, expected);
        }
        assert_eq!(read(&input), x);
        if d == BF16 {
            // Preserve both rounding boundaries through the next mixer,
            // including the inactive rows on either side of a live range.
            let joined = empty(&dev, d, &[4, C]);
            let coeff = empty(&dev, d, &[4, 4]);
            let prior = ResidualWrite {
                original: &input,
                injection: &inject,
                branch: &branch,
            };
            let args = ResidualRead {
                input: &written,
                injection: Some((&c, &coeff)),
                ..read_args
            };
            let mut enc = dev.command_encoder().unwrap();
            dispatch_residual_read(&mut enc, &mut reg, &dev, rows, args).unwrap();
            enc.commit_and_wait().unwrap();
            let reference = [&z, &low, &mixed, &coeff].map(read);
            let mut enc = dev.command_encoder().unwrap();
            assert!(dispatch_residual_fixed(
                &mut enc,
                &mut reg,
                &dev,
                rows,
                ResidualRead {
                    input: &input,
                    ..args
                },
                Some(prior)
            )
            .is_err());
            dispatch_residual_fixed(
                &mut enc,
                &mut reg,
                &dev,
                rows,
                ResidualRead {
                    input: &joined,
                    ..args
                },
                Some(prior),
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(read(&joined), read(&written));
            assert_eq!([&z, &low, &mixed, &coeff].map(read), reference);
            let mut enc = dev.command_encoder().unwrap();
            dispatch_residual_read_rows(&mut enc, &mut reg, &dev, rows, args).unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!([&z, &low, &mixed, &coeff].map(read), reference);
            assert_eq!(read(&input), x);
        }
    }
}

#[test]
fn ple_sign_zero_tiny_and_dilated_history() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let n = 13;
    for d in [F32, BF16] {
        let mut key = vec![0.; n * C];
        let mut q = vec![0.; n * C];
        for i in 0..n * 4 {
            key[i * H] = 1.;
            q[i * H] = [0., 1e-10, -0.25, 0.5][i % 4];
            q[i * H + 1] = 1.;
        }
        let v = samples(n * H, 7, 0.5);
        let wk = samples(C, 8, 0.25);
        let wq = samples(C, 9, 0.25);
        let wc = samples(C, 10, 0.25);
        let k = upload(&dev, d, &[n, C], &key);
        let query = upload(&dev, d, &[n, C], &q);
        let value = upload(&dev, d, &[n, H], &v);
        let nk = upload(&dev, d, &[C], &wk);
        let nq = upload(&dev, d, &[C], &wq);
        let nc = upload(&dev, d, &[C], &wc);
        let gated = empty(&dev, d, &[n, C]);
        let norm = empty(&dev, d, &[n, C]);
        let taps = samples(C * 4, 11, 0.25);
        let hist = samples(C * 9, 12, 0.5);
        let w = upload(&dev, d, &[C, 4], &taps);
        let tail = upload(&dev, d, &[C, 9], &hist);
        let out = empty(&dev, d, &[n, C]);
        let next = empty(&dev, d, &[C, 9]);
        let mut enc = dev.command_encoder().unwrap();
        let rows = Rows {
            len: n as u32,
            first: 1,
            valid: 11,
        };
        dispatch_ple_gate(
            &mut enc,
            &mut reg,
            &dev,
            rows,
            PleGate {
                key: &k,
                query: &query,
                value: &value,
                norm_key: &nk,
                norm_query: &nq,
                norm_conv: &nc,
                gated: &gated,
                normalized: &norm,
            },
        )
        .unwrap();
        enc.memory_barrier();
        dispatch_causal_conv(
            &mut enc,
            &mut reg,
            &dev,
            rows,
            CausalConv {
                input: &norm,
                weight: &w,
                ple_gated: Some(&gated),
                history: &tail,
                next_history: &next,
                output: &out,
            },
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        origin(&reg, d, &["ple", "conv"]);
        let mut expected = vec![0.; n * C];
        let mut normalized = vec![0.; n * C];
        for t in 1..12 {
            for stream in 0..4 {
                let i = t * C + stream * H;
                let s = stream * H;
                let a = rms(d, &key[i..i + H], &wk[s..s + H]);
                let b = rms(d, &q[i..i + H], &wq[s..s + H]);
                let dot = a.iter().zip(b).map(|(&x, y)| round(d, x * y)).sum::<f32>();
                let r = round(d, round(d, dot) / (H as f32).sqrt());
                let signed = if r == 0. {
                    0.
                } else {
                    r.signum() * round(d, r.abs().max(round(d, 1e-6)).sqrt())
                };
                let alpha = round(d, sigmoid(signed));
                for j in 0..H {
                    expected[i + j] = round(d, alpha * v[t * H + j]);
                }
                normalized[i..i + H].copy_from_slice(&rms(d, &expected[i..i + H], &wc[s..s + H]));
            }
        }
        compare("ple.gated", &gated, &expected);
        compare("ple.norm", &norm, &normalized);
        // Use the exact convolution inputs, isolating FIR error from norm error.
        let actual_norm = read(&norm);
        let mut result = read(&gated);
        let mut history = hist;
        for t in 1..12 {
            for j in 0..C {
                let h = &mut history[9 * j..9 * j + 9];
                let cur = actual_norm[t * C + j];
                let y = round(
                    d,
                    [h[0], h[3], h[6], cur]
                        .iter()
                        .zip(&taps[j * 4..])
                        .map(|(x, w)| x * w)
                        .sum(),
                );
                let i = t * C + j;
                result[i] = round(d, result[i] + round(d, y * sigmoid(y)));
                h.rotate_left(1);
                h[8] = cur;
            }
        }
        compare("ple.conv", &out, &result);
        if d == BF16 {
            let residual = upload(&dev, d, &[n, C], &samples(n * C, 456, 0.35));
            let mut expected = read(&residual);
            for (i, (v, dv)) in expected.iter_mut().zip(read(&out)).enumerate() {
                *v = if (1..12).contains(&(i / C)) {
                    round(d, *v + dv)
                } else {
                    0.
                };
            }
            let mut enc = dev.command_encoder().unwrap();
            dispatch_ple_accumulate(
                &mut enc,
                &mut reg,
                &dev,
                rows,
                CausalConv {
                    input: &norm,
                    weight: &w,
                    ple_gated: Some(&gated),
                    history: &tail,
                    next_history: &next,
                    output: &residual,
                },
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(read(&residual), expected);
        }
        assert_eq!(read(&next), history);
    }
}

// Independent scalar column updates from an explicit K-by-V state. No SIMD
// sharding, packed offset arithmetic, or production normalization helper.
fn reference_scan(d: DType, qkv: &[f32], g: &[f32], beta: &[f32], state: &mut [f32]) -> Vec<f32> {
    let mut result = Vec::with_capacity(qkv.len() / 2);
    for (t, row) in qkv.chunks_exact(C).enumerate() {
        let (q, kv) = row.split_at(H);
        let (k, v) = kv.split_at(H);
        let normalized = |x: &[f32]| {
            let norm = (x.iter().map(|&a| (a as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
            std::array::from_fn::<_, D, _>(|i| x[i] as f64 / norm)
        };
        for (pair, (qa, ka)) in q.chunks_exact(D).zip(k.chunks_exact(D)).enumerate() {
            let q = normalized(qa);
            let k = normalized(ka);
            for h in [pair * 2, pair * 2 + 1] {
                let s = &mut state[h * D * D..(h + 1) * D * D];
                let decay = (g[t * 32 + h] as f64).exp();
                let mut pred = [0f64; D];
                for (i, line) in s.chunks_exact_mut(D).enumerate() {
                    for j in 0..D {
                        line[j] = (line[j] as f64 * decay) as f32;
                        pred[j] += k[i] * line[j] as f64;
                    }
                }
                let mut y = [0f64; D];
                for (i, line) in s.chunks_exact_mut(D).enumerate() {
                    for j in 0..D {
                        let delta = (v[h * D + j] as f64 - pred[j]) * beta[t * 32 + h] as f64;
                        line[j] = (line[j] as f64 + k[i] * delta) as f32;
                        y[j] += line[j] as f64 * q[i];
                    }
                }
                result.extend(y.map(|v| round(d, (v / (D as f64).sqrt()) as f32)));
            }
        }
    }
    result
}

#[test]
fn grouped_scan_chunk_decode_and_accepted_prefix() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for d in [F32, BF16] {
        let mut inputs = samples(65 * C, 13, 0.25);
        for row in inputs.chunks_exact_mut(C) {
            for x in &mut row[..H * 2] {
                *x /= 2048.;
            }
        }
        inputs[..C].fill(0.0);
        let qkv = upload(&dev, d, &[65, C], &inputs);
        let a = samples(65 * 32, 14, 4.);
        let b = samples(65 * 32, 15, 2.);
        let log = samples(32, 16, 0.5);
        let bias = samples(32, 17, 0.25);
        let alpha = upload(&dev, d, &[65, 32], &a);
        let logits = upload(&dev, d, &[65, 32], &b);
        let aw = upload(&dev, d, &[32], &log);
        let bw = upload(&dev, d, &[32], &bias);
        let decay = empty(&dev, F32, &[65, 32]);
        let beta = empty(&dev, F32, &[65, 32]);
        let mut s = samples(S, 18, 0.03125);
        let initial = upload(&dev, F32, &[32, D, D], &s);
        let final_state = empty(&dev, F32, &[32, D, D]);
        let output = empty(&dev, d, &[65, 32, D]);
        let z = upload(&dev, d, &[65 * 32, D], &samples(65 * V, 19, 4.));
        let w = upload(&dev, d, &[D], &samples(D, 20, 1.));
        let gated = empty(&dev, d, &[65 * 32, D]);
        let mut enc = dev.command_encoder().unwrap();
        dispatch_delta_gates(
            &mut enc,
            &mut reg,
            &dev,
            Rows::full(65),
            DeltaGates {
                a: &alpha,
                b: &logits,
                a_log: &aw,
                dt_bias: &bw,
                log_decay: &decay,
                beta: &beta,
            },
        )
        .unwrap();
        enc.memory_barrier();
        let scan = DeltaScan {
            qkv: Qkv::Packed(&qkv),
            log_decay: &decay,
            beta: &beta,
            initial: &initial,
            state: &final_state,
            output: &output,
            capture: None,
        };
        dispatch_delta_scan(&mut enc, &mut reg, &dev, Rows::full(65), scan).unwrap();
        enc.memory_barrier();
        dispatch_output_gate(
            &mut enc,
            &mut reg,
            &dev,
            &output.with_shape(vec![65 * 32, D]).unwrap(),
            &z,
            &w,
            &gated,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        origin(&reg, d, &["gates", "scan", "gate"]);
        let expected_g: Vec<_> = a
            .iter()
            .enumerate()
            .map(|(i, x)| -log[i % 32].exp() * (x + bias[i % 32]).exp().ln_1p())
            .collect();
        let expected_beta: Vec<_> = b.iter().map(|&x| round(d, sigmoid(x))).collect();
        compare("log_decay", &decay, &expected_g);
        compare("beta", &beta, &expected_beta);
        let want = reference_scan(d, &inputs, &read(&decay), &read(&beta), &mut s);
        compare("updated state", &final_state, &s);
        compare("ordered reads", &output, &want);
        let z = read(&z);
        let w = read(&w);
        let mut expected = read(&output);
        for (r, head) in expected.chunks_exact_mut(D).enumerate() {
            let inv = 1. / (head.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-6).sqrt();
            for i in 0..D {
                head[i] = round(
                    d,
                    round(d, round(d, head[i] * inv) * w[i]) * sigmoid(z[r * D + i]),
                );
            }
        }
        compare("one-centered gate", &gated, &expected);
        let checkpoint = empty(&dev, F32, &[32, D, D]);
        let verify_end = empty(&dev, F32, &[32, D, D]);
        let tape = empty(&dev, F32, &[2, 32, D, D]);
        let split = empty(&dev, d, &[65, 32, D]);
        let run = |reg: &mut KernelRegistry,
                   start,
                   n,
                   src: &MlxBuffer,
                   dst: &MlxBuffer,
                   cap: Option<&MlxBuffer>,
                   rows| {
            let mut enc = dev.command_encoder().unwrap();
            dispatch_delta_grid(
                &mut enc,
                reg,
                &dev,
                rows,
                DeltaScan {
                    qkv: Qkv::Packed(&view(&qkv, start, &[n, C])),
                    log_decay: &view(&decay, start, &[n, 32]),
                    beta: &view(&beta, start, &[n, 32]),
                    initial: src,
                    state: dst,
                    output: &view(&split, start, &[n, 32, D]),
                    capture: cap,
                },
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        };
        run(&mut reg, 0, 63, &initial, &checkpoint, None, Rows::full(63));
        run(
            &mut reg,
            63,
            2,
            &checkpoint,
            &verify_end,
            Some(&tape),
            Rows::full(2),
        );
        let exact = |actual: &MlxBuffer, reference: &MlxBuffer| {
            let a = actual.as_logical_slice::<u8>().unwrap();
            let b = reference.as_logical_slice::<u8>().unwrap();
            assert_eq!(a.len(), b.len());
            assert_eq!(
                a.iter().zip(b).position(|(x, y)| x != y),
                None,
                "first different byte"
            );
        };
        exact(&split, &output);
        exact(&verify_end, &final_state);
        exact(&tape.slice_view((S * 4) as u64, S), &final_state);
        if d == BF16 {
            let short = empty(&dev, d, &[2, 32, D]);
            let end = empty(&dev, F32, &[32, D, D]);
            let mut enc = dev.command_encoder().unwrap();
            dispatch_delta_grid(
                &mut enc,
                &mut reg,
                &dev,
                Rows::full(2),
                DeltaScan {
                    qkv: Qkv::Packed(&view(&qkv, 63, &[2, C])),
                    log_decay: &view(&decay, 63, &[2, 32]),
                    beta: &view(&beta, 63, &[2, 32]),
                    initial: &checkpoint,
                    state: &end,
                    output: &short,
                    capture: None,
                },
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            exact(&end, &final_state);
            exact(&short, &view(&output, 63, &[2, 32, D]));
        }
        let accepted = tape.slice_view(0, S).with_shape(vec![32, D, D]).unwrap();
        run(&mut reg, 64, 1, &accepted, &checkpoint, None, Rows::full(1));
        exact(&checkpoint, &final_state);
        exact(&split, &output);
        // The first physical row is rejected padding, not a second update of
        // the already accepted token. Continue from its captured generation.
        run(
            &mut reg,
            63,
            2,
            &accepted,
            &verify_end,
            None,
            Rows {
                len: 2,
                first: 1,
                valid: 1,
            },
        );
        exact(&verify_end, &final_state);
        exact(
            &view(&split, 64, &[1, 32, D]),
            &view(&output, 64, &[1, 32, D]),
        );
        assert!(read(&view(&split, 63, &[1, 32, D]))
            .iter()
            .all(|x| *x == 0.));
        run(
            &mut reg,
            63,
            2,
            &checkpoint,
            &verify_end,
            Some(&tape),
            Rows {
                len: 2,
                first: 1,
                valid: 0,
            },
        );
        exact(&verify_end, &checkpoint);
        for i in 0..2 {
            exact(&tape.slice_view((i * S * 4) as u64, S), &checkpoint);
        }
        assert!(read(&split)[63 * V..].iter().all(|x| *x == 0.));
    }
}

#[test]
fn rejects_layout_alias_and_snapshot_overcommit_before_encoding() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut enc = dev.command_encoder().unwrap();
    let qkv = empty(&dev, BF16, &[1, C]);
    let gates = empty(&dev, F32, &[1, 32]);
    let state = empty(&dev, F32, &[32, D, D]);
    let next = empty(&dev, F32, &[32, D, D]);
    let out = empty(&dev, BF16, &[1, 32, D]);
    let args = DeltaScan {
        qkv: Qkv::Packed(&qkv),
        log_decay: &gates,
        beta: &gates,
        initial: &state,
        state: &next,
        output: &out,
        capture: None,
    };
    enc.start_capture();
    for rows in [
        Rows::full(0),
        Rows::full(MAX_ROWS + 1),
        Rows {
            len: 1,
            first: 1,
            valid: 1,
        },
        Rows::full(u32::MAX),
    ] {
        assert!(matches!(
            dispatch_delta_scan(&mut enc, &mut reg, &dev, rows, args),
            Err(MlxError::InvalidArgument(_))
        ));
    }
    let bad = empty(&dev, BF16, &[C + 1])
        .slice_view(2, C)
        .with_shape(vec![1, C])
        .unwrap();
    let axes = out.with_shape(vec![1, D, 32]).unwrap();
    for a in [
        DeltaScan {
            state: &state,
            ..args
        },
        DeltaScan {
            output: &axes,
            ..args
        },
        DeltaScan {
            qkv: Qkv::Packed(&bad),
            ..args
        },
    ] {
        assert!(matches!(
            dispatch_delta_scan(&mut enc, &mut reg, &dev, Rows::full(1), a),
            Err(MlxError::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        dispatch_delta_scan(
            &mut enc,
            &mut reg,
            &dev,
            Rows::full(1),
            DeltaScan {
                state: &out,
                ..args
            }
        ),
        Err(MlxError::UnsupportedDtype(_))
    ));
    assert!(matches!(
        dispatch_delta_scan(
            &mut enc,
            &mut reg,
            &dev,
            Rows::full(MAX_CAPTURE_ROWS + 1),
            DeltaScan {
                capture: Some(&state),
                ..args
            }
        ),
        Err(MlxError::InvalidArgument(_))
    ));
    let low = empty(&dev, BF16, &[1, R]);
    let mixed = empty(&dev, BF16, &[1, H]);
    let norm = empty(&dev, BF16, &[C]);
    let down = empty(&dev, BF16, &[R, C]);
    let up = empty(&dev, BF16, &[C, R]);
    let read = ResidualRead {
        input: &qkv,
        norm: &norm,
        down: &down,
        up: &up,
        injection: None,
        normalized: &qkv,
        low: &low,
        mixed: &mixed,
    };
    assert!(matches!(
        dispatch_residual_read(&mut enc, &mut reg, &dev, Rows::full(1), read),
        Err(MlxError::InvalidArgument(_))
    ));
    assert!(enc.take_capture().unwrap().is_empty());
}

#[test]
fn qkv_history_skips_padding_and_preserves_four_cache_positions() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for d in [F32, BF16] {
        let mut x = samples(5 * C, 21, 0.25);
        x[..C].fill(f32::NAN);
        x[4 * C..].fill(f32::NAN);
        let w = samples(4 * C, 22, 0.5);
        let mut h = samples(4 * C, 23, 0.5);
        let input = upload(&dev, d, &[5, C], &x);
        let weight = upload(&dev, d, &[C, 4], &w);
        let history = upload(&dev, d, &[C, 4], &h);
        let next_history = empty(&dev, d, &[C, 4]);
        let output = empty(&dev, d, &[5, C]);
        let mut enc = dev.command_encoder().unwrap();
        dispatch_causal_conv(
            &mut enc,
            &mut reg,
            &dev,
            Rows {
                len: 5,
                first: 1,
                valid: 3,
            },
            CausalConv {
                input: &input,
                weight: &weight,
                ple_gated: None,
                history: &history,
                next_history: &next_history,
                output: &output,
            },
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let mut expected = vec![0.; 5 * C];
        for t in 1..4 {
            for j in 0..C {
                let cache = &mut h[4 * j..4 * j + 4];
                cache.rotate_left(1);
                cache[3] = x[t * C + j];
                let y = round(d, cache.iter().zip(&w[4 * j..]).map(|(v, k)| v * k).sum());
                expected[t * C + j] = round(d, y * sigmoid(y));
            }
        }
        compare("qkv.conv", &output, &expected);
        assert_eq!(read(&next_history), h);
    }
}
