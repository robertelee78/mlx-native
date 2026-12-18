use super::*;
fn rms(row: &[f32]) -> Vec<f32> {
    let gain = (row.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / W as f64 + 1e-6)
        .sqrt()
        .recip() as f32;
    row.iter().map(|x| x * gain).collect()
}
fn depth(bank: &[Vec<f32>], q: &[f32]) -> Vec<f32> {
    let v = bank.iter().map(|x| rms(x)).collect::<Vec<_>>();
    let logits = v
        .iter()
        .map(|x| x.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / 48.)
        .collect::<Vec<_>>();
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights = logits.iter().map(|x| (x - peak).exp()).collect::<Vec<_>>();
    let denom = weights.iter().sum::<f32>();
    (0..W)
        .map(|i| {
            v.iter()
                .zip(&weights)
                .map(|(x, w)| x[i] * (w / denom))
                .sum()
        })
        .collect()
}

#[test]
fn previous_pass_bank_and_restored_local_stream_feed_distinct_gates() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(Attention::Local, 2, &[lane(400, 2), lane(2, 1)]).unwrap();
    let n = 4;
    let row = |j: usize, i: usize| {
        if i / W == 3 {
            f32::NAN
        } else {
            code(i / W, j, i % W, 0) * 1.17 + 0.002
        }
    };
    let prelude = f(&d, &[1, n, W], |i| row(0, i));
    let restart = f(&d, &[n, W], |i| row(1, i));
    let later = f(&d, &[1, n, W], |i| row(2, i));
    let previous = f(&d, &[n, W], |i| row(3, i));
    let attn_query = f(
        &d,
        &[1, W],
        |i| if i < 4 { code(0, 3, i, 1) * 16. } else { 0. },
    );
    let msg_query = f(&d, &[4, W], |i| {
        if i % W < 4 {
            code(i / W, 1, i % W, 0) * 13.
        } else {
            0.
        }
    });
    let state = buf(&d, DType::F32, &[1, n, W]);
    let messages = buf(&d, DType::F32, &[4, n, W]);
    let gamma = bf(&d, &[1, W], |i| 1. + (i % 3) as f32 / 8.);
    // A sparse rank-64 factorization makes the down/forget/gain order and
    // F32 promotion independently observable without another dense product.
    let down = bf(&d, &[3, 64, 2 * W], |i| {
        let stream = i / (64 * 2 * W);
        let rank = i / (2 * W) % 64;
        let col = i % (2 * W);
        if col == rank {
            0.25 + stream as f32 / 8.
        } else if col == W + rank + 7 {
            -0.5
        } else {
            0.
        }
    });
    let up = bf(&d, &[3, 2 * W, 64], |i| {
        let c = i / 64 % (2 * W);
        if i % 64 != c % 64 {
            0.
        } else if c < W {
            0.6875
        } else {
            -1.125
        }
    });
    let pair = buf(&d, DType::F32, &[3, n, 2 * W]);
    let mid = buf(&d, DType::F32, &[3, n, 64]);
    let qkv = messages
        .slice_view(0, 3 * n * W)
        .with_shape(vec![3, n, W])
        .unwrap();
    let m = Messages {
        mixed: &qkv,
        down: &down,
        forget_gain: &up,
        pair: &pair,
        mid: &mid,
    };
    let result = f(&d, &[3, n, W], |_| f32::NAN);
    let mut e = d.command_encoder().unwrap();
    batch
        .dispatch_depth(
            &mut e,
            &mut r,
            &d,
            Some(&prelude),
            &restart,
            &attn_query,
            &state,
        )
        .unwrap();
    batch
        .dispatch_depth(
            &mut e,
            &mut r,
            &d,
            Some(&later),
            &previous,
            &msg_query,
            &messages,
        )
        .unwrap();
    batch
        .dispatch_inputs(&mut e, &mut r, &d, &state, &gamma, Some(&m), &result)
        .unwrap();
    e.commit_and_wait().unwrap();
    origin(&r, "inkling_state_depth");
    origin(&r, "inkling_state_norm");
    origin(&r, "hf2q_dense_gemv_bf16_f32_r1_4");
    let mut expected_state = vec![0.; n * W];
    let mut expected_messages = vec![0.; 4 * n * W];
    let mut expected = vec![0.; 3 * n * W];
    for t in 0..3 {
        let src = |j| (0..W).map(|c| row(j, t * W + c)).collect::<Vec<_>>();
        let x = depth(&[src(0), src(1)], fs(&attn_query));
        let normalized = rms(&x);
        expected_state[t * W..(t + 1) * W].copy_from_slice(&x);
        let wrong = depth(&[src(2), src(3)], fs(&attn_query));
        assert!((wrong[0] - x[0]).abs() > 0.01);
        for s in 0..4 {
            let base = (s * n + t) * W;
            let msg = depth(&[src(2), src(3)], &fs(&msg_query)[s * W..(s + 1) * W]);
            expected_messages[base..base + W].copy_from_slice(&msg);
            if s == 3 {
                continue;
            }
            let y = rms(&msg);
            let mixed = (0..W)
                .map(|i| {
                    let col = i % 64;
                    let z = (0.25 + s as f32 / 8.) * normalized[col] - 0.5 * y[col + 7];
                    assert!((fs(&mid)[(s * n + t) * 64 + col] - z).abs() < 0.00001);
                    (1. - (z * 0.6875).tanh()) * x[i] + (-1.125 * z).tanh() * msg[i]
                })
                .collect::<Vec<_>>();
            for (i, value) in rms(&mixed).iter().enumerate() {
                expected[base + i] = b(value * bs(&gamma)[i].to_f32())
            }
        }
    }
    compare("restored live", &state, &expected_state);
    compare("message bank", &messages, &expected_messages);
    compare("message gates", &result, &expected);
    for stream in fs(&result).chunks_exact(n * W) {
        assert!(stream[3 * W..].iter().all(|x| *x == 0.))
    }
}

// The gate writes BF16 directly. Compare the final F32 bits against
// the same values explicitly widened before projection on every grid.
#[test]
fn gate_projection_matches_widened_inputs() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let (k, n) = (2304, 129);
    let w = bf(&d, &[n, k], |i| ((i * 73 % 1327) as f32 - 663.) / 917.);
    for rows in [1, 3, 4, 7, 8, 9, 127, 128] {
        let x = bf(&d, &[rows, k], |i| ((i * 127 % 1031) as f32 - 515.) / 107.);
        let wide = f(&d, &[rows, k], |i| bs(&x)[i].to_f32());
        let y = f(&d, &[rows, n], |_| f32::NAN);
        let want = f(&d, &[rows, n], |_| 0.);
        let mut e = d.command_encoder().unwrap();
        for (input, out) in [(&x, &y), (&wide, &want)] {
            dispatch_ordered_projection(&mut e, &mut r, &d, input, &w, out).unwrap();
        }
        e.commit_and_wait().unwrap();
        for (i, (a, b)) in fs(&y).iter().zip(fs(&want)).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "rows {rows}, element {i}");
        }
    }
    for name in [
        "inkling_state_project1_bf",
        "inkling_state_project4_bf",
        "inkling_state_project8_bf",
        "inkling_state_project4x6_bf",
    ] {
        origin(&r, name);
    }
}

// A native BF16 conversion may flush either operand. The tiny-input
// replay must reread its original bits, including in a ragged tile.
#[test]
fn narrow_projection_lifts_tiny_operands_at_both_edges() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let (rows, n, k) = (17, 131, 2304);
    let tiny = f32::from_bits(1 << 16);
    let x = bf(&d, &[rows, k], |i| match i % k {
        0 => tiny,
        2303 => 512.,
        _ => 0.,
    });
    let w = bf(&d, &[n, k], |i| match i % k {
        0 => 256.,
        2303 => -tiny,
        _ => 0.,
    });
    let y = f(&d, &[rows, n], |_| f32::NAN);
    let mut e = d.command_encoder().unwrap();
    dispatch_ordered_projection(&mut e, &mut r, &d, &x, &w, &y).unwrap();
    e.commit_and_wait().unwrap();
    for &value in fs(&y) {
        assert_eq!(value.to_bits(), (-256. * tiny).to_bits());
    }
}

// Preserve all four final partials, including the half SIMD adjacent to an
// odd column and the last partially occupied token tile. Rounding-sensitive inputs
// and alternating signs distinguish a sequential sum or SIMD tree from
// the declared vector reduction even when BF16 would mask a difference.
#[test]
fn ordered_projection_folds_and_ragged_tiles() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (rows, n, k, name) in [
        (1, 24, 2304, "inkling_state_project1"),
        (1, 3073, 2304, "inkling_state_head"),
        (2, 3074, 2304, "inkling_state_head"),
        (3, 3075, 2304, "inkling_state_head"),
        (4, 3076, 2304, "inkling_state_head"),
        (96, 64, 4608, "inkling_state_project1"),
        (4, 129, 2304, "inkling_state_project4"),
        (11, 131, 2304, "inkling_state_project4"),
        (15, 137, 3072, "inkling_state_project8"),
        (31, 137, 3072, "inkling_state_project4x6"),
        (96, 257, 64, "inkling_state_project4x3"),
    ] {
        let x = f(&d, &[rows, k], |i| ((i * 127 % 1031) as f32 - 515.) / 107.);
        let w = bf(&d, &[n, k], |i| ((i * 73 % 1327) as f32 - 663.) / 917.);
        let y = f(&d, &[rows, n], |_| f32::NAN);
        let mut e = d.command_encoder().unwrap();
        dispatch_ordered_projection(&mut e, &mut r, &d, &x, &w, &y).unwrap();
        e.commit_and_wait().unwrap();
        origin(&r, name);
        for (row, xs) in fs(&x).chunks_exact(k).enumerate() {
            for (col, ws) in bs(&w).chunks_exact(k).enumerate() {
                let mut s = [0f32; 64];
                for (i, (&a, &b)) in xs.iter().zip(ws).enumerate() {
                    s[i % 64] = a.mul_add(b.to_f32(), s[i % 64]);
                }
                for size in [32, 16, 8, 4] {
                    for j in 0..size {
                        s[j] += s[j + size];
                    }
                }
                let want = s[0] + s[1] + s[2] + s[3];
                assert_eq!(
                    fs(&y)[row * n + col].to_bits(),
                    want.to_bits(),
                    "{rows}x{n}x{k} row {row} col {col}"
                );
            }
        }
    }
}

#[test]
fn controller_row_matches_both_gates_before_tanh() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let input = f(&d, &[1, 2 * W], |i| ((i * 107 % 1489) as f32 - 744.) / 89.);
    let down = bf(&d, &[64, 2 * W], |i| {
        ((i * 137 % 1543) as f32 - 771.) / 65537.
    });
    let forget = bf(&d, &[W, 64], |i| ((i * 17 % 337) as f32 - 168.) / 335.);
    let gain = bf(&d, &[W, 64], |i| ((i * 131 % 389) as f32 - 194.) / 500.);
    let mid = f(&d, &[1, 64], |_| f32::NAN);
    let a = f(&d, &[1, W], |_| f32::NAN);
    let b = f(&d, &[1, W], |_| f32::NAN);
    let mut e = d.command_encoder().unwrap();
    for (src, w, out) in [
        (&input, &down, &mid),
        (&mid, &forget, &a),
        (&mid, &gain, &b),
    ] {
        dispatch_ordered_projection(&mut e, &mut r, &d, src, w, out).unwrap();
    }
    e.commit_and_wait().unwrap();
    let mut state = [f32::NAN; W];
    let mut gains = [f32::NAN; W];
    let x = fs(&input).try_into().unwrap();
    controller_row(x, &down, &forget, &gain, &mut state, &mut gains).unwrap();
    for (expected, actual) in [(fs(&a), state.as_slice()), (fs(&b), gains.as_slice())] {
        for (&want, &got) in expected.iter().zip(actual) {
            assert!(want.is_finite());
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
    assert!(controller_row(x, &forget, &down, &gain, &mut state, &mut gains).is_err());
}
