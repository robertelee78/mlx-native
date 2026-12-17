use super::*;

fn scale(row: &[f32]) -> f32 {
    let mut sums = [0f32; 16];
    for block in row.chunks_exact(256) {
        let mut chunk = [0f32; 16];
        for (i, &x) in block.iter().enumerate() {
            chunk[i % 16] += x * x;
        }
        for (s, x) in sums.iter_mut().zip(chunk) {
            *s += x;
        }
    }
    let sum = (0..4)
        .map(|i| sums[i] + sums[i + 4] + sums[i + 8] + sums[i + 12])
        .sum::<f32>();
    (sum / W as f32 + 1e-6).sqrt().recip()
}

fn score(q: &[f32], row: &[f32], gain: f32) -> f32 {
    let mut s = [0f32; 64];
    for (i, (&x, &y)) in q.iter().zip(row).enumerate() {
        s[i % 64] = x.mul_add(y * gain, s[i % 64]);
    }
    for size in [32, 16, 8, 4] {
        for i in 0..size {
            s[i] += s[i + size];
        }
    }
    s[0] + s[1] + s[2] + s[3]
}

#[test]
fn ordered_depth_carries_and_learned_rounding() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let depth = ordered::Depth::new(&d).unwrap();
    let gamma = bf(&d, &[W], |i| ((i * 37 % 109) as f32 - 54.) / 43.);
    for (blocks, rows, amplitude) in [(1, 1, 0.), (2, 31, 1.), (3, 96, 1.), (4, 17, 128.)] {
        let mut seed = 17u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 / 1073741824.
        };
        let bank = f(&d, &[blocks, rows, W], |_| sample());
        let residual = f(&d, &[rows, W], |_| sample());
        let query = f(&d, &[W], |_| sample() * amplitude);
        let stats = f(&d, &[rows, blocks + 1, 2], |_| f32::NAN);
        let y = bf(&d, &[rows, W], |_| f32::NAN);
        let mut e = d.command_encoder().unwrap();
        // Rejection of the second-stage overlap must not queue even stage one.
        let alias = bank
            .slice_view(0, rows * (blocks + 1) * 2)
            .with_shape(vec![rows, blocks + 1, 2])
            .unwrap();
        assert!(depth
            .dispatch(&mut e, &mut r, &d, &bank, &residual, &query, &gamma, &alias, &y)
            .is_err());
        if rows == 1 {
            let overlap = gamma.with_shape(vec![1, W]).unwrap();
            assert!(depth
                .dispatch(&mut e, &mut r, &d, &bank, &residual, &query, &gamma, &stats, &overlap)
                .is_err());
            e.commit_and_wait().unwrap();
            assert!(fs(&stats).iter().all(|v| v.is_nan()));
            e = d.command_encoder().unwrap();
        }
        depth
            .dispatch(
                &mut e, &mut r, &d, &bank, &residual, &query, &gamma, &stats, &y,
            )
            .unwrap();
        e.commit_and_wait().unwrap();
        origin(&r, "inkling_state_ordered_scores");
        origin(&r, "inkling_state_ordered_blend");
        for i in 0..rows {
            let stream = |j: usize| {
                if j == blocks {
                    &fs(&residual)[i * W..(i + 1) * W]
                } else {
                    let pos = (j * rows + i) * W;
                    &fs(&bank)[pos..pos + W]
                }
            };
            let mut scores = Vec::new();
            for j in 0..=blocks {
                let x = stream(j);
                let norm = scale(x);
                let dot = score(fs(&query), x, norm);
                let start = (i * (blocks + 1) + j) * 2;
                assert_eq!(
                    &fs(&stats)[start..start + 2],
                    &[norm, dot],
                    "row {i}, stream {j}"
                );
                scores.push(dot * (1. / 48.));
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for v in &mut scores {
                *v = (*v - peak).exp();
            }
            let inv = scores.iter().sum::<f32>().recip();
            let mut mix = vec![0f32; W];
            for (j, v) in scores.into_iter().enumerate() {
                let row = stream(j);
                let norm = scale(row);
                for (dst, x) in mix.iter_mut().zip(row) {
                    *dst = (v * inv).mul_add(x * norm, *dst);
                }
            }
            let norm = scale(&mix);
            for (k, x) in mix.iter().enumerate() {
                let want = bf16::from_f32(x * norm * bs(&gamma)[k].to_f32());
                assert_eq!(
                    bs(&y)[i * W + k].to_bits(),
                    want.to_bits(),
                    "{blocks} blocks row {i} col {k}"
                );
            }
        }
    }
}
