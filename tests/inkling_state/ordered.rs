use super::*;
use ordered::gate::{Controller, Path, Work};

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
fn grouped_projection_checks_all_views_before_writing() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut e = d.command_encoder().unwrap();
    let x = f(&d, &[1, 64], |i| (i as f32 - 31.) / 19.);
    let w = bf(&d, &[64, 64], |i| ((i * 73 % 101) as f32 - 50.) / 31.);
    let storage = f(&d, &[128], |_| f32::NAN);
    let y = storage.slice_view(0, 64).with_shape(vec![1, 64]).unwrap();
    let z = storage
        .slice_view(256, 64)
        .with_shape(vec![1, 8, 8])
        .unwrap();
    let overlap = storage.slice_view(252, 64).with_shape(vec![1, 64]).unwrap();
    let shifted = storage.slice_view(4, 64).with_shape(vec![1, 64]).unwrap();
    let misaligned = buf(&d, DType::BF16, &[4097])
        .slice_view(2, 4096)
        .with_shape(vec![64, 64])
        .unwrap();
    let wrong = z.with_shape(vec![2, 32]).unwrap();
    let half = bf(&d, &[68], |i| (i as f32 - 35.) / 19.);
    let short = half.slice_view(8, 64).with_shape(vec![1, 64]).unwrap();
    let odd = half.slice_view(2, 64).with_shape(vec![1, 64]).unwrap();
    let op = (&x, &w, &y);
    e.start_capture();
    assert!(dispatch_row_group(&mut e, &mut r, &d, &[]).is_err());
    for other in [
        (&x, &w, &overlap), // shifted write/write
        (&y, &w, &z),       // reads a sibling's output
        (&x, &w, &x),       // overwrites the shared input
        (&x, &w, &wrong),
        (&x, &misaligned, &z),
        (&short, &w, &z),
    ] {
        assert!(dispatch_row_group(&mut e, &mut r, &d, &[op, other]).is_err());
    }
    assert!(dispatch_row_group(&mut e, &mut r, &d, &[(&shifted, &w, &x)]).is_err());
    assert!(dispatch_row_group(&mut e, &mut r, &d, &[(&odd, &w, &y)]).is_err());
    assert!(e.take_capture().unwrap().is_empty());
    dispatch_row_group(&mut e, &mut r, &d, &[op, (&x, &w, &z)]).unwrap();
    e.commit_and_wait().unwrap();
    for (j, weights) in bs(&w).chunks_exact(64).enumerate() {
        let v = weights.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
        let want = score(fs(&x), &v, 1.).to_bits();
        assert_eq!(fs(&y)[j].to_bits(), want);
        assert_eq!(fs(&z)[j].to_bits(), want);
    }
    let expanded = f(&d, &[1, 64], |i| bs(&short)[i].to_f32());
    let mut e = d.command_encoder().unwrap();
    dispatch_row_group(&mut e, &mut r, &d, &[(&expanded, &w, &y)]).unwrap();
    dispatch_row_group(&mut e, &mut r, &d, &[(&short, &w, &z)]).unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(fs(&y), fs(&z));
}

#[test]
fn decode_rows_keep_the_ordered_fold_and_replay_both_ends() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let tiny = f32::from_bits(0x0040_0000);
    let large = 2f32.powi(100);
    for k in [W, 3072] {
        let input = |i: usize| match i {
            0 => -tiny,
            1 => large,
            j if j == k - 2 => -large,
            j if j == k - 1 => tiny,
            _ => bf16::from_f32(((i * 73 % 101) as f32 - 50.) / 31.).to_f32(),
        };
        let x = if k == W {
            bf(&d, &[1, k], input)
        } else {
            f(&d, &[1, k], input)
        };
        let w = bf(&d, &[7, k], |i| {
            let (col, j) = (i / k, i % k);
            if col < 4 {
                if j != [0, 1, k - 2, k - 1][col] {
                    -0.
                } else if col == 0 || col == 3 {
                    large
                } else {
                    tiny
                }
            } else if (2..k - 2).contains(&j) {
                ((i * 37 % 137) as f32 - 68.) / 17.
            } else {
                0.
            }
        });
        let y = f(&d, &[1, 7], |_| f32::NAN);
        let z = f(&d, &[1, 7], |_| f32::NAN);
        let other = if k == W {
            bf(&d, &[1, 64], |_| 1.)
        } else {
            f(&d, &[1, 64], |_| 1.)
        };
        let short = bf(&d, &[1, 64], |_| 2.);
        let dot = f(&d, &[1, 1], |_| f32::NAN);
        let mut e = d.command_encoder().unwrap();
        dispatch_ordered_projection(&mut e, &mut r, &d, &x, &w, &y).unwrap();
        dispatch_row_group(&mut e, &mut r, &d, &[(&x, &w, &z), (&other, &short, &dot)]).unwrap();
        e.commit_and_wait().unwrap();
        let values: Vec<_> = (0..k).map(input).collect();
        for (i, row) in bs(&w).chunks_exact(k).enumerate() {
            let weights: Vec<_> = row.iter().map(|v| v.to_f32()).collect();
            let expected = score(&values, &weights, 1.).to_bits();
            assert_eq!(fs(&y)[i].to_bits(), expected, "single K={k} col={i}");
            assert_eq!(fs(&z)[i].to_bits(), expected, "mixed K={k} col={i}");
        }
        assert_eq!(fs(&dot), &[128.]);
    }
}

fn chain_reference(q: &[f32], planes: &[&MlxBuffer], sequential: bool) -> (Vec<f32>, Vec<f32>) {
    let mut stats = Vec::new();
    let mut scores = Vec::new();
    for plane in planes {
        let row = fs(plane);
        let norm = scale(row);
        let dot = if sequential {
            q.iter()
                .zip(row)
                .fold(0f32, |acc, (&w, &x)| w.mul_add(x * norm, acc))
        } else {
            score(q, row, norm)
        };
        stats.extend([norm, dot]);
        scores.push(dot * (1. / 48.));
    }
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut scores {
        *v = (*v - peak).exp();
    }
    let inv = scores.iter().sum::<f32>().recip();
    let mut mix = vec![0f32; W];
    for (j, weight) in scores.into_iter().enumerate() {
        for (dst, x) in mix.iter_mut().zip(fs(planes[j])) {
            *dst = (weight * inv).mul_add(x * stats[j * 2], *dst);
        }
    }
    (stats, mix)
}

// Both Metal input formats can flush a subnormal before multiplication.
// Use independent CPU answers, not just agreement between GPU kernels.
#[test]
fn subnormal_inputs_can_produce_normal_projections_and_norms() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let ctl = Controller::new(&d).unwrap();
    let tiny = f32::from_bits(1 << 16);
    let large = 2f32.powi(30);
    let x = bf(&d, &[1, W], |i| match i {
        0 => tiny,
        1 => -tiny,
        2 => large,
        _ => 0.,
    });
    let wide = f(&d, &[1, W], |i| bs(&x)[i].to_f32());
    let w = bf(&d, &[3, W], |i| match i {
        0 => large,
        v if v == W + 1 => large,
        v if v == 2 * W + 2 => tiny,
        _ => 0.,
    });
    let gamma = bf(&d, &[W], |_| 1.0);
    let row = f(&d, &[1, W], |i| match i {
        0 => tiny,
        1 => -tiny,
        _ => 0.,
    });
    let norm = buf(&d, DType::BF16, &[1, W]);
    let y = buf(&d, DType::F32, &[1, 3]);
    let z = buf(&d, DType::F32, &[1, 3]);
    let mut e = d.command_encoder().unwrap();
    dispatch_row_group(&mut e, &mut r, &d, &[(&x, &w, &y)]).unwrap();
    dispatch_row_group(&mut e, &mut r, &d, &[(&wide, &w, &z)]).unwrap();
    ctl.chain_norm(&mut e, &mut r, &d, &row, &gamma, &norm)
        .unwrap();
    e.commit_and_wait().unwrap();
    let expected = [tiny * large, -tiny * large, tiny * large];
    assert_eq!(fs(&y), expected);
    assert_eq!(fs(&z), expected);
    let gain = scale(fs(&row));
    for (got, &input) in bs(&norm).iter().zip(fs(&row)) {
        assert_eq!(got.to_bits(), bf16::from_f32(input * gain).to_bits());
    }
}

#[test]
fn zeros_do_not_mask_subnormal_operands_in_partial_tiles() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let tiny = f32::from_bits(0x007f0000);
    let large = 2f32.powi(30);
    for k in [128, W] {
        let n = 129;
        let weight = bf(&d, &[n, k], |i| {
            let col = i / k;
            if i % k != col % k {
                -0.
            } else if col < 64 {
                large
            } else {
                -tiny
            }
        });
        for rows in [4, 7, 8, 9, 31, 96, 127, 128] {
            let x = f(&d, &[rows, k], |i| {
                let row = i / k;
                let col = i % k;
                if row % 2 == 0 {
                    if col < 64 {
                        tiny
                    } else {
                        -0.
                    }
                } else if col >= 64 {
                    large
                } else {
                    0.
                }
            });
            let narrow = bf(&d, &[rows, k], |i| fs(&x)[i]);
            let y = buf(&d, DType::F32, &[rows, n]);
            let z = buf(&d, DType::F32, &[rows, n]);
            let mut e = d.command_encoder().unwrap();
            dispatch_ordered_projection(&mut e, &mut r, &d, &narrow, &weight, &z).unwrap();
            dispatch_ordered_projection(&mut e, &mut r, &d, &x, &weight, &y).unwrap();
            e.commit_and_wait().unwrap();
            for (i, &actual) in fs(&y).iter().enumerate() {
                let row = i / n;
                let col = i % n;
                let at = col % k;
                assert_eq!(
                    fs(&z)[i].to_bits(),
                    actual.to_bits(),
                    "BF16 {rows}, {row}, {col}"
                );
                assert_eq!(
                    actual,
                    fs(&x)[row * k + at] * bs(&weight)[col * k + at].to_f32(),
                    "{rows}, {row}, {col}"
                );
            }
        }
    }
    origin(&r, "inkling_state_project4x3_bf");
}

#[test]
fn independent_message_queries_share_only_the_read_only_bank() {
    use mlx_native::ops::inkling_state::ordered::gate::Messages;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let ctl = Controller::new(&d).unwrap();
    let a = f(&d, &[1, W], |i| ((i * 23 % 163) as f32 - 80.) / 129.);
    let b = f(&d, &[1, W], |i| ((i * 7 % 223) as f32 - 111.) / 137.);
    let q: Vec<_> = (0..12)
        .map(|j| {
            f(&d, &[4, W], |i| {
                (((i * 47 + j * 31) % 211) as f32 - 105.) / 119.
            })
        })
        .collect();
    let mut jobs: Vec<_> = q
        .iter()
        .map(|query| Messages {
            query,
            stats: buf(&d, DType::F32, &[4, 4]),
            output: buf(&d, DType::F32, &[4, W]),
        })
        .collect();
    let mut e = d.command_encoder().unwrap();
    let alias = jobs[0]
        .output
        .slice_view(0, 16)
        .with_shape(vec![4, 4])
        .unwrap();
    let last = std::mem::replace(&mut jobs[11].stats, alias);
    e.start_capture();
    assert!(ctl
        .chain_messages(&mut e, &mut r, &d, [&a, &b], &jobs)
        .is_err());
    assert!(e.take_capture().unwrap().is_empty());
    jobs[11].stats = last;
    ctl.chain_messages(&mut e, &mut r, &d, [&a, &b], &jobs)
        .unwrap();
    e.commit_and_wait().unwrap();
    for job in &jobs {
        for (j, query) in fs(job.query).chunks_exact(W).enumerate() {
            let (scores, mix) = chain_reference(query, &[&a, &b], true);
            assert_eq!(&fs(&job.stats)[j * 4..(j + 1) * 4], scores);
            assert_eq!(&fs(&job.output)[j * W..(j + 1) * W], mix);
        }
    }
}

#[test]
fn prompt_chain_keeps_queries_contiguous_across_ragged_token_counts() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let ctl = Controller::new(&d).unwrap();
    let gamma = bf(&d, &[W], |i| ((i * 13 % 53) as f32 - 23.) / 35.);
    for (rows, queries, planes) in [(2, 1, 2), (7, 3, 4), (31, 1, 5), (127, 4, 2), (128, 3, 5)] {
        let shape = [rows, W];
        let bank: Vec<_> = (0..planes)
            .map(|p| {
                f(&d, &shape, |i| {
                    ((i * 103 + p * 131) % 997) as f32 / 317. - 1.
                })
            })
            .collect();
        let inputs: Vec<_> = bank.iter().collect();
        let shape_q = [queries, W];
        let q = f(&d, if queries == 1 { &[W] } else { &shape_q }, |i| {
            ((i * 47 % 211) as f32 - 105.) / 119.
        });
        let stats = buf(&d, DType::F32, &[queries * rows, planes * 2]);
        let mix = buf(&d, DType::F32, &[queries * rows, W]);
        let norm = buf(&d, DType::BF16, &shape);
        let mut e = d.command_encoder().unwrap();
        let short = buf(&d, DType::F32, &[queries, planes * 2]);
        e.start_capture();
        assert!(ctl
            .chain_mix(&mut e, &mut r, &d, &inputs, &q, &short, &mix)
            .is_err());
        assert!(e.take_capture().unwrap().is_empty());
        ctl.chain_mix(&mut e, &mut r, &d, &inputs, &q, &stats, &mix)
            .unwrap();
        let last = mix
            .slice_view(((queries - 1) * rows * W * 4) as u64, rows * W)
            .with_shape(shape.to_vec())
            .unwrap();
        ctl.chain_norm(&mut e, &mut r, &d, &last, &gamma, &norm)
            .unwrap();
        e.commit_and_wait().unwrap();
        for row in 0..rows {
            let blocks: Vec<_> = bank
                .iter()
                .map(|p| {
                    p.slice_view((row * W * 4) as u64, W)
                        .with_shape(vec![1, W])
                        .unwrap()
                })
                .collect();
            let refs: Vec<_> = blocks.iter().collect();
            for (i, query) in fs(&q).chunks_exact(W).enumerate() {
                let (s, y) = chain_reference(query, &refs, queries > 1);
                let j = i * rows + row;
                assert_eq!(&fs(&stats)[j * planes * 2..][..planes * 2], s);
                assert_eq!(&fs(&mix)[j * W..][..W], y);
                if i + 1 == queries {
                    let inv = scale(&y);
                    for ((v, g), got) in y.iter().zip(bs(&gamma)).zip(&bs(&norm)[row * W..][..W]) {
                        assert_eq!(
                            got.to_bits(),
                            bf16::from_f32(v * inv * g.to_f32()).to_bits()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn single_gate_down_replays_tiny_lanes_at_both_ends() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let ctl = Controller::new(&d).unwrap();
    let tiny = f32::from_bits(0x0040_0000);
    let x = f(&d, &[1, W], |i| if i == 0 { tiny } else { 2. });
    let msg = f(&d, &[1, W], |i| if i == W - 1 { -tiny } else { 2. });
    let gamma = bf(&d, &[W], |_| 1.);
    let down = bf(&d, &[64, 2 * W], |i| {
        let column = i / (2 * W);
        let t = i % (2 * W);
        if column % 2 == 0 && t == 0 || column % 2 == 1 && t == 2 * W - 1 {
            2f32.powi(32)
        } else {
            -0.
        }
    });
    let up = bf(&d, &[W, 64], |_| 1.);
    let pair = buf(&d, DType::F32, &[1, 2 * W]);
    let mid = buf(&d, DType::F32, &[1, 64]);
    let forget = buf(&d, DType::F32, &[1, W]);
    let gain = buf(&d, DType::F32, &[1, W]);
    let result = buf(&d, DType::BF16, &[1, W]);
    let mut e = d.command_encoder().unwrap();
    ctl.tile(
        &mut e, &mut r, &d, &x, &msg, &pair, &mid, &forget, &gain, &gamma, &down, &up, &up, &result,
    )
    .unwrap();
    e.commit_and_wait().unwrap();
    origin(&r, "inkling_state_gate_down");
    let want = tiny * scale(fs(&x)) * 2f32.powi(32);
    assert!(want.is_normal());
    for (j, &actual) in fs(&mid).iter().enumerate() {
        assert_eq!(actual, if j % 2 == 0 { want } else { -want });
    }
}

fn gate_reference(p: &Path<'_>) -> Vec<bf16> {
    let mut pair = [0f32; 2 * W];
    for (dst, row) in pair.chunks_exact_mut(W).zip([fs(p.x), fs(p.msg)]) {
        let norm = scale(row);
        for (y, &x) in dst.iter_mut().zip(row) {
            *y = x * norm;
        }
    }
    assert_eq!(fs(&p.pair), pair);
    let mut forget = [0f32; W];
    let mut gain = [0f32; W];
    controller_row(&pair, p.down, p.forget_w, p.gain_w, &mut forget, &mut gain).unwrap();
    assert_eq!(fs(&p.forget), forget);
    assert_eq!(fs(&p.gain), gain);
    let blend: [f32; W] = std::array::from_fn(|i| {
        (1. - forget[i].tanh()) * fs(p.x)[i] + gain[i].tanh() * fs(p.msg)[i]
    });
    let s = scale(&blend);
    blend
        .iter()
        .zip(bs(p.gamma))
        .map(|(&x, g)| bf16::from_f32(x * s * g.to_f32()))
        .collect()
}

#[test]
fn ordered_chain_and_gates_preserve_both_contractions_and_round_once() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let ctl = Controller::new(&d).unwrap();
    let mut e = d.command_encoder().unwrap();
    let gamma = bf(&d, &[W], |i| ((i * 11 % 67) as f32 - 33.) / 19.);
    let bank = f(&d, &[4, 1, W], |i| ((i * 17 % 877) as f32 - 438.) / 551.);
    let live = f(&d, &[1, W], |i| ((i * 103 % 997) as f32 - 498.) / 233.);
    let plane = |i: usize| {
        bank.slice_view((i * W * 4) as u64, W)
            .with_shape(vec![1, W])
            .unwrap()
    };
    let blocks = [plane(0), plane(1), plane(2), plane(3)];
    let planes = [&blocks[0], &blocks[1], &blocks[2], &blocks[3], &live];
    let q = f(&d, &[W], |i| ((i * 43 % 307) as f32 - 153.) / 127.);
    let qs = f(&d, &[4, W], |i| ((i * 47 % 211) as f32 - 105.) / 119.);
    let stats = buf(&d, DType::F32, &[1, 10]);
    let multi = buf(&d, DType::F32, &[4, 4]);
    let x = buf(&d, DType::F32, &[1, W]);
    let messages = buf(&d, DType::F32, &[4, W]);
    let norm = buf(&d, DType::BF16, &[1, W]);
    let dest = buf(&d, DType::F32, &[1, W]);
    let odd = buf(&d, DType::F32, &[11])
        .slice_view(4, 10)
        .with_shape(vec![1, 10])
        .unwrap();
    let mut unavailable = KernelRegistry::new();
    unavailable.register_source("inkling_state_chain_mix", "invalid Metal source");
    unavailable.register_source("inkling_state_chain_fold", "invalid Metal source");
    e.start_capture();
    assert!(ctl
        .chain_mix(&mut e, &mut unavailable, &d, &planes, &q, &stats, &x)
        .is_err());
    assert!(ctl
        .chain_mix(
            &mut e,
            &mut unavailable,
            &d,
            &planes[3..],
            &qs,
            &multi,
            &messages
        )
        .is_err());
    assert!(ctl
        .chain_mix(&mut e, &mut r, &d, &planes, &q, &odd, &x)
        .is_err());
    assert!(ctl
        .chain_mix(&mut e, &mut r, &d, &planes, &q, &stats, &live)
        .is_err());
    assert!(ctl
        .chain_mix(&mut e, &mut r, &d, &planes, &x, &stats, &dest)
        .is_err());
    assert!(ctl
        .chain_mix(&mut e, &mut r, &d, &[], &q, &stats, &x)
        .is_err());
    assert!(e.take_capture().unwrap().is_empty());
    ctl.chain_mix(&mut e, &mut r, &d, &planes, &q, &stats, &x)
        .unwrap();
    ctl.chain_mix(&mut e, &mut r, &d, &planes[3..], &qs, &multi, &messages)
        .unwrap();
    ctl.chain_norm(&mut e, &mut r, &d, &x, &gamma, &norm)
        .unwrap();
    let down = bf(&d, &[64, 2 * W], |i| {
        ((i * 137 % 1543) as f32 - 771.) / 65537.
    });
    let fw = bf(&d, &[W, 64], |i| ((i * 17 % 337) as f32 - 168.) / 335.);
    let gw = bf(&d, &[W, 64], |i| ((i * 131 % 389) as f32 - 194.) / 500.);
    let msg: [_; 3] = std::array::from_fn(|i| {
        messages
            .slice_view((i * W * 4) as u64, W)
            .with_shape(vec![1, W])
            .unwrap()
    });
    let mut paths = msg.each_ref().map(|m| Path {
        x: &x,
        msg: m,
        gamma: &gamma,
        down: &down,
        forget_w: &fw,
        gain_w: &gw,
        pair: buf(&d, DType::F32, &[1, 2 * W]),
        mid: buf(&d, DType::F32, &[1, 64]),
        forget: buf(&d, DType::F32, &[1, W]),
        gain: buf(&d, DType::F32, &[1, W]),
        output: buf(&d, DType::BF16, &[1, W]),
    });
    unavailable.register_source("inkling_state_gate_finish", "invalid Metal source");
    e.start_capture();
    assert!(ctl.paths(&mut e, &mut unavailable, &d, &paths).is_err());
    assert!(ctl.paths(&mut e, &mut r, &d, &paths[..2]).is_err());
    let alias = paths[0].mid.with_shape(vec![1, 64]).unwrap();
    let saved = std::mem::replace(&mut paths[2].mid, alias);
    assert!(ctl.paths(&mut e, &mut r, &d, &paths).is_err());
    paths[2].mid = saved;
    let alias = paths[1].gain.with_shape(vec![1, W]).unwrap();
    paths[2].x = &alias;
    assert!(ctl.paths(&mut e, &mut r, &d, &paths).is_err());
    paths[2].x = &x;
    let shifted = buf(&d, DType::BF16, &[W * 64 + 1])
        .slice_view(2, W * 64)
        .with_shape(vec![W, 64])
        .unwrap();
    paths[2].gain_w = &shifted;
    assert!(ctl.paths(&mut e, &mut r, &d, &paths).is_err());
    paths[2].gain_w = &gw;
    assert!(e.take_capture().unwrap().is_empty());
    ctl.paths(&mut e, &mut r, &d, &paths).unwrap();
    e.commit_and_wait().unwrap();
    let (expected_stats, mix) = chain_reference(fs(&q), &planes, false);
    assert_eq!(fs(&stats), expected_stats);
    assert_eq!(fs(&x), mix);
    let s = scale(&mix);
    for (i, v) in mix.iter().enumerate() {
        let expected = bf16::from_f32(v * s * bs(&gamma)[i].to_f32());
        assert_eq!(bs(&norm)[i].to_bits(), expected.to_bits());
    }
    for (j, query) in fs(&qs).chunks_exact(W).enumerate() {
        let (scores, expected) = chain_reference(query, &planes[3..], true);
        assert_eq!(&fs(&multi)[j * 4..(j + 1) * 4], scores);
        assert_eq!(&fs(&messages)[j * W..(j + 1) * W], expected);
    }
    for path in &paths {
        for (actual, want) in bs(&path.output).iter().zip(gate_reference(path)) {
            assert_eq!(actual.to_bits(), want.to_bits());
        }
    }

    // Ragged tile: every row must agree with the corresponding independent
    // path, even though the up-projections use a different grid.
    let mut e = d.command_encoder().unwrap();
    let xs = f(&d, &[5, W], |i| fs(&x)[i % W]);
    let msgs = f(&d, &[5, W], |i| fs(&messages)[i % (3 * W)]);
    let pair = buf(&d, DType::F32, &[5, 2 * W]);
    let mid = buf(&d, DType::F32, &[5, 64]);
    let forget = buf(&d, DType::F32, &[5, W]);
    let gain = buf(&d, DType::F32, &[5, W]);
    let result = buf(&d, DType::BF16, &[5, W]);
    unavailable.register_source("inkling_state_project4", "invalid Metal source");
    e.start_capture();
    assert!(ctl
        .tile(
            &mut e,
            &mut unavailable,
            &d,
            &xs,
            &msgs,
            &pair,
            &mid,
            &forget,
            &gain,
            &gamma,
            &down,
            &fw,
            &gw,
            &result
        )
        .is_err());
    assert!(ctl
        .tile(
            &mut e, &mut r, &d, &xs, &msgs, &pair, &mid, &forget, &forget, &gamma, &down, &fw, &gw,
            &result
        )
        .is_err());
    assert!(e.take_capture().unwrap().is_empty());
    ctl.tile(
        &mut e, &mut r, &d, &xs, &msgs, &pair, &mid, &forget, &gain, &gamma, &down, &fw, &gw,
        &result,
    )
    .unwrap();

    let mut work = Work::new(&d).unwrap();
    let st = buf(&d, DType::F32, &[1, 5, 2]);
    let y = buf(&d, DType::BF16, &[1, W]);
    let raw = fs(&msg[0]);
    let scale = scale(raw);
    let normalized = || raw.iter().map(|v| v * scale);
    work.message(raw, normalized()).unwrap();
    assert!(work.message(&raw[1..], normalized()).is_err());
    assert!(work.message(raw, normalized().chain([0.])).is_err());
    assert!(work.message(raw, normalized().skip(1)).is_err());
    e.start_capture();
    assert!(work
        .encode(&ctl, &mut e, &mut r, &d, &bank, &live, &q, &gamma, &st, &y, &down, &fw, &gw)
        .is_err());
    work.message(raw, normalized()).unwrap();
    let bad_bank = buf(&d, DType::F32, &[5, 1, W]);
    let bad_st = buf(&d, DType::F32, &[1, 6, 2]);
    assert!(work
        .encode(
            &ctl, &mut e, &mut r, &d, &bad_bank, &live, &q, &gamma, &bad_st, &y, &down, &fw, &gw
        )
        .is_err());
    let weight_alias = gw.slice_view(0, W).with_shape(vec![1, W]).unwrap();
    assert!(work
        .encode(
            &ctl,
            &mut e,
            &mut r,
            &d,
            &bank,
            &live,
            &q,
            &gamma,
            &st,
            &weight_alias,
            &down,
            &fw,
            &gw
        )
        .is_err());
    assert!(work
        .encode(&ctl, &mut e, &mut r, &d, &bank, &live, &q, &gamma, &st, &y, &down, &fw, &shifted)
        .is_err());
    assert!(e.take_capture().unwrap().is_empty());
    work.encode(
        &ctl, &mut e, &mut r, &d, &bank, &live, &q, &gamma, &st, &y, &down, &fw, &gw,
    )
    .unwrap();
    e.commit_and_wait().unwrap();
    // With zero gates even a subnormal state can survive learned RMS and
    // round to a nonzero BF16 subnormal. Exercise both signs and zero.
    let tiny = f(&d, &[1, W], |i| {
        let sign = ((i & 1) as u32) << 31;
        f32::from_bits(sign | (i / 2) as u32)
    });
    let zero_down = bf(&d, &[64, 2 * W], |_| 0.);
    let unit = bf(&d, &[W], |_| 1.);
    let mut e = d.command_encoder().unwrap();
    let tiny_path = Path {
        x: &tiny,
        msg: &live,
        gamma: &unit,
        down: &zero_down,
        forget_w: &fw,
        gain_w: &gw,
        pair: buf(&d, DType::F32, &[1, 2 * W]),
        mid: buf(&d, DType::F32, &[1, 64]),
        forget: buf(&d, DType::F32, &[1, W]),
        gain: buf(&d, DType::F32, &[1, W]),
        output: buf(&d, DType::BF16, &[1, W]),
    };
    ctl.paths(&mut e, &mut r, &d, std::slice::from_ref(&tiny_path))
        .unwrap();
    let projected = buf(&d, DType::F32, &[1, 64]);
    let check = buf(&d, DType::F32, &[1, 64]);
    let weights = bf(&d, &[64, W], |i| {
        if i % W == i / W + 128 {
            2f32.powi(30)
        } else {
            0.
        }
    });
    dispatch_row_group(
        &mut e,
        &mut r,
        &d,
        &[(&tiny_path.output, &weights, &projected)],
    )
    .unwrap();
    e.commit_and_wait().unwrap();
    let tiny_scale = 1e-6f32.sqrt().recip();
    for (i, (&v, &message)) in fs(&tiny).iter().zip(fs(&live)).enumerate() {
        let expected = bf16::from_f32((v + 0. * message) * tiny_scale);
        assert_eq!(bs(&tiny_path.output)[i].to_bits(), expected.to_bits());
    }
    let wide = f(&d, &[1, W], |i| bs(&tiny_path.output)[i].to_f32());
    let mut e = d.command_encoder().unwrap();
    dispatch_row_group(&mut e, &mut r, &d, &[(&wide, &weights, &check)]).unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(fs(&projected), fs(&check));
    work.validate().unwrap();
    assert_eq!(fs(&st), fs(&stats));
    for (i, row) in bs(&result).chunks_exact(W).chain([bs(&y)]).enumerate() {
        let reference = if i == 5 { &paths[0] } else { &paths[i % 3] };
        for (actual, want) in row.iter().zip(bs(&reference.output)) {
            assert_eq!(actual.to_bits(), want.to_bits());
        }
    }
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
#[test]
fn single_query_checks_all_source_counts_before_normalization() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let ctl = Controller::new(&d).unwrap();
    let rows: Vec<_> = (0..5)
        .map(|j| {
            f(&d, &[1, W], |i| {
                ((i * (j + 7) + j * 53) % 479) as f32 / 239. - 1.
            })
        })
        .collect();
    let q = f(&d, &[W], |i| ((i * 43 + 1) % 307) as f32 / 127. - 1.);
    for n in 2..=5 {
        let planes: Vec<_> = rows[..n].iter().collect();
        let stats = buf(&d, DType::F32, &[1, n * 2]);
        let out = buf(&d, DType::F32, &[1, W]);
        let (expected, mixed) = chain_reference(fs(&q), &planes, false);
        let mut e = d.command_encoder().unwrap();
        ctl.chain_mix(&mut e, &mut r, &d, &planes, &q, &stats, &out)
            .unwrap();
        e.commit_and_wait().unwrap();
        origin(&r, "inkling_state_chain_fold");
        assert_eq!(fs(&stats), expected);
        assert_eq!(fs(&out), mixed);
    }
}

#[test]
fn gate_guard_checks_each_plane_and_retains_prior_faults() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for rows in [1, 60, 127, 128] {
        let mut data = [2 * W, 64, W, W].map(|width| f(&d, &[rows, width], |_| f32::MAX));
        let mut result = bf(&d, &[rows, W], |_| 1.);
        let mut status = buf(&d, DType::U32, &[1]);
        let mut run = |inputs: &[MlxBuffer; 4], y: &MlxBuffer, initial: u32| {
            let mut e = d.command_encoder().unwrap();
            status.as_mut_slice::<u32>().unwrap()[0] = initial;
            ordered::gate::dispatch_gate_check(
                &mut e, &mut r, &d, &inputs[0], &inputs[1], &inputs[2], &inputs[3], y, &status,
            )
            .unwrap();
            e.commit_and_wait().unwrap();
            status.as_slice::<u32>().unwrap()[0]
        };
        assert_eq!(run(&data, &result, 4), 4);
        for i in 0..4 {
            let last = data[i].element_count() - 1;
            data[i].as_logical_mut_slice::<f32>().unwrap()[last] = if i % 2 == 0 {
                f32::NEG_INFINITY
            } else {
                f32::from_bits(0xff800001)
            };
            assert_eq!(run(&data, &result, 4), 5);
            data[i].as_logical_mut_slice::<f32>().unwrap()[last] = f32::MAX;
        }
        result.as_logical_mut_slice::<bf16>().unwrap()[rows * W - 1] = bf16::from_bits(0x7f81);
        assert_eq!(run(&data, &result, 0), 1);
        origin(&r, "inkling_state_gate_check");
    }
}

#[test]
fn attention_check_distinguishes_rounding_boundaries_and_preserves_faults() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (n, mode) in [
        (60, Attention::Local),
        (127, Attention::Global { capacity: 128 }),
    ] {
        let batch = Batch::new(mode, n as u32, &[lane(0, n as u32)]).unwrap();
        let q = &[n, H, D][..];
        let kv = &[n, 8, D][..];
        let rel = &[n, H, 16][..];
        let dynamic = &[n, 8, 4][..];
        let global = matches!(mode, Attention::Global { .. });
        let mut raw = [
            q,
            q,
            rel,
            &[n, H],
            &[n, K],
            &[n, K],
            dynamic,
            dynamic,
            &[n, W],
            q,
        ]
        .map(|s| f(&d, s, |_| f32::from_bits(0x7f7f7fff)));
        raw[9]
            .as_logical_mut_slice::<f32>()
            .unwrap()
            .fill(-f32::MAX);
        let mut norm = [q, kv, kv, rel].map(|s| bf(&d, s, |_| -1.));
        let mut status = buf(&d, DType::U32, &[1]);
        let mut run = |batch: Batch,
                       raw: &[MlxBuffer; 10],
                       norm: &[MlxBuffer; 4],
                       with_dynamic: bool|
         -> mlx_native::Result<u32> {
            let mut e = d.command_encoder()?;
            status.as_logical_mut_slice::<u32>()?[0] = 4;
            batch.dispatch_attention_check(
                &mut e,
                &mut r,
                &d,
                AttentionPlanes {
                    q: &raw[0],
                    gate: &raw[1],
                    rel: &raw[2],
                    sink: &raw[3],
                    k: &raw[4],
                    v: &raw[5],
                    dynamic: with_dynamic.then_some((&raw[6], &raw[7])),
                    output: &raw[8],
                    gated: &raw[9],
                    query: &norm[0],
                    key: &norm[1],
                    value: &norm[2],
                    relative: &norm[3],
                },
                &status,
            )?;
            e.commit_and_wait()?;
            Ok(status.as_logical_slice::<u32>()?[0])
        };
        let partial = Batch::new(mode, n as u32, &[lane(0, n as u32 - 1)]).unwrap();
        assert!(run(partial, &raw, &norm, global).is_err());
        assert!(run(batch, &raw, &norm, !global).is_err());
        assert_eq!(run(batch, &raw, &norm, global).unwrap(), 4);
        for i in 0..10 {
            let last = raw[i].element_count() - 1;
            let limit = if i == 9 { 0x7f800000 } else { 0x7f7f8000 };
            let active = global || !matches!(i, 6 | 7);
            for sign in [0, 0x80000000] {
                raw[i].as_logical_mut_slice::<f32>().unwrap()[last] = f32::from_bits(sign | limit);
                assert_eq!(
                    run(batch, &raw, &norm, global).unwrap(),
                    4 + u32::from(active)
                );
                raw[i].as_logical_mut_slice::<f32>().unwrap()[last] =
                    f32::from_bits(sign | (limit - 1));
                assert_eq!(run(batch, &raw, &norm, global).unwrap(), 4);
            }
        }
        for i in 0..4 {
            let last = norm[i].element_count() - 1;
            norm[i].as_logical_mut_slice::<bf16>().unwrap()[last] = bf16::from_bits(0xff81);
            assert_eq!(run(batch, &raw, &norm, global).unwrap(), 5);
            norm[i].as_logical_mut_slice::<bf16>().unwrap()[last] = bf16::from_bits(0xff7f);
        }
        assert_eq!(run(batch, &raw, &norm, global).unwrap(), 4);
        origin(&r, "inkling_state_attention_check");
    }
}
