//! FMA residual order and control mixing across a partial four-row tile.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_served_hc::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
#[test]
fn served_coefficients_and_lagged_expansion() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let alloc = |shape: &[usize]| {
        d.alloc_buffer(
            4 * shape.iter().product::<usize>(),
            DType::F32,
            shape.to_vec(),
        )
        .unwrap()
    };
    let fill = |shape: &[usize], f: fn(usize) -> f32| {
        let mut a = alloc(shape);
        for (i, x) in a.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *x = f(i);
        }
        a
    };
    const D: usize = 5120;
    const R: usize = 5;
    let x = fill(&[R, 4, D], |i| {
        ((i / D % 4 + 1) as f32)
            * if (i / (4 * D) + i) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
    });
    let w = fill(&[24, 4 * D], |i| {
        if i % (4 * D) == (i / (4 * D)) * 3 {
            0.5
        } else {
            0.
        }
    });
    let scale = fill(&[3], |i| [1., -0.5, 0.25][i]);
    let bias = fill(&[24], |i| (i as f32 - 12.) / 16.);
    let mixes = alloc(&[R, 24]);
    let pre = alloc(&[R, 4]);
    let post = alloc(&[R, 4]);
    let comb = alloc(&[R, 4, 4]);
    let update = alloc(&[R, D]);
    let out = alloc(&[R, 4, D]);
    fn f(x: &MlxBuffer) -> &[f32] {
        x.as_slice().unwrap()
    }
    for decode in [None, Some(false), Some(true)] {
        let mut e = d.command_encoder().unwrap();
        if let Some(ffn) = decode {
            dispatch_served_hc_decode_dot(&mut e, &mut reg, &d, &x, &w, &mixes, 1e-6, ffn).unwrap();
        } else {
            dispatch_served_hc_dot(&mut e, &mut reg, &d, &x, &w, &mixes, 1e-6).unwrap();
        }
        let split = if decode == Some(true) {
            dispatch_served_hc_ffn_split
        } else {
            dispatch_served_hc_split_sinkhorn
        };
        split(
            &mut e, &mut reg, &d, &mixes, &scale, &bias, &pre, &post, &comb, R as u32,
        )
        .unwrap();
        dispatch_served_hc_pre(&mut e, &mut reg, &d, &x, &pre, &update, R as u32, D as u32)
            .unwrap();
        dispatch_served_hc_post(
            &mut e, &mut reg, &d, &update, &x, &post, &comb, &out, R as u32, D as u32,
        )
        .unwrap();
        e.commit_and_wait().unwrap();
        if decode.is_none() {
            let compact = || {
                d.alloc_buffer(2 * R * 4 * D, DType::BF16, vec![R, 4, D])
                    .unwrap()
            };
            let mut bx = compact();
            for (dst, &src) in bx.as_mut_slice::<bf16>().unwrap().iter_mut().zip(f(&x)) {
                *dst = bf16::from_f32(src);
            }
            let bm = alloc(&[R, 24]);
            let bu = alloc(&[R, D]);
            let by = compact();
            let mut e = d.command_encoder().unwrap();
            dispatch_served_hc_dot(&mut e, &mut reg, &d, &bx, &w, &bm, 1e-6).unwrap();
            dispatch_served_hc_pre(&mut e, &mut reg, &d, &bx, &pre, &bu, R as u32, D as u32)
                .unwrap();
            dispatch_served_hc_post(
                &mut e, &mut reg, &d, &bu, &bx, &post, &comb, &by, R as u32, D as u32,
            )
            .unwrap();
            e.commit_and_wait().unwrap();
            for (actual, expected) in [(&bm, &mixes), (&bu, &update)] {
                for (a, b) in f(actual).iter().zip(f(expected)) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            for (a, b) in by.as_slice::<bf16>().unwrap().iter().zip(f(&out)) {
                assert_eq!(a.to_f32().to_bits(), b.to_bits());
            }
            let mut e = d.command_encoder().unwrap();
            for invalid in [&bx, &out] {
                assert!(dispatch_served_hc_post(
                    &mut e, &mut reg, &d, &bu, &bx, &post, &comb, invalid, R as u32, D as u32,
                )
                .is_err());
            }
        }
        for r in 0..R {
            let mut z = [0.; 24];
            for i in 0..24 {
                let m = f(&x)[r * 4 * D + i * 3] * 0.5 / (7.5f32 + 1e-6).sqrt();
                assert!((m - f(&mixes)[r * 24 + i]).abs() < 1e-6);
                z[i] = m.mul_add(f(&scale)[(i / 4).min(2)], f(&bias)[i]);
            }
            let mut a = [0f32; 16];
            for i in 0..4 {
                let p = 1. / (1. + (-z[i]).exp()) + 1e-6;
                let q = 2. / (1. + (-z[4 + i]).exp());
                assert!((f(&pre)[4 * r + i] - p).abs() < 1e-6);
                assert!((f(&post)[4 * r + i] - q).abs() < 1e-6);
                let row = &z[8 + 4 * i..12 + 4 * i];
                let sum: f32 = row.iter().map(|v| v.exp()).sum();
                for j in 0..4 {
                    a[4 * i + j] = row[j].exp() / sum + 1e-6;
                }
            }
            for step in 0..39 {
                for k in 0..4 {
                    let at = |j: usize| if step % 2 == 0 { 4 * j + k } else { 4 * k + j };
                    let sum = (0..4).map(|j| a[at(j)]).sum::<f32>() + 1e-6;
                    for j in 0..4 {
                        a[at(j)] /= sum;
                    }
                }
            }
            for (v, b) in a.iter().zip(&f(&comb)[16 * r..]) {
                assert!((v - b).abs() < 1e-6);
            }
            for col in 0..D {
                let row = |i: usize| f(&x)[(r * 4 + i) * D + col];
                let u = bf((0..4).fold(0., |s, i| row(i).mul_add(f(&pre)[4 * r + i], s)));
                assert_eq!(f(&update)[r * D + col], u);
                for j in 0..4 {
                    let v = (0..4).fold(0., |s, i| row(i).mul_add(f(&comb)[16 * r + i * 4 + j], s));
                    assert_eq!(
                        f(&out)[(4 * r + j) * D + col],
                        bf(u.mul_add(f(&post)[4 * r + j], v))
                    );
                }
            }
        }
    }
    // One row of asymmetric biases, with zero mix. The served reference
    // rounds differently from precise exp at both nonlinear boundaries.
    let zero = fill(&[1, 24], |_| 0.);
    let bias = fill(&[24], |i| (((13 * i + 11) % 37) as f32 - 19.) * 0.25);
    let pre = alloc(&[1, 4]);
    let post = alloc(&[1, 4]);
    let comb = alloc(&[1, 4, 4]);
    let mut e = d.command_encoder().unwrap();
    dispatch_served_hc_split_sinkhorn(
        &mut e, &mut reg, &d, &zero, &scale, &bias, &pre, &post, &comb, 1,
    )
    .unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(f(&pre)[2].to_bits(), 0x3c0c_8cc8);
    assert_eq!(f(&comb)[0].to_bits(), 0x3ba2_cd04);

    let p = alloc(&[1, 4]);
    let q = alloc(&[1, 4]);
    let c = alloc(&[1, 4, 4]);
    let streams = fill(&[1, 4, 32], |i| (i as f32 - 64.) / 32.);
    let update = fill(&[1, 32], |i| (i as f32 - 16.) / 8.);
    let expected = alloc(&[1, 4, 32]);
    let actual = alloc(&[1, 4, 32]);
    let exec = mlx_native::GraphExecutor::new(d);
    let d = exec.device();
    for ffn in [false, true] {
        let mut e = d.command_encoder().unwrap();
        let split = if ffn {
            dispatch_served_hc_ffn_split
        } else {
            dispatch_served_hc_split_sinkhorn
        };
        split(
            &mut e, &mut reg, d, &zero, &scale, &bias, &pre, &post, &comb, 1,
        )
        .unwrap();
        dispatch_served_hc_post(
            &mut e, &mut reg, d, &update, &streams, &post, &comb, &expected, 1, 32,
        )
        .unwrap();
        e.commit_and_wait().unwrap();

        let mut session = exec.begin().unwrap();
        dispatch_served_hc_split_one(
            &mut session, &mut reg, d, &zero, &scale, &bias, &p, &q, &c, ffn,
        )
        .unwrap();
        session.barrier_between(&[&update, &streams, &q, &c], &[&actual]);
        dispatch_served_hc_post(
            session.encoder_mut(), &mut reg, d, &update, &streams, &q, &c, &actual, 1, 32,
        )
        .unwrap();
        session.finish().unwrap();
        for (a, b) in [(&pre, &p), (&post, &q), (&comb, &c), (&expected, &actual)] {
            assert!(f(a).iter().zip(f(b)).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
    let mut session = exec.begin().unwrap();
    for (input, output) in [(&mixes, &q), (&zero, &p)] {
        assert!(dispatch_served_hc_split_one(
            &mut session, &mut reg, d, input, &scale, &bias, &p, output, &c, false,
        )
        .is_err());
    }
}

#[test]
fn tracked_splits_order_dependent_expansion_at_every_verify_width() {
    let exec = mlx_native::GraphExecutor::new(MlxDevice::new().unwrap());
    let d = exec.device();
    let mut reg = KernelRegistry::new();
    let make = |shape: &[usize]| {
        let len = shape.iter().product::<usize>();
        let mut buffer = d.alloc_buffer(len * 4, DType::F32, shape.to_vec()).unwrap();
        for (i, value) in buffer.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *value = ((i * 17 + 11) % 43) as f32 / 13. - 1.5;
        }
        buffer
    };
    let scale = make(&[3]);
    let bias = make(&[24]);
    for rows in 2..=13 {
        let mixes = make(&[rows, 24]);
        let streams = make(&[rows, 4, 32]);
        let update = make(&[rows, 32]);
        let outputs = || {
            [
                make(&[rows, 4]),
                make(&[rows, 4]),
                make(&[rows, 4, 4]),
                make(&[rows, 4, 32]),
            ]
        };
        for ffn in [false, true] {
            let mut actual = outputs();
            for buf in &mut actual {
                buf.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            }
            let [p, q, c, result] = &actual;
            let mut session = exec.begin().unwrap();
            let split = dispatch_served_hc_split_tracked(
                &mut session,
                &mut reg,
                d,
                &mixes,
                &scale,
                &bias,
                p,
                q,
                c,
                rows as u32,
                ffn,
            );
            if rows == 13 {
                assert!(split.is_err());
                continue;
            }
            split.unwrap();
            session.barrier_between(&[&update, &streams, q, c], &[result]);
            dispatch_served_hc_post(
                session.encoder_mut(),
                &mut reg,
                d,
                &update,
                &streams,
                q,
                c,
                result,
                rows as u32,
                32,
            )
            .unwrap();
            session.finish().unwrap();

            let expected = outputs();
            let [pre, post, comb, out] = &expected;
            let mut e = d.command_encoder().unwrap();
            let fenced = if ffn {
                dispatch_served_hc_ffn_split
            } else {
                dispatch_served_hc_split_sinkhorn
            };
            fenced(
                &mut e,
                &mut reg,
                d,
                &mixes,
                &scale,
                &bias,
                pre,
                post,
                comb,
                rows as u32,
            )
            .unwrap();
            dispatch_served_hc_post(
                &mut e,
                &mut reg,
                d,
                &update,
                &streams,
                post,
                comb,
                out,
                rows as u32,
                32,
            )
            .unwrap();
            e.commit_and_wait().unwrap();
            for (lhs, rhs) in expected.iter().zip(&actual) {
                assert_eq!(
                    lhs.as_slice::<u32>().unwrap(),
                    rhs.as_slice::<u32>().unwrap()
                );
            }
        }
    }
}

#[test]
fn short_hc_uses_previous_mix_and_exact_norm_tree() {
    use mlx_native::ops::deepseek41_served_norm::{
        dispatch_deepseek41_served_ffn_norm, dispatch_deepseek41_served_norm, ServedNorm,
    };
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let alloc = |shape: &[usize]| {
        d.alloc_buffer(
            4 * shape.iter().product::<usize>(),
            DType::F32,
            shape.to_vec(),
        )
        .unwrap()
    };
    let mut seed = 1017u32;
    let mut fill = |shape: &[usize]| {
        let mut x = alloc(shape);
        for v in x.as_mut_slice::<f32>().unwrap() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed as i32) as f32 / 2147483648.;
        }
        x
    };
    let w = fill(&[24, 20480]);
    let norm = fill(&[5120]);
    for rows in 1..=6 {
        let x = fill(&[rows, 4, 5120]);
        let previous = fill(&[rows, 4]);
        let collapsed = alloc(&[rows, 5120]);
        let expected = alloc(&[rows, 5120]);
        let actual = alloc(&[rows, 5120]);
        let mixes = alloc(&[rows, 24]);
        let combined = alloc(&[rows, 24]);
        if rows == 1 {
            let mut e = d.command_encoder().unwrap();
            let aliased = norm.with_shape(vec![1, 5120]).unwrap();
            assert!(dispatch_served_hc_decode_input(
                &mut e, &mut reg, &d, &x, &w, &previous, &norm, &combined, &aliased, 1e-6, false,
            )
            .is_err());
        }
        for ffn in [false, true] {
            let mut e = d.command_encoder().unwrap();
            dispatch_served_hc_decode_dot(&mut e, &mut reg, &d, &x, &w, &mixes, 1e-6, ffn).unwrap();
            dispatch_served_hc_pre(
                &mut e,
                &mut reg,
                &d,
                &x,
                &previous,
                &collapsed,
                rows as u32,
                5120,
            )
            .unwrap();
            if ffn {
                dispatch_deepseek41_served_ffn_norm(
                    &mut e, &mut reg, &d, &collapsed, &norm, &expected, 1e-6,
                )
                .unwrap();
            } else {
                dispatch_deepseek41_served_norm(
                    &mut e,
                    &mut reg,
                    &d,
                    &collapsed,
                    &norm,
                    &expected,
                    1e-6,
                    ServedNorm::Decode,
                )
                .unwrap();
            }
            dispatch_served_hc_decode_input(
                &mut e, &mut reg, &d, &x, &w, &previous, &norm, &combined, &actual, 1e-6, ffn,
            )
            .unwrap();
            e.commit_and_wait().unwrap();
            for (a, b) in [(&mixes, &combined), (&expected, &actual)] {
                for (i, (x, y)) in a
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .zip(b.as_slice::<f32>().unwrap())
                    .enumerate()
                {
                    assert!(x.is_finite());
                    assert_eq!(x.to_bits(), y.to_bits(), "rows={rows} ffn={ffn} index={i}");
                }
            }
        }
    }
}
