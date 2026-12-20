#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41_activation_quant::{
    dispatch_deepseek41_activation_fake_quant_bf16, DeepSeek41ActivationFormat,
    DeepSeek41ActivationQuantLayout,
};
use mlx_native::ops::deepseek41_attention::dispatch_deepseek41_rotate;
use mlx_native::ops::deepseek41_served_linear::{query, DeepSeek41DecodeWeights};
use mlx_native::ops::deepseek41_served_norm::{dispatch_deepseek41_served_norm, ServedNorm};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

#[test]
fn packed_heads_match_separate_projections_and_window() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let alloc = |ty: DType, shape: &[usize]| {
        let bytes = shape.iter().product::<usize>() * ty.size_of();
        device.alloc_buffer(bytes, ty, shape.to_vec()).unwrap()
    };
    let mut rng = 1017u32;
    let mut matrix = |shape: &[usize]| {
        let mut m = alloc(DType::F32, shape);
        for x in m.as_mut_slice::<f32>().unwrap() {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = ((rng >> 28) as i32 - 8) as f32 / 32.;
        }
        m
    };
    let mut pack = |shape: &[usize]| {
        DeepSeek41DecodeWeights::try_pack(&mut registry, &device, &matrix(shape))
            .unwrap()
            .unwrap()
            .1
    };
    let qa = pack(&[1280, 5120]);
    let kv = pack(&[512, 5120]);
    let qb = pack(&[32768, 1280]);
    let qa_norm = matrix(&[1280]);
    let kv_norm = matrix(&[512]);
    for rows in 1..=6 {
        check_rows(
            &device,
            &mut registry,
            query::QueryWeights {
                qa: &qa,
                kv: &kv,
                qb: &qb,
                qa_norm: &qa_norm,
                kv_norm: &kv_norm,
            },
            &alloc,
            matrix(&[rows, 64]),
            matrix(&[rows, 5120]),
        );
    }
}

fn check_rows(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    weights: query::QueryWeights<'_>,
    alloc: &impl Fn(DType, &[usize]) -> MlxBuffer,
    phases: MlxBuffer,
    mut x: MlxBuffer,
) {
    let rows = x.shape()[0];
    let raw = alloc(DType::F32, &[rows, 1792]);
    // A logical F32 view need not be aligned to a four-float vector.
    let mut qr = alloc(DType::F32, &[rows * 1280 + 1])
        .slice_view(4, rows * 1280)
        .with_shape(vec![rows, 1280])
        .unwrap();
    let mut q = alloc(DType::BF16, &[1, rows, 64, 512]);
    let mut win = alloc(DType::BF16, &[1, rows, 512]);
    let mut fault = alloc(DType::U32, &[1]);
    let a = alloc(DType::F32, &[rows, 1280]);
    let k = alloc(DType::F32, &[rows, 512]);
    let expected_qr = alloc(DType::F32, &[rows, 1280]);
    let norm_k = alloc(DType::F32, &[rows, 512]);
    let projected = alloc(DType::F32, &[rows, 32768]);
    let expected_q = alloc(DType::BF16, q.shape());
    let expected_win = alloc(DType::BF16, win.shape());
    let mut expected_fault = alloc(DType::U32, &[1]);
    let eps = 1e-6;
    let mut encoder = device.command_encoder().unwrap();
    let alias = raw
        .slice_view(0, rows * 1280)
        .with_shape(vec![rows, 1280])
        .unwrap();
    for (latent, epsilon) in [(&alias, eps), (&qr, f32::NAN), (&qr, 0.)] {
        assert!(query::dispatch(
            &mut encoder,
            registry,
            device,
            &x,
            query::QueryWeights { ..weights },
            &phases,
            epsilon,
            &raw,
            latent,
            &q,
            &win,
            &fault
        )
        .is_err());
    }
    let other = if rows == 1 { 2 } else { 1 };
    let wrong_phases = alloc(DType::F32, &[other, 64]);
    let wrong_query = alloc(DType::BF16, &[1, rows, 32, 1024]);
    q.as_mut_slice::<u16>().unwrap().fill(0x7fc1);
    for (phase, dst) in [(&wrong_phases, &q), (&phases, &wrong_query)] {
        assert!(query::project_after_index(
            &mut encoder,
            registry,
            device,
            &qr,
            phase,
            weights.qb,
            dst,
        )
        .is_err());
    }
    if rows == 6 {
        assert!(query::project_after_index(
            &mut encoder,
            registry,
            device,
            &alloc(DType::F32, &[7, 1280]),
            &alloc(DType::F32, &[7, 64]),
            weights.qb,
            &alloc(DType::BF16, &[1, 7, 64, 512]),
        )
        .is_err());
    }
    encoder.commit_and_wait().unwrap();
    assert!(q.as_slice::<u16>().unwrap().iter().all(|&v| v == 0x7fc1));
    let layout = DeepSeek41ActivationQuantLayout::new(
        DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32,
        rows,
        512,
    )
    .unwrap();
    let mut norm = alloc(DType::F32, &[512]);
    for case in 0..20 {
        // Test one bad block at a time, then require a clean retry.
        let bad_block = (1..=16).contains(&case);
        norm.as_mut_slice::<f32>()
            .unwrap()
            .copy_from_slice(weights.kv_norm.as_slice::<f32>().unwrap());
        if bad_block {
            norm.as_mut_slice::<f32>().unwrap()[32 * case - 1] = f32::NAN;
        }
        if case == 18 {
            x.as_mut_slice::<f32>().unwrap().fill(0.);
        }
        if case == 19 {
            x.as_mut_slice::<f32>().unwrap()[(rows - 1) * 5120] = f32::NAN;
        }
        expected_fault.as_mut_slice::<u32>().unwrap()[0] = 2;
        let mut enc = device.command_encoder().unwrap();
        for (bank, norm, product, normalized, mode) in [
            (
                weights.qa,
                weights.qa_norm,
                &a,
                &expected_qr,
                ServedNorm::Decode,
            ),
            (weights.kv, &norm, &k, &norm_k, ServedNorm::Strided),
        ] {
            bank.dispatch(&mut enc, registry, device, &x, product)
                .unwrap();
            dispatch_deepseek41_served_norm(
                &mut enc, registry, device, product, norm, normalized, eps, mode,
            )
            .unwrap();
        }
        weights
            .qb
            .dispatch(&mut enc, registry, device, &expected_qr, &projected)
            .unwrap();
        for (input, output, heads) in [(&projected, &expected_q, 64), (&norm_k, &expected_win, 1)] {
            let shape = vec![1, rows, heads, 512];
            dispatch_deepseek41_rotate(
                &mut enc,
                registry,
                device,
                &input.with_shape(shape.clone()).unwrap(),
                &phases,
                &output.with_shape(shape).unwrap(),
                false,
            )
            .unwrap();
        }
        dispatch_deepseek41_activation_fake_quant_bf16(
            &mut enc,
            registry,
            device,
            &expected_win.with_shape(vec![rows, 512]).unwrap(),
            &expected_fault,
            layout,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        for split in [false, true] {
            let mut enc = device.command_encoder().unwrap();
            fault.as_mut_slice::<u32>().unwrap()[0] = 2;
            win.as_mut_slice::<u16>().unwrap().fill(0xa3a3);
            qr.as_logical_mut_slice::<f32>().unwrap().fill(f32::NAN);
            q.as_mut_slice::<u16>().unwrap().fill(0x7fc1);
            query::dispatch_ordered(
                &mut enc,
                registry,
                device,
                &x,
                query::QueryWeights {
                    kv_norm: &norm,
                    ..weights
                },
                &phases,
                eps,
                &raw,
                &qr,
                &q,
                &win,
                &fault,
                split,
            )
            .unwrap();
            if split {
                // Also exercise the clean retry in a single command buffer.
                if case != 17 {
                    enc.commit_and_wait().unwrap();
                    assert!(q.as_slice::<u16>().unwrap().iter().all(|&v| v == 0x7fc1));
                    enc = device.command_encoder().unwrap();
                }
                query::project_after_index(
                    &mut enc, registry, device, &qr, &phases, weights.qb, &q,
                )
                .unwrap();
            }
            enc.commit_and_wait().unwrap();
            assert_eq!(
                expected_fault.as_slice::<u32>().unwrap(),
                &[2 | u32::from(bad_block || case == 19)]
            );
            let planes = raw.as_slice::<u32>().unwrap().split_at(rows * 1280);
            assert_eq!(planes.0, a.as_slice::<u32>().unwrap());
            assert_eq!(planes.1, k.as_slice::<u32>().unwrap());
            for (actual, expected) in [
                (&qr, &expected_qr),
                (&q, &expected_q),
                (&win, &expected_win),
                (&fault, &expected_fault),
            ] {
                let same = if actual.dtype() == DType::BF16 {
                    actual.as_logical_slice::<u16>().unwrap()
                        == expected.as_logical_slice::<u16>().unwrap()
                } else {
                    actual.as_logical_slice::<u32>().unwrap()
                        == expected.as_logical_slice::<u32>().unwrap()
                };
                assert!(same, "case {case}, {:?}", actual.shape());
            }
        }
    }
}
