#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41_activation_quant::{
    dispatch_deepseek41_activation_fake_quant_bf16, DeepSeek41ActivationFormat,
    DeepSeek41ActivationQuantLayout,
};
use mlx_native::ops::deepseek41_attention::dispatch_deepseek41_rotate;
use mlx_native::ops::deepseek41_served_linear::{query, DeepSeek41DecodeWeights};
use mlx_native::ops::deepseek41_served_norm::{dispatch_deepseek41_served_norm, ServedNorm};
use mlx_native::{DType, KernelRegistry, MlxDevice};

#[test]
fn singleton_heads_match_separate_projections_and_window() {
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
    let phases = matrix(&[1, 64]);
    let mut x = matrix(&[1, 5120]);
    let raw = alloc(DType::F32, &[1, 1792]);
    // A logical F32 view need not be aligned to a four-float vector.
    let mut qr = alloc(DType::F32, &[1281])
        .slice_view(4, 1280)
        .with_shape(vec![1, 1280])
        .unwrap();
    let mut q = alloc(DType::BF16, &[1, 1, 64, 512]);
    let mut win = alloc(DType::BF16, &[1, 1, 512]);
    let mut fault = alloc(DType::U32, &[1]);
    let a = alloc(DType::F32, &[1, 1280]);
    let k = alloc(DType::F32, &[1, 512]);
    let expected_qr = alloc(DType::F32, &[1, 1280]);
    let norm_k = alloc(DType::F32, &[1, 512]);
    let projected = alloc(DType::F32, &[1, 32768]);
    let expected_q = alloc(DType::BF16, q.shape());
    let expected_win = alloc(DType::BF16, win.shape());
    let mut expected_fault = alloc(DType::U32, &[1]);
    let weights = || query::QueryWeights {
        qa: &qa,
        kv: &kv,
        qb: &qb,
        qa_norm: &qa_norm,
        kv_norm: &kv_norm,
    };
    let eps = 1e-6;
    let mut encoder = device.command_encoder().unwrap();
    let alias = raw.slice_view(0, 1280).with_shape(vec![1, 1280]).unwrap();
    for (latent, epsilon) in [(&alias, eps), (&qr, f32::NAN), (&qr, 0.)] {
        assert!(query::dispatch(
            &mut encoder,
            &mut registry,
            &device,
            &x,
            weights(),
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
    encoder.commit_and_wait().unwrap();
    let layout = DeepSeek41ActivationQuantLayout::new(
        DeepSeek41ActivationFormat::Fp8E4m3E8m0Block32,
        1,
        512,
    )
    .unwrap();
    let mut norm = alloc(DType::F32, &[512]);
    for case in 0..20 {
        // Test one bad block at a time, then require a clean retry.
        let bad_block = (1..=16).contains(&case);
        norm.as_mut_slice::<f32>()
            .unwrap()
            .copy_from_slice(kv_norm.as_slice::<f32>().unwrap());
        if bad_block {
            norm.as_mut_slice::<f32>().unwrap()[32 * case - 1] = f32::NAN;
        }
        if case == 18 {
            x.as_mut_slice::<f32>().unwrap().fill(0.);
        }
        if case == 19 {
            x.as_mut_slice::<f32>().unwrap()[0] = f32::NAN;
        }
        expected_fault.as_mut_slice::<u32>().unwrap()[0] = 2;
        let mut enc = device.command_encoder().unwrap();
        for (bank, norm, product, normalized, mode) in [
            (&qa, &qa_norm, &a, &expected_qr, ServedNorm::Decode),
            (&kv, &norm, &k, &norm_k, ServedNorm::Strided),
        ] {
            bank.dispatch(&mut enc, &mut registry, &device, &x, product)
                .unwrap();
            dispatch_deepseek41_served_norm(
                &mut enc,
                &mut registry,
                &device,
                product,
                norm,
                normalized,
                eps,
                mode,
            )
            .unwrap();
        }
        qb.dispatch(&mut enc, &mut registry, &device, &expected_qr, &projected)
            .unwrap();
        for (input, output, heads) in [(&projected, &expected_q, 64), (&norm_k, &expected_win, 1)] {
            let shape = vec![1, 1, heads, 512];
            dispatch_deepseek41_rotate(
                &mut enc,
                &mut registry,
                &device,
                &input.with_shape(shape.clone()).unwrap(),
                &phases,
                &output.with_shape(shape).unwrap(),
                false,
            )
            .unwrap();
        }
        dispatch_deepseek41_activation_fake_quant_bf16(
            &mut enc,
            &mut registry,
            &device,
            &expected_win.with_shape(vec![1, 512]).unwrap(),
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
                &mut registry,
                &device,
                &x,
                query::QueryWeights {
                    kv_norm: &norm,
                    ..weights()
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
                enc.commit_and_wait().unwrap();
                assert!(q.as_slice::<u16>().unwrap().iter().all(|&v| v == 0x7fc1));
                enc = device.command_encoder().unwrap();
                query::project_after_index(&mut enc, &mut registry, &device, &qr, &phases, &qb, &q)
                    .unwrap();
            }
            enc.commit_and_wait().unwrap();
            assert_eq!(
                expected_fault.as_slice::<u32>().unwrap(),
                &[2 | u32::from(bad_block || case == 19)]
            );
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
