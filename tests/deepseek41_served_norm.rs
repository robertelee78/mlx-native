//! Served RMS must round twice, independently of verifier block width.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_served_norm::{dispatch_deepseek41_served_norm, ServedNorm};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

#[test]
fn scale_is_applied_to_rounded_normalized_values() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for (width, mode, ffn) in [
        (5120, ServedNorm::Decode, true),
        (512, ServedNorm::Strided, false),
        (5120, ServedNorm::Strided, false),
        (1280, ServedNorm::Decode, false),
        (5120, ServedNorm::Decode, false),
        (1280, ServedNorm::Matrix, false),
        (5120, ServedNorm::Matrix, false),
    ] {
        let rows = 3;
        let matrix = || {
            d.alloc_buffer(4 * (rows * width + 1), DType::F32, vec![rows * width + 1])
                .unwrap()
                .slice_view(4, rows * width)
                .with_shape(vec![rows, width])
                .unwrap()
        };
        let mut w = d.alloc_buffer(4 * width, DType::F32, vec![width]).unwrap();
        for (i, value) in w.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *value = (i % 17 + 1) as f32 / 19.0;
        }
        let mut x = matrix();
        let y = matrix();
        for (i, value) in x
            .as_logical_mut_slice::<f32>()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *value = match i / width {
                0 => 0.,
                1 => [0.25, -1.0, 1.25, -2.][i % 4],
                _ => [0.5, -1.75, 2.5, 3.][i % 4],
            };
        }
        let mut e = d.command_encoder().unwrap();
        if ffn {
            mlx_native::ops::deepseek41_served_norm::dispatch_deepseek41_served_ffn_norm(
                &mut e, &mut reg, &d, &x, &w, &y, 1e-6,
            )
            .unwrap();
        } else {
            dispatch_deepseek41_served_norm(&mut e, &mut reg, &d, &x, &w, &y, 1e-6, mode).unwrap();
        }
        e.commit_and_wait().unwrap();
        let mut sensitive = false;
        for (input, actual) in x
            .as_logical_slice::<f32>()
            .unwrap()
            .chunks_exact(width)
            .zip(y.as_logical_slice::<f32>().unwrap().chunks_exact(width))
        {
            let rms = (input.iter().map(|v| v * v).sum::<f32>() / width as f32 + 1e-6).sqrt();
            for ((&val, &out), &weight) in
                input.iter().zip(actual).zip(w.as_slice::<f32>().unwrap())
            {
                let want = bf(bf(val / rms) * bf(weight));
                sensitive |= want != bf(val / rms * bf(weight));
                assert_eq!(out, want, "{mode:?} width={width}");
            }
        }
        assert!(sensitive);
    }
}

#[test]
fn does_not_normalize_in_place_or_cross_an_incomplete_row() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut e = d.command_encoder().unwrap();
    for width in [31, 32] {
        let mat = || {
            d.alloc_buffer(width * 4, DType::F32, vec![1, width])
                .unwrap()
        };
        let x = mat();
        let w = d.alloc_buffer(width * 4, DType::F32, vec![width]).unwrap();
        let y = mat();
        let dst = if width == 32 { &x } else { &y };
        assert!(dispatch_deepseek41_served_norm(
            &mut e,
            &mut reg,
            &d,
            &x,
            &w,
            dst,
            1e-6,
            ServedNorm::Matrix
        )
        .is_err());
    }
}

#[test]
fn compact_collapse_matches_separate_strided_norm() {
    use mlx_native::ops::deepseek41_served_hc::dispatch_served_hc_pre;
    use mlx_native::ops::deepseek41_served_norm::{
        dispatch_deepseek41_served_collapse_norm, dispatch_deepseek41_served_collapse_norm_into,
        CollapseNormOutput,
    };
    use mlx_native::ops::elementwise::{cast, CastDirection};

    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    const WIDTH: usize = 5120;
    const ROWS: usize = 9;
    let plane = || {
        d.alloc_buffer(ROWS * WIDTH * 4, DType::F32, vec![ROWS, WIDTH])
            .unwrap()
    };
    let mut x = d
        .alloc_buffer(ROWS * WIDTH * 8, DType::BF16, vec![ROWS, 4, WIDTH])
        .unwrap();
    let mut pre = d
        .alloc_buffer(ROWS * 16, DType::F32, vec![ROWS, 4])
        .unwrap();
    let mut w = d.alloc_buffer(WIDTH * 4, DType::F32, vec![WIDTH]).unwrap();
    for (i, v) in w.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *v = (i % 31 + 1) as f32 / 19.0;
    }
    for p in pre.as_mut_slice::<f32>().unwrap().chunks_exact_mut(4) {
        p.copy_from_slice(&[1.0, 1.0 / 256.0, 0.78125, -0.75]);
    }
    for (i, v) in x.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
        let col = i % WIDTH;
        *v = match i / (4 * WIDTH) {
            0 => bf16::from_f32(-0.0),
            1 => bf16::from_bits(1),
            2 if i / WIDTH % 4 < 2 => bf16::ONE,
            2 => bf16::ZERO,
            3 if col == 5119 => bf16::INFINITY,
            4 if col == 0 => bf16::NAN,
            _ => bf16::from_f32(((i * 31 % 101) as f32 - 50.0) / 13.0),
        };
    }
    let collapsed = plane();
    let reference = plane();
    let mut fused = plane();
    fused.as_mut_slice::<f32>().unwrap().fill(-777.0);
    let mut e = d.command_encoder().unwrap();
    dispatch_served_hc_pre(
        &mut e,
        &mut reg,
        &d,
        &x,
        &pre,
        &collapsed,
        ROWS as u32,
        WIDTH as u32,
    )
    .unwrap();
    dispatch_deepseek41_served_norm(
        &mut e,
        &mut reg,
        &d,
        &collapsed,
        &w,
        &reference,
        1e-6,
        ServedNorm::Strided,
    )
    .unwrap();
    dispatch_deepseek41_served_collapse_norm(&mut e, &mut reg, &d, &x, &pre, &w, &fused, 1e-6)
        .unwrap();
    // The BF16 forms hold what a cast of the F32 form gives, bit for bit.
    let (wide, metal) = (plane(), d.metal_device());
    let [packed, alone, beside] = std::array::from_fn(|_| {
        d.alloc_buffer(ROWS * WIDTH * 2, DType::BF16, vec![ROWS, WIDTH])
            .unwrap()
    });
    cast(&mut e, &mut reg, metal, &fused, &packed, ROWS * WIDTH, CastDirection::F32ToBF16).unwrap();
    for output in [
        CollapseNormOutput::Bf16(&alone),
        CollapseNormOutput::Both(&wide, &beside),
    ] {
        dispatch_deepseek41_served_collapse_norm_into(
            &mut e, &mut reg, &d, &x, &pre, &w, output, 1e-6,
        )
        .unwrap();
    }
    e.commit_and_wait().unwrap();
    let want = packed.as_slice::<u16>().unwrap();
    assert!(alone.as_slice::<u16>().unwrap() == want);
    assert!(beside.as_slice::<u16>().unwrap() == want);
    assert!(wide.as_slice::<u32>().unwrap() == fused.as_slice::<u32>().unwrap());
    for (i, (&got, &want)) in fused
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .zip(reference.as_slice::<f32>().unwrap())
        .enumerate()
    {
        assert_eq!(got.to_bits(), want.to_bits(), "element {i}");
    }
    let mut e = d.command_encoder().unwrap();
    e.start_capture();
    // The BF16 form over the first half of the F32 form is refused.
    let half = MlxBuffer::from_raw(wide.metal_buffer().clone(), DType::BF16, vec![2 * ROWS * WIDTH]);
    let half = half.slice_view(0, ROWS * WIDTH).with_shape(vec![ROWS, WIDTH]).unwrap();
    for (narrow, fits) in [(&half, false), (&beside, true)] {
        let output = CollapseNormOutput::Both(&wide, narrow);
        let done = dispatch_deepseek41_served_collapse_norm_into(
            &mut e, &mut reg, &d, &x, &pre, &w, output, 1e-6,
        );
        assert_eq!(done.is_ok(), fits);
    }
    let nodes = e.take_capture().unwrap();
    let Some(mlx_native::CapturedNode::Dispatch { reads, writes, .. }) = nodes.first() else {
        panic!("no dispatch");
    };
    let range = |b: &MlxBuffer| {
        let start = b.contents_ptr() as usize + b.byte_offset() as usize;
        (start, start + b.data_byte_len())
    };
    assert_eq!(nodes.len(), 2);
    assert_eq!(reads[..], [range(&x), range(&pre), range(&w)]);
    assert_eq!(writes[..], [range(&wide), range(&beside)]);
    let alias = fused.slice_view(0, WIDTH).with_shape(vec![WIDTH]).unwrap();
    let mut e = d.command_encoder().unwrap();
    for (weight, eps) in [(&alias, 1e-6), (&w, f32::NAN), (&w, 0.0)] {
        assert!(dispatch_deepseek41_served_collapse_norm(
            &mut e, &mut reg, &d, &x, &pre, weight, &fused, eps,
        )
        .is_err());
    }
}
