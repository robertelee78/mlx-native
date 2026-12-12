//! Served RMS must round twice, independently of verifier block width.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_served_norm::{dispatch_deepseek41_served_norm, ServedNorm};
use mlx_native::{DType, KernelRegistry, MlxDevice};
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
