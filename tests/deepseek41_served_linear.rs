#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_served_linear::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn matrix(device: &MlxDevice, rows: usize, cols: usize) -> MlxBuffer {
    let len = rows * cols;
    device
        .alloc_buffer((len + 1) * 4, DType::F32, vec![len + 1])
        .unwrap()
        .slice_view(4, len)
        .with_shape(vec![rows, cols])
        .unwrap()
}

fn exercise(device: &MlxDevice, registry: &mut KernelRegistry, k: usize, n: usize) {
    let mut w = matrix(device, n, k);
    let weights = w.as_mut_slice::<f32>().unwrap();
    weights.fill(0.0);
    let step = if k == 8192 { 512 } else { 256 };
    let last_large = if k == 5120 { 4096 } else { 2 * step };
    // Use only unit coefficients for cancellation so each 32-weight block
    // is exactly representable with a shared MXFP8 exponent.
    for (c, col) in weights.chunks_exact_mut(k).enumerate() {
        match c {
            0 => col[..4].copy_from_slice(&[1., 1., -1., 1.]),
            1 => {
                col[0] = 1.;
                col[8] = -1.;
                col[9] = 1.;
            }
            2 => {
                col[0] = 1.;
                col[step] = 1.;
                col[last_large] = -1.;
            }
            3 if k != 5120 => {
                col[0] = 1.;
                col[32] = 1.;
                col[last_large] = -1.;
            }
            4 if k == 1280 => {
                col[0] = 1.;
                col[16] = 1.;
                col[128] = -1.;
            }
            7 if k != 5120 => {
                col[0] = 1.;
                col[last_large] = -1.;
                col[last_large + 1] = 1.;
            }
            5 | 6 => {
                col[96] = 1.;
                col[97] = (2 * (c - 5) + 1) as f32 / 256.;
            }
            _ => {
                col[k - 1] = (c % 23) as f32 - 11.;
                col[k / 2 + 7] = (c % 7) as f32;
            }
        }
    }
    let mut packed = device
        .alloc_buffer(n * k * 2, DType::BF16, vec![n, k])
        .unwrap();
    for (p, &v) in packed
        .as_mut_slice::<bf16>()
        .unwrap()
        .iter_mut()
        .zip(weights.iter())
    {
        *p = bf16::from_f32(v);
    }
    for rows in 1..=6 {
        let mut x = matrix(device, rows, k);
        let mut out = matrix(device, rows, n);
        out.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        for (r, row) in x
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(k)
            .enumerate()
        {
            let scale = (1 << r) as f32;
            row.fill(scale);
            for i in [0, 2, 8, 128, last_large] {
                row[i] = scale * 67_108_864.;
            }
            row[k - 1] = (r + 1) as f32;
        }
        let mut encoder = device.command_encoder().unwrap();
        dispatch_deepseek41_served_linear(&mut encoder, registry, device, &x, &w, &out).unwrap();
        let compact = matrix(device, rows, n);
        dispatch_deepseek41_served_linear(&mut encoder, registry, device, &x, &packed, &compact)
            .unwrap();
        encoder.commit_and_wait().unwrap();
        assert_eq!(
            out.as_slice::<f32>().unwrap(),
            compact.as_slice::<f32>().unwrap()
        );
        for (r, row) in out.as_slice::<f32>().unwrap().chunks_exact(n).enumerate() {
            let scale = (1 << r) as f32;
            for (c, &actual) in row.iter().enumerate() {
                // Hand-derived witnesses avoid assuming an implementation
                // order for Metal's full-width simd_sum.
                let expected = match c {
                    0 => scale,                    // left-to-right inside a fragment
                    1 if k == 5120 => 0.,          // unit lost in the second 8-wide fragment
                    1 => scale,                    // cancellation inside a single 16-wide fragment
                    2 => 0.,                       // unit lost before cancellation across K steps
                    3 if k != 5120 => scale,       // separate lane retains the unit
                    4 if k == 1280 => scale,       // lanes 0 and 8 combine before lane 1
                    5 => scale,                    // BF16 halfway, even lower neighbor
                    6 => scale * (1. + 2. / 128.), // odd lower neighbor
                    7 if k != 5120 => 0.,          // restart each 16-wide dot before adding it
                    _ => {
                        let tail = (r + 1) as f32 * ((c % 23) as f32 - 11.);
                        bf16::from_f32(tail + scale * (c % 7) as f32).to_f32()
                    }
                };
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "K={k} N={n} rows={rows} [{r},{c}]"
                );
            }
        }
    }
}

#[test]
fn served_attention_reductions_and_bf16_boundaries() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (k, n) in [
        (5120, 1280),
        (5120, 512),
        (1280, 32768),
        (1280, 4096),
        (8192, 5120),
    ] {
        exercise(&device, &mut registry, k, n);
    }
    for name in DEEPSEEK41_SERVED_LINEAR_KERNELS {
        assert!(registry.pipeline_identity(name).unwrap().precise_fp32_math);
    }
}

#[test]
fn control_projections_preserve_raw_pool_scores_and_ordered_folds() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let k = 5120;
    for (rows, n, narrow) in [(1, 512, false), (6, 512, true), (3, 32, true)] {
        let mut x = matrix(&d, rows, k);
        let mut w = d
            .alloc_buffer((n * k + 1) * 2, DType::BF16, vec![n * k + 1])
            .unwrap()
            .slice_view(2, n * k)
            .with_shape(vec![n, k])
            .unwrap();
        let y = matrix(&d, rows, n);
        for (i, r) in x
            .as_logical_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(k)
            .enumerate()
        {
            r.fill(1.);
            r[k - 1] = (i + 1) as f32;
        }
        for r in w
            .as_logical_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(k)
        {
            r.fill(bf16::ZERO);
            r[0] = bf16::from_f32(67_108_864.);
            r[256] = bf16::ONE;
            r[4096] = -r[0];
            r[k - 2] = bf16::from_f32(1. / 512.);
            r[k - 1] = bf16::ONE;
        }
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_served_linear_bf16(&mut enc, &mut reg, &d, &x, &w, &y, narrow).unwrap();
        enc.commit_and_wait().unwrap();
        for (i, &v) in y.as_logical_slice::<f32>().unwrap().iter().enumerate() {
            assert_eq!(v, (i / n + 1) as f32 + if narrow { 0. } else { 1. / 512. });
        }
    }
}

#[test]
fn wider_control_rows_preserve_head_and_kv_lane_order() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for n in [32, 512] {
        let mut w = d
            .alloc_buffer(2 * n * 5120, DType::BF16, vec![n, 5120])
            .unwrap();
        for col in w.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(5120) {
            col.fill(bf16::ZERO);
            col[0] = bf16::from_f32(67_108_864.);
            col[64] = bf16::ONE;
            col[128] = -col[0];
            col[5119] = bf16::ONE;
        }
        for rows in 7..=16 {
            let mut x = matrix(&d, rows, 5120);
            let y = matrix(&d, rows, n);
            for (i, r) in x
                .as_logical_mut_slice::<f32>()
                .unwrap()
                .chunks_exact_mut(5120)
                .enumerate()
            {
                r.fill(1.);
                r[5119] = (i + 1) as f32;
            }
            let mut enc = d.command_encoder().unwrap();
            if n == 512 {
                assert!(dispatch_deepseek41_served_linear_bf16(
                    &mut enc, &mut reg, &d, &x, &w, &y, false
                )
                .is_err());
            }
            let result =
                dispatch_deepseek41_served_linear_bf16(&mut enc, &mut reg, &d, &x, &w, &y, true);
            if rows == 16 {
                assert!(result.is_err());
                continue;
            }
            result.unwrap();
            enc.commit_and_wait().unwrap();
            for (i, row) in y
                .as_logical_slice::<f32>()
                .unwrap()
                .chunks_exact(n)
                .enumerate()
            {
                // Lane 16 retains the unit for index heads. With 16 lanes
                // all three terms meet in stripe zero and the unit is lost.
                let expected = (i + 1 + usize::from(n == 32)) as f32;
                assert!(row.iter().all(|&v| v == expected), "M={rows} N={n} row={i}");
            }
        }
    }
    assert!(reg
        .pipeline_identity("deepseek41_served_linear_wide_control")
        .unwrap()
        .precise_fp32_math);
}
