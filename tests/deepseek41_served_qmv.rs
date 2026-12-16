#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_served_linear::DeepSeek41DecodeWeights;
use mlx_native::ops::deepseek41_served_qmv::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

// Neither activation nor weight views need vector alignment.
fn matrix(device: &MlxDevice, dtype: DType, rows: usize, cols: usize) -> MlxBuffer {
    let len = rows * cols;
    device
        .alloc_buffer((len + 1) * dtype.size_of(), dtype, vec![len + 1])
        .unwrap()
        .slice_view(dtype.size_of() as u64, len)
        .with_shape(vec![rows, cols])
        .unwrap()
}

fn fill_weights<T: Copy>(weights: &mut [T], k: usize, encode: impl Fn(f32) -> T) {
    // The allocations are zero-filled. Every coefficient in a group of
    // 32 fits E4M3 with one common power-of-two scale.
    for (c, col) in weights.chunks_exact_mut(k).enumerate() {
        let taps: &[(usize, f32)] = match c {
            0 => &[(0, 1.), (1, 1.), (4, -1.), (5, 1.)],
            1 => &[(0, 1.), (8, -1.), (12, 1.)],
            2 => &[(0, 1.), (512, 1.), (1024, -1.)],
            3 => &[(0, 1.), (32, 1.), (1024, -1.)],
            4 => &[(0, 1.), (32, 1.), (256, -1.)],
            5 => &[(0, 1.), (256, -1.), (260, 1.)],
            6 => &[(0, 1.), (1024, -1.), (1028, 1.)],
            7 => &[(96, 1.), (97, 1. / 256.)],
            8 => &[(96, 1.), (97, 3. / 256.)],
            _ => {
                col[k / 2 + 7] = encode((c % 7) as f32);
                col[k - 1] = encode((c % 23) as f32 - 11.);
                continue;
            }
        };
        for &(i, weight) in taps {
            col[i] = encode(weight);
        }
    }
}

#[test]
fn short_products_preserve_fragment_group_lane_and_rounding_boundaries() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (k, n, dtype) in [
        (15360, 5120, DType::BF16),
        (6144, 25600, DType::F32),
        (5120, 512, DType::BF16),
        (5120, 1280, DType::BF16),
        (1280, 32768, DType::BF16),
        (1280, 4096, DType::F32),
        (8192, 5120, DType::BF16),
        (5120, 2304, DType::BF16),
        (2304, 5120, DType::BF16),
        (5120, 2304, DType::F32),
        (2304, 5120, DType::F32),
    ] {
        let mut w = matrix(&device, dtype, n, k);
        if dtype == DType::BF16 {
            fill_weights(w.as_mut_slice::<bf16>().unwrap(), k, bf16::from_f32);
        } else {
            fill_weights(w.as_mut_slice::<f32>().unwrap(), k, |v| v);
        }
        let verify = matches!((k, n), (15360, 5120) | (6144, 25600) | (5120, 512));
        let max_rows = match n {
            512 => 11,
            _ if verify => 6,
            _ => 5,
        };
        let engram = (k == 6144).then(|| {
            DeepSeek41DecodeWeights::try_pack(&mut registry, &device, &w)
                .unwrap()
                .unwrap()
                .1
        });
        for m in 1..=max_rows {
            let mut x = matrix(&device, DType::F32, m, k);
            let mut y = matrix(&device, DType::F32, m, n);
            y.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            for (r, row) in x
                .as_mut_slice::<f32>()
                .unwrap()
                .chunks_exact_mut(k)
                .enumerate()
            {
                let unit = (1 << r) as f32;
                row.fill(unit);
                for i in [0, 4, 8, 256, 1024] {
                    row[i] = 67_108_864. * unit;
                }
                row[k - 1] = (r + 1) as f32;
            }
            let mut encoder = device.command_encoder().unwrap();
            dispatch_deepseek41_served_qmv(&mut encoder, &mut registry, &device, &x, &w, &y)
                .unwrap();
            encoder.commit_and_wait().unwrap();
            if let Some(packed) = &engram {
                let mut result = matrix(&device, DType::F32, m, n);
                result.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
                let mut encoder = device.command_encoder().unwrap();
                let dispatch = packed.dispatch(&mut encoder, &mut registry, &device, &x, &result);
                if m == 1 || device.name() == "Apple M5 Ultra" {
                    dispatch.unwrap();
                    encoder.commit_and_wait().unwrap();
                    assert_eq!(
                        y.as_slice::<u32>().unwrap(),
                        result.as_slice::<u32>().unwrap()
                    );
                } else {
                    assert!(dispatch.is_err());
                }
            }
            for (r, row) in y.as_slice::<f32>().unwrap().chunks_exact(n).enumerate() {
                let unit = (1 << r) as f32;
                for (c, value) in row.iter().enumerate() {
                    // At 2^26 the unit disappears on either side of zero.
                    // Derive the surviving terms without emulating simd_sum.
                    let lane8 = m == 1 || (verify && m <= 6);
                    let expected = match c {
                        0 if lane8 => unit,  // continuous eight-term dot
                        1 if !lane8 => unit, // cancellation before the fourth dot4
                        0..=2 => 0.,         // same-lane unit lost before the final group
                        3 => unit,           // independent lane survives until the final sum
                        4 => unit,           // wide lanes 0 and 8 cancel before adding lane 1
                        5 | 6 => 0.,         // restart each fragment/group before accumulating
                        7 => unit,           // BF16 midpoint: lower neighbor is even
                        8 => unit * (1. + 2. / 128.),
                        _ => bf16::from_f32(
                            unit * (c % 7) as f32 + (r + 1) as f32 * ((c % 23) as f32 - 11.),
                        )
                        .to_f32(),
                    };
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "{dtype:?} M={m} K={k} N={n} [{r},{c}]"
                    );
                }
            }
        }
        if let Some(packed) = engram {
            let mut encoder = device.command_encoder().unwrap();
            let input = matrix(&device, DType::F32, 7, k);
            let output = matrix(&device, DType::F32, 7, n);
            assert!(packed
                .dispatch(&mut encoder, &mut registry, &device, &input, &output)
                .is_err());
            drop(packed);
            w.as_mut_slice::<f32>().unwrap()[k * n - 1] = f32::from_bits(0x3f80_0001);
            assert!(
                DeepSeek41DecodeWeights::try_pack(&mut registry, &device, &w)
                    .unwrap()
                    .is_none()
            );
        }
    }
    for name in DEEPSEEK41_SERVED_QMV_KERNELS {
        assert!(registry.pipeline_identity(name).unwrap().precise_fp32_math);
    }
}

#[test]
fn rejects_overlaps_wrong_layout_and_six_row_matrix_route() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let mut reject = |x: &MlxBuffer, w: &MlxBuffer, y: &MlxBuffer| {
        assert!(
            dispatch_deepseek41_served_qmv(&mut encoder, &mut registry, &device, x, w, y).is_err()
        );
    };
    let x = matrix(&device, DType::F32, 5, 5120);
    let w = matrix(&device, DType::F32, 512, 5120);
    let y = matrix(&device, DType::F32, 5, 512);
    let overlap = |base: &MlxBuffer| {
        base.slice_view(4, 5 * 512)
            .with_shape(vec![5, 512])
            .unwrap()
    };
    reject(&x, &w, &overlap(&x));
    reject(&x, &w, &overlap(&w));
    reject(
        &w.slice_view(4, 5 * 5120).with_shape(vec![5, 5120]).unwrap(),
        &w,
        &y,
    );
    reject(&x, &matrix(&device, DType::F16, 512, 5120), &y);
    reject(&x, &matrix(&device, DType::BF16, 512, 1280), &y);
    reject(&x, &w, &matrix(&device, DType::F32, 512, 5));
    reject(
        &x,
        &device
            .alloc_buffer(4, DType::BF16, vec![512, 5120])
            .unwrap(),
        &y,
    );
    reject(
        &matrix(&device, DType::F32, 6, 5120),
        &matrix(&device, DType::BF16, 1280, 5120),
        &matrix(&device, DType::F32, 6, 1280),
    );
    reject(
        &matrix(&device, DType::F32, 6, 1280),
        &matrix(&device, DType::F32, 4096, 1280),
        &matrix(&device, DType::F32, 6, 4096),
    );
    reject(
        &matrix(&device, DType::F32, 12, 5120),
        &w,
        &matrix(&device, DType::F32, 12, 512),
    );
}

#[test]
fn grouped_heads_use_their_own_input_slice_in_both_reductions() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut w = matrix(&device, DType::BF16, 8192, 4096);
    for col in w.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(4096) {
        col[0] = bf16::ONE;
        col[8] = bf16::NEG_ONE;
        col[12] = bf16::ONE;
    }
    for m in [1, 5, 7, 13, 15, 17] {
        let mut x = matrix(&device, DType::F32, m, 32768);
        for (i, head) in x
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(4096)
            .enumerate()
        {
            head.fill((i + 1) as f32);
            if m > 1 {
                // The half-SIMD fold cancels the large terms before adding lane 12.
                head[0] = 67108864.;
                head[8] = 67108864.;
            }
        }
        let y = matrix(&device, DType::F32, m, 8192);
        let mut encoder = device.command_encoder().unwrap();
        dispatch_deepseek41_served_qmv(&mut encoder, &mut registry, &device, &x, &w, &y).unwrap();
        encoder.commit_and_wait().unwrap();
        for (i, head) in y.as_slice::<f32>().unwrap().chunks_exact(1024).enumerate() {
            assert!(head.iter().all(|&v| v == (i + 1) as f32));
        }
    }
}
