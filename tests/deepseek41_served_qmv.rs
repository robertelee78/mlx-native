#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_served_linear::{DeepSeek41DecodeWeights, DeepSeek41DraftWeights};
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
fn packed_draft_matches_decoded_bits_and_rejects_inexact_banks() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (n, k, width) in [
        (5120, 15360, 15360),
        (1280, 5120, 5120),
        (32768, 1280, 1280),
        (8192, 4096, 32768),
        (5120, 8192, 8192),
        (2304, 5120, 5120),
        (5120, 2304, 2304),
    ] {
        let mut w = matrix(&device, DType::BF16, n, k);
        let data = w.as_mut_slice::<bf16>().unwrap();
        fill_weights(data, k, bf16::from_f32);
        // Keep the cancellation and midpoint sentinels. Exercise every code
        // and scale address in the remaining columns, including Q-B's tail.
        for (i, block) in data[9 * k..].chunks_exact_mut(32).enumerate() {
            let scale = f32::from_bits(((119 + i % 17) as u32) << 23);
            for (j, value) in block.iter_mut().enumerate() {
                let v = ((i * 13 + j * 7 + i / 17) % 31) as f32 - 15.;
                *value = bf16::from_f32(v * scale);
            }
        }
        if n == 8192 {
            let bad = w.with_shape(vec![4, 2048, 4096]).unwrap();
            assert!(DeepSeek41DraftWeights::try_pack(&mut registry, &device, &bad).is_err());
            w = w.with_shape(vec![8, 1024, 4096]).unwrap();
        }
        let packed = DeepSeek41DraftWeights::try_pack(&mut registry, &device, &w)
            .unwrap()
            .unwrap();
        assert_eq!(packed.byte_len(), n * k / 32 * 33);
        let tap = k == 15360;
        for rows in if tap { 2..=6 } else { 5..=5 } {
            let mut x = matrix(&device, DType::F32, rows, width);
            for (i, head) in x
                .as_mut_slice::<f32>()
                .unwrap()
                .chunks_exact_mut(k)
                .enumerate()
            {
                for (j, value) in head.iter_mut().enumerate() {
                    *value = (i + 1) as f32 * ((j % 47) as f32 - 21.);
                }
                head[..128].fill((i + 1) as f32);
                for j in [0, 4, 8, 256, 1024] {
                    head[j] = 67_108_864.;
                }
            }
            let expected = matrix(&device, DType::F32, rows, n);
            let mut actual = matrix(&device, DType::F32, rows, n);
            actual.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_served_qmv(&mut enc, &mut registry, &device, &x, &w, &expected)
                .unwrap();
            packed
                .dispatch(&mut enc, &mut registry, &device, &x, &actual)
                .unwrap();
            enc.commit_and_wait().unwrap();
            for (i, (a, b)) in expected
                .as_slice::<u32>()
                .unwrap()
                .iter()
                .zip(actual.as_slice::<u32>().unwrap())
                .enumerate()
            {
                assert_eq!(a, b, "N={n} row {} col {}", i / n, i % n);
            }
            if rows != 5 {
                continue;
            }
            let mut enc = device.command_encoder().unwrap();
            let narrow = matrix(&device, DType::BF16, 5, width);
            assert!(packed
                .dispatch(&mut enc, &mut registry, &device, &narrow, &actual)
                .is_err());
            if width != k {
                let wrong_group = matrix(&device, DType::F32, 5, k);
                assert!(packed
                    .dispatch(&mut enc, &mut registry, &device, &wrong_group, &actual)
                    .is_err());
            }
            let wrong = matrix(&device, DType::BF16, 5, n);
            assert!(packed
                .dispatch(&mut enc, &mut registry, &device, &x, &wrong)
                .is_err());
            let overlap = matrix(&device, DType::F32, 5, width.max(n));
            let view = |cols| {
                overlap
                    .slice_view(0, 5 * cols)
                    .with_shape(vec![5, cols])
                    .unwrap()
            };
            assert!(packed
                .dispatch(&mut enc, &mut registry, &device, &view(width), &view(n))
                .is_err());
        }
        let mut enc = device.command_encoder().unwrap();
        for &rows in if tap { &[1, 7][..] } else { &[1, 4, 6][..] } {
            let bad = matrix(&device, DType::F32, rows, width);
            let out = matrix(&device, DType::F32, rows, n);
            assert!(packed
                .dispatch(&mut enc, &mut registry, &device, &bad, &out)
                .is_err());
        }
        drop(enc);
        w.as_mut_slice::<bf16>().unwrap()[n * k - 1] = bf16::from_bits(0x3f81);
        assert!(DeepSeek41DraftWeights::try_pack(&mut registry, &device, &w)
            .unwrap()
            .is_none());
    }
    // KV remains dense. FC and Q-A cannot be transposed.
    for (n, k) in [(512, 5120), (15360, 5120), (5120, 1280)] {
        let unsupported = matrix(&device, DType::BF16, n, k);
        assert!(DeepSeek41DraftWeights::try_pack(&mut registry, &device, &unsupported).is_err());
    }
    let short = device
        .alloc_buffer(4, DType::BF16, vec![5120, 8192])
        .unwrap();
    assert!(DeepSeek41DraftWeights::try_pack(&mut registry, &device, &short).is_err());
    for name in [
        "deepseek41_served_qmv_draft_five",
        "deepseek41_served_qmv_fc_mx_two",
        "deepseek41_served_qmv_fc_mx_three",
        "deepseek41_served_qmv_fc_mx_four",
        "deepseek41_served_qmv_fc_mx_five",
        "deepseek41_served_qmv_fc_mx_six",
    ] {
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

/// Random rows with signed zeros, subnormals and values close to the edges of
/// BF16 mixed in. `spread` sets how far the exponents lie apart.
fn row_values(out: &mut [f32], state: &mut u64, spread: u32) {
    for v in out {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let bits = (*state >> 16) as u32;
        let sign = bits & 0x8000_0000;
        *v = f32::from_bits(match bits & 15 {
            0 => sign,                              // +0 and -0
            1 => sign | ((bits >> 8) & 0x7f) << 16, // BF16 subnormals and zeros
            2 => sign | 0x0080_0000,                // smallest normal
            _ => {
                let exponent = 127 - spread / 2 + (bits >> 8) % spread;
                sign | exponent << 23 | (bits >> 16 & 0x7f) << 16
            }
        });
    }
}

#[test]
fn shared_expert_rows_do_not_depend_on_the_writing_step() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    const MOST: usize = DEEPSEEK41_SERVED_WRITING_ROWS;
    for (k, n) in [(5120, 2304), (2304, 5120)] {
        for dtype in [DType::BF16, DType::F32] {
            let mut w = matrix(&device, dtype, n, k);
            let mut x = matrix(&device, DType::F32, MOST, k);
            for round in 0..40 {
                let spread = [4, 12, 40][round % 3];
                let mut values = vec![0f32; n * k];
                row_values(&mut values, &mut state, spread);
                if dtype == DType::BF16 {
                    let out = w.as_mut_slice::<bf16>().unwrap();
                    for (o, v) in out.iter_mut().zip(&values) {
                        *o = bf16::from_f32(*v);
                    }
                } else {
                    w.as_mut_slice::<f32>().unwrap().copy_from_slice(&values);
                }
                let rows = x.as_mut_slice::<f32>().unwrap();
                row_values(rows, &mut state, spread);
                match round % 10 {
                    // A whole row of one kind of zero, and one of tiny values.
                    8 => {
                        rows[..k].fill(-0.0);
                        rows[k..2 * k].fill(0.0);
                    }
                    9 => rows[..2 * k].iter_mut().for_each(|v| *v *= 1e-36),
                    _ => {}
                }
                let run = |registry: &mut KernelRegistry, first: usize, m: usize, new: bool| {
                    let x = x
                        .slice_view((first * k * 4) as u64, m * k)
                        .with_shape(vec![m, k])
                        .unwrap();
                    let mut y = matrix(&device, DType::F32, m, n);
                    y.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
                    let mut encoder = device.command_encoder().unwrap();
                    let product = if new {
                        dispatch_deepseek41_served_shared_rows
                    } else {
                        dispatch_deepseek41_served_qmv
                    };
                    product(&mut encoder, registry, &device, &x, &w, &y).unwrap();
                    encoder.commit_and_wait().unwrap();
                    // The buffer was filled with NaN: every value is written.
                    assert!(y.as_slice::<f32>().unwrap().iter().all(|v| v.is_finite()));
                    y.as_slice::<u32>().unwrap().to_vec()
                };
                // The route of a token alone is the one that stays.
                let alone: Vec<_> = (0..MOST)
                    .flat_map(|r| run(&mut registry, r, 1, false))
                    .collect();
                assert!(alone.iter().any(|bits| bits & 0x7fff_ffff != 0));
                for m in 1..=MOST {
                    // Any lane may start anywhere in the packed step.
                    for first in [0, MOST - m] {
                        let got = run(&mut registry, first, m, true);
                        let want = &alone[first * n..(first + m) * n];
                        if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
                            panic!(
                                "{dtype:?} K={k} N={n} round {round} M={m} from {first}: \
                                 [{}, {}] {:#x} instead of {:#x}",
                                i / n,
                                i % n,
                                got[i],
                                want[i]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn shared_expert_rows_reject_longer_steps_and_other_matrices() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    for (rows, k, n) in [
        (DEEPSEEK41_SERVED_WRITING_ROWS + 1, 5120, 2304),
        (DEEPSEEK41_SERVED_WRITING_ROWS + 1, 2304, 5120),
        (1, 5120, 1280),
        (2, 8192, 5120),
        (2, 5120, 512),
    ] {
        let x = matrix(&device, DType::F32, rows, k);
        let w = matrix(&device, DType::BF16, n, k);
        let y = matrix(&device, DType::F32, rows, n);
        assert!(dispatch_deepseek41_served_shared_rows(
            &mut encoder,
            &mut registry,
            &device,
            &x,
            &w,
            &y
        )
        .is_err());
    }
}
