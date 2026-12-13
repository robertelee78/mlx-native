//! Ordered V4.1 HC and head projections, including cancellation and FMA witnesses.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_projection::*;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

fn matrix(device: &MlxDevice, dtype: DType, rows: usize, cols: usize) -> MlxBuffer {
    let n = rows * cols;
    let base = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    base.slice_view(16, n).with_shape(vec![rows, cols]).unwrap()
}

fn project(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    x: &MlxBuffer,
    w: &MlxBuffer,
) -> MlxBuffer {
    let mut out = matrix(device, DType::F32, x.shape()[0], w.shape()[0]);
    out.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_projection(&mut enc, registry, device, x, w, &out).unwrap();
    enc.commit_and_wait().unwrap();
    out
}

fn reference<T: Copy + Into<f32>>(x: &[f32], w: &[T]) -> f32 {
    let mut lanes = [0.0f32; 64];
    for (i, (&a, &b)) in x.iter().zip(w).enumerate() {
        lanes[i % 64] = a.mul_add(b.into(), lanes[i % 64]);
    }
    for stride in [32, 16, 8, 4] {
        for i in 0..stride {
            lanes[i] += lanes[i + stride];
        }
    }
    ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]
}

fn check_shape<T: bytemuck::Pod + Into<f32>>(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    k: usize,
    n: usize,
    dtype: DType,
    pack: impl Fn(f32) -> T,
) {
    let mut seed = 0x24b1_947du32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32) as f32 * (1.0 / 2147483648.0)
    };
    let mut x = matrix(device, DType::F32, 3, k);
    let data = x.as_mut_slice::<f32>().unwrap();
    data[..k].fill(1.0);
    data[65] += f32::EPSILON;
    data[k..2 * k].fill_with(&mut sample);
    data[2 * k..].fill_with(|| bf16::from_f32(sample()).to_f32());

    let mut w = matrix(device, dtype, n, k);
    let weights = w.as_mut_slice::<T>().unwrap();
    let big = 67108864.0;
    // The final four must be summed left-to-right (1), not in pairs (0).
    for (v, value) in weights[..4].iter_mut().zip([big, 1.0, -big, 1.0]) {
        *v = pack(value);
    }
    // Cancel a large pair at each reduction level before adding the unit.
    for (col, stride) in [32, 16, 8, 4].into_iter().enumerate() {
        let base = (col + 1) * k;
        weights[base] = pack(big);
        weights[base + stride] = pack(-big);
        weights[base + stride / 2] = pack(1.0);
    }
    // Within a lane, the unit is lost before cancellation. In the next
    // column only a fused multiply-add retains the full residual.
    weights[5 * k] = pack(big);
    weights[5 * k + 64] = pack(1.0);
    weights[5 * k + 128] = pack(-big);
    let factor = 1.0 + 1.0 / 128.0;
    weights[6 * k + 1] = pack(-factor);
    weights[6 * k + 65] = pack(factor);
    weights[7 * k..].fill_with(|| pack(sample()));

    let out = project(device, registry, &x, &w);
    let result = out.as_slice::<f32>().unwrap();
    assert_eq!(
        &result[..7],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, factor * f32::EPSILON]
    );
    for (r, row) in x.as_slice::<f32>().unwrap().chunks_exact(k).enumerate() {
        for (c, weight) in w.as_slice::<T>().unwrap().chunks_exact(k).enumerate() {
            assert_eq!(
                result[r * n + c].to_bits(),
                reference(row, weight).to_bits(),
                "{dtype:?} K={k} N={n} row={r} column={c}"
            );
        }
    }
}

fn check_fp8_cancellation(device: &MlxDevice, registry: &mut KernelRegistry) {
    let mut x = matrix(device, DType::F32, 1, 32);
    x.as_mut_slice::<f32>().unwrap().fill(1.);
    let big = 67108864.;
    for (n, expected) in [(96, 0.), (128, 1.), (5120, 1.)] {
        let mut w = matrix(device, DType::F32, n, 32);
        let mut packed = matrix(device, DType::BF16, n, 32);
        let data = w.as_mut_slice::<f32>().unwrap();
        data.fill(0.);
        // The wide fold cancels 0 and 16 before adding 4. The second
        // column distinguishes its serial finish from two pairwise sums.
        data[0] = big;
        data[4] = 1.;
        data[16] = -big;
        data[32..36].copy_from_slice(&[big, 0., -big, 1.]);
        for (dst, &src) in packed.as_mut_slice::<bf16>().unwrap().iter_mut().zip(data.iter()) {
            *dst = bf16::from_f32(src);
        }
        let out = matrix(device, DType::F32, 1, n);
        for weights in [&w, &packed] {
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_block32(&mut enc, registry, device, &x, weights, &out).unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(&out.as_slice::<f32>().unwrap()[..2], &[expected; 2]);
        }
    }
}

fn check_blocks(device: &MlxDevice, registry: &mut KernelRegistry, k: usize) {
    let mut x = matrix(device, DType::F32, 3, k);
    let mut w = matrix(device, DType::F32, 2, k);
    let out = matrix(device, DType::F32, 3, 2);
    let big = 67108864.0;
    for (i, row) in x
        .as_mut_slice::<f32>()
        .unwrap()
        .chunks_exact_mut(k)
        .enumerate()
    {
        row.fill(i as f32 + 1.0);
    }
    let data = w.as_mut_slice::<f32>().unwrap();
    data.fill(0.0);
    // Across blocks, adding the unit between two large terms loses it.
    data[0] = big;
    data[32] = 1.0;
    data[64] = -big;
    // Within a block the two pairs are evaluated before their sum.
    data[k..k + 4].copy_from_slice(&[big, 1.0, -big, 1.0]);
    data[2 * k - 1] = 1.0;
    let mut packed = matrix(device, DType::BF16, 2, k);
    for (p, &v) in packed
        .as_mut_slice::<bf16>()
        .unwrap()
        .iter_mut()
        .zip(data.iter())
    {
        *p = bf16::from_f32(v);
    }
    for weights in [&w, &packed] {
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_block32(&mut enc, registry, device, &x, weights, &out).unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(out.as_slice::<f32>().unwrap(), &[0., 1., 0., 2., 0., 3.]);
    }
}

fn check_dspark(device: &MlxDevice, registry: &mut KernelRegistry) {
    let (rows, k, n) = (2, 1056, 37);
    let mut x = matrix(device, DType::F32, rows, k);
    x.as_mut_slice::<f32>().unwrap()[..k].fill(1.0);
    x.as_mut_slice::<f32>().unwrap()[k..].fill(2.0);
    for dtype in [DType::F32, DType::BF16] {
        let mut w = matrix(device, dtype, n, k);
        let mut values = vec![0f32; k * n];
        for (col, row) in values.chunks_mut(k).enumerate() {
            row[0] = 67108864.;
            row[32] = -67108864.;
            row[33] = 1.;
            row[k - 1] = col as f32;
        }
        if dtype == DType::F32 {
            w.as_mut_slice::<f32>().unwrap().copy_from_slice(&values);
        } else {
            for (dst, v) in w.as_mut_slice::<u16>().unwrap().iter_mut().zip(values) {
                *dst = bf16::from_f32(v).to_bits();
            }
        }
        let out = matrix(device, DType::F32, rows, n);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_dspark_projection(&mut enc, registry, device, &x, &w, &out).unwrap();
        enc.commit_and_wait().unwrap();
        for (i, &value) in out.as_logical_slice::<f32>().unwrap().iter().enumerate() {
            // Only the unbroken FMA chain retains the unit after cancellation.
            let expected = (i % n + usize::from(dtype == DType::F32)) * (1 + i / n);
            assert_eq!(value, expected as f32, "{dtype} index {i}");
        }
    }
}

fn check_grouped(device: &MlxDevice, registry: &mut KernelRegistry) {
    let k = 4096;
    let mut w = matrix(device, DType::BF16, 3, k);
    let bits = w.as_mut_slice::<u16>().unwrap();
    bits.fill(0);
    // A 64-lane dot loses the unit in column 0; a left fold loses it
    // in column 1. Column 2 exercises all three upper shuffle levels.
    for (i, value) in [
        (0, 67108864.),
        (32, -67108864.),
        (64, 1.),
        (k, 1.),
        (k + 2, 67108864.),
        (k + 3, -67108864.),
        (3 * k - 1, 3.),
    ] {
        bits[i] = bf16::from_f32(value).to_bits();
    }
    for rows in [1, 5] {
        let mut x = matrix(device, DType::F32, rows, k);
        for (i, row) in x.as_mut_slice::<f32>().unwrap().chunks_mut(k).enumerate() {
            row.fill((1 << i) as f32);
        }
        let out = matrix(device, DType::F32, rows, 3);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_grouped_bf16(&mut enc, registry, device, &x, &w, &out).unwrap();
        enc.commit_and_wait().unwrap();
        for (i, row) in out.as_logical_slice::<f32>().unwrap().chunks(3).enumerate() {
            let scale = (1 << i) as f32;
            assert_eq!(row, &[scale, scale, 3. * scale]);
        }
    }
}

fn check_experts(device: &MlxDevice, registry: &mut KernelRegistry) {
    use mlx_native::ops::deepseek41::DeepSeek41Shape;
    let shape = DeepSeek41Shape::SyntheticDspark;
    let mut ids = matrix(device, DType::U32, 2, 3);
    ids.as_mut_slice::<u32>()
        .unwrap()
        .copy_from_slice(&[0, 1, 2, 2, 1, 8]);
    for (rows, k, n) in [(2, 1024, 512), (6, 512, 1024)] {
        let mut input = matrix(device, DType::F32, rows, k);
        for (row, x) in input
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_mut(k)
            .enumerate()
        {
            x.fill(0.);
            x[0] = 67108864.;
            x[32] = -67108864.;
            x[64] = (row + 1) as f32;
            x[k - 1] = -4.;
        }
        let bytes = shape.experts() * n * (k / 32) * 17;
        let mut bank = device.alloc_buffer(bytes, DType::U8, vec![bytes]).unwrap();
        let stride = n * (k / 32);
        for (i, block) in bank
            .as_mut_slice::<u8>()
            .unwrap()
            .chunks_mut(17)
            .enumerate()
        {
            block[0] = 127 + (i / stride) as u8;
            block[1..].fill(0xb2); // 1, -1.5
        }
        let out = matrix(device, DType::F32, 6, n);
        let mut encoder = device.command_encoder().unwrap();
        dispatch_deepseek41_expert_block32(
            &mut encoder,
            registry,
            device,
            &input,
            &bank,
            &ids,
            &out,
            shape,
        )
        .unwrap();
        encoder.commit_and_wait().unwrap();
        for (slot, y) in out.as_slice::<f32>().unwrap().chunks(n).enumerate() {
            if slot == 5 {
                assert!(y.iter().all(|v| v.is_nan()));
            } else {
                let scale = [1., 2., 4., 4., 2.][slot];
                let expected = (7 + slot / (6 / rows)) as f32 * scale;
                assert!(y.iter().all(|v| v.to_bits() == expected.to_bits()));
            }
        }
        let short = bank.slice_view(0, bytes - 17);
        let mut encoder = device.command_encoder().unwrap();
        assert!(dispatch_deepseek41_expert_block32(
            &mut encoder,
            registry,
            device,
            &input,
            &short,
            &ids,
            &out,
            shape,
        )
        .is_err());
    }
}

#[test]
fn hc_and_head_match_ordered_fma_at_synthetic_and_real_widths() {
    let device = MlxDevice::new().unwrap();
    for explicit in [false, true] {
        let mut registry = KernelRegistry::new();
        if explicit {
            register(&mut registry);
        }
        for (k, n) in [(4096, 24), (20480, 24), (1024, 64), (5120, 64), (1056, 8), (5376, 8)] {
            check_shape(&device, &mut registry, k, n, DType::F32, |f| f);
            check_shape(&device, &mut registry, k, n, DType::BF16, bf16::from_f32);
        }
        for k in [128, 1024, 1280, 5120] {
            check_blocks(&device, &mut registry, k);
        }
        check_fp8_cancellation(&device, &mut registry);
        check_dspark(&device, &mut registry);
        check_grouped(&device, &mut registry);
        check_experts(&device, &mut registry);
        let runtime = explicit
            || matches!(
                std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
                Ok("0" | "false" | "off")
            );
        for name in DEEPSEEK41_PROJECTION_KERNELS
            .into_iter()
            .chain(DEEPSEEK41_DSPARK_PROJECTION_KERNELS)
            .chain([
                "deepseek41_projection_grouped_bf16",
                "deepseek41_projection_expert_block32",
            ])
        {
            let id = registry.pipeline_identity(name).unwrap();
            assert!(id.precise_fp32_math);
            assert_eq!(
                id.origin,
                if runtime {
                    KernelPipelineOrigin::RuntimeSource
                } else {
                    KernelPipelineOrigin::PrecompiledMetallib
                }
            );
        }
    }
}

#[test]
fn single_row_addresses_every_vocabulary_column_at_minimum_k() {
    const N: usize = 129280;
    let device = MlxDevice::new().unwrap();
    let mut x = matrix(&device, DType::F32, 1, 32);
    x.as_mut_slice::<f32>().unwrap()[31] = 1.0;
    let mut w = matrix(&device, DType::BF16, N, 32);
    for (i, row) in w
        .as_mut_slice::<bf16>()
        .unwrap()
        .chunks_exact_mut(32)
        .enumerate()
    {
        row[31] = bf16::from_f32((i % 251 + 1) as f32);
    }
    let out = project(&device, &mut KernelRegistry::new(), &x, &w);
    for (i, &v) in out.as_slice::<f32>().unwrap().iter().enumerate() {
        assert_eq!(v.to_bits(), ((i % 251 + 1) as f32).to_bits(), "column {i}");
    }
}

#[test]
fn rejects_malformed_matrices_and_overlaps_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let x = matrix(&device, DType::F32, 2, 64);
    let w = matrix(&device, DType::F32, 3, 64);
    let out = matrix(&device, DType::F32, 2, 3);
    let mut reject = |x: &MlxBuffer, w: &MlxBuffer, out: &MlxBuffer| {
        assert!(
            dispatch_deepseek41_projection(&mut enc, &mut registry, &device, x, w, out).is_err()
        );
    };
    reject(
        &matrix(&device, DType::F32, 2, 65),
        &matrix(&device, DType::F32, 3, 65),
        &out,
    );
    reject(&x, &matrix(&device, DType::F32, 3, 128), &out);
    reject(&x, &w, &out.with_shape(vec![3, 2]).unwrap());
    reject(&x.with_shape(vec![1, 2, 64]).unwrap(), &w, &out);
    reject(&matrix(&device, DType::BF16, 2, 64), &w, &out);
    reject(&x, &matrix(&device, DType::F16, 3, 64), &out);
    reject(&x, &w, &matrix(&device, DType::BF16, 2, 3));
    reject(
        &x,
        &device.alloc_buffer(4, DType::F32, vec![3, 64]).unwrap(),
        &out,
    );
    let unaligned = w.slice_view(1, 128).with_shape(vec![2, 64]).unwrap();
    reject(&unaligned, &matrix(&device, DType::F32, 3, 64), &out);
    for input in [&x, &w] {
        let alias = input.slice_view(4, 6).with_shape(vec![2, 3]).unwrap();
        reject(&x, &w, &alias);
    }
    reject(&x, &x, &matrix(&device, DType::F32, 2, 2));
    assert_eq!(registry.cached_count(), 0);
}
