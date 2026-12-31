//! Served dense and grouped products on partial SIMD tiles.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_served_dense::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let base = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    base.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

#[test]
fn ultra_ragged_projection_tiles_match_the_square_bf16_product() {
    let device = MlxDevice::new().unwrap();
    if !mlx_native::tuned_m5(&device.name()) {
        return;
    }
    let mut registry = KernelRegistry::new();
    // One live row in the last tile, three fully masked tiles in the Q-A band.
    let m = 4097;
    for (n, k) in [(1280, 5120), (2304, 5120), (5120, 8192)] {
        let mut x = buffer(&device, DType::BF16, &[m, k]);
        let mut w = buffer(&device, DType::BF16, &[n, k]);
        for b in [&mut x, &mut w] {
            for (i, v) in b.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
                *v = bf16::from_f32(((i * 31 + i / k * 7) % 251) as f32 / 113. - 1.);
            }
        }
        let mut wide = buffer(&device, DType::F32, &[m, n]);
        wide.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let square = buffer(&device, DType::BF16, &[m, n]);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_dense_bf16(&mut enc, &mut registry, &device, &x, &w, &square)
            .unwrap();
        let project = match n {
            1280 => dispatch_deepseek41_served_dense_slice::<1792>,
            2304 => dispatch_deepseek41_served_dense_slice::<4608>,
            _ => dispatch_deepseek41_served_dense,
        };
        project(&mut enc, &mut registry, &device, &x, &w, &wide).unwrap();
        enc.commit_and_wait().unwrap();
        let expected = square.as_logical_slice::<bf16>().unwrap();
        for (a, b) in wide.as_logical_slice::<f32>().unwrap().iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_f32().to_bits());
        }
    }
}

#[test]
fn groups_offsets_and_partial_tiles_match_scalar_dots() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (rows, groups, n, k, ty) in [
        (93, 1, 96, 128, DType::F32),
        (8, 8, 32, 4096, DType::BF16),
        (33, 2, 64, 80, DType::BF16),
        (2048, 1, 128, 64, DType::F32),
        (2051, 2, 128, 64, DType::BF16),
        (2051, 2, 64, 272, DType::BF16),
        (2048, 1, 64, 16, DType::BF16),
        (2051, 1, 128, 64, DType::BF16),
        (2051, 1, 96, 64, DType::F32),
    ] {
        let width = groups * k;
        let mut x = buffer(&device, DType::F32, &[rows, width]);
        let mut w = buffer(&device, ty, &[groups * n, k]);
        let mut y = buffer(&device, DType::F32, &[rows, groups * n]);
        y.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let xs = x.as_mut_slice::<f32>().unwrap();
        for (i, v) in xs.iter_mut().enumerate() {
            *v = ((i * 13 + i / width * 7) % 41) as f32 - 20.;
            *v += 1. / 4096.;
        }
        let mut expected = vec![0.; rows * groups * n];
        for col in 0..groups * n {
            for j in 0..k {
                let scalar = (((col * 53 + j * 19 + col * j) % 37) as f32 - 18.) / 8.;
                if ty == DType::BF16 {
                    w.as_mut_slice::<bf16>().unwrap()[col * k + j] = bf16::from_f32(scalar);
                } else {
                    w.as_mut_slice::<f32>().unwrap()[col * k + j] = scalar;
                }
                for row in 0..rows {
                    let v = xs[row * width + col / n * k + j];
                    expected[row * groups * n + col] += bf16::from_f32(v).to_f32() * scalar;
                }
            }
        }
        let w = if groups == 1 {
            w
        } else {
            w.with_shape(vec![groups, n, k]).unwrap()
        };
        let mut enc = device.command_encoder().unwrap();
        let project = if groups == 1 && rows >= 2048 && ty == DType::BF16 {
            dispatch_deepseek41_served_dense_slice::<256>
        } else {
            dispatch_deepseek41_served_dense
        };
        project(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
        enc.commit_and_wait().unwrap();
        if rows >= 2048 && ty == DType::BF16 {
            let mut compact = buffer(&device, DType::BF16, &[rows, width]);
            for (dst, &src) in compact
                .as_mut_slice::<bf16>()
                .unwrap()
                .iter_mut()
                .zip(x.as_slice::<f32>().unwrap())
            {
                *dst = bf16::from_f32(src);
            }
            let result = buffer(&device, DType::F32, y.shape());
            let narrow = buffer(&device, DType::BF16, y.shape());
            let mut enc = device.command_encoder().unwrap();
            project(&mut enc, &mut registry, &device, &compact, &w, &result).unwrap();
            dispatch_deepseek41_served_dense_bf16(
                &mut enc, &mut registry, &device, &compact, &w, &narrow,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(result.as_slice::<f32>().unwrap(), y.as_slice::<f32>().unwrap());
            for (&v, &expected) in narrow
                .as_slice::<bf16>()
                .unwrap()
                .iter()
                .zip(y.as_slice::<f32>().unwrap())
            {
                assert_eq!(v.to_f32().to_bits(), expected.to_bits());
            }
        }
        for (i, (got, want)) in y
            .as_logical_slice::<f32>()
            .unwrap()
            .iter()
            .zip(expected)
            .enumerate()
        {
            assert_eq!(
                *got,
                bf16::from_f32(want).to_f32(),
                "rows={rows} offset={i}"
            );
        }
    }
}
#[test]
fn rejects_alias_and_incomplete_group() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let x = buffer(&device, DType::F32, &[8, 64]);
    let w = buffer(&device, DType::F32, &[64, 32]);
    let wrong = buffer(&device, DType::F32, &[64, 48]);
    let y = buffer(&device, DType::F32, &[8, 64]);
    assert!(
        dispatch_deepseek41_served_dense(&mut enc, &mut registry, &device, &x, &w, &x).is_err()
    );
    assert!(
        dispatch_deepseek41_served_dense(&mut enc, &mut registry, &device, &x, &wrong, &y).is_err()
    );
}

#[test]
fn compact_output_rounds_halfway_values_once() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let mut x = buffer(&device, DType::BF16, &[2048, 16]);
    let mut w = buffer(&device, DType::BF16, &[64, 16]);
    let y = buffer(&device, DType::BF16, &[2048, 64]);
    x.as_mut_slice::<bf16>().unwrap().fill(bf16::ONE);
    for (i, row) in w.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(16).enumerate() {
        row.fill(bf16::ZERO);
        row[0] = bf16::ONE;
        row[1] = bf16::from_f32(if i % 2 == 0 { 1. / 256. } else { 3. / 256. });
    }
    dispatch_deepseek41_served_dense_bf16(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
    enc.commit_and_wait().unwrap();
    for pair in y.as_slice::<bf16>().unwrap().chunks_exact(2) {
        assert_eq!(pair[0], bf16::ONE);
        assert_eq!(pair[1].to_f32(), 1. + 2. / 128.);
    }
}

#[test]
fn ultra_attention_suffix_matches_widened_output_bitwise() {
    let device = MlxDevice::new().unwrap();
    if !mlx_native::tuned_m5(&device.name()) {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (m, groups, k, n) in [(32, 1, 1280, 32768), (221, 8, 4096, 1024)] {
        let mut x = buffer(&device, DType::BF16, &[m, groups * k]);
        let mut w = buffer(&device, DType::BF16, &[groups, n, k]);
        for b in [&mut x, &mut w] {
            for (i, v) in b.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
                *v = bf16::from_f32(((i * 31 + i / k * 7) % 251) as f32 / 113. - 1.);
            }
        }
        let mut enc = device.command_encoder().unwrap();
        let mut wide_x;
        let input = if groups == 1 {
            &x
        } else {
            wide_x = buffer(&device, DType::F32, x.shape());
            let src = x.as_logical_slice::<bf16>().unwrap();
            for (dst, v) in wide_x.as_mut_slice::<f32>().unwrap().iter_mut().zip(src) {
                *dst = v.to_f32();
            }
            &wide_x
        };
        let wide = buffer(&device, DType::F32, &[m, groups * n]);
        let narrow = buffer(&device, DType::BF16, wide.shape());
        dispatch_deepseek41_served_dense(&mut enc, &mut registry, &device, input, &w, &wide)
            .unwrap();
        dispatch_deepseek41_served_dense_bf16(&mut enc, &mut registry, &device, &x, &w, &narrow)
            .unwrap();
        enc.commit_and_wait().unwrap();
        let expected = wide.as_logical_slice::<f32>().unwrap();
        for (v, a) in narrow.as_logical_slice::<bf16>().unwrap().iter().zip(expected) {
            assert_eq!(v.to_f32().to_bits(), a.to_bits());
        }
    }
}

#[test]
fn compact_output_requires_supported_disjoint_bf16_matrices() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let x = buffer(&device, DType::BF16, &[2048, 64]);
    let w = buffer(&device, DType::BF16, &[64, 64]);
    let f = buffer(&device, DType::F32, x.shape());
    let y = buffer(&device, DType::BF16, x.shape());
    let narrow = buffer(&device, DType::BF16, &[32, 64]);
    let half = buffer(&device, DType::BF16, &[2048, 32]);
    for (src, weight, dst) in [
        (&x, &w, &x),
        (&f, &w, &y),
        (&x, &w, &f),
        (&x, &narrow, &half),
        (&narrow, &w, &buffer(&device, DType::BF16, narrow.shape())),
    ] {
        assert!(dispatch_deepseek41_served_dense_bf16(
            &mut enc, &mut registry, &device, src, weight, dst,
        )
        .is_err());
    }
    assert!(dispatch_deepseek41_served_dense(&mut enc, &mut registry, &device, &x, &w, &y).is_err());
    assert_eq!(registry.cached_count(), 0);
}

#[test]
fn ultra_compact_suffix_preserves_joined_partitions_and_ragged_rows() {
    let device = MlxDevice::new().unwrap();
    if !mlx_native::tuned_m5(&device.name()) {
        return;
    }
    let mut registry = KernelRegistry::new();
    // Joined Q-A/KV width 1792 gives four, two and one partition respectively.
    let (n, k) = (512, 5120);
    for (m, parts) in [(43, 4), (160, 2), (317, 1)] {
        let mut x = buffer(&device, DType::BF16, &[m, k]);
        let mut f = buffer(&device, DType::F32, &[m, k]);
        let mut w = buffer(&device, DType::BF16, &[n, k]);
        for b in [&mut x, &mut w] {
            for (i, v) in b.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
                *v = bf16::from_f32(((i * 31 + i / k * 7) % 251) as f32 / 113. - 1.);
            }
        }
        x.as_mut_slice::<bf16>().unwrap()[..k].fill(bf16::ONE);
        let col = &mut w.as_mut_slice::<bf16>().unwrap()[..k];
        col.fill(bf16::ZERO);
        let cut = k / parts.max(2);
        col[0] = bf16::from_f32(67_108_864.);
        col[cut] = -col[0];
        col[cut + 16] = bf16::ONE;
        let src = x.as_logical_slice::<bf16>().unwrap();
        for (dst, v) in f.as_mut_slice::<f32>().unwrap().iter_mut().zip(src) {
            *dst = v.to_f32();
        }
        let mut y = buffer(&device, DType::F32, &[m, n]);
        y.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let reference = buffer(&device, DType::F32, &[m, n]);
        let mut enc = device.command_encoder().unwrap();
        let project = dispatch_deepseek41_served_dense_slice::<1792>;
        project(&mut enc, &mut registry, &device, &f, &w, &reference).unwrap();
        project(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
        enc.commit_and_wait().unwrap();
        let actual = y.as_logical_slice::<f32>().unwrap();
        assert_eq!(actual[0], if parts == 1 { 1. } else { 0. });
        let expected = reference.as_logical_slice::<f32>().unwrap();
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn short_prefill_preserves_partition_rounding_before_narrowing() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (m, k, n, dtype) in [(93, 5120, 1280, DType::F32), (128, 5120, 512, DType::BF16)] {
        let mut x = buffer(&device, DType::F32, &[m, k]);
        x.as_mut_slice::<f32>().unwrap().fill(1.0);
        let mut w = buffer(&device, dtype, &[n, k]);
        // The second partition loses the unit after the large negative
        // term. A continuous FMA chain would return seven instead of six.
        let entries = [
            (0, 67_108_864.),
            (k / 4, -67_108_864.),
            (k / 4 + 16, 1.),
            (k / 2, 2.),
            (3 * k / 4, 4.),
        ];
        if dtype == DType::BF16 {
            let dst = w.as_mut_slice::<bf16>().unwrap();
            dst.fill(bf16::ZERO);
            for (i, v) in entries {
                dst[i] = bf16::from_f32(v);
            }
        } else {
            let dst = w.as_mut_slice::<f32>().unwrap();
            dst.fill(0.);
            for (i, v) in entries {
                dst[i] = v;
            }
        }
        let y = buffer(&device, DType::F32, &[m, n]);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_dense(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
        enc.commit_and_wait().unwrap();
        for row in y.as_logical_slice::<f32>().unwrap().chunks_exact(n) {
            assert_eq!(row[0], 6.);
        }
    }
}

#[test]
fn projection_slice_uses_joined_width_for_partition_rounding() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (m, k, n) in [(93, 512, 2304), (257, 512, 512)] {
        let mut x = buffer(&device, DType::F32, &[m, k]);
        x.as_mut_slice::<f32>().unwrap().fill(1.0);
        let mut w = buffer(&device, DType::F32, &[n, k]);
        let dst = w.as_mut_slice::<f32>().unwrap();
        dst.fill(0.0);
        // Split at K/2: the unit is lost in the negative partial. Joined
        // width: cancellation is complete before the unit is accumulated.
        dst[0] = 67_108_864.;
        dst[k / 2] = -67_108_864.;
        dst[k / 2 + 16] = 1.;
        let y = buffer(&device, DType::F32, &[m, n]);
        for (paired, want) in [(false, 0.), (true, 1.)] {
            let project = if !paired {
                dispatch_deepseek41_served_dense
            } else if n == 512 {
                dispatch_deepseek41_served_dense_slice::<1792>
            } else {
                dispatch_deepseek41_served_dense_slice::<4608>
            };
            let mut enc = device.command_encoder().unwrap();
            project(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
            enc.commit_and_wait().unwrap();
            for row in y.as_logical_slice::<f32>().unwrap().chunks_exact(n) {
                assert_eq!(row[0], want);
            }
        }
        let mut enc = device.command_encoder().unwrap();
        assert!(dispatch_deepseek41_served_dense_slice::<512>(
            &mut enc,
            &mut registry,
            &device,
            &x,
            &w,
            &y
        )
        .is_err());
    }
}

#[test]
fn router_and_compressor_preserve_partition_and_store_boundaries() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (n, rounded) in [(384, false), (512, false), (512, true)] {
        let project = if rounded {
            dispatch_deepseek41_served_span_mm
        } else if n == 384 {
            dispatch_deepseek41_served_router_mm
        } else {
            dispatch_deepseek41_served_pool_mm
        };
        let mut w = buffer(&device, DType::BF16, &[n, 5120]);
        let ws = w.as_mut_slice::<bf16>().unwrap();
        ws.fill(bf16::ZERO);
        for (i, v) in [
            (0, 67_108_864.),
            (2048, -67_108_864.),
            (2064, 1.),
            (4096, 2.),
            (5119, 1. / 1024.),
        ] {
            ws[i] = bf16::from_f32(v);
        }
        for m in [1706, 1707] {
            let want = if rounded {
                2.
            } else if n == 384 && m == 1707 {
                3. + 1. / 1024.
            } else {
                2. + 1. / 1024.
            };
            let mut x = buffer(&device, DType::F32, &[m, 5120]);
            x.as_mut_slice::<f32>().unwrap().fill(1.);
            let y = buffer(&device, DType::F32, &[m, n]);
            let mut enc = device.command_encoder().unwrap();
            project(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
            enc.commit_and_wait().unwrap();
            for row in y.as_logical_slice::<f32>().unwrap().chunks_exact(n) {
                assert_eq!(row[0], want);
            }
        }
    }
}

#[test]
fn router_scores_do_not_depend_on_the_input_storage() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let fill = |b: &mut MlxBuffer, salt: usize| {
        for (i, v) in b.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
            let x = ((i * 7919 + salt) % 1021) as f32 / 509. - 1.;
            *v = bf16::from_f32(x * f32::powi(2., (i % 41) as i32 - 20));
        }
    };
    let mut w = buffer(&device, DType::BF16, &[384, 5120]);
    fill(&mut w, 3);
    for m in [17, 512, 1040, 1706, 1707] {
        let mut narrow = buffer(&device, DType::BF16, &[m, 5120]);
        fill(&mut narrow, 5);
        let mut wide = buffer(&device, DType::F32, &[m, 5120]);
        let values = narrow.as_logical_slice::<bf16>().unwrap();
        for (x, y) in wide.as_mut_slice::<f32>().unwrap().iter_mut().zip(values) {
            *x = y.to_f32();
        }
        let out = [(); 2].map(|()| buffer(&device, DType::F32, &[m, 384]));
        let mut enc = device.command_encoder().unwrap();
        let mut project =
            |x, y| dispatch_deepseek41_served_router_mm(&mut enc, &mut registry, &device, x, &w, y);
        project(&wide, &out[0]).unwrap();
        // One pass over K has no kernel for BF16 input.
        assert_eq!(project(&narrow, &out[1]).is_ok(), m < 1707);
        enc.commit_and_wait().unwrap();
        if m < 1707 {
            let [a, b] = out.each_ref().map(|y| y.as_logical_slice::<f32>().unwrap());
            assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()), "{m} rows");
            assert!(a.iter().any(|&a| a != 0.));
        }
    }
    // Refused before anything is encoded: row counts without a kernel, and
    // BF16 input of the compressor products.
    let mut pool = buffer(&device, DType::BF16, &[512, 5120]);
    fill(&mut pool, 7);
    let mut enc = device.command_encoder().unwrap();
    enc.start_capture();
    for (m, n) in [(16, 384), (1707, 384), (4096, 384), (512, 512)] {
        let x = buffer(&device, DType::BF16, &[m, 5120]);
        let y = buffer(&device, DType::F32, &[m, n]);
        let refused = if n == 384 {
            dispatch_deepseek41_served_router_mm(&mut enc, &mut registry, &device, &x, &w, &y)
        } else {
            dispatch_deepseek41_served_pool_mm(&mut enc, &mut registry, &device, &x, &pool, &y)
        };
        assert!(refused.is_err(), "{m} rows, {n} columns");
    }
    assert!(enc.take_capture().unwrap().is_empty());
}

#[test]
fn sparse_index_projections_use_the_span_reduction_before_rounding() {
    let d = MlxDevice::new().unwrap();
    if !d.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    for (m, n, k, want) in [
        (256, 32, 5120, [0., 1.]),
        (64, 512, 5120, [0., 1.]),
        (64, 128, 512, [0., 1.]),
        (65, 128, 512, [3., 0.]),
        (128, 128, 512, [3., 0.]),
        (256, 128, 512, [3., 1.]),
    ] {
        let mut x = buffer(&d, DType::F32, &[m, k]);
        x.as_mut_slice::<f32>().unwrap().fill(1.);
        let mut w = buffer(&d, DType::BF16, &[n, k]);
        let dst = w.as_mut_slice::<bf16>().unwrap();
        dst.fill(bf16::ZERO);
        // Column zero loses both small terms only in separate stripes. Column
        // one loses its unit only when the second partition starts at 256.
        for (i, v) in [
            (0, 67108864.),
            (64, -67108864.),
            (80, 1.),
            (256, 2.),
            (k, 67108864.),
            (k + 256, -67108864.),
            (k + 272, 1.),
        ] {
            dst[i] = bf16::from_f32(v);
        }
        let out = buffer(&d, DType::F32, &[m, n]);
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_served_span_mm(&mut enc, &mut reg, &d, &x, &w, &out).unwrap();
        enc.commit_and_wait().unwrap();
        for row in out.as_logical_slice::<f32>().unwrap().chunks_exact(n) {
            assert_eq!(row[..2], want, "m={m} n={n}");
        }
    }
}

#[test]
fn short_products_interleave_fragments_before_folding_stripes() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (m, n, dtype) in [(6, 1024, DType::BF16), (16, 512, DType::F32)] {
        let k = 1280;
        let mut x = buffer(&device, DType::F32, &[m, k]);
        x.as_mut_slice::<f32>().unwrap().fill(1.);
        let mut w = buffer(&device, dtype, &[n, k]);
        // Column zero: channels 0 and 32 cancel before channel 4.
        // Column one: the unit in the negative stripe is lost before the fold.
        let big = 67108864.;
        let entries = [
            (0, big),
            (32, -big),
            (4, 1.),
            (k, big),
            (k + 128, -big),
            (k + 132, 1.),
            (k + 256, 2.),
            (n * k - 1, 5.),
        ];
        if dtype == DType::BF16 {
            let v = w.as_mut_slice::<bf16>().unwrap();
            v.fill(bf16::ZERO);
            for (i, x) in entries {
                v[i] = bf16::from_f32(x);
            }
        } else {
            let v = w.as_mut_slice::<f32>().unwrap();
            v.fill(0.);
            for (i, x) in entries {
                v[i] = x;
            }
        }
        let y = buffer(&device, DType::F32, &[m, n]);
        let mut enc = device.command_encoder().unwrap();
        let project = if n == 512 {
            dispatch_deepseek41_served_dense_slice::<1792>
        } else {
            dispatch_deepseek41_served_dense
        };
        project(&mut enc, &mut registry, &device, &x, &w, &y).unwrap();
        enc.commit_and_wait().unwrap();
        for row in y.as_logical_slice::<f32>().unwrap().chunks_exact(n) {
            assert_eq!([row[0], row[1], row[n - 1]], [1., 2., 5.]);
        }
    }
}
