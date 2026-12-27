//! Served routing and weighted activation, including biased ties at the cut.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_served_route::{
    dispatch_deepseek41_served_gate, dispatch_deepseek41_served_route,
    dispatch_deepseek41_served_swiglu,
};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const SHAPES: [DeepSeek41Shape; 5] = [
    DeepSeek41Shape::MAIN,
    DeepSeek41Shape::Main(326),
    DeepSeek41Shape::Dspark,
    DeepSeek41Shape::SyntheticMain,
    DeepSeek41Shape::SyntheticDspark,
];

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let root = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    root.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

fn status(device: &MlxDevice) -> MlxBuffer {
    let mut flag = buffer(device, DType::U32, &[1]);
    flag.as_mut_slice::<u32>().unwrap()[0] = 0x80;
    flag
}

#[test]
fn short_gate_preserves_the_eight_neighbor_lane_order_and_f32_result() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, h) = (shape.experts(), shape.hidden_dim());
        let rows = match shape {
            DeepSeek41Shape::MAIN => 1,
            DeepSeek41Shape::Dspark => 5,
            _ => 16,
        };
        let mut x = buffer(&device, DType::F32, &[rows, h]);
        for (row, input) in x
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(h)
            .enumerate()
        {
            input.fill(1.0);
            input[h - 1] = (row + 1) as f32;
        }
        let logits = buffer(&device, DType::F32, &[rows, e]);
        for dtype in [DType::BF16, DType::F32] {
            let mut w = buffer(&device, dtype, &[e, h]);
            let mut set = |index: usize, value: f32| match dtype {
                DType::BF16 => w.as_mut_slice::<bf16>().unwrap()[index] = bf16::from_f32(value),
                _ => w.as_mut_slice::<f32>().unwrap()[index] = value,
            };
            // Lane zero loses the neighbor at +1 before cancellation at +256;
            // the +8 term survives in lane one. A serial dot gives zero.
            set(0, 16_777_216.0);
            set(1, 1.0);
            set(8, 1.0);
            set(256, -16_777_216.0);
            for expert in 1..e {
                set(expert * h + (expert * 17) % (h - 1), (expert % 127) as f32);
                set((expert + 1) * h - 1, 1.0 / 1024.0);
            }
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_served_gate(
                &mut enc,
                &mut registry,
                &device,
                &x,
                &w,
                &logits,
                shape,
                rows,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            for (row, result) in logits
                .as_slice::<f32>()
                .unwrap()
                .chunks_exact(e)
                .enumerate()
            {
                assert_eq!(result[0], 1.0);
                for (expert, &value) in result.iter().enumerate().skip(1) {
                    assert_eq!(value, (expert % 127) as f32 + (row + 1) as f32 / 1024.0);
                }
            }
        }
    }
}

// Use the library log1p for small tails and a full CPU sort instead of the
// shader's polynomial and successive two-level max/min tournaments.
fn expected_routes(logits: &[f32], bias: &[f32], k: usize) -> Vec<(i32, f32)> {
    let mut scores = logits
        .iter()
        .enumerate()
        .map(|(id, &z)| {
            let y = (-z.abs()).exp();
            let delta = if y < 1e-4 { y.ln_1p() } else { (1.0 + y).ln() };
            let raw = (z.max(0.0) + delta).sqrt();
            (id, raw, raw + bias[id])
        })
        .collect::<Vec<_>>();
    scores.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    scores.truncate(k);
    let sum = scores.iter().fold(0.0f32, |sum, entry| sum + entry.1);
    scores
        .iter()
        .map(|&(id, raw, _)| (id as i32, raw / (sum + 1e-20) * 1.5))
        .collect()
}

#[test]
fn wide_selection_respects_f32_ties_selection_only_bias_and_rank_order_normalization() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, k, rows) = (shape.experts(), shape.top_k(), 17);
        let mut logits = buffer(&device, DType::F32, &[rows, e]);
        let mut bias = buffer(&device, DType::F32, &[e]);
        let ids = buffer(&device, DType::I32, &[rows, k]);
        let weights = buffer(&device, DType::F32, &[rows, k]);
        let flag = status(&device);
        bias.as_mut_slice::<f32>().unwrap()[e - 1] = 4.0;
        for (r, row) in logits
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(e)
            .enumerate()
        {
            row.fill(-1000.0);
            match r {
                0 => (), // Zero scores are valid; bias alone picks the last expert first.
                1 => {
                    // More than k ties, across SIMD groups for real shapes.
                    for i in 0..=k {
                        row[i * (e - 2) / k] = 25.0;
                    }
                }
                2 => {
                    // Distinct logits collide only after the F32 addition 1 + exp(z).
                    row.fill(-9.0);
                    row[e - 2] = -8.99999;
                }
                3 => {
                    row.fill(-10.0);
                    row[e - 2] = -9.25;
                    row[e - 1] = -20.0;
                }
                4 => {
                    // Selected 2^28 comes first: subsequent scores of 9 vanish
                    // one by one. Accumulating by expert ID changes the sum.
                    row.fill(81.0);
                    row[e - 1] = (1u64 << 56) as f32;
                }
                5 => row.fill(-80.0), // normalization epsilon is observable
                6 => {
                    // Scores 5 and 6 sum to exactly 16 (draft) or 32 (target).
                    row.fill(25.0);
                    row[..k / 3].fill(36.0);
                }
                _ => {
                    for (id, z) in row.iter_mut().enumerate() {
                        *z = 1.0 - ((id * 17 + r * 13) % e) as f32 * 0.25;
                    }
                }
            }
        }
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_route(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &ids,
            &weights,
            &flag,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x80]);
        let ids = ids.as_slice::<i32>().unwrap();
        let weights = weights.as_slice::<f32>().unwrap();
        for (r, row) in logits
            .as_slice::<f32>()
            .unwrap()
            .chunks_exact(e)
            .enumerate()
        {
            let expected = expected_routes(row, bias.as_slice::<f32>().unwrap(), k);
            for (slot, (id, w)) in expected.into_iter().enumerate() {
                let n = r * k + slot;
                assert_eq!(ids[n], id, "{shape:?} row {r} slot {slot}");
                if matches!(r, 0 | 4 | 6) {
                    assert_eq!(weights[n], w);
                } else {
                    assert!(
                        (weights[n] - w).abs() < 1e-6,
                        "{shape:?} row {r} slot {slot}: {} vs {w}",
                        weights[n]
                    );
                }
            }
        }
        assert_eq!(ids[2 * k], (e - 1) as i32);
        assert_eq!(ids[2 * k + 1], 0);
    }
}

#[test]
fn paired_route_keeps_raw_rejections_and_dispatches_only_safe_ids() {
    use mlx_native::ops::deepseek41_served_route::dispatch_deepseek41_served_route_with_safe_ids as paired;
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let shape = DeepSeek41Shape::MAIN;
    let (e, k) = (shape.experts(), shape.top_k());
    for rows in [1, 6] {
        let mut logits = buffer(&device, DType::F32, &[rows, e]);
        let mut bias = buffer(&device, DType::F32, &[e]);
        let ids = buffer(&device, DType::I32, &[rows, k]);
        let raw = buffer(&device, DType::I32, &[rows, k]);
        let mut safe = buffer(&device, DType::U32, &[rows, k]);
        let weights = buffer(&device, DType::F32, &[rows, k]);
        let reference = buffer(&device, DType::F32, &[rows, k]);
        let mut enc = device.command_encoder().unwrap();
        let overlap = raw.view_dtype(DType::U32).unwrap();
        assert!(paired(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &raw,
            &weights,
            &overlap,
            &status(&device),
            shape,
            rows
        )
        .is_err());
        let flag = status(&device);
        let expected = status(&device);
        for trial in 0..4 {
            bias.as_mut_slice::<f32>().unwrap().fill(0.0);
            logits.as_mut_slice::<f32>().unwrap().fill(0.0);
            match trial {
                0 => bias.as_mut_slice::<f32>().unwrap()[e - 1] = 8.0,
                1 => logits.as_mut_slice::<f32>().unwrap()[e - 1] = f32::NEG_INFINITY,
                2 => bias.as_mut_slice::<f32>().unwrap()[e - 1] = f32::NAN,
                _ => logits.as_mut_slice::<f32>().unwrap()[e - 1] = 16.0,
            }
            safe.as_mut_slice::<u32>().unwrap().fill(u32::MAX);
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_served_route(
                &mut enc,
                &mut registry,
                &device,
                &logits,
                &bias,
                &ids,
                &reference,
                &expected,
                shape,
                rows,
            )
            .unwrap();
            paired(
                &mut enc,
                &mut registry,
                &device,
                &logits,
                &bias,
                &raw,
                &weights,
                &safe,
                &flag,
                shape,
                rows,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(
                flag.as_slice::<u32>().unwrap(),
                &[if trial == 0 { 0x80 } else { 0x81 }]
            );
            assert_eq!(
                ids.as_slice::<i32>().unwrap(),
                raw.as_slice::<i32>().unwrap()
            );
            assert_eq!(
                reference.as_slice::<f32>().unwrap(),
                weights.as_slice::<f32>().unwrap()
            );
            for (i, (&id, &valid)) in raw
                .as_slice::<i32>()
                .unwrap()
                .iter()
                .zip(safe.as_slice::<u32>().unwrap())
                .enumerate()
            {
                let bad = trial == 2 || (trial == 1 && i < k);
                assert_eq!(id == -1, bad);
                assert_eq!(valid, if bad { 0 } else { id as u32 });
                assert!(valid < e as u32);
            }
        }
    }
}

#[test]
fn arrival_router_resets_counter_and_preserves_gate_and_selection() {
    use mlx_native::ops::deepseek41_served_hc::dispatch_served_hc_decode_input;
    use mlx_native::ops::deepseek41_served_route::{
        dispatch_deepseek41_served_route_with_safe_ids, dispatch_served_hc_decode_route,
    };
    let d = MlxDevice::new().unwrap();
    if d.name() != "Apple M5 Ultra" {
        return;
    }
    let mut reg = KernelRegistry::new();
    let shape = DeepSeek41Shape::MAIN;
    let f = |size: &[usize]| buffer(&d, DType::F32, size);
    let mut residual = f(&[1, 4, 5120]);
    let mut projection = f(&[24, 20480]);
    let mut previous = f(&[1, 4]);
    let mut norm = f(&[5120]);
    let mut gate = buffer(&d, DType::BF16, &[384, 5120]);
    let mut bias = f(&[384]);
    residual.as_mut_slice::<f32>().unwrap().fill(1.);
    projection.as_mut_slice::<f32>().unwrap().fill(0.125);
    previous
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&[1., 0., 0., 0.]);
    norm.as_mut_slice::<f32>().unwrap().fill(1.);
    let raw = || buffer(&d, DType::I32, &[1, 6]);
    let safe = || buffer(&d, DType::U32, &[1, 6]);
    let (mix, x, z, ids, weights, valid) = (
        f(&[1, 24]),
        f(&[1, 5120]),
        f(&[1, 384]),
        raw(),
        f(&[1, 6]),
        safe(),
    );
    let (other, input, mut logits, index, scale, clean) = (
        f(&[1, 24]),
        f(&[1, 5120]),
        f(&[1, 384]),
        raw(),
        f(&[1, 6]),
        safe(),
    );
    let packed = buffer(&d, DType::BF16, &[1, 5120]);
    let mut counter = status(&d);
    for trial in 0..6 {
        let w = gate.as_mut_slice::<bf16>().unwrap();
        w.fill(bf16::ZERO);
        bias.as_mut_slice::<f32>().unwrap().fill(0.);
        match trial {
            0 => bias.as_mut_slice::<f32>().unwrap()[383] = 1.,
            1 => {
                for (row, x) in w.chunks_exact_mut(5120).enumerate() {
                    x[0] = bf16::from_f32([9.1875, 9.25, -9.1875, -9.25, -0., 0.][row % 6]);
                }
            }
            2 => w[383 * 5120] = bf16::from_f32(f32::NEG_INFINITY),
            3 => bias.as_mut_slice::<f32>().unwrap()[382] = f32::NAN,
            4 => w[1] = bf16::from_f32(f32::INFINITY),
            _ => {
                for (i, a) in residual
                    .as_mut_slice::<f32>()
                    .unwrap()
                    .iter_mut()
                    .enumerate()
                {
                    *a = ((i * 6571) % 107) as f32 / 53. - 1.;
                }
                for (i, a) in w.iter_mut().enumerate() {
                    *a = bf16::from_f32(((i * 367) % 137) as f32 / 1024. - 0.0625);
                }
            }
        }
        let (expected, flag) = (status(&d), status(&d));
        let mut e = d.command_encoder().unwrap();
        dispatch_served_hc_decode_input(
            &mut e,
            &mut reg,
            &d,
            &residual,
            &projection,
            &previous,
            &norm,
            &mix,
            &x,
            1e-6,
            true,
        )
        .unwrap();
        dispatch_deepseek41_served_gate(&mut e, &mut reg, &d, &x, &gate, &z, shape, 1).unwrap();
        e.memory_barrier();
        dispatch_deepseek41_served_route_with_safe_ids(
            &mut e, &mut reg, &d, &z, &bias, &ids, &weights, &valid, &expected, shape, 1,
        )
        .unwrap();
        logits.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        counter.as_mut_slice::<u32>().unwrap()[0] = u32::MAX;
        let mut run = |e: &mut mlx_native::CommandEncoder, word: &MlxBuffer, eps| {
            dispatch_served_hc_decode_route(
                e,
                &mut reg,
                &d,
                &residual,
                &projection,
                &previous,
                &norm,
                &gate,
                &bias,
                &other,
                &input,
                &packed,
                &logits,
                &index,
                &scale,
                &clean,
                &flag,
                word,
                eps,
            )
        };
        assert!(run(&mut e, &flag, 1e-6).is_err());
        assert!(run(&mut e, &counter, 0.).is_err());
        for _ in 0..2 {
            e.memory_barrier();
            run(&mut e, &counter, 1e-6).unwrap();
        }
        e.commit_and_wait().unwrap();
        assert_eq!(counter.as_slice::<u32>().unwrap()[0], 96);
        for (a, b) in [
            (&mix, &other),
            (&x, &input),
            (&z, &logits),
            (&weights, &scale),
        ] {
            for (&a, &b) in a
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(b.as_slice::<f32>().unwrap())
            {
                assert_eq!(a.to_bits(), b.to_bits(), "trial {trial}");
            }
        }
        for (&a, &b) in x
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(packed.as_slice::<bf16>().unwrap())
        {
            assert_eq!(bf16::from_f32(a).to_bits(), b.to_bits());
        }
        assert_eq!(
            ids.as_slice::<i32>().unwrap(),
            index.as_slice::<i32>().unwrap()
        );
        assert_eq!(
            valid.as_slice::<u32>().unwrap(),
            clean.as_slice::<u32>().unwrap()
        );
        assert_eq!(
            expected.as_slice::<u32>().unwrap(),
            flag.as_slice::<u32>().unwrap()
        );
        assert_eq!(
            flag.as_slice::<u32>().unwrap()[0],
            if (2..=4).contains(&trial) { 0x81 } else { 0x80 }
        );
    }
}

#[test]
fn activation_clamps_asymmetrically_and_rounds_after_multiplying_the_route() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let pairs = [
        (-1000.0, 3.0),
        (-13.0, -12.0),
        (-3.5, 4.0),
        (-0.25, 0.125),
        (0.0, 5.0),
        (1.0, -15.5),
        (1.25, 3.0),
        (2.5, 4.75),
        (11.5, 12.0),
    ];
    let scales = [0.3123457f32, 1.5, 0.0];
    let rows = scales.len();
    let mut weights = buffer(&device, DType::F32, &[rows]);
    weights
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&scales);
    for shape in SHAPES {
        let width = shape.intermediate_dim();
        let matrix = || buffer(&device, DType::F32, &[rows, width]);
        let (mut gate, mut up, out) = (matrix(), matrix(), matrix());
        let flag = status(&device);
        for (n, (g, u)) in gate
            .as_mut_slice::<f32>()
            .unwrap()
            .iter_mut()
            .zip(up.as_mut_slice::<f32>().unwrap())
            .enumerate()
        {
            (*g, *u) = pairs[n % pairs.len()];
        }
        for weight in [None, Some(&weights)] {
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_served_swiglu(
                &mut enc,
                &mut registry,
                &device,
                &gate,
                &up,
                weight,
                &out,
                &flag,
                shape,
                rows,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x80]);
            for (n, &value) in out.as_slice::<f32>().unwrap().iter().enumerate() {
                let (gate, up) = pairs[n % pairs.len()];
                let g = f64::from(gate.min(10.0));
                let u = f64::from(up.clamp(-10.0, 10.0));
                let w = weight.map_or(1.0, |_| f64::from(scales[n / width]));
                let expected = bf16::from_f64(g / (1.0 + (-g).exp()) * u * w);
                assert_eq!(value, expected.to_f32(), "{shape:?} element {n}");
            }
        }
    }
}

#[test]
fn bad_inputs_fail_only_the_affected_rows_and_preserve_other_status_bits() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let shape = DeepSeek41Shape::Dspark;
    let (e, k, rows) = (shape.experts(), shape.top_k(), 4);
    let mut logits = buffer(&device, DType::F32, &[rows, e]);
    let mut bias = buffer(&device, DType::F32, &[e]);
    let ids = buffer(&device, DType::I32, &[rows, k]);
    let weights = buffer(&device, DType::F32, &[rows, k]);
    logits.as_mut_slice::<f32>().unwrap()[2 * e - 1] = f32::NEG_INFINITY;
    for poison_bias in [false, true] {
        let flag = status(&device);
        if poison_bias {
            bias.as_mut_slice::<f32>().unwrap()[e - 1] = f32::NAN;
        }
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_route(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &ids,
            &weights,
            &flag,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x81]);
        for n in 0..rows * k {
            let bad = poison_bias || n / k == 1;
            assert_eq!(
                ids.as_slice::<i32>().unwrap()[n],
                if bad { -1 } else { (n % k) as i32 }
            );
            assert_eq!(weights.as_slice::<f32>().unwrap()[n] == 0.0, bad);
        }
    }
    let width = shape.intermediate_dim();
    let mut gate = buffer(&device, DType::F32, &[rows, width]);
    let mut up = buffer(&device, DType::F32, &[rows, width]);
    let out = buffer(&device, DType::F32, &[rows, width]);
    let mut scales = buffer(&device, DType::F32, &[rows]);
    let flag = status(&device);
    scales
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&[1.0, 1.0, f32::NAN, f32::MAX]);
    gate.as_mut_slice::<f32>().unwrap().fill(2.0);
    up.as_mut_slice::<f32>().unwrap().fill(1.0);
    up.as_mut_slice::<f32>().unwrap()[2 * width - 1] = f32::INFINITY;
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_served_swiglu(
        &mut enc,
        &mut registry,
        &device,
        &gate,
        &up,
        Some(&scales),
        &out,
        &flag,
        shape,
        rows,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x81]);
    let values = out.as_slice::<f32>().unwrap();
    assert!(values[..width].iter().all(|&v| v > 1.0));
    assert!(values[width..].iter().all(|&v| v == 0.0));
}

#[test]
fn rejects_long_gate_incorrect_dtype_and_overlapping_views_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let shape = DeepSeek41Shape::SyntheticMain;
    let (e, h, k, rows) = (shape.experts(), shape.hidden_dim(), shape.top_k(), 17);
    let x = buffer(&device, DType::F32, &[rows, h]);
    let gate = buffer(&device, DType::F32, &[e, h]);
    let logits = buffer(&device, DType::F32, &[rows, e]);
    assert!(dispatch_deepseek41_served_gate(
        &mut enc,
        &mut registry,
        &device,
        &x,
        &gate,
        &logits,
        shape,
        rows
    )
    .is_err());
    let bias = buffer(&device, DType::F32, &[e]);
    let wrong = buffer(&device, DType::U32, &[rows, k]);
    let ids = buffer(&device, DType::I32, &[rows, k]);
    let output = buffer(&device, DType::F32, &[rows, k]);
    let overlap = logits
        .slice_view(4, rows * k)
        .with_shape(vec![rows, k])
        .unwrap();
    let flag = status(&device);
    for (id, w) in [(&wrong, &output), (&ids, &overlap)] {
        assert!(dispatch_deepseek41_served_route(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            id,
            w,
            &flag,
            shape,
            rows
        )
        .is_err());
    }
    let matrix = buffer(&device, DType::F32, &[rows, shape.intermediate_dim()]);
    assert!(dispatch_deepseek41_served_swiglu(
        &mut enc,
        &mut registry,
        &device,
        &matrix,
        &matrix,
        None,
        &matrix,
        &flag,
        shape,
        rows
    )
    .is_err());
}

// A one-ULP shift in the logarithm can change BF16 expert contributions
// for this served layer-11 routing row. Bias fixes the selection order only.
#[test]
fn negative_router_logits_keep_the_served_normalized_weights() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let shape = DeepSeek41Shape::MAIN;
    let n = shape.experts();
    let rows = 17;
    let mut logits = buffer(&d, DType::F32, &[rows, n]);
    let mut bias = buffer(&d, DType::F32, &[n]);
    let ids = buffer(&d, DType::I32, &[rows, 6]);
    let weights = buffer(&d, DType::F32, &[rows, 6]);
    let invalid = status(&d);
    let scores = [
        0xbf532341, 0xbf5ea396, 0xc027edcf, 0xc0349c5c, 0xc039305e, 0xc031b375,
    ]
    .map(f32::from_bits);
    for row in logits.as_mut_slice::<f32>().unwrap().chunks_exact_mut(n) {
        row.fill(-100.);
        row[..6].copy_from_slice(&scores);
    }
    let prior = bias.as_mut_slice::<f32>().unwrap();
    prior.fill(0.);
    prior[..6].copy_from_slice(&[6., 5., 4., 3., 2., 1.]);
    let mut enc = d.command_encoder().unwrap();
    dispatch_deepseek41_served_route(
        &mut enc, &mut r, &d, &logits, &bias, &ids, &weights, &invalid, shape, rows,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let expected = [
        0x3ed4a6e8, 0x3ed0ac02, 0x3e3aa75b, 0x3e299200, 0x3e23c5dc, 0x3e2d5aec,
    ]
    .map(f32::from_bits);
    for row in weights.as_slice::<f32>().unwrap().chunks_exact(6) {
        assert_eq!(row, expected);
    }
    assert_eq!(invalid.as_slice::<u32>().unwrap(), &[0x80]);
}

#[test]
fn short_main_gate_cancels_only_after_the_two_halves_are_folded() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let shape = DeepSeek41Shape::MAIN;
    let (h, e) = (shape.hidden_dim(), shape.experts());
    let mut w = buffer(&d, DType::BF16, &[e, h]);
    for row in w.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(h) {
        row.fill(bf16::ZERO);
        row[0] = bf16::from_f32(67_108_864.);
        row[2560] = -row[0];
        row[2816] = bf16::ONE;
    }
    for (rows, expected) in [(1, 0.), (6, 0.), (7, 1.)] {
        let mut x = buffer(&d, DType::F32, &[rows, h]);
        x.as_mut_slice::<f32>().unwrap().fill(1.);
        let out = buffer(&d, DType::F32, &[rows, e]);
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_served_gate(&mut enc, &mut reg, &d, &x, &w, &out, shape, rows).unwrap();
        enc.commit_and_wait().unwrap();
        assert!(out
            .as_logical_slice::<f32>()
            .unwrap()
            .iter()
            .all(|&v| v == expected));
    }
}
