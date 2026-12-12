//! Served expert boundaries with raw F32 projections.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_served_route::{
    dispatch_deepseek41_served_reduce, dispatch_deepseek41_served_swiglu_raw,
};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap()
        .slice_view(16, n)
        .with_shape(shape.to_vec())
        .unwrap()
}

fn status(device: &MlxDevice) -> MlxBuffer {
    let mut word = buffer(device, DType::U32, &[1]);
    word.as_mut_slice::<u32>().unwrap()[0] = 0x80;
    word
}

#[test]
fn rounds_down_values_then_sums_slots_in_rank_order_and_adds_shared_last() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (shape, rows) in [
        (DeepSeek41Shape::Main, 1),
        (DeepSeek41Shape::Dspark, 17),
        (DeepSeek41Shape::SyntheticMain, 23),
        (DeepSeek41Shape::SyntheticDspark, 3),
    ] {
        let (h, k) = (shape.hidden_dim(), shape.top_k());
        let mut down = buffer(&device, DType::F32, &[rows, k, h]);
        let mut shared = buffer(&device, DType::F32, &[rows, h]);
        let out = buffer(&device, DType::F32, &[rows, h]);
        let flag = status(&device);
        let mut expected = Vec::with_capacity(rows * h);
        for (row, slots) in down
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(k * h)
            .enumerate()
        {
            for c in 0..h {
                // Cancellation distinguishes the F32 fold from reassociation,
                // shared-first addition and rounding the routed sum early.
                let (values, residual) = match (c + row) % 4 {
                    0 => ([33554432., 1., -33554432., 0., 0., 0.], 0.5),
                    1 => ([1.00390625, -1., 0.001, 2.011, -2., 0.01], 0.),
                    2 => ([1., 0.00390625, 0., 0., 0., 0.], -1.),
                    _ => ([1.012, 0.1234, 0.03, 0.01, 0.001, -0.002], 0.25),
                };
                shared.as_mut_slice::<f32>().unwrap()[row * h + c] = residual;
                let mut sum = 0.0f32;
                for slot in 0..k {
                    slots[slot * h + c] = values[slot];
                    sum += bf16::from_f32(values[slot]).to_f32();
                }
                expected.push(bf16::from_f32(sum + residual).to_f32());
            }
        }
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_reduce(
            &mut enc,
            &mut registry,
            &device,
            &down,
            &shared,
            &out,
            &flag,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x80]);
        for (i, (&actual, expected)) in out
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(expected)
            .enumerate()
        {
            assert_eq!(actual, expected, "{shape:?} element {i}");
        }
    }
}

#[test]
fn reduction_rejects_aliases_and_zeros_only_rows_with_nonfinite_results() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let shape = DeepSeek41Shape::Main;
    let (rows, h, k) = (5, shape.hidden_dim(), shape.top_k());
    let mut down = buffer(&device, DType::F32, &[rows, k, h]);
    let mut shared = buffer(&device, DType::F32, &[rows, h]);
    let out = buffer(&device, DType::F32, &[rows, h]);
    let flag = status(&device);
    let slots = down.as_mut_slice::<f32>().unwrap();
    slots.fill(1.0);
    slots[2 * k * h - 1] = f32::NAN;
    slots[2 * k * h + 32] = f32::MAX;
    // Both inputs and the F32 sum are finite; only the final BF16 cast overflows.
    slots[3 * k * h] = bf16::MAX.to_f32();
    slots[3 * k * h + h] = 2.0f32.powi(119);
    shared.as_mut_slice::<f32>().unwrap()[rows * h - 1] = f32::NEG_INFINITY;
    let mut enc = device.command_encoder().unwrap();
    assert!(dispatch_deepseek41_served_reduce(
        &mut enc,
        &mut registry,
        &device,
        &down,
        &shared,
        &shared,
        &flag,
        shape,
        rows
    )
    .is_err());
    dispatch_deepseek41_served_reduce(
        &mut enc,
        &mut registry,
        &device,
        &down,
        &shared,
        &out,
        &flag,
        shape,
        rows,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x81]);
    let values = out.as_slice::<f32>().unwrap();
    assert!(values[..h].iter().all(|&v| v == k as f32));
    assert!(values[h..].iter().all(|&v| v == 0.0));
}

#[test]
fn raw_activation_rounds_both_inputs_before_clamping_and_rejects_cast_overflow() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let shape = DeepSeek41Shape::Main;
    let (rows, width) = (4, shape.intermediate_dim());
    let matrix = || buffer(&device, DType::F32, &[rows, width]);
    let (mut gate, mut up, out) = (matrix(), matrix(), matrix());
    let mut weights = buffer(&device, DType::F32, &[rows]);
    let scales = [0.3123457f32, 1.5, 1.0, 1.0];
    weights
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&scales);
    let pairs = [
        (-3.507, 4.013),
        (1.253, 3.007),
        (2.507, 4.765),
        (11.4, -12.3),
    ];
    for (i, (g, u)) in gate
        .as_mut_slice::<f32>()
        .unwrap()
        .iter_mut()
        .zip(up.as_mut_slice::<f32>().unwrap())
        .enumerate()
    {
        (*g, *u) = pairs[i % pairs.len()];
    }
    gate.as_mut_slice::<f32>().unwrap()[3 * width - 1] = f32::MAX;
    up.as_mut_slice::<f32>().unwrap()[3 * width] = f32::NAN;
    for weight in [None, Some(&weights)] {
        let flag = status(&device);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_swiglu_raw(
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
        assert_eq!(flag.as_slice::<u32>().unwrap(), &[0x81]);
        let values = out.as_slice::<f32>().unwrap();
        for (i, &value) in values[..2 * width].iter().enumerate() {
            let (g, u) = pairs[i % pairs.len()];
            let g = bf16::from_f32(g).to_f64().min(10.0);
            let u = bf16::from_f32(u).to_f64().clamp(-10.0, 10.0);
            let w = weight.map_or(1.0, |_| f64::from(scales[i / width]));
            let expected = bf16::from_f64(g / (1.0 + (-g).exp()) * u * w);
            assert_eq!(value, expected.to_f32(), "element {i}");
        }
        assert!(values[2 * width..].iter().all(|&v| v == 0.0));
    }
}
