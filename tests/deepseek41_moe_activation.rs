//! V4.1 shape parity and row/token fail-closed activation/reduction edges.
#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_moe_activation::{
    dispatch_deepseek41_moe_swiglu, dispatch_deepseek41_moe_weighted_reduce,
};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const SHAPES: [DeepSeek41Shape; 4] = [
    DeepSeek41Shape::Main,
    DeepSeek41Shape::Dspark,
    DeepSeek41Shape::SyntheticMain,
    DeepSeek41Shape::SyntheticDspark,
];
fn alloc(device: &MlxDevice, dtype: DType, shape: Vec<usize>) -> MlxBuffer {
    device
        .alloc_buffer(
            shape.iter().product::<usize>() * dtype.size_of(),
            dtype,
            shape,
        )
        .unwrap()
}
fn floats(device: &MlxDevice, values: &[f32], shape: Vec<usize>) -> MlxBuffer {
    let mut b = alloc(device, DType::F32, shape);
    b.as_mut_slice::<f32>().unwrap().copy_from_slice(values);
    b
}
fn integers(device: &MlxDevice, values: &[i32], shape: Vec<usize>) -> MlxBuffer {
    let mut b = alloc(device, DType::I32, shape);
    b.as_mut_slice::<i32>().unwrap().copy_from_slice(values);
    b
}
fn close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tolerance, "[{i}] {a} != {b}");
    }
}

#[test]
fn every_shape_swiglu_matches_asymmetric_clamp_cpu_with_and_without_route_weights() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (i, rows) = (shape.intermediate_dim(), 5);
        let mut gv = (0..rows * i)
            .map(|n| (n % 97) as f32 * 0.31 - 15.0)
            .collect::<Vec<_>>();
        let mut uv = (0..rows * i)
            .map(|n| (n % 89) as f32 * 0.39 - 18.0)
            .collect::<Vec<_>>();
        // Weighted down-projection inputs on opposite sides of BF16 ties.
        // A tolerance on F32 alone misses a changed FP8 code downstream.
        gv[2] = -0.96484375;
        uv[2] = 0.76171875;
        gv[i + 2] = 0.24609375;
        uv[i + 2] = -0.3203125;
        gv[0] = -12.0;
        uv[0] = -20.0;
        gv[1] = 20.0;
        uv[1] = 20.0;
        gv[i - 1] = -1000.0; // finite exp overflow is a valid negative-zero SiLU
        let gate = floats(&device, &gv, vec![rows, i]);
        let up = floats(&device, &uv, vec![rows, i]);
        let wv = [0.2979868, 0.2849027, 0.0, 0.25, 1.5];
        let weights = floats(&device, &wv, vec![rows]);
        let output = alloc(&device, DType::F32, vec![rows, i]);
        let status = alloc(&device, DType::U32, vec![1]);
        for weighted in [false, true] {
            let want = gv
                .iter()
                .zip(&uv)
                .enumerate()
                .map(|(n, (&g, &u))| {
                    let g = g.min(10.0);
                    g / (1.0 + (-g).exp())
                        * u.clamp(-10.0, 10.0)
                        * if weighted { wv[n / i] } else { 1.0 }
                })
                .collect::<Vec<_>>();
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_moe_swiglu(
                &mut enc,
                &mut registry,
                &device,
                &gate,
                &up,
                if weighted { Some(&weights) } else { None },
                &output,
                &status,
                shape,
                rows,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            let got = output.as_slice::<f32>().unwrap();
            close(got, &want, 3e-5);
            if weighted {
                for n in [2, i + 2] {
                    assert_eq!(half::bf16::from_f32(got[n]), half::bf16::from_f32(want[n]));
                }
            }
            assert_eq!(status.as_slice::<u32>().unwrap(), &[0]);
        }
    }
}

#[test]
fn every_shape_swiglu_nonfinite_sources_fail_only_their_rows_and_status_is_sticky() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (i, rows) = (shape.intermediate_dim(), 4);
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut gv = vec![0.5; rows * i];
            gv[2 * i - 1] = poison;
            let mut uv = vec![0.75; rows * i];
            uv[3 * i - 1] = poison;
            let mut wv = vec![0.25; rows];
            wv[3] = poison;
            let mut gate = floats(&device, &gv, vec![rows, i]);
            let mut up = floats(&device, &uv, vec![rows, i]);
            let mut weights = floats(&device, &wv, vec![rows]);
            let output = floats(&device, &vec![9.0; rows * i], vec![rows, i]);
            let mut status = alloc(&device, DType::U32, vec![1]);
            status.as_mut_slice::<u32>().unwrap()[0] = 0x80;
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_moe_swiglu(
                &mut enc,
                &mut registry,
                &device,
                &gate,
                &up,
                Some(&weights),
                &output,
                &status,
                shape,
                rows,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            let got = output.as_slice::<f32>().unwrap();
            assert!(got[..i].iter().all(|&v| v.is_finite() && v > 0.0));
            assert!(got[i..].iter().all(|&v| v == 0.0));
            assert_eq!(status.as_slice::<u32>().unwrap(), &[0x81]);
            gate.as_mut_slice::<f32>().unwrap().fill(0.5);
            up.as_mut_slice::<f32>().unwrap().fill(0.75);
            weights.as_mut_slice::<f32>().unwrap().fill(0.25);
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_moe_swiglu(
                &mut enc,
                &mut registry,
                &device,
                &gate,
                &up,
                Some(&weights),
                &output,
                &status,
                shape,
                rows,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert!(output.as_slice::<f32>().unwrap().iter().all(|&v| v > 0.0));
            assert_eq!(status.as_slice::<u32>().unwrap(), &[0x81]);
        }
    }
}

fn reduce_cpu(
    ids: &[i32],
    weights: &[f32],
    routed: &[f32],
    shared: &[f32],
    k: usize,
    h: usize,
) -> Vec<f32> {
    let rows = ids.len() / k;
    let mut want = vec![0.0; rows * h];
    for row in 0..rows {
        let mut order = (0..k).collect::<Vec<_>>();
        order.sort_by_key(|&slot| ids[row * k + slot]);
        for feature in 0..h {
            let mut acc = 0.0f32;
            for &slot in &order {
                acc = weights[row * k + slot].mul_add(routed[(row * k + slot) * h + feature], acc);
            }
            want[row * h + feature] = acc + shared[row * h + feature];
        }
    }
    want
}

#[test]
fn every_shape_weighted_reduction_matches_ascending_expert_order_with_shared_last() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, k, h, rows) = (shape.experts(), shape.top_k(), shape.hidden_dim(), 2);
        let mut iv = (0..rows * k)
            .map(|n| (e - 1 - n % e) as i32)
            .collect::<Vec<_>>();
        iv[0] = (e - 1) as i32;
        iv[1] = 1;
        iv[2] = 0;
        if k > 3 {
            iv[3] = 1;
        }
        let mut wv = vec![1.0; rows * k];
        wv[0] = 0.5;
        let mut rv = (0..rows * k * h)
            .map(|n| (n % 113) as f32 * 0.007 - 0.39)
            .collect::<Vec<_>>();
        // Slot order gives zero; the required ascending-expert order gives one.
        for slot in 0..k {
            rv[slot * h] = 0.0;
        }
        rv[0] = 2.0;
        rv[h] = 1e20;
        rv[2 * h] = -1e20;
        let mut sv = (0..rows * h)
            .map(|n| (n % 79) as f32 * 0.004 - 0.12)
            .collect::<Vec<_>>();
        sv[0] = 0.125;
        let want = reduce_cpu(&iv, &wv, &rv, &sv, k, h);
        assert_eq!(want[0], 1.125);
        let ids = integers(&device, &iv, vec![rows, k]);
        let weights = floats(&device, &wv, vec![rows, k]);
        let routed = floats(&device, &rv, vec![rows, k, h]);
        let shared = floats(&device, &sv, vec![rows, h]);
        let output = alloc(&device, DType::F32, vec![rows, h]);
        let status = alloc(&device, DType::U32, vec![1]);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_moe_weighted_reduce(
            &mut enc,
            &mut registry,
            &device,
            &ids,
            &weights,
            &routed,
            &shared,
            &output,
            &status,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        close(output.as_slice::<f32>().unwrap(), &want, 2e-6);
        assert_eq!(status.as_slice::<u32>().unwrap(), &[0]);
    }
}

#[test]
fn every_shape_reduction_rejects_invalid_ids_nonfinite_sources_and_overflow() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, k, h, rows) = (shape.experts(), shape.top_k(), shape.hidden_dim(), 7);
        let mut iv = (0..rows * k).map(|n| (n % k) as i32).collect::<Vec<_>>();
        iv[k] = -1;
        iv[2 * k] = e as i32;
        let mut wv = vec![0.25; rows * k];
        wv[3 * k] = f32::NAN;
        let mut rv = vec![0.5; rows * k * h];
        rv[4 * k * h + h - 1] = f32::INFINITY;
        let mut sv = vec![0.125; rows * h];
        sv[6 * h - 1] = f32::NEG_INFINITY;
        // Finite producer values can still overflow a dynamic result.
        for slot in 0..k {
            rv[(6 * k + slot) * h + h - 1] = f32::MAX;
            wv[6 * k + slot] = 2.0;
        }
        let mut ids = integers(&device, &iv, vec![rows, k]);
        let mut weights = floats(&device, &wv, vec![rows, k]);
        let mut routed = floats(&device, &rv, vec![rows, k, h]);
        let mut shared = floats(&device, &sv, vec![rows, h]);
        let output = floats(&device, &vec![9.0; rows * h], vec![rows, h]);
        let mut status = alloc(&device, DType::U32, vec![1]);
        status.as_mut_slice::<u32>().unwrap()[0] = 0x80;
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_moe_weighted_reduce(
            &mut enc,
            &mut registry,
            &device,
            &ids,
            &weights,
            &routed,
            &shared,
            &output,
            &status,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let got = output.as_slice::<f32>().unwrap();
        assert!(got[..h].iter().all(|&v| v == k as f32 * 0.125 + 0.125));
        assert!(got[h..].iter().all(|&v| v == 0.0));
        assert_eq!(status.as_slice::<u32>().unwrap(), &[0x81]);
        ids.as_mut_slice::<i32>().unwrap().fill(0);
        weights.as_mut_slice::<f32>().unwrap().fill(0.25);
        routed.as_mut_slice::<f32>().unwrap().fill(0.5);
        shared.as_mut_slice::<f32>().unwrap().fill(0.125);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_moe_weighted_reduce(
            &mut enc,
            &mut registry,
            &device,
            &ids,
            &weights,
            &routed,
            &shared,
            &output,
            &status,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert!(output
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|&v| v == k as f32 * 0.125 + 0.125));
        assert_eq!(status.as_slice::<u32>().unwrap(), &[0x81]);
    }
}
