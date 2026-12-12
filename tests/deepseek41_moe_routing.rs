//! V4.1 routing/sanitizer parity, including padded tiny-shape SIMD lanes.
#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_moe_routing::{
    dispatch_deepseek41_moe_sanitize_indices, dispatch_deepseek41_moe_score_route,
    dispatch_deepseek41_moe_score_with_witness,
};
use mlx_native::ops::routing_selection_witness::{
    read_after_checked_drain, SelectionBoundary, SelectionWitness,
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
fn score(x: f32) -> f32 {
    (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt()
}
fn assert_close(a: f32, b: f32) {
    assert!((a - b).abs() <= 2e-6, "{a} != {b}");
}

#[test]
fn normalized_weights_keep_the_reference_rounding_before_expert_down() {
    // Selected logits from B3 main position 0 layer 0, without selection
    // bias. CPU F32 softplus -> sqrt -> topk -> divide by sum -> scale.
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in [DeepSeek41Shape::SyntheticMain, DeepSeek41Shape::Main] {
        let e = shape.experts();
        let mut values = vec![-1.0; e];
        let bits = [
            1058138233, 1057778846, 1055870456, 1050075947, 1045045812, 1040440480,
        ];
        values[..6].copy_from_slice(&bits.map(f32::from_bits));
        let logits = floats(&device, &values, vec![1, e]);
        let bias = floats(&device, &vec![0.0; e], vec![e]);
        let ids = alloc(&device, DType::I32, vec![1, 6]);
        let weights = alloc(&device, DType::F32, vec![1, 6]);
        let status = alloc(&device, DType::U32, vec![1]);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_moe_score_route(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &ids,
            &weights,
            &status,
            shape,
            1,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(status.as_slice::<u32>().unwrap(), &[0]);
        assert_eq!(ids.as_slice::<i32>().unwrap(), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(
            weights.as_slice::<u32>().unwrap(),
            &[1049136998, 1049076896, 1048849861, 1048165605, 1047631984, 1047258902]
        );
    }
}

#[test]
fn every_shape_matches_cpu_and_witness_observes_actual_selected_boundary() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, k, rows) = (shape.experts(), shape.top_k(), 5);
        let mut values = vec![0.0; rows * e];
        for expert in 0..e {
            values[e + expert] = expert as f32 * 0.02 - 1.0;
        }
        values[2 * e..3 * e].fill(-120.0); // finite underflow: epsilon, not an invalid route
        values[3 * e..4 * e].fill(-3.0);
        values[4 * e - 1] = 100.0;
        values[4 * e..5 * e].fill(-80.0); // normal exp, but normalization epsilon is observable
        let logits = floats(&device, &values, vec![rows, e]);
        let bias = floats(&device, &vec![0.0; e], vec![e]);
        let ids = alloc(&device, DType::I32, vec![rows, k]);
        let weights = alloc(&device, DType::F32, vec![rows, k]);
        let ordinary_ids = alloc(&device, DType::I32, vec![rows, k]);
        let ordinary_weights = alloc(&device, DType::F32, vec![rows, k]);
        let status = alloc(&device, DType::U32, vec![1]);
        let ws = alloc(&device, DType::F32, vec![rows, 2]);
        let wi = alloc(&device, DType::U32, vec![rows, 2]);
        let wt = alloc(&device, DType::U32, vec![rows]);
        let witness = SelectionWitness {
            scores: &ws,
            ids: &wi,
            status: &wt,
        };
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_moe_score_with_witness(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &ids,
            &weights,
            &status,
            shape,
            rows,
            Some(witness),
        )
        .unwrap();
        dispatch_deepseek41_moe_score_route(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &ordinary_ids,
            &ordinary_weights,
            &status,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(status.as_slice::<u32>().unwrap(), &[0]);
        assert_eq!(
            ids.as_slice::<i32>().unwrap(),
            ordinary_ids.as_slice::<i32>().unwrap()
        );
        assert_eq!(
            weights
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            ordinary_weights
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        let boundaries =
            read_after_checked_drain(witness, rows as u32, e as u32, k as u32).unwrap();
        for row in 0..rows {
            let scores = values[row * e..(row + 1) * e]
                .iter()
                .map(|&x| score(x))
                .collect::<Vec<_>>();
            let mut order = (0..e).collect::<Vec<_>>();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let sum = order[..k].iter().map(|&id| scores[id]).sum::<f32>() + 1e-20;
            for slot in 0..k {
                assert_eq!(
                    ids.as_slice::<i32>().unwrap()[row * k + slot],
                    order[slot] as i32
                );
                assert_close(
                    weights.as_slice::<f32>().unwrap()[row * k + slot],
                    scores[order[slot]] / sum * 1.5,
                );
            }
            match boundaries[row] {
                SelectionBoundary::Scored {
                    kth_id,
                    next_id,
                    kth_score,
                    next_score,
                } => {
                    assert_eq!(
                        kth_id as i32,
                        ids.as_slice::<i32>().unwrap()[row * k + k - 1]
                    );
                    assert_eq!(kth_id, order[k - 1] as u32);
                    assert_eq!(next_id, order[k] as u32);
                    assert_close(kth_score, scores[order[k - 1]]);
                    assert_close(next_score, scores[order[k]]);
                }
                other => panic!("unexpected {shape:?} row {row}: {other:?}"),
            }
        }
        assert_eq!(
            &ids.as_slice::<i32>().unwrap()[..k],
            &(0..k as i32).collect::<Vec<_>>()
        );
        assert!(weights.as_slice::<f32>().unwrap()[2 * k..3 * k]
            .iter()
            .all(|&x| x == 0.0));

        // Bias must select the last expert (also tests expert 383), not scale its weight.
        let mut biased = vec![0.0; e];
        biased[e - 1] = 20.0;
        let bias = floats(&device, &biased, vec![e]);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_moe_score_route(
            &mut enc,
            &mut registry,
            &device,
            &logits,
            &bias,
            &ids,
            &weights,
            &status,
            shape,
            rows,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(ids.as_slice::<i32>().unwrap()[0], (e - 1) as i32);
        for &w in &weights.as_slice::<f32>().unwrap()[..k] {
            assert_close(w, 1.5 / k as f32);
        }
    }
}

#[test]
fn nonfinite_logits_and_bias_fail_closed_and_preserve_sticky_status() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, k) = (shape.experts(), shape.top_k());
        for source in 0..2 {
            let rows = if source == 0 { 4 } else { 1 };
            for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut lv = vec![0.0; rows * e];
                let mut bv = vec![0.0; e];
                if source == 0 {
                    for row in 1..rows {
                        lv[(row + 1) * e - 1] = poison;
                    }
                } else {
                    bv[e - 1] = poison;
                }
                let mut logits = floats(&device, &lv, vec![rows, e]);
                let mut bias = floats(&device, &bv, vec![e]);
                let ids = alloc(&device, DType::I32, vec![rows, k]);
                let weights = alloc(&device, DType::F32, vec![rows, k]);
                let mut status = alloc(&device, DType::U32, vec![1]);
                status.as_mut_slice::<u32>().unwrap()[0] = 0x80;
                let ws = alloc(&device, DType::F32, vec![rows, 2]);
                let wi = alloc(&device, DType::U32, vec![rows, 2]);
                let wt = alloc(&device, DType::U32, vec![rows]);
                let w = SelectionWitness {
                    scores: &ws,
                    ids: &wi,
                    status: &wt,
                };
                let mut enc = device.command_encoder().unwrap();
                dispatch_deepseek41_moe_score_with_witness(
                    &mut enc,
                    &mut registry,
                    &device,
                    &logits,
                    &bias,
                    &ids,
                    &weights,
                    &status,
                    shape,
                    rows,
                    Some(w),
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
                let boundaries =
                    read_after_checked_drain(w, rows as u32, e as u32, k as u32).unwrap();
                for row in 0..rows {
                    if source == 0 && row == 0 {
                        assert!(matches!(boundaries[row], SelectionBoundary::Scored { .. }));
                    } else {
                        assert_eq!(boundaries[row], SelectionBoundary::Invalid);
                        assert!(ids.as_slice::<i32>().unwrap()[row * k..(row + 1) * k]
                            .iter()
                            .all(|&x| x == -1));
                        assert!(weights.as_slice::<f32>().unwrap()[row * k..(row + 1) * k]
                            .iter()
                            .all(|&x| x == 0.0));
                    }
                }
                assert_eq!(status.as_slice::<u32>().unwrap(), &[0x81]);
                logits.as_mut_slice::<f32>().unwrap().fill(0.0);
                bias.as_mut_slice::<f32>().unwrap().fill(0.0);
                let mut enc = device.command_encoder().unwrap();
                dispatch_deepseek41_moe_score_route(
                    &mut enc,
                    &mut registry,
                    &device,
                    &logits,
                    &bias,
                    &ids,
                    &weights,
                    &status,
                    shape,
                    rows,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
                assert_eq!(status.as_slice::<u32>().unwrap(), &[0x81]);
            }
        }
    }
}

#[test]
fn sanitizer_checks_each_shape_boundary_and_never_clears_invalid_status() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in SHAPES {
        let (e, k) = (shape.experts(), shape.top_k());
        let valid = (0..2 * k)
            .map(|i| (e - 1 - i % e) as i32)
            .collect::<Vec<_>>();
        let mut indices = integers(&device, &valid, vec![2, k]);
        let safe = alloc(&device, DType::U32, vec![2, k]);
        let mut status = alloc(&device, DType::U32, vec![1]);
        for pass in 0..3 {
            let mut expected = valid.iter().map(|&x| x as u32).collect::<Vec<_>>();
            if pass == 1 {
                let values = indices.as_mut_slice::<i32>().unwrap();
                values[0] = -1;
                values[1] = e as i32;
                values[k] = i32::MIN;
                values[k + 1] = i32::MAX;
                for i in [0, 1, k, k + 1] {
                    expected[i] = 0;
                }
                status.as_mut_slice::<u32>().unwrap()[0] = 0x80;
            } else {
                indices
                    .as_mut_slice::<i32>()
                    .unwrap()
                    .copy_from_slice(&valid);
            }
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_moe_sanitize_indices(
                &mut enc,
                &mut registry,
                &device,
                &indices,
                &safe,
                &status,
                shape,
                2,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(safe.as_slice::<u32>().unwrap(), expected);
            assert_eq!(
                status.as_slice::<u32>().unwrap()[0],
                if pass == 0 { 0 } else { 0x81 }
            );
        }
    }
}
