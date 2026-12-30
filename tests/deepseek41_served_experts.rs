//! The weighted corner below must survive the down projection. In FP16
//! staging it becomes zero even before the expert-specific scale is read.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::dispatch_deepseek41_served_experts;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

#[path = "support/served_hc_expand.rs"]
mod expand;

fn upload<T: bytemuck::Pod>(
    device: &MlxDevice,
    dtype: DType,
    shape: Vec<usize>,
    values: &[T],
) -> MlxBuffer {
    let prefix = 32 / dtype.size_of();
    let n = values.len() + prefix;
    let mut root = device
        .alloc_buffer(n * dtype.size_of(), dtype, vec![n])
        .unwrap();
    root.as_mut_slice::<T>().unwrap()[prefix..].copy_from_slice(values);
    root.slice_view(32, values.len()).with_shape(shape).unwrap()
}
#[test]
fn sub_half_activations_survive_ragged_expert_tiles_and_bad_maps_poison() {
    let d = MlxDevice::new().unwrap();
    if !d.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    let shape = DeepSeek41Shape::SyntheticMain;
    let (m, e, h, n, k) = (
        67,
        shape.experts(),
        shape.hidden_dim(),
        shape.intermediate_dim(),
        shape.top_k(),
    );
    let bank = |width: usize, output: usize, power: u8| {
        let mut bytes = vec![0u8; e * h * n / 32 * 17];
        for expert in 0..e {
            // High nibble of the last block, last output channel.
            let end = (expert + 1) * output * (width / 32) * 17;
            bytes[end - 17] = power + if width == n { (expert % 4) as u8 } else { 0 };
            bytes[end - 1] = 0x20;
        }
        upload(&d, DType::U8, vec![bytes.len()], &bytes)
    };
    let banks = [bank(h, n, 127), bank(h, n, 100), bank(n, h, 127)];
    let mut inputs = vec![0f32; m * h];
    for row in 0..m {
        inputs[(row + 1) * h - 1] = 1. + (row % 2) as f32;
    }
    let x = upload(&d, DType::F32, vec![m, h], &inputs);
    let mut indices: Vec<u32> = (0..m * k)
        .map(|i| ((i / k + i % k) % (k + 1)) as u32)
        .collect();
    let weights: Vec<f32> = (0..m * k).map(|i| 1. / (1 + (i % k)) as f32).collect();
    let scores = upload(&d, DType::F32, vec![m * k], &weights);
    let act = upload(&d, DType::F32, vec![m * k, n], &vec![f32::NAN; m * k * n]);
    let y = upload(&d, DType::F32, vec![m * k, h], &vec![f32::NAN; m * k * h]);
    let mut run = |indices: &[u32]| {
        let ids = upload(&d, DType::U32, vec![m, k], indices);
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_served_experts(
            &mut enc,
            &mut reg,
            &d,
            &x,
            &ids,
            &scores,
            banks.each_ref(),
            &act,
            &y,
            shape,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    };
    run(&indices);
    for (i, row) in y
        .as_logical_slice::<f32>()
        .unwrap()
        .chunks_exact(h)
        .enumerate()
    {
        let g = inputs[(i / k + 1) * h - 1];
        let want =
            bf16::from_f32(g / (1. + (-g).exp()) * (g * 2f32.powi(-27)) * weights[i]).to_f32();
        assert_eq!(
            row[h - 1],
            want * 2f32.powi((indices[i] % 4) as i32),
            "slot {i}"
        );
        assert!(row[..h - 1].iter().all(|&v| v == 0.));
    }
    indices[0] = e as u32;
    run(&indices);
    assert!(y
        .as_logical_slice::<f32>()
        .unwrap()
        .iter()
        .all(|v| v.is_nan()));
}

#[test]
fn decode_combines_raw_products_before_rounding_and_preserves_faults() {
    check_combined_decode(DType::F32, DType::F32);
    check_combined_decode(DType::BF16, DType::F32);
    check_combined_decode(DType::U8, DType::F32);
    check_combined_decode(DType::U8, DType::BF16);
}

fn check_combined_decode(dtype: DType, storage: DType) {
    use mlx_native::ops::deepseek41_served_linear::DeepSeek41DecodeWeights;
    use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::{
        dispatch_deepseek41_served_decode_experts, SharedWeights,
    };
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let shape = DeepSeek41Shape::SyntheticMain;
    let (e, h, n) = (
        shape.experts(),
        shape.hidden_dim(),
        shape.intermediate_dim(),
    );
    // Expert 2 and the shared slot have identical activations in columns
    // 0 and 32. The two unit down products cancel. Rounding a down slot
    // before addition would lose the only remaining signal, 2^-9 * act.
    let mut bytes = vec![0u8; e * n * h / 32 * 17];
    for col in [0, 16, 32] {
        let start = (2 * n + col) * h / 32 * 17;
        bytes[start] = 127;
        bytes[start + 1] = 2;
    }
    let packed = upload(&d, DType::U8, vec![bytes.len()], &bytes);
    bytes.fill(0);
    let first = (2 * h + h - 1) * n / 32 * 17;
    bytes[first] = 127;
    bytes[first + 1] = 2;
    bytes[first + 17] = 118;
    bytes[first + 18] = 2;
    // Both halves of each GGUF block: all codes, including the half-unit
    // and negative zero, multiplied by the same nonzero activation.
    for col in 0..32 {
        let start = (2 * h + col) * n / 32 * 17;
        bytes[start] = 127;
        bytes[start + 1] = ((col % 16) << (4 * (col / 16))) as u8;
    }
    let down = upload(&d, DType::U8, vec![bytes.len()], &bytes);
    let mut dense = vec![0f32; n * h];
    dense[0] = 1.;
    dense[32 * h] = 1.;
    let upload_as = |dtype, shape, values: &[f32]| match dtype {
        DType::F32 => upload(&d, dtype, shape, values),
        DType::U8 => upload(&d, DType::F32, shape, values),
        DType::BF16 => {
            let packed: Vec<_> = values.iter().copied().map(bf16::from_f32).collect();
            upload(&d, dtype, shape, &packed)
        }
        _ => unreachable!(),
    };
    // Give all three final blocks different exponents. A swapped gate/up
    // or a scale read from block zero must change the penultimate output.
    dense[n * h - 1] = 2.;
    let sg = upload_as(dtype, vec![n, h], &dense);
    dense[n * h - 1] = -4.;
    let su = upload_as(dtype, vec![n, h], &dense);
    dense.fill(0.);
    dense[(h - 1) * n] = -1.;
    dense[(h - 2) * n + n - 1] = 0.25;
    let sd = upload_as(dtype, vec![h, n], &dense);
    let (gate, up, down_shared);
    let weights = if dtype == DType::U8 {
        let mut pack = |w| {
            DeepSeek41DecodeWeights::try_pack(&mut reg, &d, w)
                .unwrap()
                .unwrap()
                .1
        };
        gate = pack(&sg);
        up = pack(&su);
        down_shared = pack(&sd);
        SharedWeights::Packed([&gate, &up, &down_shared])
    } else {
        SharedWeights::Dense([&sg, &su, &sd])
    };
    for m in 1..=6 {
        let mut source = vec![0f32; m * h];
        for i in 0..m {
            source[i * h] = (i + 1) as f32;
            source[i * h + h - 1] = 0.5;
        }
        let x = upload_as(storage, vec![m, h], &source);
        let mut order: Vec<u32> = (0..m * 6).map(|i| ((i + i / 6) % 6) as u32).collect();
        let scores = upload(&d, DType::F32, vec![m * 6], &vec![1f32; m * 6]);
        let a = upload_as(storage, vec![m, 7, n], &vec![f32::NAN; m * 7 * n]);
        let y = upload(&d, DType::F32, vec![m, h], &vec![f32::NAN; m * h]);
        let fault = upload(&d, DType::U32, vec![1], &[0u32]);
        let split_fault = upload(&d, DType::U32, vec![1], &[0u32]);
        let fused_fault = upload(&d, DType::U32, vec![1], &[0u32]);
        let mut run = |ids: &[u32], x: &MlxBuffer, a: &MlxBuffer| {
            let ids = upload(&d, DType::U32, vec![m, 6], ids);
            let mut enc = d.command_encoder().unwrap();
            dispatch_deepseek41_served_decode_experts(
                &mut enc,
                &mut reg,
                &d,
                x,
                &ids,
                &scores,
                [&packed, &packed, &down],
                weights,
                a,
                &y,
                &fault,
                shape,
            )?;
            enc.commit_and_wait().unwrap();
            let fuses = m == 1 || mlx_native::tuned_m5(&d.name());
            if storage == DType::BF16 && fuses {
                use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::dispatch_deepseek41_served_decode_with_hc;
                let fused_a = upload_as(storage, vec![m, 7, n], &vec![f32::NAN; m * 7 * n]);
                expand::check(&d, &mut reg, &y, |encoder, reg, raw, hc| {
                    dispatch_deepseek41_served_decode_with_hc(
                        encoder, reg, &d, x, &ids, &scores, [&packed, &packed, &down], weights,
                        &fused_a, raw, &fused_fault, shape, Some(hc),
                    )
                });
                assert_eq!(
                    a.as_logical_slice::<u16>().unwrap(),
                    fused_a.as_logical_slice::<u16>().unwrap()
                );
                assert_eq!(
                    fault.as_logical_slice::<u32>().unwrap(),
                    fused_fault.as_logical_slice::<u32>().unwrap()
                );
            }
            if storage == DType::BF16 && m == 1 {
                use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::dispatch_deepseek41_served_decode_split;
                let SharedWeights::Packed(codes) = weights else { unreachable!() };
                let split_a = upload_as(storage, vec![1, 7, n], &vec![f32::NAN; 7 * n]);
                expand::check(&d, &mut reg, &y, |encoder, reg, raw, hc| {
                    dispatch_deepseek41_served_decode_split(
                        encoder, reg, &d, x, &ids, &scores, [&packed, &packed, &down], codes,
                        &split_a, raw, &split_fault, shape, hc,
                    )
                });
                assert_eq!(
                    a.as_logical_slice::<u16>().unwrap(),
                    split_a.as_logical_slice::<u16>().unwrap()
                );
                assert_eq!(
                    fault.as_logical_slice::<u32>().unwrap(),
                    split_fault.as_logical_slice::<u32>().unwrap()
                );
            }
            Ok::<_, mlx_native::MlxError>(fault.as_logical_slice::<u32>().unwrap()[0])
        };
        if storage == DType::BF16 && m == 1 {
            let padded = upload_as(storage, vec![h + 1], &vec![0.; h + 1]);
            let unaligned = padded.slice_view(2, h).with_shape(vec![m, h]).unwrap();
            let wide = upload_as(DType::F32, vec![m, 7, n], &vec![0.; m * 7 * n]);
            assert!(run(&order, &unaligned, &a).is_err());
            assert!(run(&order, &x, &wide).is_err());
        }
        assert_eq!(run(&order, &x, &a).unwrap(), 0);
        for (i, row) in y
            .as_logical_slice::<f32>()
            .unwrap()
            .chunks_exact(h)
            .enumerate()
        {
            let v = source[i * h];
            let act = bf16::from_f32(v / (1. + (-v).exp()) * v).to_f32();
            assert_eq!(row[h - 1], act / 512.);
            for (col, &value) in row[..32].iter().enumerate() {
                let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][col % 8];
                let weight = if col & 8 == 0 { mag } else { -mag };
                assert_eq!(value, bf16::from_f32(act * weight).to_f32(), "col {col}");
            }
            let last = bf16::from_f32(-2. / (1. + (-1f32).exp())).to_f32();
            assert_eq!(row[h - 2], last * 0.25);
            assert!(row[32..h - 2].iter().all(|&x| x == 0.));
        }
        order[0] = e as u32;
        assert_eq!(run(&order, &x, &a).unwrap(), 1);
        assert!(y.as_logical_slice::<f32>().unwrap()[..h]
            .iter()
            .all(|&x| x == 0.));
        order[0] = 0;
        assert_eq!(run(&order, &x, &a).unwrap(), 1);
        if m > 1 && storage == DType::BF16 {
            // A bad final route must not poison the adjacent row sharing its weights.
            let before = y.as_logical_slice::<f32>().unwrap()[..(m - 1) * h].to_vec();
            order[m * 6 - 1] = u32::MAX;
            assert_eq!(run(&order, &x, &a).unwrap(), 1);
            let after = y.as_logical_slice::<f32>().unwrap();
            assert_eq!(&after[..(m - 1) * h], before);
            assert!(after[(m - 1) * h..].iter().all(|&x| x == 0.));
        }
    }
}

#[test]
fn unsorted_verification_preserves_quartet_cancellation_and_slot_order() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for (shape, m) in [
        (DeepSeek41Shape::SyntheticDspark, 5),
        (DeepSeek41Shape::SyntheticMain, 16),
    ] {
        let (e, h, n, k) = (
            shape.experts(),
            shape.hidden_dim(),
            shape.intermediate_dim(),
            shape.top_k(),
        );
        let mut gate = vec![0u8; e * h * n / 32 * 17];
        let mut up = gate.clone();
        let mut down = gate.clone();
        for expert in 0..e {
            for col in [0, 4, 5, 8, 24] {
                let p = (expert * n + col) * (h / 32) * 17;
                // (2^26) + (-2^26 + 1) + 1 = 1, not 2.
                gate[p] = 127;
                for t in [0, 4, 5, 8] {
                    gate[p + 1 + t] = 0xa2;
                }
                up[p] = if matches!(col, 5 | 8 | 24) { 101 } else { 127 };
                up[p + 9] = 0xa2;
            }
            let p = ((expert + 1) * h - 1) * (n / 32) * 17;
            down[p] = 127 + expert as u8;
            // A separate channel reads only high nibble 13 (-3) at 24.
            let high = p - (n / 32) * 17;
            down[high] = 127;
            down[high + 9] = 0xd0;
            // The first tiny term rounds away in its quartet, not the second.
            for t in [0, 4, 5, 8] {
                down[p + 1 + t] = if t == 4 { 10 } else { 2 };
            }
        }
        let banks = [gate, up, down].map(|v| upload(&d, DType::U8, vec![v.len()], &v));
        let mut x = vec![0f32; m * h];
        // Odd rows use the opposite nibble and opposite input sign.
        for (i, row) in x.chunks_exact_mut(h).enumerate() {
            let start = (i % 2) * 16;
            let sign = if start == 0 { 1. } else { -1. };
            row[start] = sign * 2f32.powi(26);
            row[start + 4] = -row[start];
            row[start + 5] = sign;
            row[start + 8] = sign;
        }
        let x = upload(&d, DType::F32, vec![m, h], &x);
        let weights: Vec<_> = (0..m * k).map(|i| 2f32.powi(-((i % k) as i32))).collect();
        let scores = upload(&d, DType::F32, vec![m * k], &weights);
        let act = upload(&d, DType::F32, vec![m * k, n], &vec![f32::NAN; m * k * n]);
        let y = upload(&d, DType::F32, vec![m * k, h], &vec![f32::NAN; m * k * h]);
        let mut order: Vec<_> = (0..m * k).map(|i| ((i * 5 + 3) % e) as u32).collect();
        order[1] = e as u32;
        let ids = upload(&d, DType::U32, vec![m, k], &order);
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_served_experts(
            &mut enc,
            &mut reg,
            &d,
            &x,
            &ids,
            &scores,
            banks.each_ref(),
            &act,
            &y,
            shape,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        for (i, row) in y
            .as_logical_slice::<f32>()
            .unwrap()
            .chunks_exact(h)
            .enumerate()
        {
            if i == 1 {
                assert!(row.iter().all(|x| x.is_nan()));
                continue;
            }
            let tiny = bf16::from_f32(weights[i] * 2f32.powi(-26) / (1. + (-1f32).exp())).to_f32();
            assert_eq!(row[h - 1], tiny * 2f32.powi(order[i] as i32));
            assert_eq!(row[h - 2], -3. * tiny);
            assert!(row[..h - 2].iter().all(|x| *x == 0.));
        }
    }
}
