//! The weighted corner below must survive the down projection. In FP16
//! staging it becomes zero even before the expert-specific scale is read.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::dispatch_deepseek41_served_experts;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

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
