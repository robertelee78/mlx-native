use half::{bf16, f16};
use mlx_native::ops::embedding_dense::embedding_gather_bf16_hc4;
use mlx_native::{embedding_gather_dense, DType, EmbeddingDenseParams, KernelRegistry, MlxDevice};

fn run_dense(dtype: DType) {
    const VOCAB: usize = 4;
    const HIDDEN: usize = 7;
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    mlx_native::ops::embedding_dense::register(&mut registry);
    let values: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|index| index as f32 * 0.25 - 2.0)
        .collect();
    let bytes: Vec<u8> = match dtype {
        DType::BF16 => values
            .iter()
            .flat_map(|value| bf16::from_f32(*value).to_le_bytes())
            .collect(),
        DType::F16 => values
            .iter()
            .flat_map(|value| f16::from_f32(*value).to_le_bytes())
            .collect(),
        DType::F32 => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        other => panic!("unsupported fixture dtype {other:?}"),
    };
    let mut weight = device
        .alloc_buffer(bytes.len(), dtype, vec![VOCAB, HIDDEN])
        .unwrap();
    weight.as_mut_slice::<u8>().unwrap().copy_from_slice(&bytes);
    let ids_values = [3_u32, 1, 0];
    let mut ids = device
        .alloc_buffer(ids_values.len() * 4, DType::U32, vec![ids_values.len()])
        .unwrap();
    ids.as_mut_slice::<u32>()
        .unwrap()
        .copy_from_slice(&ids_values);
    let output = device
        .alloc_buffer(
            ids_values.len() * HIDDEN * 4,
            DType::F32,
            vec![ids_values.len(), HIDDEN],
        )
        .unwrap();
    let mut encoder = device.command_encoder().unwrap();
    embedding_gather_dense(
        &mut encoder,
        &mut registry,
        &device,
        &weight,
        &ids,
        &output,
        &EmbeddingDenseParams {
            vocab_size: VOCAB,
            embed_dim: HIDDEN,
            n_tokens: ids_values.len(),
        },
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();

    let actual = output.as_slice::<f32>().unwrap();
    for (row, token) in ids_values.into_iter().enumerate() {
        for column in 0..HIDDEN {
            let source = values[token as usize * HIDDEN + column];
            let expected = match dtype {
                DType::BF16 => bf16::from_f32(source).to_f32(),
                DType::F16 => f16::from_f32(source).to_f32(),
                DType::F32 => source,
                _ => unreachable!(),
            };
            assert_eq!(actual[row * HIDDEN + column], expected);
        }
    }
}

#[test]
fn dense_embedding_preserves_bf16_rows() {
    run_dense(DType::BF16);
}

#[test]
fn dense_embedding_preserves_f16_rows() {
    run_dense(DType::F16);
}

#[test]
fn dense_embedding_preserves_f32_rows() {
    run_dense(DType::F32);
}

#[test]
fn dense_embedding_rejects_out_of_range_token_before_encoding() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let weight = device.alloc_buffer(8, DType::BF16, vec![2, 2]).unwrap();
    let mut ids = device.alloc_buffer(4, DType::U32, vec![1]).unwrap();
    ids.as_mut_slice::<u32>().unwrap()[0] = 2;
    let output = device.alloc_buffer(8, DType::F32, vec![1, 2]).unwrap();
    let mut encoder = device.command_encoder().unwrap();
    let error = embedding_gather_dense(
        &mut encoder,
        &mut registry,
        &device,
        &weight,
        &ids,
        &output,
        &EmbeddingDenseParams {
            vocab_size: 2,
            embed_dim: 2,
            n_tokens: 1,
        },
    )
    .expect_err("out-of-range token must fail closed");
    assert!(error.to_string().contains("exceeds vocabulary"));
}

#[test]
fn hc4_matches_materialized_metal_cast_for_every_bf16_pattern() {
    use mlx_native::ops::elementwise::{cast, CastDirection};
    const D: usize = 256;
    const N: usize = D * D;
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut table = device
        .alloc_buffer(2 * (N + 4), DType::BF16, vec![N + 4])
        .unwrap();
    for (i, x) in table.as_mut_slice::<u16>().unwrap()[4..]
        .iter_mut()
        .enumerate()
    {
        *x = i as u16;
    }
    let weight = table.slice_view(8, N);
    let mut tokens = device
        .alloc_buffer(4 * (D + 1), DType::U32, vec![D + 1])
        .unwrap();
    let values = tokens.as_mut_slice::<u32>().unwrap();
    values[0] = u32::MAX;
    for (i, id) in values[1..].iter_mut().enumerate() {
        *id = (D - 1 - i) as u32;
    }
    let ids = tokens.slice_view(4, D);
    let mut dest = device
        .alloc_buffer(2 * (4 * N + 8), DType::BF16, vec![4 * N + 8])
        .unwrap();
    dest.as_mut_slice::<u16>().unwrap().fill(0xa55a);
    let output = dest.slice_view(8, 4 * N);
    let gathered = device.alloc_buffer(4 * N, DType::F32, vec![D, D]).unwrap();
    let reference = device.alloc_buffer(2 * N, DType::BF16, vec![D, D]).unwrap();
    let params = EmbeddingDenseParams {
        vocab_size: D,
        embed_dim: D,
        n_tokens: D,
    };
    let mut encoder = device.command_encoder().unwrap();
    embedding_gather_dense(
        &mut encoder,
        &mut registry,
        &device,
        &weight,
        &ids,
        &gathered,
        &params,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    let mut encoder = device.command_encoder().unwrap();
    cast(
        &mut encoder,
        &mut registry,
        device.metal_device(),
        &gathered,
        &reference,
        N,
        CastDirection::F32ToBF16,
    )
    .unwrap();
    embedding_gather_bf16_hc4(
        &mut encoder,
        &mut registry,
        &device,
        &weight,
        &ids,
        &output,
        &params,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    let expected = reference.as_slice::<u16>().unwrap();
    let actual = dest.as_slice::<u16>().unwrap();
    assert_eq!(actual[..4], [0xa55a; 4]);
    assert_eq!(actual[4 + 4 * N..], [0xa55a; 4]);
    for (index, row) in actual[4..4 + 4 * N].chunks_exact(D).enumerate() {
        let start = (index / 4) * D;
        assert_eq!(row, &expected[start..start + D], "stream row {index}");
    }
}

#[test]
fn hc4_rejects_bad_ids_short_views_and_aliases_before_writing() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let w = device.alloc_buffer(48, DType::BF16, vec![8, 3]).unwrap();
    let mut ids = device.alloc_buffer(8, DType::U32, vec![2]).unwrap();
    let mut out = device.alloc_buffer(48, DType::BF16, vec![2, 4, 3]).unwrap();
    out.as_mut_slice::<u16>().unwrap().fill(0xffff);
    let p = EmbeddingDenseParams {
        vocab_size: 8,
        embed_dim: 3,
        n_tokens: 2,
    };
    let mut reject = |input: &mlx_native::MlxBuffer, dst: &mlx_native::MlxBuffer| {
        embedding_gather_bf16_hc4(&mut encoder, &mut registry, &device, &w, input, dst, &p)
            .unwrap_err()
            .to_string()
    };
    for bad in [8, u32::MAX] {
        ids.as_mut_slice::<u32>().unwrap()[1] = bad;
        assert!(reject(&ids, &out).contains("token_ids[1]"));
    }
    ids.as_mut_slice::<u32>().unwrap()[1] = 1;
    assert!(reject(&ids, &out.slice_view(0, 23)).contains("output buffer"));
    assert!(reject(&ids, &w).contains("independent"));
    assert!(reject(&ids.slice_view(0, 1), &out).contains("token_ids buffer"));
    encoder.commit_and_wait().unwrap();
    assert_eq!(out.as_slice::<u16>().unwrap(), &[0xffff; 24]);
}
#[test]
fn queued_ids_use_the_gpu_value_and_mask_invalid_rows() {
    use mlx_native::ops::embedding_dense::embedding_gather_dense_gpu_ids;
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut weight = device.alloc_buffer(8, DType::BF16, vec![2, 2]).unwrap();
    weight.as_mut_slice::<bf16>().unwrap().copy_from_slice(
        &[bf16::ONE, bf16::ZERO, bf16::ZERO, bf16::ONE],
    );
    let mut source = device.alloc_buffer(12, DType::I32, vec![3]).unwrap();
    source.as_mut_slice::<i32>().unwrap().copy_from_slice(&[1, -1, 2]);
    let mut ids = device.alloc_buffer(12, DType::I32, vec![3]).unwrap();
    ids.as_mut_slice::<i32>().unwrap().fill(-1);
    let output = device.alloc_buffer(24, DType::F32, vec![3, 2]).unwrap();
    let mut encoder = device.command_encoder().unwrap();
    encoder.blit_copy_bytes(&source, 0, &ids, 0, 12).unwrap();
    embedding_gather_dense_gpu_ids(
        &mut encoder, &mut registry, &device, &weight, &ids, &output,
        &EmbeddingDenseParams { vocab_size: 2, embed_dim: 2, n_tokens: 3 },
    ).unwrap();
    encoder.commit_and_wait().unwrap();
    assert_eq!(output.as_slice::<f32>().unwrap(), &[0., 1., 0., 0., 0., 0.]);
}
