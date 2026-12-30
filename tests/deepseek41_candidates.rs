//! Exact candidate and masked-indexer decisions, including masked -inf ties.
#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41_candidates::*;
use mlx_native::ops::deepseek41_indexer::DeepSeek41IndexerParams;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

const K: usize = 512;
const STRIDE: usize = K + 11;
const COLUMN: usize = 7;
const CANARY: i32 = 0x12345678;

fn params(batch: u32, queries: u32, width: u32, start: u32, ratio: u32) -> DeepSeek41IndexerParams {
    DeepSeek41IndexerParams {
        batch,
        query_len: queries,
        kv_len: width,
        start_pos: start,
        ratio,
        heads: 32,
        head_dim: 128,
        top_k: K as u32,
        offset: 129,
    }
}

// The oracle uses a full stable sort, a dense boolean mask and a second full
// stable sort (including every -inf). No radix keys or sparse gap filling.
fn top(scores: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    ids.truncate(k);
    ids
}

struct Guarded {
    root: MlxBuffer,
    view: MlxBuffer,
}

impl Guarded {
    fn new(device: &MlxDevice, dtype: DType, shape: [usize; 3]) -> Self {
        let n = shape.iter().product::<usize>();
        let mut root = device
            .alloc_buffer((n + 8) * 4, DType::I32, vec![n + 8])
            .unwrap();
        root.as_mut_slice::<i32>().unwrap().fill(CANARY);
        let view = root
            .slice_view(12, n)
            .view_dtype(dtype)
            .unwrap()
            .with_shape(shape.to_vec())
            .unwrap();
        Self { root, view }
    }

    fn scores(device: &MlxDevice, shape: [usize; 3], values: &[f32]) -> Self {
        let mut buffer = Self::new(device, DType::F32, shape);
        let data = buffer.root.as_mut_slice::<i32>().unwrap();
        data[3..3 + values.len()].copy_from_slice(bytemuck::cast_slice(values));
        buffer
    }

    fn data(&self) -> &[i32] {
        let data = self.root.as_slice::<i32>().unwrap();
        assert_eq!(&data[..3], &[CANARY; 3]);
        assert_eq!(&data[data.len() - 5..], &[CANARY; 5]);
        &data[3..data.len() - 5]
    }
}

fn check(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    p: DeepSeek41IndexerParams,
    size: u32,
    keep: u32,
    source: &[f32],
    second: &[f32],
) {
    let layout = DeepSeek41CandidateLayout::new(&p, size, keep).unwrap();
    let (b, q, w) = (p.batch as usize, p.query_len as usize, p.kv_len as usize);
    let source_buf = Guarded::scores(device, [b, q, w], source);
    let second_buf = Guarded::scores(device, [b, q, w], second);
    let maxima = Guarded::new(device, DType::F32, layout.block_scores_shape());
    let mask = Guarded::new(device, DType::I32, layout.candidates_shape());
    let out = Guarded::new(device, DType::I32, [b, q, STRIDE]);
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_candidates(
        &mut enc,
        registry,
        device,
        &source_buf.view,
        &maxima.view,
        &mask.view,
        layout,
    )
    .unwrap();
    dispatch_deepseek41_masked_topk_into(
        &mut enc,
        registry,
        device,
        &second_buf.view,
        &mask.view,
        &out.view,
        STRIDE,
        COLUMN,
        layout,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    assert_eq!(source_buf.data(), bytemuck::cast_slice::<_, i32>(source));
    assert_eq!(second_buf.data(), bytemuck::cast_slice::<_, i32>(second));
    let size = size as usize;
    let blocks = w.div_ceil(size);
    let cap = blocks.min(keep as usize);
    for row in 0..b * q {
        let valid = (p.start_pos as usize + row % q + 1) / p.ratio as usize;
        let mut visible = source[row * w..(row + 1) * w].to_vec();
        visible[valid..].fill(f32::NEG_INFINITY);
        let mut scores: Vec<_> = visible
            .chunks(size)
            .map(|block| block.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        if valid > 0 {
            scores[(valid - 1) / size] = f32::INFINITY;
        }
        let actual: &[f32] = bytemuck::cast_slice(&maxima.data()[row * blocks..(row + 1) * blocks]);
        assert_eq!(actual, scores, "maxima row {row}");
        let mut active = vec![false; w];
        for id in top(&scores, cap) {
            if scores[id] > f32::NEG_INFINITY {
                active[id * size..w.min((id + 1) * size)].fill(true);
            }
        }
        let mut expected: Vec<_> = active
            .chunks(size)
            .enumerate()
            .filter_map(|(id, chunk)| chunk[0].then_some(id as i32))
            .collect();
        expected.resize(cap, -1);
        assert_eq!(&mask.data()[row * cap..(row + 1) * cap], expected, "mask row {row}");

        let mut masked = second[row * w..(row + 1) * w].to_vec();
        for (id, score) in masked.iter_mut().enumerate() {
            if !active[id] || id >= valid {
                *score = f32::NEG_INFINITY;
            }
        }
        let mut ids = top(&masked, K);
        ids.sort_unstable();
        let mut expected = [CANARY; STRIDE];
        expected[COLUMN..COLUMN + K].fill(-1);
        for (slot, id) in ids.into_iter().enumerate() {
            if id < valid {
                expected[COLUMN + slot] = id as i32 + p.offset;
            }
        }
        assert_eq!(&out.data()[row * STRIDE..(row + 1) * STRIDE], &expected, "top-k row {row}");
    }
}

#[test]
fn causal_batched_partial_blocks_and_masked_reentry_on_both_origins() {
    let device = MlxDevice::new().unwrap();
    for explicit in [false, true] {
        let mut registry = KernelRegistry::new();
        if explicit {
            register(&mut registry);
        }
        for (p, size, keep) in [
            (params(1, 8, 8, 0, 1), 2, 1),
            (params(2, 17, 13, 0, 2), 8, 2048),
            (params(2, 5, 523, 516, 1), 8, 3),
            (params(2, 3, 2051, 2048, 1), 8, 93),
            (params(1, 2, 16403, 16400, 1), 8, 2048),
        ] {
            let n = (p.batch * p.query_len * p.kv_len) as usize;
            let source: Vec<_> = (0..n)
                .map(|i| match i / 8 % 17 {
                    0 => f32::NEG_INFINITY,
                    1 => -0.0,
                    2 => 0.0,
                    3 => f32::from_bits(1),
                    _ => (i * 29 % 37) as f32 - 24.0,
                })
                .collect();
            let second: Vec<_> = (0..n)
                .map(|i| match i % 11 {
                    0 => f32::NEG_INFINITY,
                    1 => f32::from_bits(1),
                    2 => -0.0,
                    _ => (i * 71 % 149) as f32 - 70.0,
                })
                .collect();
            check(&device, &mut registry, p, size, keep, &source, &second);
        }
        assert_origin(&registry, explicit);
    }
}

fn assert_origin(registry: &KernelRegistry, explicit: bool) {
    let runtime = explicit
        || matches!(
            std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        );
    let expected = if runtime {
        KernelPipelineOrigin::RuntimeSource
    } else {
        KernelPipelineOrigin::PrecompiledMetallib
    };
    for name in DEEPSEEK41_CANDIDATE_KERNELS {
        assert_eq!(registry.pipeline_identity(name).unwrap().origin, expected);
    }
}

#[test]
fn million_positions_tied_cutoffs_and_pinned_negative_infinity() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    const N: usize = 1 << 20;
    let p = params(1, 1, N as u32, N as u32 - 1, 1);
    let mut source = vec![-1.0; N];
    // Winning blocks distributed across the entire row; thousands tie at
    // the boundary. The last block has no finite value to win on its own.
    for block in 0..N / 8 {
        if block % 61 == 3 {
            source[block * 8 + block % 8] = 0.0;
        } else if block % 251 == 0 {
            source[block * 8 + 7] = f32::from_bits(1);
        }
    }
    source[N - 8..].fill(f32::NEG_INFINITY);
    let mut second = vec![2.0; N];
    second[N - 1] = 4.0;
    check(&device, &mut registry, p, 8, 2048, &source, &second);
    // Only the pinned block remains. Masked reachable positions must fill
    // the rest of the result even when the row itself is much wider than K.
    source.fill(f32::NEG_INFINITY);
    check(&device, &mut registry, p, 8, 2048, &source, &second);
}

#[test]
fn long_decode_matches_separate_direct_and_candidate_selection() {
    use half::bf16;
    use mlx_native::ops::deepseek41_indexer::{
        deepseek41_indexer_topk_scratch_elements, dispatch_deepseek41_indexer_into_served,
        dispatch_deepseek41_long_publish, supports_deepseek41_long_publish,
    };
    let device = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for p in [
        params(1, 3, 131072, 131069, 1),
        params(1, 4, 1048577, 1048573, 1),
        params(1, 7, 524288, 524281, 1),
        params(1, 2, 524288, 524286, 2),
        params(2, 1, 524288, 524287, 1),
    ] {
        assert!(!supports_deepseek41_long_publish(&device, &p));
    }
    if !mlx_native::tuned_m5(&device.name()) {
        return;
    }
    for (rows, width, end) in [
        (1, 131073, 510),
        (2, 131073, 131073),
        (3, 262145, 262145),
        (4, 524289, 524288),
        (5, 1047809, 1047806),
        (6, 1048576, 1048576),
    ] {
        let p = params(1, rows as u32, width as u32, (end - rows) as u32, 1);
        assert!(supports_deepseek41_long_publish(&device, &p));
        let bf = |shape: Vec<usize>| {
            let mut b = device
                .alloc_buffer(shape.iter().product::<usize>() * 2, DType::BF16, shape)
                .unwrap();
            b.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
            b
        };
        let mut q = bf(vec![1, rows, 32, 128]);
        let mut kv = bf(vec![1, width, 128]);
        for row in q.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(32 * 128) {
            row[0] = bf16::from_f32(1.0);
        }
        // Ties across slabs. Partial and complete terminal octets have no
        // finite score; earlier slab ends must not get a spurious pin.
        for (i, key) in kv
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(128)
            .enumerate()
        {
            key[0] = if i + 16 >= end || i % 29 == 0 {
                bf16::INFINITY
            } else {
                bf16::from_f32((i % 23) as f32)
            };
        }
        let mut w = vec![1.0; rows * 32];
        if rows > 1 {
            w[0] = f32::NAN;
        }
        let weights = Guarded::scores(&device, [1, rows, 32], &w);
        let make = |kind, n| Guarded::new(&device, kind, [1, rows, n]);
        let scores = make(DType::F32, width);
        let expected = make(DType::I32, K);
        let reference = make(DType::I32, 2048);
        let maxima = make(DType::F32, width.div_ceil(8));
        let produced = make(DType::F32, width);
        let direct = make(DType::I32, K);
        let blocks = make(DType::I32, 2048);
        let bank_words = deepseek41_indexer_topk_scratch_elements(1, 1, width).unwrap();
        let workspace = make(DType::I32, bank_words);
        let mut enc = device.command_encoder().unwrap();
        let alias = workspace
            .view
            .slice_view(0, rows * 2048)
            .with_shape(vec![1, rows, 2048])
            .unwrap();
        let short = make(DType::I32, bank_words - 1);
        for (banks, mask) in [
            (&workspace.view, &alias),
            (&short.view, &blocks.view),
            (&workspace.view, &direct.view),
        ] {
            assert!(dispatch_deepseek41_long_publish(
                &mut enc,
                &mut reg,
                &device,
                &q,
                &kv,
                &weights.view,
                &scores.view,
                banks,
                &direct.view,
                mask,
                &p
            )
            .is_err());
        }
        dispatch_deepseek41_indexer_into_served(
            &mut enc,
            &mut reg,
            &device,
            &q,
            &kv,
            &weights.view,
            &scores.view,
            &workspace.view,
            &expected.view,
            K,
            0,
            &p,
        )
        .unwrap();
        enc.memory_barrier();
        let layout = DeepSeek41CandidateLayout::new(&p, 8, 2048).unwrap();
        dispatch_deepseek41_candidates(
            &mut enc,
            &mut reg,
            &device,
            &scores.view,
            &maxima.view,
            &reference.view,
            layout,
        )
        .unwrap();
        enc.start_capture();
        dispatch_deepseek41_long_publish(
            &mut enc,
            &mut reg,
            &device,
            &q,
            &kv,
            &weights.view,
            &produced.view,
            &workspace.view,
            &direct.view,
            &blocks.view,
            &p,
        )
        .unwrap();
        let mut nodes = enc.take_capture().unwrap();
        nodes.retain(|n| !matches!(n, mlx_native::CapturedNode::Barrier));
        mlx_native::ComputeGraph::from_nodes(nodes).encode_with_barriers(&mut enc);
        enc.commit_and_wait().unwrap();
        assert_eq!(produced.data(), scores.data(), "scores {width}");
        assert_eq!(direct.data(), expected.data(), "direct {width}");
        assert_eq!(blocks.data(), reference.data(), "octets {width}");
        workspace.data();
        let merge = match width {
            ..=262144 => "deepseek41_peak_merge_4",
            ..=524288 => "deepseek41_peak_merge_8",
            _ => "deepseek41_peak_merge_16",
        };
        let origin = reg
            .pipeline_identity("deepseek41_candidate_blocks_i32")
            .unwrap()
            .origin;
        for kernel in [
            "deepseek41_publish_chunk_32k",
            "deepseek41_peak_slab",
            merge,
        ] {
            assert_eq!(reg.pipeline_identity(kernel).unwrap().origin, origin);
        }
        if rows > 1 {
            assert_eq!(blocks.data()[0], ((end - rows) / 8) as i32);
            assert!(blocks.data()[1..2048].iter().all(|&x| x == -1));
        }
    }
}

#[test]
fn invalid_geometry_extents_alias_and_output_offsets_rejected_before_encoding() {
    let p = params(1, 1, 1024, 1023, 1);
    for bad in [
        params(0, 1, 1024, 0, 1),
        params(1, 0, 1024, 0, 1),
        params(1, 1, 0, 0, 1),
        params(1, 1, 1024, 0, 0),
        params(1, 1, 1024, 1024, 1),
        params(1, 1, 1024, u32::MAX, 2),
        params(u32::MAX, 2, 2, 0, 1),
        DeepSeek41IndexerParams { offset: -1, ..p },
        DeepSeek41IndexerParams { offset: i32::MAX, ..p },
    ] {
        assert!(DeepSeek41CandidateLayout::new(&bad, 8, 2048).is_err());
    }
    for (size, keep) in [(0, 1), (8, 0), (8, 2049), (3, 5)] {
        assert!(DeepSeek41CandidateLayout::new(&p, size, keep).is_err());
    }
    let layout = DeepSeek41CandidateLayout::new(&p, 8, 2048).unwrap();
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let scores = Guarded::new(&device, DType::F32, [1, 1, 1024]);
    let maxima = Guarded::new(&device, DType::F32, [1, 1, 128]);
    let mask = Guarded::new(&device, DType::I32, [1, 1, 128]);
    let out = Guarded::new(&device, DType::I32, [1, 1, K]);
    let alias = scores
        .view
        .slice_view(4, 128)
        .with_shape(vec![1, 1, 128])
        .unwrap();
    let short = device.alloc_buffer(508, DType::F32, vec![1, 1, 128]).unwrap();
    let misaligned = maxima
        .root
        .view_dtype(DType::F32)
        .unwrap()
        .slice_view(1, 128)
        .with_shape(vec![1, 1, 128])
        .unwrap();
    let wrong_type = maxima.view.view_dtype(DType::I32).unwrap()
        .with_shape(vec![1, 1, 128]).unwrap();
    let wrong_shape = maxima.view.with_shape(vec![128]).unwrap();
    for invalid in [&alias, &short, &misaligned, &wrong_type, &wrong_shape] {
        assert!(dispatch_deepseek41_candidates(
            &mut enc, &mut registry, &device, &scores.view, invalid, &mask.view, layout,
        )
        .is_err());
    }
    for (stride, column) in [(K, 1), (K, usize::MAX), (usize::MAX, 0)] {
        assert!(dispatch_deepseek41_masked_topk_into(
            &mut enc, &mut registry, &device, &scores.view, &mask.view, &out.view, stride,
            column, layout,
        )
        .is_err());
    }
    let alias = scores.view.slice_view(16, K).view_dtype(DType::I32).unwrap()
        .with_shape(vec![1, 1, K]).unwrap();
    assert!(dispatch_deepseek41_masked_topk_into(
        &mut enc, &mut registry, &device, &scores.view, &mask.view, &alias, K, 0, layout,
    )
    .is_err());
    assert!(mask.data().iter().all(|&x| x == CANARY));
    assert_eq!(registry.cached_count(), 0);
}

#[test]
fn malformed_compact_masks_invalidate_only_the_affected_rows() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let p = params(5, 1, 1024, 1023, 1);
    let layout = DeepSeek41CandidateLayout::new(&p, 8, 3).unwrap();
    let scores = Guarded::new(&device, DType::F32, [5, 1, 1024]);
    let mut mask = Guarded::new(&device, DType::I32, [5, 1, 3]);
    mask.view.as_mut_slice::<i32>().unwrap().copy_from_slice(&[
        2, 2, 127, 3, 1, 127, 1, -1, 127, 1, 128, -1, 0, 127, -1,
    ]);
    let out = Guarded::new(&device, DType::I32, [5, 1, K]);
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_masked_topk_into(
        &mut enc,
        &mut registry,
        &device,
        &scores.view,
        &mask.view,
        &out.view,
        K,
        0,
        layout,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let data = out.data();
    assert!(data[..4 * K].iter().all(|&x| x == -1));
    let expected: Vec<_> = (0..504).chain(1016..1024).map(|i| i + p.offset).collect();
    assert_eq!(&data[4 * K..], expected);
}

// Optional replay of an external, digest-bound trace. The source scores,
// expanded masks, position IDs and both indexer outputs are recorded directly.
// The two consumer score rows are independently derived from the recorded
// rounded projections and operands, not inferred from the expected outputs.
#[derive(serde::Deserialize)]
struct CandidateRow {
    source_bf16: Vec<u16>,
    mask: Vec<bool>,
    indices: Vec<i64>,
    consumers: [ConsumerRow; 2],
}

#[derive(serde::Deserialize)]
struct ConsumerRow {
    scores_bf16: Vec<u16>,
    topk: Vec<i32>,
}

fn widen(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect()
}

#[test]
#[ignore = "requires MLX_NATIVE_CANDIDATE_REPLAY pointing to the external JSON operands"]
fn recorded_candidate_masks_and_consumer_indices() {
    use sha2::{Digest, Sha256};

    let path = std::env::var_os("MLX_NATIVE_CANDIDATE_REPLAY").expect("candidate replay path");
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&bytes)),
        "c2f99257c54203ea7aa9e016f686d02c4bf721bdd0d9beb6427dae1698874e42"
    );
    let traces: std::collections::BTreeMap<String, [CandidateRow; 8]> =
        serde_json::from_slice(&bytes).unwrap();
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for variant in ["main", "vision", "dspark"] {
        let mut excluded = 0;
        for (pos, row) in traces[variant].iter().enumerate() {
            let width = pos + 1;
            let shape = [1, 1, width];
            let mut p = params(1, 1, width as u32, pos as u32, 1);
            // One prefill key at position zero, then the whole window cache.
            p.offset = if pos == 0 { 1 } else { 128 };
            let layout = DeepSeek41CandidateLayout::new(&p, 2, 1).unwrap();
            let scores = widen(&row.source_bf16);
            let source = Guarded::scores(&device, shape, &scores);
            let maxima = Guarded::new(&device, DType::F32, layout.block_scores_shape());
            let mask = Guarded::new(&device, DType::I32, layout.candidates_shape());
            let inputs = row
                .consumers
                .each_ref()
                .map(|c| Guarded::scores(&device, shape, &widen(&c.scores_bf16)));
            let outputs = [6, 7].map(|_| Guarded::new(&device, DType::I32, [1, 1, K]));
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_candidates(
                &mut enc,
                &mut registry,
                &device,
                &source.view,
                &maxima.view,
                &mask.view,
                layout,
            )
            .unwrap();
            for (input, output) in inputs.iter().zip(&outputs) {
                dispatch_deepseek41_masked_topk_into(
                    &mut enc,
                    &mut registry,
                    &device,
                    &input.view,
                    &mask.view,
                    &output.view,
                    K,
                    0,
                    layout,
                )
                .unwrap();
            }
            enc.commit_and_wait().unwrap();
            for (block, chunk) in scores.chunks(2).enumerate() {
                let expected = if block == pos / 2 {
                    f32::INFINITY
                } else {
                    chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                };
                assert_eq!(
                    maxima.data()[block] as u32,
                    expected.to_bits(),
                    "{variant} position {pos} block {block}"
                );
            }
            let mut active = vec![false; width];
            let mut positions = vec![-1_i64; width];
            for i in 0..width {
                if mask.data().contains(&((i / 2) as i32)) {
                    active[i] = true;
                    positions[i] = i as i64;
                } else {
                    excluded += 1;
                }
            }
            assert_eq!(active, row.mask, "{variant} position {pos}");
            assert_eq!(positions, row.indices, "{variant} position {pos}");
            for (i, consumer) in row.consumers.iter().enumerate() {
                let result = outputs[i].data();
                assert_eq!(
                    &result[..width],
                    consumer.topk,
                    "{variant} position {pos} layer {}",
                    i + 6
                );
                assert!(result[width..].iter().all(|&id| id == -1));
            }
        }
        assert_eq!(excluded, 24, "{variant}");
        println!("{variant}: 8 masks and index rows, 24 excluded positions, 16 consumer rows");
    }
    assert_origin(&registry, false);
}
