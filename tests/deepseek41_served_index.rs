//! Served indexer: BF16 tensor inputs, F32 scores and causal position order.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_indexer::{
    deepseek41_indexer_topk_scratch_elements, dispatch_deepseek41_indexer_into_served,
    dispatch_deepseek41_indexer_into_served_beside,
    dispatch_deepseek41_served_index_radix, dispatch_deepseek41_served_index_register,
    dispatch_deepseek41_served_index_scores, DeepSeek41IndexerParams, ServedIndexQuery,
};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const HEADS: usize = 32;
const DIM: usize = 128;
const K: usize = 512;
const STRIDE: usize = K + 9;
const COLUMN: usize = 3;
const OFFSET: i32 = 81;

struct Case {
    batch: usize,
    rows: usize,
    keys: usize,
    start: usize,
    ratio: usize,
    q: Vec<bf16>,
    kv: Vec<bf16>,
    weights: Vec<f32>,
}

impl Case {
    fn new(batch: usize, rows: usize, keys: usize, start: usize, ratio: usize) -> Self {
        Self {
            batch,
            rows,
            keys,
            start,
            ratio,
            q: vec![bf16::ZERO; batch * rows * HEADS * DIM],
            kv: vec![bf16::ZERO; batch * keys * DIM],
            weights: vec![0.; batch * rows * HEADS],
        }
    }

    fn check(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        score: impl Fn(usize, usize) -> f32,
    ) {
        self.check_path(device, registry, false, score);
    }

    fn check_path(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        replay: bool,
        score: impl Fn(usize, usize) -> f32,
    ) {
        let (b, r, n) = (self.batch, self.rows, self.keys);
        let alloc = |dtype: DType, shape: Vec<usize>| -> MlxBuffer {
            let size = shape.iter().product::<usize>() * dtype.size_of();
            device.alloc_buffer(size, dtype, shape).unwrap()
        };
        let mut q = alloc(DType::BF16, vec![b, r, HEADS, DIM]);
        let mut kv = alloc(DType::BF16, vec![b, n, DIM]);
        let mut weights = alloc(DType::F32, vec![b, r, HEADS]);
        q.as_mut_slice::<bf16>().unwrap().copy_from_slice(&self.q);
        kv.as_mut_slice::<bf16>().unwrap().copy_from_slice(&self.kv);
        weights
            .as_mut_slice::<f32>()
            .unwrap()
            .copy_from_slice(&self.weights);
        let mut scores = alloc(DType::F32, vec![b, r, n]);
        scores.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut output = alloc(DType::I32, vec![b, r, STRIDE]);
        output.as_mut_slice::<i32>().unwrap().fill(-99);
        let params = DeepSeek41IndexerParams {
            batch: b as u32,
            query_len: r as u32,
            kv_len: n as u32,
            start_pos: self.start as u32,
            ratio: self.ratio as u32,
            heads: HEADS as u32,
            head_dim: DIM as u32,
            top_k: K as u32,
            offset: OFFSET,
        };
        let mut enc = device.command_encoder().unwrap();
        if replay {
            enc.start_capture();
        }
        if r > 256 {
            dispatch_deepseek41_served_index_radix(
                &mut enc, registry, device, &q, &kv, &weights, &scores, &output, STRIDE, COLUMN,
                &params,
            )
            .unwrap();
        } else {
            if r < 128 {
                let error = dispatch_deepseek41_served_index_radix(
                    &mut enc, registry, device, &q, &kv, &weights, &scores, &output, STRIDE, COLUMN,
                    &params,
                )
                .unwrap_err();
                assert!(error.to_string().contains("at least 128 queries"));
            }
            let size = deepseek41_indexer_topk_scratch_elements(b, r, n).unwrap();
            let workspace = alloc(DType::I32, vec![b, r, size / (b * r)]);
            dispatch_deepseek41_indexer_into_served(
                &mut enc, registry, device, &q, &kv, &weights, &scores, &workspace, &output, STRIDE,
                COLUMN, &params,
            )
            .unwrap();
        }
        if replay {
            // Both score -> chunk IDs and chunk IDs -> final output must
            // survive graph scheduling when explicit barriers are stripped.
            let mut nodes = enc.take_capture().unwrap();
            let count = nodes.len();
            nodes.retain(|n| !matches!(n, mlx_native::CapturedNode::Barrier));
            assert_eq!(count - nodes.len(), 2);
            let graph = mlx_native::ComputeGraph::from_nodes(nodes);
            assert_eq!(graph.encode_with_barriers(&mut enc), 2);
        }
        let mut alone = alloc(DType::F32, vec![b, r, n]);
        alone.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let single = dispatch_deepseek41_served_index_scores(
            &mut enc, registry, device, &q, &kv, &weights, &alone, &params,
        );
        assert_eq!(single.is_ok(), r <= 6);
        let mut again = alloc(DType::F32, vec![b, r, n]);
        again.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut second = alloc(DType::I32, vec![b, r, STRIDE]);
        second.as_mut_slice::<i32>().unwrap().fill(-99);
        let register = dispatch_deepseek41_served_index_register(
            &mut enc, registry, device, &q, &kv, &weights, &again, &second, STRIDE, COLUMN,
            &params,
        );
        assert_eq!(register.is_ok(), r <= 6 && n <= 131_072);
        enc.commit_and_wait().unwrap();
        if register.is_ok() {
            assert!(again.as_slice::<u32>().unwrap() == scores.as_slice::<u32>().unwrap());
            assert!(second.as_slice::<i32>().unwrap() == output.as_slice::<i32>().unwrap());
        }
        if single.is_ok() {
            assert!(alone.as_slice::<u32>().unwrap() == scores.as_slice::<u32>().unwrap());
        }

        let scores = scores.as_slice::<f32>().unwrap();
        let output = output.as_slice::<i32>().unwrap();
        let mut ranked = Vec::new();
        for row in 0..b * r {
            let visible = (self.start + row % r + 1) / self.ratio;
            ranked.clear();
            for key in 0..n {
                let expected = if key < visible {
                    score(row, key)
                } else {
                    f32::NEG_INFINITY
                };
                assert_eq!(
                    scores[row * n + key],
                    expected,
                    "rows={r} row={row} key={key}"
                );
                if expected.is_finite() {
                    ranked.push((key, expected));
                }
            }
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            ranked.truncate(K);
            ranked.sort_unstable_by_key(|&(key, _)| key);
            let mut expected = [-99; STRIDE];
            expected[COLUMN..COLUMN + K].fill(-1);
            for (slot, &(key, _)) in ranked.iter().enumerate() {
                expected[COLUMN + slot] = OFFSET + key as i32;
            }
            assert_eq!(
                &output[row * STRIDE..(row + 1) * STRIDE],
                &expected,
                "rows={r} row={row}"
            );
        }
    }
}

#[test]
fn scores_alone_end_with_a_barrier_and_refuse_overlap() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let alloc = |dtype: DType, shape: Vec<usize>| {
        let size = shape.iter().product::<usize>() * dtype.size_of();
        device.alloc_buffer(size, dtype, shape).unwrap()
    };
    let n = 5000;
    let q = alloc(DType::BF16, vec![1, 1, HEADS, DIM]);
    let kv = alloc(DType::BF16, vec![1, n, DIM]);
    let both = alloc(DType::F32, vec![n + HEADS]);
    let view = |at: usize, shape: Vec<usize>| {
        let len = shape.iter().product();
        both.slice_view(at as u64 * 4, len).with_shape(shape).unwrap()
    };
    let scores = view(0, vec![1, 1, n]);
    let params = DeepSeek41IndexerParams {
        batch: 1,
        query_len: 1,
        kv_len: n as u32,
        start_pos: n as u32 - 1,
        ratio: 1,
        heads: HEADS as u32,
        head_dim: DIM as u32,
        top_k: K as u32,
        offset: 0,
    };
    let mut enc = device.command_encoder().unwrap();
    enc.start_capture();
    for (at, fits) in [(n - 1, false), (n, true)] {
        let weights = view(at, vec![1, 1, HEADS]);
        let done = dispatch_deepseek41_served_index_scores(
            &mut enc, &mut registry, &device, &q, &kv, &weights, &scores, &params,
        );
        assert_eq!(done.is_ok(), fits, "weights at {at}");
    }
    let nodes = enc.take_capture().unwrap();
    use mlx_native::CapturedNode::{Barrier, Dispatch};
    let [Dispatch { reads, writes, .. }, Barrier] = &nodes[..] else {
        panic!("not one launch and its barrier");
    };
    let range = |b: &MlxBuffer| {
        let start = b.contents_ptr() as usize + b.byte_offset() as usize;
        (start, start + b.data_byte_len())
    };
    let weights = view(n, vec![1, 1, HEADS]);
    assert_eq!(reads[..], [range(&q), range(&kv), range(&weights)]);
    assert_eq!(writes[..], [range(&scores)]);
}

#[test]
fn joint_publication_matches_both_rankings_at_ragged_octets_and_capacity() {
    use mlx_native::ops::deepseek41_candidates::{
        dispatch_deepseek41_candidates, DeepSeek41CandidateLayout,
    };
    use mlx_native::ops::deepseek41_indexer::{
        dispatch_deepseek41_joint_publish, supports_deepseek41_joint_publish,
    };
    let device = MlxDevice::new().unwrap();
    if !mlx_native::tuned_m5(&device.name()) {
        return;
    }
    let mut reg = KernelRegistry::new();
    let alloc = |dtype: DType, shape: Vec<usize>| {
        device
            .alloc_buffer(
                shape.iter().product::<usize>() * dtype.size_of(),
                dtype,
                shape,
            )
            .unwrap()
    };
    let mut q = alloc(DType::BF16, vec![1, 1, HEADS, DIM]);
    let mut w = alloc(DType::F32, vec![1, 1, HEADS]);
    q.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
    q.as_mut_slice::<bf16>().unwrap()[0] = bf16::from_f32(1.);
    w.as_mut_slice::<f32>().unwrap().fill(0.);
    w.as_mut_slice::<f32>().unwrap()[0] = 1.;
    for (n, visible) in [
        (40_961, 511),
        (65_999, 65_997),
        (66_000, 66_000),
        (73_728, 73_728),
    ] {
        let p = DeepSeek41IndexerParams {
            batch: 1,
            query_len: 1,
            kv_len: n as u32,
            start_pos: visible - 1,
            ratio: 1,
            heads: HEADS as u32,
            head_dim: DIM as u32,
            top_k: K as u32,
            offset: OFFSET,
        };
        assert!(supports_deepseek41_joint_publish(&device, &p));
        for width in [40_960, 73_729] {
            let outside = DeepSeek41IndexerParams {
                kv_len: width,
                start_pos: width - 1,
                ..p
            };
            assert!(!supports_deepseek41_joint_publish(&device, &outside));
        }
        let mut kv = alloc(DType::BF16, vec![1, n, DIM]);
        let values = kv.as_mut_slice::<bf16>().unwrap();
        values.fill(bf16::ZERO);
        for i in 0..n {
            // Ties straddle the cutoff. The final visible block must be pinned
            // even though it contains no finite direct winner.
            let invalid = i / 8 == (visible as usize - 1) / 8 || (n != 66_000 && i % 29 == 0);
            values[i * DIM] = if invalid {
                bf16::INFINITY
            } else if i % 23 == 0 {
                bf16::NAN
            } else if i % 19 == 0 {
                bf16::NEG_INFINITY
            } else if i % 17 == 0 {
                bf16::from_f32(-0.0)
            } else {
                bf16::from_f32((i % 13) as f32)
            };
        }
        let buf = |kind, count| alloc(kind, vec![1, 1, count]);
        let scores = buf(DType::F32, n);
        let banks = buf(
            DType::I32,
            deepseek41_indexer_topk_scratch_elements(1, 1, n).unwrap(),
        );
        let expected = buf(DType::I32, K);
        let maxima = buf(DType::F32, n.div_ceil(8));
        let reference = buf(DType::I32, 2048);
        let mut produced = buf(DType::F32, n);
        let mut actual = buf(DType::I32, K);
        let mut blocks = buf(DType::I32, 2048);
        produced.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        actual.as_mut_slice::<i32>().unwrap().fill(-99);
        blocks.as_mut_slice::<i32>().unwrap().fill(-98);
        let mut enc = device.command_encoder().unwrap();
        let aliased = blocks.slice_view(0, K).with_shape(vec![1, 1, K]).unwrap();
        assert!(dispatch_deepseek41_joint_publish(
            &mut enc, &mut reg, &device, &q, &kv, &w, &scores, &aliased, &blocks, &p
        )
        .is_err());
        dispatch_deepseek41_indexer_into_served(
            &mut enc, &mut reg, &device, &q, &kv, &w, &scores, &banks, &expected, K, 0, &p,
        )
        .unwrap();
        enc.memory_barrier();
        let layout = DeepSeek41CandidateLayout::new(&p, 8, 2048).unwrap();
        dispatch_deepseek41_candidates(
            &mut enc, &mut reg, &device, &scores, &maxima, &reference, layout,
        )
        .unwrap();
        enc.start_capture();
        dispatch_deepseek41_joint_publish(
            &mut enc, &mut reg, &device, &q, &kv, &w, &produced, &actual, &blocks, &p,
        )
        .unwrap();
        let graph = mlx_native::ComputeGraph::from_nodes(enc.take_capture().unwrap());
        graph.encode_sequential(&mut enc);
        enc.commit_and_wait().unwrap();
        assert_eq!(produced.as_slice::<f32>().unwrap(), scores.as_slice::<f32>().unwrap());
        let ids = actual.as_slice::<i32>().unwrap();
        let mask = blocks.as_slice::<i32>().unwrap();
        assert_eq!(ids, expected.as_slice::<i32>().unwrap(), "direct n={n}");
        assert_eq!(mask, reference.as_slice::<i32>().unwrap(), "blocks n={n}");
        let last = ((visible - 1) / 8) as i32;
        assert!(mask.contains(&last));
        assert!(!ids.iter().any(|&id| id >= OFFSET + 8 * last));
    }
}

#[test]
fn dense_batched_scores_at_decode_and_prefill_edges() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    // Include a completely empty causal row, fully future tiles, and tails
    // on both axes. Small dyadic products make the serial oracle exact.
    for (rows, start, ratio) in [(6, 0, 2), (7, 57, 1), (35, 49, 2)] {
        let mut c = Case::new(2, rows, 99, start, ratio);
        for (i, x) in c.q.iter_mut().enumerate() {
            *x = bf16::from_f32(((i * 5 % 13) as f32 - 6.) / 16.);
        }
        for (i, x) in c.kv.iter_mut().enumerate() {
            *x = bf16::from_f32(((i * 11 % 17) as f32 - 8.) / 32.);
        }
        for (i, x) in c.weights.iter_mut().enumerate() {
            *x = ((i * 3 % 11) as f32 - 4.) / 64.;
        }
        c.check(&device, &mut registry, |row, key| {
            let k = (row / rows * c.keys + key) * DIM;
            let mut sum = 0.;
            for head in row * HEADS..(row + 1) * HEADS {
                let mut dot = 0.0_f32;
                for d in 0..DIM {
                    dot += c.q[head * DIM + d].to_f32() * c.kv[k + d].to_f32();
                }
                sum += c.weights[head] * dot.max(0.);
            }
            sum
        });
    }
}

#[test]
fn f32_cutoff_survives_causal_mask_and_cross_block_selection() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    // The one-row case forces another pass over the decode key stream.
    for (rows, keys, start) in [
        (1, 16411, 32771),
        (6, 1031, 2044),
        (17, 1031, 2044),
        (127, 1031, 1935),
        (128, 1031, 1934),
        (256, 8193, 16130),
        (463, 1031, 1599),
        (512, 1031, 1550),
    ] {
        let mut c = Case::new(1, rows, keys, start, 2);
        let residual = 1. / 1024.;
        for row in 0..rows {
            let q = &mut c.q[row * HEADS * DIM..];
            q[0] = bf16::ONE;
            q[1] = bf16::ONE;
            q[DIM + 2] = bf16::ONE;
            q[2 * DIM + 3] = bf16::from_f32(131072.);
            q[3 * DIM + 4] = bf16::from_f32(1. / 131072.);
            q[4 * DIM + 5] = bf16::ONE;
            q[8 * DIM + 5] = bf16::ONE;
            q[20 * DIM + 5] = bf16::ONE;
            let w = &mut c.weights[row * HEADS..];
            w[..4].copy_from_slice(&[1., 1. + residual, 1., 0.5]);
            w[4] = 67108864.;
            w[8] = -67108864.;
            w[20] = 1.;
        }
        for key in 0..K - 1 {
            c.kv[key * DIM] = bf16::from_f32(2.);
        }
        c.kv[(K - 1) * DIM] = bf16::ONE;
        // BF16-rounded scores would tie 511. The F32 dot wins, then ties
        // an F32-only weight in the next block (lower key wins that tie).
        c.kv[1024 * DIM] = bf16::ONE;
        c.kv[1024 * DIM + 1] = bf16::from_f32(residual);
        c.kv[1025 * DIM + 2] = bf16::ONE;
        c.kv[512 * DIM + 3] = bf16::from_f32(1. / 262144.);
        c.kv[513 * DIM + 4] = bf16::from_f32(131072.);
        c.kv[514 * DIM + 5] = bf16::ONE;
        c.kv[515 * DIM] = bf16::NAN;
        if keys > 16385 {
            c.kv[16385 * DIM] = bf16::from_f32(1.5);
        }
        c.check(&device, &mut registry, |_, key| match key {
            0..=510 => 2.,
            511 => 1.,
            512 | 513 => 0.5,
            // Decode adds head 20 into head 4 before the cancellation;
            // prefill adds it after the cancellation with head 8.
            514 if rows > 6 => 1.,
            515 => f32::NEG_INFINITY,
            1024 | 1025 => 1. + residual,
            16385 => 1.5,
            _ => 0.,
        });
    }
}

#[test]
fn short_register_rows_keep_causal_ties_across_octets_and_simd_groups() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    for (batch, rows, keys, start, ratio) in [
        (2, 6, 16384, 0, 2),       // empty row, padding and batch stride
        (1, 1, 33000, 65999, 2),
        (1, 2, 40960, 40958, 1),
        (1, 6, 40961, 81916, 2),
        (1, 6, 69632, 69626, 1),
        (1, 2, 131072, 131070, 1),
        (1, 1, 131073, 131072, 1), // larger than a register row
        (2, 6, 131073, 0, 2),      // empty first row and batched padding
        (2, 3, 131079, 262155, 2), // partially visible tail, tied cutoff
        (1, 2, 262145, 262143, 1), // ninth chunk
        (1, 4, 524289, 1048574, 2), // seventeenth chunk
        (1, 5, 1048576, 1048571, 1), // all 32 chunks
        (1, 1, 1048577, 1048576, 1), // beyond the last merge specialization
        (1, 7, 131073, 131066, 1), // prefill, not long decode
    ] {
        let mut c = Case::new(batch, rows, keys, start, ratio);
        for row in 0..batch * rows {
            c.q[row * HEADS * DIM] = bf16::ONE;
            c.weights[row * HEADS] = 1.;
        }
        // A score tie on the last position of each block, superseded by
        // several adjacent keys in the last, sometimes partial, block.
        let score = |b: usize, key: usize| {
            if key + 5 >= keys {
                3.
            } else if key % 8 == 7 {
                2.
            } else if key % 3 == b {
                1.
            } else {
                0.
            }
        };
        for b in 0..batch {
            for key in 0..keys {
                c.kv[(b * keys + key) * DIM] = bf16::from_f32(score(b, key));
            }
        }
        c.check(&device, &mut registry, |row, key| score(row / rows, key));
    }
}

#[test]
fn dense_radix_boundaries_keep_sparse_winners_and_first_cutoff_ties() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let rows = 512;
    for (keys, back, stripes) in [
        (131_071, 512, false),
        (131_072, 512, true),
        (131_072, 1023, false),
        (131_072, 1024, true),
        (131_072, 1536, true),
        (131_072, 2048, true),
        (131_072, 2049, false),
        (524_288, 512, true),
        (524_289, 512, false),
    ] {
        let mut registry = KernelRegistry::new();
        let mut c = Case::new(1, rows, keys, 2 * keys - back, 2);
        for row in 0..rows {
            c.q[row * HEADS * DIM] = bf16::ONE;
            c.weights[row * HEADS] = 1.;
        }
        // Underfill at the lower boundary; ties spanning all eight stripes
        // at the upper one. Final winners become visible row by row.
        let last = (c.start + rows) / 2;
        let score = |key: usize| {
            if key + 3 >= last {
                3.
            } else if key % 1536 == 0 {
                2.
            } else if key % 512 == 0 {
                1.
            } else {
                f32::NEG_INFINITY
            }
        };
        for key in 0..keys {
            c.kv[key * DIM] = bf16::from_f32(score(key));
        }
        c.check(&device, &mut registry, |_, key| score(key));
        let kernel = if stripes {
            "deepseek41_served_stripes_i32"
        } else {
            "deepseek41_served_index_topk_i32"
        };
        let origin = registry.pipeline_identity(kernel).unwrap().origin;
        let runtime = matches!(
            std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        );
        let expected = if runtime {
            mlx_native::KernelPipelineOrigin::RuntimeSource
        } else {
            mlx_native::KernelPipelineOrigin::PrecompiledMetallib
        };
        assert_eq!(origin, expected);
    }
}

#[test]
fn long_decode_replays_sparse_winners_across_chunks_with_strided_padding() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let keys = 131_079;
    let rows = 6;
    let mut c = Case::new(2, rows, keys, 2 * keys - rows, 2);
    for row in 0..2 * rows {
        c.q[row * HEADS * DIM] = bf16::ONE;
        c.weights[row * HEADS] = 1.;
    }
    // Fewer than 512 finite entries, with holes in every chunk. The
    // high-scoring final keys become visible on different query rows.
    let score = |batch: usize, key: usize| {
        if key + 3 >= keys {
            2.
        } else if key % 1024 == batch {
            1.
        } else {
            f32::NEG_INFINITY
        }
    };
    for batch in 0..2 {
        for key in 0..keys {
            let v = score(batch, key);
            c.kv[(batch * keys + key) * DIM] = if v.is_finite() {
                bf16::from_f32(v)
            } else {
                bf16::INFINITY
            };
        }
    }
    c.check_path(&device, &mut registry, true, |row, key| score(row / rows, key));
}

#[test]
fn candidate_tiles_keep_exact_scores_original_positions_and_mask_failures() {
    use mlx_native::ops::deepseek41_candidates::{
        dispatch_deepseek41_masked_topk_into, DeepSeek41CandidateLayout,
    };
    use mlx_native::ops::deepseek41_indexer::dispatch_deepseek41_served_index_gather;

    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let alloc = |dtype: DType, shape: Vec<usize>| {
        let size = shape.iter().product::<usize>() * dtype.size_of();
        device.alloc_buffer(size, dtype, shape).unwrap()
    };
    for (rows, keys, start) in [
        (1, 16384),
        (1, 66047),
        (2, 66000),
        (3, 66000),
        (4, 66003),
        (5, 66004),
        (6, 32767),
        (7, 65537),
        (33, 65536),
        (256, 66000),
    ]
    .into_iter()
    .map(|(rows, keys)| (rows, keys, keys - rows))
    .chain([(3, 16384, 510), (1, 16384, 511)])
    {
        let p = DeepSeek41IndexerParams {
            batch: 1,
            query_len: rows as u32,
            kv_len: keys as u32,
            start_pos: start as u32,
            ratio: 1,
            heads: HEADS as u32,
            head_dim: DIM as u32,
            top_k: K as u32,
            offset: OFFSET,
        };
        let mut q = alloc(DType::BF16, vec![1, rows, HEADS, DIM]);
        let mut kv = alloc(DType::BF16, vec![1, keys, DIM]);
        for b in [&mut q, &mut kv] {
            for (i, v) in b.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
                *v = bf16::from_f32(((i * 17 % 113) as f32 - 53.) / 45.);
            }
        }
        kv.as_mut_slice::<bf16>().unwrap()[8 * DIM] = bf16::NAN;
        let mut weights = alloc(DType::F32, vec![1, rows, HEADS]);
        for (i, w) in weights
            .as_mut_slice::<f32>()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *w = (i % 5) as f32 / 13. - 0.1;
        }
        let mut blocks = alloc(DType::I32, vec![1, rows, 2048]);
        for (r, ids) in blocks
            .as_mut_slice::<i32>()
            .unwrap()
            .chunks_mut(2048)
            .enumerate()
        {
            let newest = (start + r) / 8;
            ids.fill(-1);
            let last = newest.min(2047);
            for (slot, id) in ids[..=last].iter_mut().enumerate() {
                *id = (slot * newest / last) as i32;
            }
            match r {
                // Even if every visible key fits, validate the final mask entry.
                0 if start + 1 == K => ids[2047] = 0,
                0 if rows == 2 => {
                    // Only the last partial octet is scored: fill earlier
                    // gaps in order without losing the high original IDs.
                    ids.fill(-1);
                    ids[0] = newest as i32;
                }
                3 if rows == 4 => ids[2047] = ids[2046],
                1 => ids[3..].fill(-1), // reachable gaps must fill the remaining -inf ties
                2 => ids.fill(-1),
                3 => ids[4] = ids[3],
                4 => ids[0] = i32::MAX,
                5 => ids[1] = -1,
                _ => (),
            }
        }
        let dense = alloc(DType::F32, vec![1, rows, keys]);
        let compact = alloc(DType::F32, vec![1, rows, 16384]);
        let width = deepseek41_indexer_topk_scratch_elements(1, rows, keys).unwrap() / rows;
        let banks = alloc(DType::I32, vec![1, rows, width]);
        let expected = alloc(DType::I32, vec![1, rows, K]);
        let actual = alloc(DType::I32, vec![1, rows, K]);
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_indexer_into_served(
            &mut enc,
            &mut registry,
            &device,
            &q,
            &kv,
            &weights,
            &dense,
            &banks,
            &expected,
            K,
            0,
            &p,
        )
        .unwrap();
        enc.memory_barrier();
        dispatch_deepseek41_masked_topk_into(
            &mut enc,
            &mut registry,
            &device,
            &dense,
            &blocks,
            &expected,
            K,
            0,
            DeepSeek41CandidateLayout::new(&p, 8, 2048).unwrap(),
        )
        .unwrap();
        dispatch_deepseek41_served_index_gather(
            &mut enc,
            &mut registry,
            &device,
            &q,
            &kv,
            &weights,
            &blocks,
            &compact,
            &actual,
            &p,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let actual = actual.as_slice::<i32>().unwrap();
        assert_eq!(actual, expected.as_slice::<i32>().unwrap());
        if start + 1 == K {
            assert!(actual.iter().all(|&id| id == -1));
        }
        if rows == 4 {
            assert!(actual[3 * K..].iter().all(|&id| id == -1));
        }
        if rows >= 6 {
            assert!(actual[3 * K..6 * K].iter().all(|&id| id == -1));
        }
        let dense = dense.as_slice::<f32>().unwrap();
        let mask = blocks.as_slice::<i32>().unwrap();
        for (i, &score) in compact.as_slice::<f32>().unwrap().iter().enumerate() {
            let row = i / 16384;
            let key = i64::from(mask[i / 8]) * 8 + (i % 8) as i64;
            let want = if (0..keys as i64).contains(&key) {
                dense[row * keys + key as usize]
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(score.to_bits(), want.to_bits(), "row={row} key={key}");
        }
    }
}

// The main query projection needs no score, so it may share the first
// selection pass: several passes below 16,384 keys, one group from there on.
#[test]
fn main_query_beside_the_selection_keeps_both_outputs() {
    use mlx_native::ops::deepseek41_served_linear::{query, DeepSeek41DecodeWeights};
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let alloc = |dtype: DType, shape: &[usize]| -> MlxBuffer {
        let size = shape.iter().product::<usize>() * dtype.size_of();
        device.alloc_buffer(size, dtype, shape.to_vec()).unwrap()
    };
    let mut seed = 0x1214_u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 60) as i32 - 8) as f32 / 32.
    };
    let mut source = alloc(DType::F32, &[32768, 1280]);
    source.as_mut_slice::<f32>().unwrap().fill_with(&mut random);
    let bank = DeepSeek41DecodeWeights::try_pack(&mut registry, &device, &source)
        .unwrap()
        .unwrap()
        .1;
    let mut latent = alloc(DType::F32, &[6, 1280]);
    latent.as_mut_slice::<f32>().unwrap().fill_with(&mut random);
    let mut phases = alloc(DType::F32, &[6, 64]);
    for (i, pair) in phases.as_mut_slice::<f32>().unwrap().chunks_exact_mut(2).enumerate() {
        let (s, c) = (0.37 * (i + 1) as f32).sin_cos();
        pair.copy_from_slice(&[c, s]);
    }
    for (rows, keys, start) in
        [(1, 300, 599), (1, 5000, 9999), (3, 5000, 9990), (6, 16_384, 32_760), (1, 20_000, 39_999)]
    {
        let latent = latent.slice_view(0, rows * 1280).with_shape(vec![rows, 1280]).unwrap();
        let phases = phases.slice_view(0, rows * 64).with_shape(vec![rows, 64]).unwrap();
        let mut q = alloc(DType::BF16, &[1, rows, HEADS, DIM]);
        q.as_mut_slice::<bf16>().unwrap().fill_with(|| bf16::from_f32(random()));
        let mut kv = alloc(DType::BF16, &[1, keys, DIM]);
        kv.as_mut_slice::<bf16>().unwrap().fill_with(|| bf16::from_f32(random()));
        let mut weights = alloc(DType::F32, &[1, rows, HEADS]);
        weights.as_mut_slice::<f32>().unwrap().fill_with(|| random().abs() + 0.125);
        let params = DeepSeek41IndexerParams {
            batch: 1,
            query_len: rows as u32,
            kv_len: keys as u32,
            start_pos: start as u32,
            ratio: 2,
            heads: HEADS as u32,
            head_dim: DIM as u32,
            top_k: K as u32,
            offset: OFFSET,
        };
        let size = deepseek41_indexer_topk_scratch_elements(1, rows, keys).unwrap() / rows;
        let run = |beside: bool, registry: &mut KernelRegistry| {
            let mut scores = alloc(DType::F32, &[1, rows, keys]);
            scores.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            let workspace = alloc(DType::I32, &[1, rows, size]);
            let mut ids = alloc(DType::I32, &[1, rows, STRIDE]);
            ids.as_mut_slice::<i32>().unwrap().fill(-99);
            let mut main = alloc(DType::BF16, &[1, rows, 64, 512]);
            main.as_mut_slice::<u16>().unwrap().fill(0x7fc1);
            let mut enc = device.command_encoder().unwrap();
            if beside {
                let main = ServedIndexQuery {
                    latent: &latent,
                    phases: &phases,
                    weights: &bank,
                    output: &main,
                };
                if keys >= 1280 {
                    // The projection must not read what the index writes.
                    let stale =
                        scores.slice_view(0, rows * 1280).with_shape(vec![rows, 1280]).unwrap();
                    assert!(dispatch_deepseek41_indexer_into_served_beside(
                        &mut enc, registry, &device, &q, &kv, &weights, &scores, &workspace, &ids,
                        STRIDE, COLUMN, &params,
                        ServedIndexQuery { latent: &stale, ..main },
                    )
                    .is_err());
                }
                dispatch_deepseek41_indexer_into_served_beside(
                    &mut enc, registry, &device, &q, &kv, &weights, &scores, &workspace, &ids,
                    STRIDE, COLUMN, &params, main,
                )
                .unwrap();
            } else {
                dispatch_deepseek41_indexer_into_served(
                    &mut enc, registry, &device, &q, &kv, &weights, &scores, &workspace, &ids,
                    STRIDE, COLUMN, &params,
                )
                .unwrap();
                enc.memory_barrier();
                query::project_after_index(
                    &mut enc, registry, &device, &latent, &phases, &bank, &main,
                )
                .unwrap();
            }
            enc.commit_and_wait().unwrap();
            (scores, ids, main)
        };
        let expected = run(false, &mut registry);
        let actual = run(true, &mut registry);
        assert!(expected.0.as_slice::<u32>().unwrap() == actual.0.as_slice::<u32>().unwrap());
        assert_eq!(
            expected.1.as_slice::<i32>().unwrap(),
            actual.1.as_slice::<i32>().unwrap(),
            "rows={rows} keys={keys}"
        );
        assert!(expected.2.as_slice::<u16>().unwrap() == actual.2.as_slice::<u16>().unwrap());
        let picked = &actual.1.as_slice::<i32>().unwrap()[COLUMN..COLUMN + K];
        assert!(picked.iter().any(|&id| id >= OFFSET));
        assert!(actual.2.as_slice::<u16>().unwrap().iter().all(|&bits| bits != 0x7fc1));
    }
}
