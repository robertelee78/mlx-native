//! Served indexer: BF16 tensor inputs, F32 scores and causal position order.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_indexer::{
    deepseek41_indexer_topk_scratch_elements, dispatch_deepseek41_indexer_into_served,
    dispatch_deepseek41_served_index_radix, DeepSeek41IndexerParams,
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
        let size = deepseek41_indexer_topk_scratch_elements(b, r, n).unwrap();
        let workspace = alloc(DType::I32, vec![b, r, size / (b * r)]);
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
            dispatch_deepseek41_indexer_into_served(
                &mut enc, registry, device, &q, &kv, &weights, &scores, &workspace, &output, STRIDE,
                COLUMN, &params,
            )
            .unwrap();
        }
        enc.commit_and_wait().unwrap();

        let scores = scores.as_slice::<f32>().unwrap();
        let output = output.as_slice::<i32>().unwrap();
        for row in 0..b * r {
            let visible = (self.start + row % r + 1) / self.ratio;
            let mut ranked = Vec::with_capacity(visible);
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
            for (slot, (key, _)) in ranked.into_iter().enumerate() {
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
