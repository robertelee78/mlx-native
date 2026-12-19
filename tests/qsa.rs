//! Public QSA consumers. Run both MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::qsa::*;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice, MlxError};

#[path = "qsa/b2.rs"]
mod b2;
#[path = "qsa/bench.rs"]
mod bench;
#[path = "qsa/pool_cost.rs"]
mod pool_cost;

fn setup() -> (MlxDevice, QsaKernels) {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let kernels = QsaKernels::new(&device, &mut registry).unwrap();
    for name in KERNELS.into_iter().chain(APPEND_KERNELS) {
        let id = registry.pipeline_identity(name).unwrap();
        assert!(id.precise_fp32_math);
        match std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() {
            Ok("1") => assert_eq!(id.origin, KernelPipelineOrigin::PrecompiledMetallib),
            Ok("0") => assert_eq!(id.origin, KernelPipelineOrigin::RuntimeSource),
            _ => (),
        }
        println!(
            "{name} {:?} {:?}",
            id.origin,
            id.runtime_source_sha256.or(id.embedded_metallib_sha256)
        );
    }
    (device, kernels)
}

fn alloc(d: &MlxDevice, ty: DType, shape: &[usize]) -> MlxBuffer {
    d.alloc_buffer(
        shape.iter().product::<usize>() * ty.size_of(),
        ty,
        shape.to_vec(),
    )
    .unwrap()
}
fn upload<T: bytemuck::Pod>(d: &MlxDevice, ty: DType, shape: &[usize], data: &[T]) -> MlxBuffer {
    let mut b = alloc(d, ty, shape);
    b.as_logical_mut_slice::<T>().unwrap().copy_from_slice(data);
    b
}
fn values(b: &MlxBuffer) -> Vec<f32> {
    b.as_logical_slice::<bf16>()
        .unwrap()
        .iter()
        .map(|v| v.to_f32())
        .collect()
}
fn round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
fn data(d: &MlxDevice, shape: &[usize], mut seed: u32) -> MlxBuffer {
    let mut b = alloc(d, DType::BF16, shape);
    for x in b.as_logical_mut_slice::<bf16>().unwrap() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *x = bf16::from_f32(((seed >> 27) as f32 - 16.) / 16.);
    }
    b
}

// Frozen same-mode isolated-site limits. Measure independently, including
// zero denominators. Never use this tolerance to permit a decision change.
fn compare(site: &str, observed: &[f32], expected: &[f32]) {
    assert_eq!(observed.len(), expected.len(), "{site}");
    assert!(!observed.is_empty());
    let (mut err, mut norm, mut peak, mut max) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in observed.iter().zip(expected) {
        assert!(a.is_finite() && b.is_finite(), "{site}: {a} vs {b}");
        let delta = (a as f64 - b as f64).abs();
        err += delta * delta;
        norm += (b as f64).powi(2);
        peak = peak.max(delta);
        max = max.max(b.abs() as f64);
    }
    let relative = |num: f64, den: f64| if num == 0. { 0. } else { num / den };
    let l2 = relative(err.sqrt(), norm.sqrt());
    let linf = relative(peak, max);
    println!("{site}: relative_l2={l2:e} relative_peak={linf:e}");
    assert!(l2 <= 0.001 && linf <= 0.003, "{site}: {l2}, {linf}");
}

fn pos(i: usize) -> Option<QsaPosition> {
    Some(QsaPosition {
        absolute: i as u32,
        thw: [i as u32, (i % 5) as u32, (9 - i % 7) as u32],
    })
}
fn contiguous(prefix: usize, queries: &[Option<QsaPosition>]) -> QsaSequence<'_> {
    QsaSequence {
        columns: QsaColumns::Contiguous(0),
        pool_start: 0,
        prefix,
        queries,
    }
}
fn phase(p: QsaPosition) -> Vec<f32> {
    let mut out = vec![0.; 128];
    for j in 0..64 {
        let f = j % 32;
        let axis = match f {
            1 | 4 | 7 | 10 | 13 | 16 | 19 | 22 | 25 | 28 | 31 => 1,
            2 | 5 | 8 | 11 | 14 | 17 | 20 | 23 | 26 | 29 => 2,
            _ => 0,
        };
        let x = p.thw[axis] as f32 * (1.0 / 10_000_000f32.powf(f as f32 / 32.));
        out[j] = round(x.cos());
        out[64 + j] = round(x.sin());
    }
    out
}
fn normalize(x: &[f32], norm: &[f32], phases: &[f32]) -> Vec<f32> {
    let inv = (x.iter().map(|a| a * a).sum::<f32>() / x.len() as f32 + 1e-6)
        .sqrt()
        .recip();
    let n: Vec<_> = x
        .iter()
        .zip(norm)
        .map(|(a, w)| round(a * inv * (1. + w)))
        .collect();
    let mut out = n.clone();
    for j in 0..64 {
        let other = if j < 32 { -n[j + 32] } else { n[j - 32] };
        out[j] = round(round(n[j] * phases[j]) + round(other * phases[64 + j]));
    }
    out
}

#[test]
fn projection_pooling_and_split_continuations() {
    let (d, k) = setup();
    let mut positions: Vec<_> = (0..17).map(pos).collect();
    positions[16] = Some(QsaPosition {
        absolute: 1_048_575,
        thw: [1_048_575, 843_557, 932_472],
    });
    let x = data(&d, &[17, 2048], 10);
    let w = data(&d, &[640, 2048], 21);
    let qn = data(&d, &[128], 38);
    let kn = data(&d, &[128], 44);
    let (x_cpu, w_cpu, q_norm, k_norm) = (values(&x), values(&w), values(&qn), values(&kn));
    let mut projected = vec![];
    let mut iq = vec![];
    let mut raw = vec![];
    let mut pooled = vec![];
    for (input, position) in x_cpu.chunks_exact(2048).zip(&positions) {
        let phases = phase(position.unwrap());
        let row: Vec<_> = w_cpu
            .chunks_exact(2048)
            .map(|weight| round(input.iter().zip(weight).map(|(a, b)| a * b).sum()))
            .collect();
        for q in row[..512].chunks_exact(128) {
            iq.extend(normalize(q, &q_norm, &phases));
        }
        raw.extend_from_slice(&row[512..]);
        raw.extend(phases);
        projected.extend(row);
    }
    for block in raw.chunks_exact(4 * 256) {
        let mean: Vec<_> = (0..128)
            .map(|i| round(block.chunks_exact(256).map(|k| k[i]).sum::<f32>() / 4.))
            .collect();
        pooled.extend(normalize(&mean, &k_norm, &block[128..256]));
    }
    for ends in [&[17usize][..], &[3, 5, 7, 8, 9, 10, 12, 13, 16, 17][..]] {
        let pools = alloc(&d, DType::BF16, &[4, 128]);
        let mut carry = vec![];
        let mut start = 0;
        for &end in ends {
            let n = end - start;
            let plan =
                QsaPlan::new(&d, 17, 4, &[contiguous(start, &positions[start..end])]).unwrap();
            let input = x
                .slice_view((start * 4096) as u64, n * 2048)
                .with_shape(vec![n, 2048])
                .unwrap();
            let proj = alloc(&d, DType::BF16, &[n, 640]);
            let queries = alloc(&d, DType::BF16, &[n, 4, 128]);
            let mut records = alloc(&d, DType::BF16, &[plan.raw_rows(), 256]);
            records.as_logical_mut_slice::<bf16>().unwrap()[..carry.len()].copy_from_slice(&carry);
            let mut enc = d.command_encoder().unwrap();
            k.project(&mut enc, &plan, &input, &w, &proj).unwrap();
            k.prepare(&mut enc, &plan, &proj, &qn, &kn, &queries, &records, &pools)
                .unwrap();
            enc.commit_and_wait().unwrap();
            compare(
                "projection",
                &values(&proj),
                &projected[start * 640..end * 640],
            );
            compare(
                "normalized Q",
                &values(&queries),
                &iq[start * 512..end * 512],
            );
            let base = start / 4 * 4;
            compare(
                "raw and phases",
                &values(&records),
                &raw[base * 256..end * 256],
            );
            if end >= 4 {
                compare(
                    "pooled K",
                    &values(&pools)[..end / 4 * 128],
                    &pooled[..end / 4 * 128],
                );
            }
            carry =
                records.as_logical_slice::<bf16>().unwrap()[(end / 4 * 4 - base) * 256..].to_vec();
            start = end;
        }
    }
}

fn ranked(scores: &[f32], columns: &[usize]) -> Vec<i32> {
    let groups = columns.len() / 4;
    let mut block: Vec<_> = (0..groups).collect();
    block.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    let mut out = vec![-1; 2051];
    for (to, &from) in block.iter().take(512).enumerate() {
        for j in 0..4 {
            out[4 * to + j] = columns[4 * from + j] as i32;
        }
    }
    for (j, &c) in columns[groups * 4..].iter().enumerate() {
        out[2048 + j] = c as i32;
    }
    out
}

fn cpu_score(q: &[f32], pool: &[f32]) -> f32 {
    q.chunks_exact(128)
        .map(|h| h.iter().zip(pool).map(|(a, b)| a * b).sum::<f32>().max(0.))
        .sum::<f32>()
        / 128f32.sqrt()
}

fn cpu_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    columns: &[i32],
    stride: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut probs = vec![0.; 16 * stride];
    let mut out = vec![0.; 4096];
    for head in 0..16 {
        let query = &q[head * 256..head * 256 + 256];
        let offsets: Vec<_> = columns
            .iter()
            .filter(|&&c| c >= 0)
            .map(|&c| (c as usize * 2 + head / 8) * 256)
            .collect();
        let logits: Vec<_> = offsets
            .iter()
            .map(|&i| round(query.iter().zip(&k[i..i + 256]).map(|(a, b)| a * b).sum()) / 16.)
            .collect();
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<_> = logits.iter().map(|x| (x - m).exp()).collect();
        let sum: f64 = exp.iter().map(|&x| x as f64).sum();
        for (j, &i) in offsets.iter().enumerate() {
            let p = round((exp[j] as f64 / sum) as f32);
            probs[head * stride + j] = p;
            for d in 0..256 {
                out[head * 256 + d] += p * v[i + d];
            }
        }
    }
    out.iter_mut().for_each(|x| *x = round(*x));
    (probs, out)
}

#[test]
fn heterogeneous_verify_gqa_and_causal_competition() {
    let (d, kernels) = setup();
    let long: Vec<_> = (2049..2057).map(pos).collect();
    let short = [None, pos(1), pos(2), None, pos(3), pos(4)];
    let map = [0, 2, 3, 7, 8];
    let plan = QsaPlan::new(
        &d,
        2067,
        516,
        &[
            QsaSequence {
                columns: QsaColumns::Contiguous(10),
                pool_start: 2,
                prefix: 2049,
                queries: &long,
            },
            QsaSequence {
                columns: QsaColumns::Mapped(&map),
                pool_start: 0,
                prefix: 1,
                queries: &short,
            },
        ],
    )
    .unwrap();
    let n = plan.rows();
    let iq = data(&d, &[n, 4, 128], 123);
    let mut pools = data(&d, &[516, 128], 45);
    // Force the just-completed block to lose. No earlier query may see
    // all four members, even though they are present at the end of verify.
    pools.as_logical_mut_slice::<bf16>().unwrap()[514 * 128..515 * 128].fill(bf16::ZERO);
    let q = data(&d, &[n, 16, 256], 3);
    let k = data(&d, &[2067, 2, 256], 4);
    let v = data(&d, &[2067, 2, 256], 5);
    let scores = alloc(&d, DType::F32, &[n, plan.score_width()]);
    let indices = alloc(&d, DType::I32, &[n, 2051]);
    let probs = alloc(&d, DType::F32, &[n, 16, plan.probability_width()]);
    let out = alloc(&d, DType::BF16, &[n, 16, 256]);
    let mut enc = d.command_encoder().unwrap();
    kernels
        .score(&mut enc, &plan, &iq, &pools, &scores)
        .unwrap();
    kernels
        .attention(&mut enc, &plan, &scores, &q, &k, &v, &indices, &probs, &out)
        .unwrap();
    enc.commit_and_wait().unwrap();
    let (q, k, v, iq, pools) = (
        values(&q),
        values(&k),
        values(&v),
        values(&iq),
        values(&pools),
    );
    let mut expected_probs = vec![];
    let mut expected_out = vec![];
    for (row, p) in long.iter().chain(&short).enumerate() {
        let cols: Vec<_> = match p {
            None => vec![],
            Some(pos) if row < long.len() => (10..=10 + pos.absolute as usize).collect(),
            Some(pos) => map[..=pos.absolute as usize]
                .iter()
                .map(|&x| x as usize)
                .collect(),
        };
        let base = if row < long.len() { 2 } else { 0 };
        let reference: Vec<_> = (base..base + cols.len() / 4)
            .map(|i| {
                cpu_score(
                    &iq[row * 512..row * 512 + 512],
                    &pools[i * 128..i * 128 + 128],
                )
            })
            .collect();
        let s = &scores.as_logical_slice::<f32>().unwrap()
            [row * plan.score_width()..(row + 1) * plan.score_width()];
        if !reference.is_empty() {
            compare("complete scores", &s[..reference.len()], &reference);
        }
        assert!(s[reference.len()..].iter().all(|&x| x == f32::NEG_INFINITY));
        let selected = ranked(&reference, &cols);
        assert_eq!(
            selected,
            &indices.as_logical_slice::<i32>().unwrap()[row * 2051..row * 2051 + 2051]
        );
        if row == 2 {
            assert!(!selected.contains(&(10 + 2051)));
        }
        let (p, o) = cpu_gqa(
            &q[row * 4096..row * 4096 + 4096],
            &k,
            &v,
            &selected,
            plan.probability_width(),
        );
        expected_probs.extend(p);
        expected_out.extend(o);
    }
    compare(
        "verify probabilities",
        probs.as_logical_slice().unwrap(),
        &expected_probs,
    );
    compare("verify GQA", &values(&out), &expected_out);
}

#[test]
fn million_position_decode_index_and_lower_rank_ties() {
    let (d, k) = setup();
    let blocks = CONTEXT / 4;
    let plan = QsaPlan::new(
        &d,
        CONTEXT,
        blocks,
        &[contiguous(CONTEXT - 1, &[pos(CONTEXT - 1)])],
    )
    .unwrap();
    let mut iq = alloc(&d, DType::BF16, &[1, 4, 128]);
    iq.as_logical_mut_slice::<bf16>().unwrap()[0] = bf16::ONE;
    let mut pools = alloc(&d, DType::BF16, &[blocks, 128]);
    let mut reference = Vec::with_capacity(blocks);
    for (i, pool) in pools
        .as_logical_mut_slice::<bf16>()
        .unwrap()
        .chunks_exact_mut(128)
        .enumerate()
    {
        pool[0] = bf16::from_f32(if i == blocks - 1 {
            256.
        } else {
            ((i * 73) % 251) as f32
        });
        reference.push(pool[0].to_f32() / 128f32.sqrt());
    }
    let scores = alloc(&d, DType::F32, &[1, blocks]);
    let indices = alloc(&d, DType::I32, &[1, 2051]);
    let mut enc = d.command_encoder().unwrap();
    k.score(&mut enc, &plan, &iq, &pools, &scores).unwrap();
    k.select(&mut enc, &plan, &scores, &indices).unwrap();
    enc.commit_and_wait().unwrap();
    compare("1M scores", scores.as_logical_slice().unwrap(), &reference);
    assert_eq!(
        indices.as_logical_slice::<i32>().unwrap(),
        ranked(&reference, &(0..CONTEXT).collect::<Vec<_>>())
    );
    assert!(plan.metadata_bytes() < 1024);
}

#[test]
fn pool_append_preserves_prefix_and_matches_full_causal_scores() {
    let (d, k) = setup();
    let qn = data(&d, &[128], 37);
    let kn = data(&d, &[128], 39);
    for (cut, n) in [
        (1usize, 1usize),
        (2, 4),
        (3, 9),
        (4, 1),
        (5, 2),
        (6, 4),
        (7, 9),
        (2047, 128),
        (524287, 5),
        (CONTEXT - 1, 1),
    ] {
        let total = cut + n;
        let old = cut / 4;
        let complete = total / 4;
        let queries: Vec<_> = (cut..total).map(pos).collect();
        let plan = QsaPlan::new(&d, total, complete.max(1), &[contiguous(cut, &queries)]).unwrap();
        let x = data(&d, &[n, 640], 41);
        let mut prior = alloc(&d, DType::BF16, &[old + 1, 128]);
        let mut all = alloc(&d, DType::BF16, &[complete.max(1), 128]);
        let src = prior.as_logical_mut_slice::<bf16>().unwrap();
        for (i, block) in src[..old * 128].chunks_exact_mut(128).enumerate() {
            block[i % 128] = bf16::from_f32(((i * 37) % 251 + 1) as f32);
        }
        src[old * 128..].fill(bf16::from_f32(-8192.));
        all.as_logical_mut_slice::<bf16>().unwrap()[..old * 128].copy_from_slice(&src[..old * 128]);
        let mut suffix = alloc(&d, DType::BF16, &[(complete - old).max(1), 128]);
        suffix
            .as_logical_mut_slice::<bf16>()
            .unwrap()
            .fill(bf16::from_f32(8192.));
        let iq = || alloc(&d, DType::BF16, &[n, 4, 128]);
        let raw = || data(&d, &[plan.raw_rows(), 256], 28);
        let scores = || alloc(&d, DType::F32, &[n, plan.score_width()]);
        let indices = || alloc(&d, DType::I32, &[n, SELECTION_WIDTH]);
        let (qa, qb, ra, rb, sa, sb, ia, ib) = (
            iq(),
            iq(),
            raw(),
            raw(),
            scores(),
            scores(),
            indices(),
            indices(),
        );
        let mut enc = d.command_encoder().unwrap();
        k.prepare(&mut enc, &plan, &x, &qn, &kn, &qa, &ra, &all)
            .unwrap();
        k.score(&mut enc, &plan, &qa, &all, &sa).unwrap();
        k.select(&mut enc, &plan, &sa, &ia).unwrap();
        {
            let mut append = |tokens, tail: &MlxBuffer| {
                k.index_append(
                    &mut enc,
                    &plan,
                    &x,
                    &qn,
                    &kn,
                    QsaPoolPrefix::new(&prior, tokens),
                    &qb,
                    &rb,
                    tail,
                    &sb,
                )
            };
            assert!(append(cut - 1, &suffix).is_err());
            assert!(append(cut, &prior).is_err());
            append(cut, &suffix).unwrap();
        }
        k.select(&mut enc, &plan, &sb, &ib).unwrap();
        enc.commit_and_wait().unwrap();
        let kept = prior.as_logical_slice::<bf16>().unwrap();
        let full = all.as_logical_slice::<bf16>().unwrap();
        let changed = suffix.as_logical_slice::<bf16>().unwrap();
        assert!(kept[..old * 128] == full[..old * 128]);
        assert!(kept[old * 128..].iter().all(|x| x.to_f32() == -8192.));
        assert_eq!(
            &changed[..(complete - old) * 128],
            &full[old * 128..complete * 128]
        );
        if complete == old {
            assert!(changed.iter().all(|x| x.to_f32() == 8192.));
        }
        assert_eq!(values(&qa), values(&qb));
        assert_eq!(values(&ra), values(&rb));
        assert!(
            sa.as_logical_slice::<f32>().unwrap() == sb.as_logical_slice::<f32>().unwrap(),
            "score mismatch at {cut}+{n}"
        );
        assert_eq!(
            ia.as_logical_slice::<i32>().unwrap(),
            ib.as_logical_slice::<i32>().unwrap()
        );
    }
}

#[test]
fn rejects_unsupported_geometry_and_views_before_dispatch() {
    let (d, k) = setup();
    let rows = [pos(0), pos(1), pos(2), pos(3)];
    let seq = contiguous(0, &rows);
    for bad in [
        contiguous(CONTEXT, &rows),
        QsaSequence {
            columns: QsaColumns::Mapped(&[0, 1, 1, 2]),
            ..seq
        },
        QsaSequence {
            columns: QsaColumns::Mapped(&[0, 1, 2, 4]),
            ..seq
        },
        QsaSequence {
            pool_start: 1,
            ..seq
        },
        contiguous(0, &[pos(CONTEXT)]),
    ] {
        assert!(matches!(
            QsaPlan::new(&d, 4, 1, &[bad]),
            Err(MlxError::InvalidArgument(_))
        ));
    }
    assert!(QsaPlan::new(&d, 8, 2, &[seq, seq]).is_err());
    assert!(QsaPlan::new(
        &d,
        8,
        2,
        &[
            seq,
            QsaSequence {
                columns: QsaColumns::Contiguous(4),
                ..seq
            }
        ]
    )
    .is_err());
    let plan = QsaPlan::new(&d, 4, 1, &[seq]).unwrap();
    let mut enc = d.command_encoder().unwrap();
    let mut indices = alloc(&d, DType::I32, &[4, 2051]);
    indices.as_logical_mut_slice::<i32>().unwrap().fill(333);
    let scores = alloc(&d, DType::F32, &[4, 1]);
    let q = alloc(&d, DType::BF16, &[4, 16, 256]);
    let kv = alloc(&d, DType::BF16, &[4, 2, 256]);
    let p = alloc(&d, DType::F32, &[4, 16, 4]);
    let wrong = alloc(&d, DType::F16, &[4, 16, 256]);
    assert!(matches!(
        k.attention(&mut enc, &plan, &scores, &q, &kv, &kv, &indices, &p, &wrong),
        Err(MlxError::UnsupportedDtype(_))
    ));
    assert!(k
        .attention(&mut enc, &plan, &scores, &q, &kv, &kv, &indices, &p, &q)
        .is_err());
    let wrong_head = q.with_shape(vec![4, 32, 128]).unwrap();
    assert!(k
        .attention(
            &mut enc,
            &plan,
            &scores,
            &wrong_head,
            &kv,
            &kv,
            &indices,
            &p,
            &q
        )
        .is_err());
    let too_short = d.alloc_buffer(12, DType::F32, vec![4, 1]).unwrap();
    let misaligned = alloc(&d, DType::F32, &[5])
        .slice_view(1, 4)
        .with_shape(vec![4, 1])
        .unwrap();
    for bad in [&too_short, &misaligned] {
        assert!(k.select(&mut enc, &plan, bad, &indices).is_err());
    }
    let mut valid = alloc(&d, DType::I32, &[4, 2051]);
    valid.as_logical_mut_slice::<i32>().unwrap().fill(77);
    let bad_score = upload(&d, DType::F32, &[4, 1], &[0f32, 0., 0., f32::NAN]);
    k.select(&mut enc, &plan, &bad_score, &valid).unwrap();
    enc.commit_and_wait().unwrap();
    assert!(indices
        .as_logical_slice::<i32>()
        .unwrap()
        .iter()
        .all(|&i| i == 333));
    assert!(valid.as_logical_slice::<i32>().unwrap()[3 * 2051..]
        .iter()
        .all(|&i| i == -2));
}

#[test]
fn long_decode_reads_only_scored_rows_and_three_open_tokens() {
    let (d, kernels) = setup();
    const N: usize = 32771;
    let plan = QsaPlan::new(&d, N, N / 4, &[contiguous(N - 1, &[pos(N - 1)])]).unwrap();
    let scores: Vec<_> = (0..N / 4).map(|i| ((i * 107) % 4093) as f32).collect();
    let selected = ranked(&scores, &(0..N).collect::<Vec<_>>());
    let scores = upload(&d, DType::F32, &[1, N / 4], &scores);
    let q = data(&d, &[1, 16, 256], 99);
    let make_bank = |seed| {
        let active = data(&d, &[2051, 2, 256], seed);
        let mut bank = alloc(&d, DType::BF16, &[N, 2, 256]);
        let rows = bank.as_logical_mut_slice::<bf16>().unwrap();
        rows.fill(bf16::NAN);
        for (&column, src) in selected
            .iter()
            .zip(active.as_logical_slice::<bf16>().unwrap().chunks_exact(512))
        {
            let start = column as usize * 512;
            rows[start..start + 512].copy_from_slice(src);
        }
        (bank, values(&active))
    };
    let (k, keys) = make_bank(77);
    let (v, vals) = make_bank(88);
    let indices = alloc(&d, DType::I32, &[1, 2051]);
    let probs = alloc(&d, DType::F32, &[1, 16, 2051]);
    let out = alloc(&d, DType::BF16, &[1, 16, 256]);
    let mut enc = d.command_encoder().unwrap();
    kernels
        .attention(&mut enc, &plan, &scores, &q, &k, &v, &indices, &probs, &out)
        .unwrap();
    enc.commit_and_wait().unwrap();
    assert_eq!(indices.as_logical_slice::<i32>().unwrap(), selected);
    let (p, o) = cpu_gqa(
        &values(&q),
        &keys,
        &vals,
        &(0..2051).collect::<Vec<_>>(),
        2051,
    );
    compare(
        "32K decode probabilities",
        probs.as_logical_slice().unwrap(),
        &p,
    );
    compare("32K decode GQA", &values(&out), &o);
}

#[test]
fn split_prefix_equals_contiguous_at_open_and_competitive_cuts() {
    let (d, kernels) = setup();
    for (prefix, rows) in [(1, 1), (2, 4), (127, 128), (2045, 9), (32770, 1)] {
        let n = prefix + rows;
        let queries: Vec<_> = (prefix..n).map(pos).collect();
        let plan = QsaPlan::new(&d, n, (n / 4).max(1), &[contiguous(prefix, &queries)]).unwrap();
        let blocks = plan.score_width();
        // Positive increasing scores keep the newest complete group selected.
        let scores = upload(
            &d,
            DType::F32,
            &[rows, blocks],
            &(0..rows * blocks)
                .map(|i| (i % blocks) as f32)
                .collect::<Vec<_>>(),
        );
        let q = data(&d, &[rows, 16, 256], 37);
        let banks = |seed| {
            let joint = data(&d, &[n, 2, 256], seed);
            let mut old = alloc(&d, DType::BF16, &[n + 1, 512]);
            let split = prefix * 512;
            let (history, new) = joint.as_logical_slice::<bf16>().unwrap().split_at(split);
            let slot = old.as_logical_mut_slice::<bf16>().unwrap();
            slot[..split].copy_from_slice(history);
            slot[split..].fill(bf16::NAN);
            let suffix = upload(&d, DType::BF16, &[rows, 2, 256], new);
            (joint, old, suffix)
        };
        let (keys, old_k, k) = banks(71);
        let (values, old_v, v) = banks(91);
        let run = |split: bool| {
            let indices = alloc(&d, DType::I32, &[rows, SELECTION_WIDTH]);
            let probs = alloc(&d, DType::F32, &[rows, 16, plan.probability_width()]);
            let out = alloc(&d, DType::BF16, &[rows, 16, 256]);
            let mut enc = d.command_encoder().unwrap();
            if split {
                let mut append = |plan: &QsaPlan, cut| {
                    kernels.attention_append(
                        &mut enc,
                        plan,
                        &scores,
                        &q,
                        QsaPrefix::new(&old_k, &old_v, cut),
                        &k,
                        &v,
                        &indices,
                        &probs,
                        &out,
                    )
                };
                assert!(append(&plan, prefix - 1).is_err());
                let mut holes = queries.clone();
                holes[0] = None;
                let padded = QsaPlan::new(&d, n, blocks, &[contiguous(prefix, &holes)]).unwrap();
                assert!(append(&padded, prefix).is_err());
                let slack =
                    QsaPlan::new(&d, n + 1, blocks, &[contiguous(prefix, &queries)]).unwrap();
                assert!(append(&slack, prefix).is_err());
                append(&plan, prefix).unwrap();
            } else {
                kernels
                    .attention(
                        &mut enc, &plan, &scores, &q, &keys, &values, &indices, &probs, &out,
                    )
                    .unwrap();
            }
            enc.commit_and_wait().unwrap();
            (indices, probs, out)
        };
        let (i, p, o) = run(false);
        let (j, q2, z) = run(true);
        assert_eq!(
            i.as_logical_slice::<i32>().unwrap(),
            j.as_logical_slice::<i32>().unwrap()
        );
        assert_eq!(
            p.as_logical_slice::<f32>().unwrap(),
            q2.as_logical_slice::<f32>().unwrap()
        );
        assert_eq!(
            o.as_logical_slice::<bf16>().unwrap(),
            z.as_logical_slice::<bf16>().unwrap()
        );
        for (old, full) in [(&old_k, &keys), (&old_v, &values)] {
            let (prior, unused) = old
                .as_logical_slice::<bf16>()
                .unwrap()
                .split_at(prefix * 512);
            assert_eq!(
                prior,
                &full.as_logical_slice::<bf16>().unwrap()[..prior.len()]
            );
            assert!(unused.iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn joined_heads_preserve_rounded_mrope_and_exclude_interleaved_gates() {
    let (d, kernels) = setup();
    for r in [1, 3, 127, 128] {
        let queries: Vec<_> = (CONTEXT - r..CONTEXT).map(pos).collect();
        let plan = QsaPlan::new(&d, r, (r / 4).max(1), &[contiguous(0, &queries)]).unwrap();
        let mut projected =
            [8192, 512, 512, 512, 128].map(|width| data(&d, &[r, width], (width + 311 * r) as u32));
        for (i, b) in projected.iter_mut().enumerate() {
            for (j, x) in b
                .as_logical_mut_slice::<bf16>()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                let code = (j as u32)
                    .wrapping_mul(0xd116af2d)
                    .wrapping_add((i * 7027) as u32);
                let shift = ((code >> 25) % 21) as i32 - 10;
                *x = bf16::from_f32(x.to_f32() * 2.0f32.powi(shift));
                if i == 0 && j % 512 >= 256 {
                    *x = bf16::NAN;
                }
            }
        }
        let qn = data(&d, &[256], 767);
        let kn = data(&d, &[256], 91);
        let table: Vec<_> = queries
            .iter()
            .flat_map(|p| phase(p.unwrap()))
            .map(bf16::from_f32)
            .collect();
        let phases = upload(&d, DType::BF16, &[r, 128], &table);
        let q = alloc(&d, DType::BF16, &[r, 16, 256]);
        let k = alloc(&d, DType::BF16, &[r, 2, 256]);
        let v = alloc(&d, DType::BF16, &[r, 2, 256]);
        let index = alloc(&d, DType::BF16, &[r, 640]);
        let mut enc = d.command_encoder().unwrap();
        assert!(kernels
            .heads(&mut enc, &plan, &projected, &qn, &kn, &phases, &q, &k, &k, &index)
            .is_err());
        kernels
            .heads(
                &mut enc, &plan, &projected, &qn, &kn, &phases, &q, &k, &v, &index,
            )
            .unwrap();
        enc.commit_and_wait().unwrap();
        let rotary = values(&phases);
        for (input, norm, observed, heads, stride) in [
            (&projected[0], &qn, &q, 16, 512),
            (&projected[1], &kn, &k, 2, 256),
        ] {
            let src = values(input);
            let weights = values(norm);
            let result = observed.as_logical_slice::<bf16>().unwrap();
            for (head, x) in src.chunks_exact(stride).enumerate() {
                let row = head / heads;
                let expected = normalize(&x[..256], &weights, &rotary[128 * row..128 * (row + 1)]);
                for (j, want) in expected.into_iter().enumerate() {
                    assert_eq!(
                        result[256 * head + j].to_bits(),
                        bf16::from_f32(want).to_bits(),
                        "{r} rows, {heads} heads, head {head}, channel {j}"
                    );
                }
            }
        }
        assert_eq!(values(&v), values(&projected[2]));
        let (iq, ik) = (values(&projected[3]), values(&projected[4]));
        for (i, x) in values(&index).chunks_exact(640).enumerate() {
            assert_eq!(&x[..512], &iq[i * 512..i * 512 + 512]);
            assert_eq!(&x[512..], &ik[i * 128..i * 128 + 128]);
        }
    }
}
