//! Replay the independent, hash-bound isolated-site captures. No model load.
use super::*;
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

fn artifact(name: &str, digest: &str) -> Vec<u8> {
    let directory =
        std::env::var_os("QSA_B2_DIR").expect("set QSA_B2_DIR to the B2 capture directory");
    let bytes = std::fs::read(std::path::Path::new(&directory).join(name)).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&bytes)),
        digest,
        "unexpected {name} capture"
    );
    bytes
}
fn tensor<T: bytemuck::Pod>(file: &SafeTensors<'_>, name: &str) -> Vec<T> {
    let view = file.tensor(name).unwrap();
    bytemuck::cast_slice(view.data()).to_vec()
}

#[test]
#[ignore = "requires QSA_B2_DIR"]
fn boundary_masks_and_canonical_indices() {
    let bytes = artifact(
        "controls.safetensors",
        "b1d607b5eea65dfdc0757dcb619fb21e31966adda01ccf5b33b6b4f3e6334c0a",
    );
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let (device, kernels) = setup();
    for case in ["over", "packed", "padded", "empty"] {
        let name = |field: &str| format!("qsa.{case}.{field}");
        let scores = tensor::<f32>(&file, &name("scores"));
        let counts = tensor::<i64>(&file, &name("counts"));
        let mask = tensor::<u8>(&file, &name("mask"));
        let indices = tensor::<i32>(&file, &name("indices"));
        let shape = file.tensor(&name("scores")).unwrap();
        let [batch, rows, blocks] = *shape.shape() else {
            panic!("invalid scores")
        };
        let columns = counts.len() / batch - 1;
        let width = indices.len() / (batch * rows);
        for b in 0..batch {
            let c = &counts[b * (columns + 1)..(b + 1) * (columns + 1)];
            let begin = columns - rows;
            // Count jumps mark packed boundaries; the newly started sequence
            // has its own local block 0 and a possibly nonzero physical base.
            let mut cuts = vec![begin];
            cuts.extend((begin + 1..columns).filter(|&i| c[i + 1] - c[i] > 1));
            cuts.push(columns);
            for window in cuts.windows(2) {
                let (lo, hi) = (window[0], window[1]);
                let prefix = if lo == begin { c[lo] as usize } else { 0 };
                let base = if lo == begin {
                    0
                } else {
                    (c[lo + 1] as usize - 1) / 4
                };
                let queries: Vec<_> = (lo..hi)
                    .map(|i| if c[i + 1] == c[i] { None } else { pos(i) })
                    .collect();
                let physical: Vec<_> = (lo - prefix..hi)
                    .filter(|&i| c[i + 1] != c[i])
                    .map(|i| i as u32)
                    .collect();
                let plan = QsaPlan::new(
                    &device,
                    columns,
                    blocks.max(1),
                    &[QsaSequence {
                        columns: QsaColumns::Mapped(&physical),
                        pool_start: base as u32,
                        prefix,
                        queries: &queries,
                    }],
                )
                .unwrap();
                let mut local = vec![f32::NEG_INFINITY; plan.rows() * plan.score_width()];
                let start = b * rows + lo - begin;
                for row in 0..plan.rows() {
                    for j in 0..plan.score_width().min(blocks - base) {
                        local[row * plan.score_width() + j] =
                            scores[(start + row) * blocks + base + j];
                    }
                }
                let input = upload(
                    &device,
                    DType::F32,
                    &[plan.rows(), plan.score_width()],
                    &local,
                );
                let selected = alloc(&device, DType::I32, &[plan.rows(), 2051]);
                let mut enc = device.command_encoder().unwrap();
                kernels.select(&mut enc, &plan, &input, &selected).unwrap();
                enc.commit_and_wait().unwrap();
                for (i, out) in selected
                    .as_logical_slice::<i32>()
                    .unwrap()
                    .chunks_exact(2051)
                    .enumerate()
                {
                    let row = i + start;
                    let want = &indices[row * width..(row + 1) * width];
                    // The small controls have one eligible group at most and
                    // a four-token budget. Keep the production tail offset.
                    assert_eq!(&out[..width - 3], &want[..width - 3], "{case} row {row}");
                    assert!(out[width - 3..2048].iter().all(|&x| x == -1));
                    assert_eq!(&out[2048..], &want[width - 3..], "{case} tail {row}");
                    let mut actual = vec![0u8; columns];
                    for &ix in out.iter().filter(|&&ix| ix >= 0) {
                        actual[ix as usize] += 1;
                    }
                    assert_eq!(
                        actual,
                        &mask[row * columns..(row + 1) * columns],
                        "{case} mask {row}"
                    );
                    if plan.score_width() > 512 && c[lo + i + 1] >= 2052 {
                        let mut ordered =
                            local[i * plan.score_width()..(i + 1) * plan.score_width()].to_vec();
                        ordered.sort_by(|a, b| b.total_cmp(a));
                        let margin = ordered[511] - ordered[512];
                        println!("B2 {case} row {row}: cutoff={margin:e} tied={} within_1e-4={} changed=0",margin==0.,margin<=1e-4);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires QSA_B2_DIR"]
fn real_layer_index_scores_positions_and_sparse_gqa() {
    let bytes = artifact(
        "real.safetensors",
        "cba96094680a2dfa83f11ac7f1efb6358762151bd8151df41e9627c0fa1e682f",
    );
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let (d, kernels) = setup();
    let positions = tensor::<i64>(&file, "qsa.positions");
    let queries: Vec<_> = (0..9)
        .map(|i| {
            Some(QsaPosition {
                absolute: i as u32,
                thw: std::array::from_fn(|j| positions[j * 9 + i].try_into().unwrap()),
            })
        })
        .collect();
    let plan = QsaPlan::new(&d, 9, 2, &[contiguous(0, &queries)]).unwrap();
    let read =
        |name: &str, shape: &[usize]| upload(&d, DType::BF16, shape, &tensor::<bf16>(&file, name));
    let index = read("qsa.index_q", &[9, 4, 128]);
    let pools = read("qsa.pools", &[2, 128]);
    let q = read("qsa.q", &[9, 16, 256]);
    let k = read("qsa.k", &[9, 2, 256]);
    let v = read("qsa.v", &[9, 2, 256]);
    let scores = alloc(&d, DType::F32, &[9, 2]);
    let indices = alloc(&d, DType::I32, &[9, 2051]);
    let probs = alloc(&d, DType::F32, &[9, 16, 9]);
    let out = alloc(&d, DType::BF16, &[9, 16, 256]);
    // The capture contains raw K but not projection/norm weights. Replay its
    // complete raw-record site, then consume captured normalized Q and pools.
    let mut projection = alloc(&d, DType::BF16, &[9, 640]);
    let raw = tensor::<bf16>(&file, "qsa.raw");
    for (row, key) in projection
        .as_logical_mut_slice::<bf16>()
        .unwrap()
        .chunks_exact_mut(640)
        .zip(raw.chunks_exact(128))
    {
        row[512..].copy_from_slice(key);
    }
    let norm = alloc(&d, DType::BF16, &[128]);
    let scratch_q = alloc(&d, DType::BF16, &[9, 4, 128]);
    let scratch_k = alloc(&d, DType::BF16, &[2, 128]);
    let records = alloc(&d, DType::BF16, &[9, 256]);
    let mut enc = d.command_encoder().unwrap();
    kernels
        .prepare(
            &mut enc,
            &plan,
            &projection,
            &norm,
            &norm,
            &scratch_q,
            &records,
            &scratch_k,
        )
        .unwrap();
    kernels
        .score(&mut enc, &plan, &index, &pools, &scores)
        .unwrap();
    kernels
        .attention(&mut enc, &plan, &scores, &q, &k, &v, &indices, &probs, &out)
        .unwrap();
    enc.commit_and_wait().unwrap();
    let records = records.as_logical_slice::<bf16>().unwrap();
    let cos = tensor::<bf16>(&file, "qsa.cos");
    let sin = tensor::<bf16>(&file, "qsa.sin");
    for (i, r) in records.chunks_exact(256).enumerate() {
        assert_eq!(plan.position(i).unwrap(), queries[i]);
        assert_eq!(&r[..128], &raw[i * 128..i * 128 + 128]);
        assert_eq!(&r[128..192], &cos[i * 64..i * 64 + 64]);
        assert_eq!(&r[192..], &sin[i * 64..i * 64 + 64]);
    }
    assert_eq!(
        &records[8 * 256..],
        &tensor::<bf16>(&file, "qsa.tail")[..256]
    );
    let reference = tensor::<f32>(&file, "qsa.scores");
    let s = scores.as_logical_slice::<f32>().unwrap();
    let mut actual = vec![];
    let mut expected = vec![];
    for i in 0..9 {
        for j in 0..2 {
            if j < (i + 1) / 4 {
                actual.push(s[i * 2 + j]);
                expected.push(reference[i * 2 + j]);
            } else {
                assert_eq!(s[i * 2 + j], f32::NEG_INFINITY);
            }
        }
    }
    compare("B2 eligible scores", &actual, &expected);
    let cols = indices.as_logical_slice::<i32>().unwrap();
    assert_eq!(cols, tensor::<i32>(&file, "qsa.indices"));
    let sparse = probs.as_logical_slice::<f32>().unwrap();
    let dense = tensor::<bf16>(&file, "qsa.weights")
        .iter()
        .map(|x| x.to_f32())
        .collect::<Vec<_>>();
    let v = values(&v);
    let mut restored = vec![0.; dense.len()];
    let mut heads = vec![0.; 9 * 16 * 256];
    for i in 0..9 {
        for h in 0..16 {
            let dst = (h * 9 + i) * 9;
            for (j, &col) in cols[i * 2051..(i + 1) * 2051]
                .iter()
                .filter(|&&c| c >= 0)
                .enumerate()
            {
                restored[dst + col as usize] = sparse[(i * 16 + h) * 9 + j];
            }
            for feature in 0..256 {
                heads[(i * 16 + h) * 256 + feature] = round(
                    (0..9)
                        .map(|j| dense[dst + j] * v[(j * 2 + h / 8) * 256 + feature])
                        .sum(),
                );
            }
        }
    }
    compare("B2 probabilities", &restored, &dense);
    compare("B2 ungated GQA", &values(&out), &heads);
}
