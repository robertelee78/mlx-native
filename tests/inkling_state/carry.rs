use super::*;

fn raw(j: usize, l: usize, p: usize, c: usize) -> f32 {
    code(p, j, c, l) * (if j == 0 { 4.725 } else { 1.937 }) + 0.011
}
fn tap(j: usize, t: usize, c: usize) -> f32 {
    b(code(t, j, c, 0) / 2.)
}
fn coefficient(j: usize, l: usize, p: usize, h: usize, t: usize) -> f32 {
    code(p, j * 8 + h, t, l) * 0.313
}
fn conv(j: usize, l: usize, p: usize, c: usize, global: bool) -> f32 {
    let dynamic = global && j < 2;
    let mut sum = 0.;
    for back in 0..=p.min(3) {
        let weight = if dynamic {
            tap(j, back, c) + b(coefficient(j, l, p, c / D, back))
        } else {
            tap(j, 3 - back, c)
        };
        sum += b(raw(j, l, p - back, c)) * weight;
    }
    b((sum + b(raw(j, l, p, c))) / if dynamic { 3. } else { 5f32.sqrt() })
}
fn expected_kv(j: usize, l: usize, p: usize, global: bool) -> Vec<f32> {
    let mut row = (0..K).map(|c| conv(j, l, p, c, global)).collect::<Vec<_>>();
    for head in row.chunks_exact_mut(D) {
        let squares = head.iter().map(|x| x * x).sum::<f32>();
        let gain = if j == 0 {
            (512f32.sqrt() / (squares.sqrt() + 1e-6)).min(1.)
        } else {
            (squares / D as f32 + 1e-6).sqrt().recip()
        };
        for x in head {
            *x = b(*x * gain)
        }
    }
    row
}

#[test]
fn all_four_histories_speculative_prefix_and_boundary() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for global in [false, true] {
        let capacity = if global { 24 } else { 1024 };
        let mode = if global {
            Attention::Global { capacity: 24 }
        } else {
            Attention::Local
        };
        let mut start = [if global { 8 } else { 1022 }, 0, 3];
        let width = |j: usize| if j < 2 { K } else { W };
        let past: [MlxBuffer; 4] = std::array::from_fn(|j| {
            let w = width(j);
            bf(&d, &[3, 4, w], |i| {
                let l = i / w / 4;
                let slot = i / w % 4;
                let n = start[l];
                let pos = if n < 4 {
                    slot
                } else {
                    n - 4 + (slot + 4 - n % 4) % 4
                };
                if pos < n {
                    raw(j, l, pos, i % w)
                } else {
                    f32::NAN
                }
            })
        });
        let weights: [MlxBuffer; 4] =
            std::array::from_fn(|j| bf(&d, &[4, width(j)], |i| tap(j, i / width(j), i % width(j))));
        let keys = bf(&d, &[3, capacity, 8, D], |_| f32::NAN);
        let values = bf(&d, &[3, capacity, 8, D], |_| f32::NAN);
        let cache = VisitCache {
            keys: &keys,
            values: &values,
            key_history: &past[0],
            value_history: &past[1],
            attention_history: &past[2],
            ffn_history: &past[3],
        };
        for (stride, lengths, accept, boundary) in [
            (8, [8, 4, 0], [5, 2, 0], true),
            (1, [1, 1, 1], [1, 0, 1], false),
        ] {
            let lanes: [Lane; 3] = std::array::from_fn(|l| lane(start[l] as u32, lengths[l]));
            let batch = Batch::new(mode, stride as u32, &lanes).unwrap();
            let n = stride * 3;
            let row = |i: usize| {
                let l = i / stride;
                (l, start[l] + i % stride, i % stride < lengths[l] as usize)
            };
            let projected: [MlxBuffer; 4] = std::array::from_fn(|j| {
                let w = width(j);
                f(&d, &[n, w], |i| {
                    let (l, p, active) = row(i / w);
                    if active {
                        raw(j, l, p, i % w)
                    } else {
                        f32::NAN
                    }
                })
            });
            let coeff: [MlxBuffer; 2] = std::array::from_fn(|j| {
                f(&d, &[n, 8, 4], |i| {
                    let (l, p, active) = row(i / 32);
                    if active {
                        coefficient(j, l, p, i / 4 % 8, i % 4)
                    } else {
                        f32::NAN
                    }
                })
            });
            let dynamic = global.then_some((&coeff[0], &coeff[1]));
            let k = buf(&d, DType::BF16, &[n, 8, D]);
            let v = buf(&d, DType::BF16, &[n, 8, D]);
            let live = f(&d, &[n, W], |i| {
                if row(i / W).2 {
                    code(i / W, 0, i % W, 0) + 0.01371
                } else {
                    f32::NAN
                }
            });
            let saved = f(&d, &[n, W], |_| f32::NAN);
            let residual = f(&d, &[n, W], |_| f32::NAN);
            let out = f(&d, &[n, W], |_| f32::NAN);
            let finish = if boundary {
                Finish::Boundary { save: &saved }
            } else {
                Finish::Attention
            };
            let mut e = d.command_encoder().unwrap();
            let aliased = VisitCache {
                value_history: cache.key_history,
                ..cache
            };
            let try_kv = |e: &mut CommandEncoder,
                          r: &mut KernelRegistry,
                          c: &VisitCache<'_>,
                          dynamic: Option<(&MlxBuffer, &MlxBuffer)>,
                          keys: &MlxBuffer| {
                batch.dispatch_kv(
                    e,
                    r,
                    &d,
                    c,
                    &projected[0],
                    &projected[1],
                    &weights[0],
                    &weights[1],
                    dynamic,
                    keys,
                    &v,
                )
            };
            assert!(try_kv(&mut e, &mut r, &aliased, dynamic, &k).is_err());
            let bad_mode = (!global).then_some((&coeff[0], &coeff[1]));
            assert!(try_kv(&mut e, &mut r, &cache, bad_mode, &k).is_err());
            let premature = keys.slice_view(0, n * K).with_shape(vec![n, 8, D]).unwrap();
            assert!(try_kv(&mut e, &mut r, &cache, dynamic, &premature).is_err());
            batch
                .dispatch_kv(
                    &mut e,
                    &mut r,
                    &d,
                    &cache,
                    &projected[0],
                    &projected[1],
                    &weights[0],
                    &weights[1],
                    dynamic,
                    &k,
                    &v,
                )
                .unwrap();
            batch
                .dispatch_writer(
                    &mut e,
                    &mut r,
                    &d,
                    &cache,
                    &projected[2],
                    &weights[2],
                    &live,
                    finish,
                    &residual,
                )
                .unwrap();
            batch
                .dispatch_writer(
                    &mut e,
                    &mut r,
                    &d,
                    &cache,
                    &projected[3],
                    &weights[3],
                    &residual,
                    Finish::Ffn,
                    &out,
                )
                .unwrap();
            let rows = [&projected[0], &projected[1], &projected[2], &projected[3]];
            assert!(batch
                .dispatch_commit(&mut e, &mut r, &d, &cache, &k, &v, rows, &[0, 0, 2])
                .is_err());
            batch
                .dispatch_commit(&mut e, &mut r, &d, &cache, &k, &v, rows, &accept)
                .unwrap();
            e.commit_and_wait().unwrap();
            for j in 0..2 {
                let mut expected = Vec::new();
                for i in 0..n {
                    let (l, p, active) = row(i);
                    if active {
                        expected.extend(expected_kv(j, l, p, global))
                    } else {
                        expected.extend([0.; K])
                    }
                }
                compare(
                    if j == 0 { "clipped K" } else { "RMS V" },
                    if j == 0 { &k } else { &v },
                    &expected,
                );
            }
            for i in 0..n * W {
                let (l, p, active) = row(i / W);
                let x = if active { fs(&live)[i] } else { 0. };
                if boundary {
                    assert_eq!(fs(&saved)[i], x)
                }
                let a = if active {
                    conv(2, l, p, i % W, global)
                } else {
                    0.
                };
                let partial = if boundary { a } else { x + a };
                let ff = if active {
                    conv(3, l, p, i % W, global)
                } else {
                    0.
                };
                assert_eq!(fs(&residual)[i], partial);
                assert_eq!(fs(&out)[i], b(partial + ff));
            }
            for l in 0..3 {
                for t in 0..stride {
                    let slot = l * capacity + (start[l] + t) % capacity;
                    for (src, dst) in [(&k, &keys), (&v, &values)] {
                        let published = &bs(dst)[slot * K..(slot + 1) * K];
                        if t < accept[l] as usize {
                            let off = (l * stride + t) * K;
                            assert_eq!(published, &bs(src)[off..off + K])
                        } else {
                            assert!(published.iter().all(|x| x.is_nan()))
                        }
                    }
                }
                start[l] += accept[l] as usize;
                for (j, x) in past.iter().enumerate() {
                    let w = width(j);
                    for pos in start[l].saturating_sub(4)..start[l] {
                        for c in 0..w {
                            assert_eq!(
                                bs(x)[(l * 4 + pos % 4) * w + c].to_f32(),
                                b(raw(j, l, pos, c))
                            );
                        }
                    }
                }
            }
        }
    }
    for op in ["kv", "writer", "commit"] {
        origin(&r, &format!("inkling_state_{op}"))
    }
}

#[test]
fn query_clipping_double_round_log_floor_and_last_position() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let lanes = [
        lane(8190, 4),
        lane(8192, 1),
        lane(8800, 2),
        lane(1048575, 1),
    ];
    let n = 16;
    let valid = |row: usize| row % 4 < lanes[row / 4].valid as usize;
    let projection = |dim: usize| {
        f(&d, &[n, H, dim], |i| {
            if !valid(i / H / dim) {
                return f32::NAN;
            }
            match i / dim % H {
                0 => 0.,
                1 => 0.3032,
                _ => code(i / H / dim, i / dim % H, i % dim, 0) * 4.007,
            }
        })
    };
    let q = projection(D);
    let rel = projection(16);
    let qs = bf(&d, &[H, D], |i| 1. + ((i % 5) as f32) / 8.);
    let rs = bf(&d, &[H, 16], |i| 1. - ((i % 5) as f32) / 8.);
    for mode in [Attention::Local, Attention::Global { capacity: 1048576 }] {
        let batch = Batch::new(mode, 4, &lanes).unwrap();
        let query = buf(&d, DType::BF16, q.shape());
        let relative = buf(&d, DType::BF16, rel.shape());
        let mut e = d.command_encoder().unwrap();
        batch
            .dispatch_queries(&mut e, &mut r, &d, &q, &rel, &qs, &rs, &query, &relative)
            .unwrap();
        e.commit_and_wait().unwrap();
        for (input, scale, actual, dim, limit) in [
            (&q, &qs, &query, D, 512f32.sqrt()),
            (&rel, &rs, &relative, 16, 8.),
        ] {
            let mut expected = vec![0.; input.element_count()];
            let mut sensitive = false;
            for row in 0..n {
                if valid(row) {
                    let pos = lanes[row / 4].start + row as u32 % 4;
                    let tau = if mode == Attention::Local {
                        1.
                    } else {
                        1. + 0.1 * ((pos + 1) as f32 / 8192.).max(1.).ln()
                    };
                    for h in 0..H {
                        let values = (0..dim)
                            .map(|j| {
                                b(fs(input)[(row * H + h) * dim + j])
                                    * bs(scale)[h * dim + j].to_f32()
                            })
                            .collect::<Vec<_>>();
                        let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt();
                        let gain = (limit / (norm + 1e-6)).min(1.);
                        for (j, x) in values.iter().enumerate() {
                            let y = b(b(x * gain) * tau);
                            sensitive |= y != b(x * gain * tau);
                            expected[(row * H + h) * dim + j] = y
                        }
                    }
                }
            }
            if mode != Attention::Local {
                assert!(sensitive)
            }
            compare("query/relative", actual, &expected);
            for (i, &x) in expected.iter().enumerate() {
                if i / dim % H == 1 || !valid(i / dim / H) {
                    assert_eq!(bs(actual)[i].to_f32(), x)
                }
            }
        }
    }
    origin(&r, "inkling_state_queries");
}
