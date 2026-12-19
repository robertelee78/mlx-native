//! Production-size primitives, independent serial references and optional sealed B2 replay.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::inkling_state::*;
use mlx_native::{
    CommandEncoder, DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice,
};
use std::time::Instant;

const W: usize = 2304;
const H: usize = 24;
const D: usize = 128;
const K: usize = 1024;
fn b(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
fn buf(d: &MlxDevice, ty: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    d.alloc_buffer(n * ty.size_of() + 32, ty, vec![n])
        .unwrap()
        .slice_view(16, n)
        .with_shape(shape.to_vec())
        .unwrap()
}
fn f(d: &MlxDevice, shape: &[usize], mut fun: impl FnMut(usize) -> f32) -> MlxBuffer {
    let mut t = buf(d, DType::F32, shape);
    for (i, x) in t.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *x = fun(i)
    }
    t
}
fn bf(d: &MlxDevice, shape: &[usize], mut fun: impl FnMut(usize) -> f32) -> MlxBuffer {
    let mut t = buf(d, DType::BF16, shape);
    for (i, x) in t.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
        *x = bf16::from_f32(fun(i))
    }
    t
}
fn fs(x: &MlxBuffer) -> &[f32] {
    x.as_slice().unwrap()
}
fn bs(x: &MlxBuffer) -> &[bf16] {
    x.as_slice().unwrap()
}
fn compare(site: &str, got: &MlxBuffer, want: &[f32]) {
    let mut err = 0f64;
    let mut norm = 0f64;
    let mut peak = 0f64;
    let mut delta = 0f64;
    let mut first = None;
    assert_eq!(want.len(), got.element_count());
    let fp = (got.dtype() == DType::F32).then(|| fs(got));
    let narrow = (got.dtype() == DType::BF16).then(|| bs(got));
    for (i, &y) in want.iter().enumerate() {
        let x = fp.map_or_else(|| narrow.unwrap()[i].to_f32(), |data| data[i]);
        assert!(x.is_finite() && y.is_finite(), "{site} nonfinite at {i}");
        if x.to_bits() != y.to_bits() && first.is_none() {
            first = Some((i, x, y))
        }
        let diff = (x as f64 - y as f64).abs();
        err += diff * diff;
        norm += (y as f64).powi(2);
        peak = peak.max(y.abs() as f64);
        delta = delta.max(diff);
    }
    eprintln!(
        "{site} bitwise_first={first:?} l2={}/{} peak={delta}/{peak}",
        err.sqrt(),
        norm.sqrt()
    );
    assert!(
        err.sqrt() <= 0.006 * norm.sqrt() && delta <= 0.003 * peak,
        "{site}: {first:?}"
    );
}
fn origin(r: &KernelRegistry, name: &str) {
    let id = r.pipeline_identity(name).unwrap();
    let source = matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0" | "false" | "off")
    );
    assert_eq!(
        id.origin,
        if source {
            KernelPipelineOrigin::RuntimeSource
        } else {
            KernelPipelineOrigin::PrecompiledMetallib
        },
        "{name}"
    );
    if name.starts_with("inkling_state_") {
        assert!(id.precise_fp32_math)
    }
}
fn lane(start: u32, valid: u32) -> Lane {
    Lane { start, valid }
}
fn code(pos: usize, h: usize, c: usize, l: usize) -> f32 {
    (((pos * 7 + h * 5 + c * 11 + l * 3) % 31) as f32 - 15.) / 8.
}
struct AttentionCase {
    batch: Batch,
    lanes: Vec<Lane>,
    rows: usize,
    cap: usize,
    local: bool,
    q: MlxBuffer,
    rel: MlxBuffer,
    table: MlxBuffer,
    sink: MlxBuffer,
    gate: MlxBuffer,
    k: MlxBuffer,
    v: MlxBuffer,
    old_k: MlxBuffer,
    old_v: MlxBuffer,
    scratch: Option<MlxBuffer>,
    out: MlxBuffer,
}
impl AttentionCase {
    fn new(d: &MlxDevice, lanes: &[Lane], rows: usize, local: bool) -> Self {
        let cap = if local {
            1024
        } else {
            lanes
                .iter()
                .map(|x| x.start as usize + rows + 2)
                .max()
                .unwrap()
        };
        let batch = Batch::new(
            if local {
                Attention::Local
            } else {
                Attention::Global {
                    capacity: cap as u32,
                }
            },
            rows as u32,
            lanes,
        )
        .unwrap();
        let n = rows * lanes.len();
        let valid = |row: usize| row % rows < lanes[row / rows].valid as usize;
        let old = |key: bool| {
            bf(d, &[lanes.len(), cap, 8, D], |i| {
                let l = i / K / cap;
                let start = lanes[l].start as usize;
                let slot = i / K % cap;
                let pos = if local && start > cap {
                    start - cap + (slot + cap - start % cap) % cap
                } else {
                    slot
                };
                if pos >= start || lanes[l].valid == 0 {
                    return f32::NAN;
                }
                if key {
                    code(pos, i / D % 8, i % D, l) / 4.
                } else {
                    code(pos, i / D % 8, i % D, l)
                }
            })
        };
        let incoming = |key: bool| {
            bf(d, &[n, 8, D], |i| {
                let row = i / K;
                if !valid(row) {
                    return f32::NAN;
                }
                let l = row / rows;
                code(lanes[l].start as usize + row % rows, i / D % 8, i % D, l)
                    / if key { 4. } else { 1. }
            })
        };
        Self {
            batch,
            lanes: lanes.into(),
            rows,
            cap,
            local,
            q: bf(d, &[n, H, D], |i| {
                if valid(i / H / D) {
                    code(i / H / D, i / D % H, i % D, 1)
                } else {
                    f32::NAN
                }
            }),
            rel: bf(d, &[n, H, 16], |i| {
                if valid(i / H / 16) {
                    code(i / H / 16, i / 16 % H, i % 16, 2)
                } else {
                    f32::NAN
                }
            }),
            table: bf(d, &[16, 1024], |i| {
                if i % 1024 == 1023 {
                    if i / 1024 == 1 {
                        8.
                    } else {
                        0.
                    }
                } else {
                    code(i % 1024, i / 1024, 0, 3) / 4.
                }
            }),
            sink: f(d, &[n, H], |i| {
                if valid(i / H) {
                    (i % H) as f32 / 2. - 2.
                } else {
                    f32::NAN
                }
            }),
            gate: f(d, &[n, H, D], |i| {
                if valid(i / H / D) {
                    code(i / H / D, i / D % H, i % D, 3) * 2.17
                } else {
                    f32::NAN
                }
            }),
            k: incoming(true),
            v: incoming(false),
            old_k: old(true),
            old_v: old(false),
            scratch: batch
                .attention_scratch_shape()
                .map(|s| buf(d, DType::F32, &s)),
            out: f(d, &[n, H, D], |_| f32::NAN),
        }
    }
    fn encode(&self, e: &mut CommandEncoder, r: &mut KernelRegistry, d: &MlxDevice) {
        self.batch
            .dispatch_attention(
                e,
                r,
                d,
                &self.q,
                &self.rel,
                &self.table,
                &self.sink,
                &self.gate,
                &self.old_k,
                &self.old_v,
                &self.k,
                &self.v,
                self.scratch.as_ref(),
                &self.out,
            )
            .unwrap();
    }
    fn check(&self) {
        let mut want = vec![0.; self.out.element_count()];
        let q = bs(&self.q);
        let rel = bs(&self.rel);
        let table = bs(&self.table);
        let sink = fs(&self.sink);
        let gate = fs(&self.gate);
        let mut logits = Vec::new();
        for (l, lane) in self.lanes.iter().enumerate() {
            for t in 0..lane.valid as usize {
                let row = l * self.rows + t;
                let end = lane.start as usize + t + 1;
                let begin = if self.local {
                    end.saturating_sub(1024)
                } else {
                    0
                };
                for h in 0..H {
                    let head = row * H + h;
                    logits.clear();
                    for p in begin..end {
                        let dot = (0..D)
                            .map(|i| q[head * D + i].to_f32() * code(p, h / 3, i, l) / 4.)
                            .sum::<f32>();
                        let age = end - 1 - p;
                        let bias = if age < 1024 {
                            b((0..16)
                                .map(|j| {
                                    rel[head * 16 + j].to_f32() * table[j * 1024 + age].to_f32()
                                })
                                .sum())
                        } else {
                            0.
                        };
                        logits.push(b(b(b(dot) * (D as f32).sqrt().recip()) + bias));
                    }
                    logits.push(b(sink[head]));
                    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum = logits.iter().map(|x| (x - max).exp() as f64).sum::<f64>() as f32;
                    for (pos, &x) in (begin..end).zip(&logits) {
                        let prob = b((x - max).exp() / sum);
                        for i in 0..D {
                            want[head * D + i] += prob * code(pos, h / 3, i, l)
                        }
                    }
                    for i in head * D..(head + 1) * D {
                        want[i] = b(b(want[i]) * (1. / (1. + (-b(gate[i])).exp())))
                    }
                }
            }
        }
        compare("gated attention", &self.out, &want);
        for (i, x) in fs(&self.out).chunks_exact(H * D).enumerate() {
            if i % self.rows >= self.lanes[i / self.rows].valid as usize {
                assert!(x.iter().all(|v| *v == 0.))
            }
        }
    }
}
#[test]
fn serial_and_joint_causal_sink_wrap_reach_and_masked_nan() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (lanes, rows, local) in [
        (vec![lane(0, 1)], 1, true),
        (vec![lane(8, 1)], 1, false),
        (
            vec![lane(1023, 8), lane(2049, 2), lane(0, 1), lane(17, 0)],
            8,
            true,
        ),
        (
            vec![lane(1023, 3), lane(2, 1), lane(0, 0), lane(2052, 8)],
            8,
            false,
        ),
        (vec![lane(8192, 1)], 1, false),
    ] {
        let a = AttentionCase::new(&d, &lanes, rows, local);
        let mut e = d.command_encoder().unwrap();
        a.encode(&mut e, &mut r, &d);
        e.commit_and_wait().unwrap();
        a.check();
    }
    origin(&r, "inkling_state_attention");
}

#[test]
fn prompt_check_ignores_inactive_planes_and_preserves_other_status_bits() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let rows = 60;
    let batch = Batch::new(Attention::Local, rows, &[lane(0, rows)]).unwrap();
    let n = rows as usize;
    let mut status = buf(&d, DType::U32, &[1]);
    let mut planes = [1, 1, 3, 4].map(|k| f(&d, &[n * k, W], |_| -f32::MAX));
    for (plane, query, value) in [
        (0, 0, f32::INFINITY),
        (1, 0, -f32::INFINITY),
        (2, 0, f32::NAN),
        (2, 2, -f32::NAN),
        (3, 3, f32::from_bits(0xff80_0001)),
    ] {
        let pos = (query + 1) * n * W - 1;
        planes[plane].as_mut_slice::<f32>().unwrap()[pos] = value;
        for (queries, msg) in [
            (0, false),
            (1, false),
            (3, false),
            (0, true),
            (1, true),
            (3, true),
        ] {
            let mut e = d.command_encoder().unwrap();
            status.as_mut_slice::<u32>().unwrap()[0] = 5;
            batch
                .dispatch_prompt_check(
                    &mut e,
                    &mut r,
                    &d,
                    &planes[0],
                    &planes[1],
                    (queries != 0).then_some((&planes[2], queries)),
                    msg.then_some(&planes[3]),
                    &status,
                )
                .unwrap();
            e.commit_and_wait().unwrap();
            let active = plane < 2 || (plane == 2 && query < queries) || (plane == 3 && msg);
            assert_eq!(
                status.as_slice::<u32>().unwrap()[0],
                if active { 7 } else { 5 }
            );
        }
        planes[plane].as_mut_slice::<f32>().unwrap()[pos] = -f32::MAX;
    }
    origin(&r, "inkling_state_prompt_check");
}

// The masked second lane forces the general reduction. The first lane has
// identical inputs including unused cache poisoned with NaNs. Head zero ties
// the sink; head one has a dominant sink that underflows the PV weights.
fn compare_attention(d: &MlxDevice, r: &mut KernelRegistry, live: Lane, rows: usize, local: bool) {
    let mut single = AttentionCase::new(d, &[live], rows, local);
    if !local && live.valid as usize == rows {
        let mode = Attention::Global {
            capacity: single.cap as u32,
        };
        single.batch = Batch::serial_tile(mode, live).unwrap();
    }
    let mut joint = AttentionCase::new(d, &[live, lane(0, 0)], rows, local);
    for case in [&mut single, &mut joint] {
        for row in 0..live.valid as usize {
            let h = row * H;
            case.q.as_mut_slice::<bf16>().unwrap()[h * D..(h + 1) * D].fill(bf16::ZERO);
            case.rel.as_mut_slice::<bf16>().unwrap()[h * 16..(h + 1) * 16].fill(bf16::ZERO);
            case.sink.as_mut_slice::<f32>().unwrap()[h..h + 2].copy_from_slice(&[0., 256.]);
        }
    }
    let mut e = d.command_encoder().unwrap();
    single.encode(&mut e, r, d);
    joint.encode(&mut e, r, d);
    e.commit_and_wait().unwrap();
    let expected = &fs(&joint.out)[..rows * H * D];
    assert!(expected.iter().all(|v| v.is_finite()));
    assert_eq!(
        fs(&single.out)
            .iter()
            .zip(expected)
            .position(|(a, b)| a.to_bits() != b.to_bits()),
        None,
        "rows={rows} {live:?} local={local}"
    );
}

#[test]
fn short_attention_matches_padded_batch_bitwise_at_stripe_and_tile_edges() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for local in [true, false] {
        for keys in [1, 7, 8, 9, 31, 32, 33, 127, 128, 129, 255, 256, 257] {
            compare_attention(&d, &mut r, lane(keys - 1, 1), 1, local);
        }
        for rows in [2, 7, 32, 33, 127, 128, 129] {
            compare_attention(&d, &mut r, lane(0, rows), rows as usize, local);
        }
        compare_attention(&d, &mut r, lane(1, 128), 128, local);
        compare_attention(&d, &mut r, lane(0, 127), 128, local);
    }
    origin(&r, "inkling_state_attention_short");
    origin(&r, "inkling_state_attention_fresh");
    origin(&r, "inkling_state_attention");
}

#[test]
fn dense_tile_preserves_serial_reduction_after_the_first_key_block() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mode = Attention::Global { capacity: 1 << 20 };
    assert!(Batch::serial_tile(mode, lane(1023, 2)).is_err());
    assert!(Batch::serial_tile(mode, lane(2047, 2)).is_err());
    assert!(Batch::serial_tile(mode, lane(1 << 20, 1)).is_err());
    assert!(Batch::serial_tile(mode, lane(0, 0)).is_err());
    for (start, rows) in [(1024, 33), (8192, 9), (65536, 2)] {
        let input = lane(start, rows);
        let mut a = AttentionCase::new(&d, &[input], rows as usize, false);
        a.batch = Batch::serial_tile(
            Attention::Global {
                capacity: a.cap as u32,
            },
            input,
        )
        .unwrap();
        let shape = a.batch.attention_scratch_shape().unwrap();
        a.scratch = Some(buf(&d, DType::F32, &shape));
        let mut e = d.command_encoder().unwrap();
        a.encode(&mut e, &mut r, &d);
        e.commit_and_wait().unwrap();
        a.check();

        // Replay the ordinary decoder with exactly the query and history
        // visible at each step, leaving future KV slots poisoned.
        let mode = Attention::Global {
            capacity: a.cap as u32,
        };
        let scratch = buf(&d, DType::F32, &[1, H, shape[2], 130]);
        let out = buf(&d, DType::F32, &[1, H, D]);
        for i in 0..a.rows {
            let row = |x: &MlxBuffer| {
                let n = x.element_count() / a.rows;
                let mut dims = x.shape().to_vec();
                dims[0] = 1;
                x.slice_view((i * n * x.dtype().size_of()) as u64, n)
                    .with_shape(dims)
                    .unwrap()
            };
            let batch = Batch::new(mode, 1, &[lane(start + i as u32, 1)]).unwrap();
            let (k, v) = (row(&a.k), row(&a.v));
            let mut e = d.command_encoder().unwrap();
            batch
                .dispatch_attention(
                    &mut e,
                    &mut r,
                    &d,
                    &row(&a.q),
                    &row(&a.rel),
                    &a.table,
                    &row(&a.sink),
                    &row(&a.gate),
                    &a.old_k,
                    &a.old_v,
                    &k,
                    &v,
                    Some(&scratch),
                    &out,
                )
                .unwrap();
            e.commit_and_wait().unwrap();
            let expected = &fs(&a.out)[i * H * D..(i + 1) * H * D];
            assert_eq!(
                fs(&out)
                    .iter()
                    .zip(expected)
                    .position(|(x, y)| x.to_bits() != y.to_bits()),
                None,
                "serial mismatch at start={start} row={i}"
            );
            let offset = (start as usize + i) * K;
            for (cache, incoming) in [(&mut a.old_k, &k), (&mut a.old_v, &v)] {
                cache.as_mut_slice::<bf16>().unwrap()[offset..offset + K]
                    .copy_from_slice(bs(incoming));
            }
        }
    }
    origin(&r, "inkling_state_attention");
}

#[test]
#[ignore = "bounded Metal resource and latency evidence"]
fn attention_cost() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (local, start, rows, lanes) in [
        (true, 4096, 1, 1),
        (true, 4096, 8, 4),
        (false, 8192, 1, 1),
        (false, 8192, 8, 4),
    ] {
        let prep = Instant::now();
        let a = AttentionCase::new(&d, &vec![lane(start, rows); lanes], rows as usize, local);
        let bytes = a.scratch.as_ref().map_or(0, |b| b.data_byte_len());
        assert!(bytes <= H * 64 * 130 * 4);
        eprintln!("local={local} lanes={lanes} rows={rows} start={start} preparation_us={} cache_bytes={} scratch_bytes={bytes}",prep.elapsed().as_micros(),lanes*a.cap*K*4);
        let mut samples = Vec::new();
        for trial in 0..=6 {
            let sample = timed(&d, if bytes == 0 { 1 } else { 3 }, |e| {
                a.encode(e, &mut r, &d)
            });
            if trial != 0 {
                samples.push(sample)
            }
        }
        origin(&r, "inkling_state_attention");
        report(&samples);
        assert!(fs(&a.out).iter().all(|v| v.is_finite()));
    }
}

#[path = "inkling_state/carry.rs"]
mod carry;
#[path = "inkling_state/depth.rs"]
mod depth;
#[path = "inkling_state/head.rs"]
mod head;
#[path = "inkling_state/ordered.rs"]
mod ordered_cases;
#[path = "inkling_state/replay.rs"]
mod replay;

#[test]
fn sink_is_not_a_value_and_distant_global_key_has_zero_bias() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut a = AttentionCase::new(&d, &[lane(1024, 1)], 1, false);
    a.q.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
    for (i, x) in a.rel.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
        *x = bf16::from_f32(if i % 16 == 0 { 1. } else { 0. })
    }
    for (i, x) in a
        .table
        .as_mut_slice::<bf16>()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *x = bf16::from_f32(match i {
            0 => 4f32.ln(),
            1023 => 0.,
            _ => -80.,
        })
    }
    a.sink.as_mut_slice::<f32>().unwrap().fill(2f32.ln());
    a.gate.as_mut_slice::<f32>().unwrap().fill(100.);
    for (i, x) in a
        .old_v
        .as_mut_slice::<bf16>()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *x = bf16::from_f32(if i / K >= 1024 {
            f32::NAN
        } else if i / K < 2 && i / K == i % D {
            1.
        } else {
            0.
        });
    }
    for (i, x) in a.v.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
        *x = bf16::from_f32(if i % D == 2 { 1. } else { 0. })
    }
    let mut e = d.command_encoder().unwrap();
    a.encode(&mut e, &mut r, &d);
    e.commit_and_wait().unwrap();
    let current = b(4f32.ln()).exp();
    let z = 2. + current + b(2f32.ln()).exp();
    for head in fs(&a.out).chunks_exact(D) {
        assert_eq!(&head[..3], &[b(1. / z), b(1. / z), b(current / z)]);
        assert!(head[3..].iter().all(|x| *x == 0.));
    }
}

#[test]
fn rejected_shapes_offsets_aliases_and_cursors_leave_admitted_route_usable() {
    assert!(Batch::new(Attention::Global { capacity: 1024 }, 1, &[lane(1024, 1)]).is_err());
    for lanes in [
        vec![],
        vec![lane(0, 1); 5],
        vec![lane(u32::MAX, 1)],
        vec![lane(0, 2)],
        vec![lane(0, 0)],
        vec![lane(1048576, 1)],
    ] {
        assert!(Batch::new(Attention::Local, 1, &lanes).is_err());
    }
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let a = AttentionCase::new(&d, &[lane(1, 1)], 1, true);
    let mut e = d.command_encoder().unwrap();
    let bad = |e: &mut CommandEncoder, r: &mut KernelRegistry, q: &MlxBuffer, out: &MlxBuffer| {
        a.batch.dispatch_attention(
            e, r, &d, q, &a.rel, &a.table, &a.sink, &a.gate, &a.old_k, &a.old_v, &a.k, &a.v, None,
            out,
        )
    };
    assert!(bad(&mut e, &mut r, &a.gate, &a.out).is_err());
    assert!(bad(&mut e, &mut r, &a.q, &a.gate).is_err());
    let wrong = a.q.clone().with_shape(vec![H, D]).unwrap();
    assert!(bad(&mut e, &mut r, &wrong, &a.out).is_err());
    let root = buf(&d, DType::F32, &[H * D + 1]);
    let shifted = root.slice_view(2, H * D).with_shape(vec![1, H, D]).unwrap();
    assert!(bad(&mut e, &mut r, &a.q, &shifted).is_err());
    let bad_scratch = buf(&d, DType::F32, &[1, 24, 1, 130]);
    assert!(a
        .batch
        .dispatch_attention(
            &mut e,
            &mut r,
            &d,
            &a.q,
            &a.rel,
            &a.table,
            &a.sink,
            &a.gate,
            &a.old_k,
            &a.old_v,
            &a.k,
            &a.v,
            Some(&bad_scratch),
            &a.out
        )
        .is_err());
    a.encode(&mut e, &mut r, &d);
    e.commit_and_wait().unwrap();
    a.check();
}

fn timed(d: &MlxDevice, dispatches: u64, mut work: impl FnMut(&mut CommandEncoder)) -> (f64, f64) {
    let before = (
        mlx_native::dispatch_count(),
        mlx_native::commit_count(),
        mlx_native::sync_count(),
    );
    let t = Instant::now();
    let mut e = d.command_encoder().unwrap();
    work(&mut e);
    let (s, end) = e.commit_wait_with_gpu_time().unwrap();
    let wall = t.elapsed().as_secs_f64() * 1e6;
    let gpu = (end - s) * 1e6;
    let counts = (
        mlx_native::dispatch_count() - before.0,
        mlx_native::commit_count() - before.1,
        mlx_native::sync_count() - before.2,
    );
    assert_eq!(
        counts,
        (dispatches, 1, 1),
        "run evidence with --test-threads=1"
    );
    assert!(gpu > 0.);
    eprintln!("dispatches_commits_waits={counts:?} wall_us={wall} gpu_us={gpu}");
    (wall, gpu)
}
fn report(samples: &[(f64, f64)]) {
    for gpu in [false, true] {
        let mut x = samples
            .iter()
            .map(|&(a, b)| if gpu { b } else { a })
            .collect::<Vec<_>>();
        x.sort_by(f64::total_cmp);
        eprintln!(
            "{} min/median/max us = {} / {} / {}",
            if gpu { "GPU" } else { "wall" },
            x[0],
            (x[2] + x[3]) / 2.,
            x[5]
        );
    }
}

#[test]
#[ignore = "bounded fused state resource and latency evidence"]
fn state_cost() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (lanes, stride) in [(1, 1), (4, 2)] {
        let prep = Instant::now();
        let n = lanes * stride;
        let batch = Batch::new(
            Attention::Global { capacity: 32 },
            stride as u32,
            &vec![lane(8, stride as u32); lanes],
        )
        .unwrap();
        let raw = |shape: &[usize]| f(&d, shape, |i| code(i / 128, 0, i, 2));
        let weight = |shape: &[usize]| bf(&d, shape, |i| code(i / 128, 1, i, 1) * 0.03125);
        let dest = |shape: &[usize]| buf(&d, DType::F32, shape);
        let old_k = weight(&[lanes, 32, 8, D]);
        let old_v = weight(&[lanes, 32, 8, D]);
        let history = [K, K, W, W].map(|w| weight(&[lanes, 4, w]));
        let cache = VisitCache {
            keys: &old_k,
            values: &old_v,
            key_history: &history[0],
            value_history: &history[1],
            attention_history: &history[2],
            ffn_history: &history[3],
        };
        let projected = [K, K, W, W].map(|w| raw(&[n, w]));
        let taps = [K, K, W, W].map(|w| weight(&[4, w]));
        let k = buf(&d, DType::BF16, &[n, 8, D]);
        let v = buf(&d, DType::BF16, &[n, 8, D]);
        let coeff = raw(&[n, 8, 4]);
        let q = raw(&[n, H, D]);
        let rel = raw(&[n, H, 16]);
        let qs = weight(&[H, D]);
        let rs = weight(&[H, 16]);
        let query = buf(&d, DType::BF16, q.shape());
        let relative = buf(&d, DType::BF16, rel.shape());
        let live = raw(&[n, W]);
        let blocks = raw(&[2, n, W]);
        let later = raw(&[1, n, W]);
        let prev = raw(&[n, W]);
        let attn_query = raw(&[3, W]);
        let msg_query = raw(&[4, W]);
        let mlp_query = raw(&[1, W]);
        let norm = weight(&[3, W]);
        let post = weight(&[1, W]);
        let state = dest(&[3, n, W]);
        let messages = dest(&[4, n, W]);
        let partial = dest(&[n, W]);
        let output = dest(&[n, W]);
        let mlp = dest(&[1, n, W]);
        let inputs = dest(&[3, n, W]);
        let mlp_input = dest(&[1, n, W]);
        let down = weight(&[3, 64, 2 * W]);
        let up = weight(&[3, 2 * W, 64]);
        let pair = dest(&[3, n, 2 * W]);
        let mid = dest(&[3, n, 64]);
        let qkv = messages
            .slice_view(0, 3 * n * W)
            .with_shape(vec![3, n, W])
            .unwrap();
        let fourth = messages
            .slice_view((3 * n * W * 4) as u64, n * W)
            .with_shape(vec![1, n, W])
            .unwrap();
        let md = weight(&[1, 64, 2 * W]);
        let mu = weight(&[1, 2 * W, 64]);
        let mp = pair
            .slice_view(0, n * 2 * W)
            .with_shape(vec![1, n, 2 * W])
            .unwrap();
        let mm = mid
            .slice_view(0, n * 64)
            .with_shape(vec![1, n, 64])
            .unwrap();
        let gates = Messages {
            mixed: &qkv,
            down: &down,
            forget_gain: &up,
            pair: &pair,
            mid: &mid,
        };
        let last = Messages {
            mixed: &fourth,
            down: &md,
            forget_gain: &mu,
            pair: &mp,
            mid: &mm,
        };
        let accepted = vec![1; lanes];
        eprintln!("state excluding attention lanes={lanes} stride={stride} prep_us={} gate_weight_bytes={} gate_scratch_bytes={} history_bytes={} kv_bytes={}",prep.elapsed().as_micros(),down.data_byte_len()+up.data_byte_len()+md.data_byte_len()+mu.data_byte_len(),pair.data_byte_len()+mid.data_byte_len(),history.iter().map(|x|x.data_byte_len()).sum::<usize>(),old_k.data_byte_len()+old_v.data_byte_len());
        let mut samples = Vec::new();
        for trial in 0..=6 {
            let sample = timed(&d, 16, |e| {
                batch
                    .dispatch_depth(e, &mut r, &d, Some(&blocks), &live, &attn_query, &state)
                    .unwrap();
                batch
                    .dispatch_depth(e, &mut r, &d, Some(&later), &prev, &msg_query, &messages)
                    .unwrap();
                batch
                    .dispatch_inputs(e, &mut r, &d, &state, &norm, Some(&gates), &inputs)
                    .unwrap();
                batch
                    .dispatch_queries(e, &mut r, &d, &q, &rel, &qs, &rs, &query, &relative)
                    .unwrap();
                batch
                    .dispatch_kv(
                        e,
                        &mut r,
                        &d,
                        &cache,
                        &projected[0],
                        &projected[1],
                        &taps[0],
                        &taps[1],
                        Some((&coeff, &coeff)),
                        &k,
                        &v,
                    )
                    .unwrap();
                batch
                    .dispatch_writer(
                        e,
                        &mut r,
                        &d,
                        &cache,
                        &projected[2],
                        &taps[2],
                        &live,
                        Finish::Attention,
                        &partial,
                    )
                    .unwrap();
                batch
                    .dispatch_depth(e, &mut r, &d, Some(&blocks), &partial, &mlp_query, &mlp)
                    .unwrap();
                batch
                    .dispatch_inputs(e, &mut r, &d, &mlp, &post, Some(&last), &mlp_input)
                    .unwrap();
                batch
                    .dispatch_writer(
                        e,
                        &mut r,
                        &d,
                        &cache,
                        &projected[3],
                        &taps[3],
                        &partial,
                        Finish::Ffn,
                        &output,
                    )
                    .unwrap();
                batch
                    .dispatch_commit(
                        e,
                        &mut r,
                        &d,
                        &cache,
                        &k,
                        &v,
                        [&projected[0], &projected[1], &projected[2], &projected[3]],
                        &accepted,
                    )
                    .unwrap();
            });
            if trial != 0 {
                samples.push(sample)
            }
        }
        for op in ["depth", "queries", "kv", "norm", "writer", "commit"] {
            origin(&r, &format!("inkling_state_{op}"))
        }
        report(&samples);
        assert!(fs(&output).iter().all(|x| x.is_finite()));
    }
}

#[test]
fn ffn_commit_matches_separate_at_history_and_local_wrap() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let taps = bf(&d, &[4, W], |i| (1 + i / W) as f32 / 9.);
    let live = f(&d, &[1, W], |i| (i % 17) as f32 / 31.);
    let out = [0, 1].map(|_| buf(&d, DType::F32, &[1, W]));
    for (mode, capacity) in [
        (Attention::Local, 1024),
        (Attention::Global { capacity: 1029 }, 1029),
    ] {
        let planes = [0, 1].map(|_| [0, 1].map(|_| bf(&d, &[1, capacity, 8, D], |_| -7.)));
        let hist = [0, 1].map(|_| [K, K, W, W].map(|w| bf(&d, &[1, 4, w], |i| (i / w + 1) as f32)));
        let cache = [0, 1].map(|i| VisitCache {
            keys: &planes[i][0],
            values: &planes[i][1],
            key_history: &hist[i][0],
            value_history: &hist[i][1],
            attention_history: &hist[i][2],
            ffn_history: &hist[i][3],
        });
        for pos in (0..6).chain(1020..1029) {
            let batch = Batch::new(mode, 1, &[lane(pos, 1)]).unwrap();
            let kv = [0, 1].map(|j| bf(&d, &[1, 8, D], |i| code(pos as usize, j, i, 0)));
            let raw =
                [K, K, W, W].map(|w| f(&d, &[1, w], |i| ((i + pos as usize) % 41) as f32 / 23.));
            let mut e = d.command_encoder().unwrap();
            if pos == 0 {
                let multi = Batch::new(mode, 2, &[lane(0, 1)]).unwrap();
                e.start_capture();
                for (bad, dst) in [(&multi, &out[1]), (&batch, &raw[2])] {
                    assert!(bad
                        .dispatch_ffn_commit(
                            &mut e,
                            &mut r,
                            &d,
                            &cache[1],
                            &kv[0],
                            &kv[1],
                            raw.each_ref(),
                            &taps,
                            &live,
                            dst
                        )
                        .is_err());
                }
                assert!(e.take_capture().unwrap().is_empty());
            }
            batch
                .dispatch_writer(
                    &mut e,
                    &mut r,
                    &d,
                    &cache[0],
                    &raw[3],
                    &taps,
                    &live,
                    Finish::Ffn,
                    &out[0],
                )
                .unwrap();
            batch
                .dispatch_commit(
                    &mut e,
                    &mut r,
                    &d,
                    &cache[0],
                    &kv[0],
                    &kv[1],
                    raw.each_ref(),
                    &[1],
                )
                .unwrap();
            batch
                .dispatch_ffn_commit(
                    &mut e,
                    &mut r,
                    &d,
                    &cache[1],
                    &kv[0],
                    &kv[1],
                    raw.each_ref(),
                    &taps,
                    &live,
                    &out[1],
                )
                .unwrap();
            e.commit_and_wait().unwrap();
            assert_eq!(fs(&out[0]), fs(&out[1]));
            for j in 0..4 {
                assert_eq!(bs(&hist[0][j]), bs(&hist[1][j]));
            }
        }
        for j in 0..2 {
            assert_eq!(bs(&planes[0][j]), bs(&planes[1][j]));
        }
    }
}

#[test]
fn shared_weights_distinct_visit_rings_and_oversized_chunk() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let storage = || {
        let planes = [0, 1].map(|_| bf(&d, &[1, 1024, 8, D], |_| -5.));
        let history = [K, K, W, W].map(|w| bf(&d, &[1, 4, w], |_| -7.));
        (planes, history)
    };
    let (first, fh) = storage();
    let (second, sh) = storage();
    let pass1 = VisitCache {
        keys: &first[0],
        values: &first[1],
        key_history: &fh[0],
        value_history: &fh[1],
        attention_history: &fh[2],
        ffn_history: &fh[3],
    };
    let pass2 = VisitCache {
        keys: &second[0],
        values: &second[1],
        key_history: &sh[0],
        value_history: &sh[1],
        attention_history: &sh[2],
        ffn_history: &sh[3],
    };
    let rows = 1027;
    let batch = Batch::new(Attention::Local, rows as u32, &[lane(0, rows as u32)]).unwrap();
    let kv = [0, 1].map(|j| bf(&d, &[rows, 8, D], |i| code(i / K, j, i % K, 0)));
    let raw = [K, K, W, W].map(|w| f(&d, &[rows, w], |i| code(i / w, w, i % w, 0)));
    let mut e = d.command_encoder().unwrap();
    batch
        .dispatch_commit(
            &mut e,
            &mut r,
            &d,
            &pass1,
            &kv[0],
            &kv[1],
            [&raw[0], &raw[1], &raw[2], &raw[3]],
            &[rows as u32],
        )
        .unwrap();
    let next = Batch::new(Attention::Local, 1, &[lane(rows as u32, 1)]).unwrap();
    let query = buf(&d, DType::F32, &[1, W]);
    let taps = bf(&d, &[4, W], |i| if i / W == 2 { 1. } else { 0. });
    let result = [0, 1].map(|_| buf(&d, DType::F32, &[1, W]));
    for (visit, out) in [(&pass1, &result[0]), (&pass2, &result[1])] {
        next.dispatch_writer(
            &mut e,
            &mut r,
            &d,
            visit,
            &query,
            &taps,
            &query,
            Finish::Attention,
            out,
        )
        .unwrap();
    }
    e.commit_and_wait().unwrap();
    for j in 0..2 {
        let old = bs(&first[j]);
        let src = bs(&kv[j]);
        for pos in rows - 1024..rows {
            let start = pos % 1024 * K;
            assert_eq!(&old[start..start + K], &src[pos * K..(pos + 1) * K]);
        }
        assert!(bs(&second[j]).iter().all(|v| v.to_f32() == -5.));
    }
    for plane in &sh {
        assert!(bs(plane).iter().all(|v| v.to_f32() == -7.))
    }
    for c in 0..W {
        assert_eq!(fs(&result[0])[c], b(code(rows - 1, W, c, 0) / 5f32.sqrt()));
        assert_eq!(fs(&result[1])[c], b(-7. / 5f32.sqrt()));
    }
}
