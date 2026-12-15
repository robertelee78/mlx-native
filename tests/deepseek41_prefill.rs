//! Sparse prefill on real-width, offset views. Scalar oracle, no device scores.
#![cfg(target_vendor = "apple")]

use half::{bf16, f16};
use mlx_native::ops::deepseek41_attention::DeepSeek41AttentionParams;
use mlx_native::ops::deepseek41_prefill::{
    dispatch_deepseek41_prefill, register, DeepSeek41PrefillRoute as Route,
};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

#[path = "deepseek41_prefill/flash_ab.rs"]
mod flash_ab;

const H: usize = 64;
const D: usize = 512;
const W: usize = 128;
const K: usize = 512;
const STICKY: u32 = 0x80;

fn view(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let root = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    root.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

fn half(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

// Each key carries a signature beyond the dot product, including both ends
// of the rotated tail. Only live rows should ever be fetched.
fn key(row: &mut [bf16], id: usize, compressed: bool) {
    let sign = if compressed { -1.0 } else { 1.0 };
    let value = sign * (id % 11 + 1) as f32;
    row.fill(bf16::from_f32(value * 0.125));
    row[0] = bf16::from_f32(if compressed {
        if id == 17 {
            7.15625
        } else {
            2.84375
        }
    } else {
        (id % 5) as f32 * 0.25 - 1.
    });
    row[1] = bf16::from_f32(value * 0.375);
    row[447] = bf16::from_f32(-value);
    row[448] = bf16::from_f32(3.25 + value);
    row[449] = bf16::from_f32(2.375 - value * 0.125);
    row[510] = bf16::from_f32(value * 0.5);
    row[511] = bf16::from_f32(1.625);
}

struct Case {
    p: DeepSeek41AttentionParams,
    floor: u32,
    k: u32,
    q: MlxBuffer,
    slab: MlxBuffer,
    window: MlxBuffer,
    sinks: MlxBuffer,
    picks: Option<MlxBuffer>,
    phases: MlxBuffer,
}

impl Case {
    fn new(device: &MlxDevice, start: usize, rows: usize, floor: usize, ratio: usize) -> Self {
        let count = (start + rows).checked_div(ratio).unwrap_or(0);
        let k = count.min(K);
        let p = DeepSeek41AttentionParams {
            start_pos: start as u32,
            window_offset: 7,
            compressed_offset: 141,
            ratio: ratio as u32,
        };
        let mut slab = view(device, DType::BF16, &[1, 141 + count, D]);
        let data = slab.as_mut_slice::<bf16>().unwrap();
        data.fill(bf16::NAN);
        for pos in floor.max(start.saturating_sub(W - 1))..start {
            key(&mut data[(7 + pos % W) * D..][..D], pos, false);
        }
        for id in 0..count {
            key(&mut data[(141 + id) * D..][..D], id, true);
        }
        let mut window = view(device, DType::BF16, &[1, rows, D]);
        for (i, kv) in window
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(D)
            .enumerate()
        {
            key(kv, start + i, false);
        }
        let picks = (k != 0).then(|| {
            let mut top = view(device, DType::I32, &[1, rows, K]);
            for (i, row) in top
                .as_mut_slice::<i32>()
                .unwrap()
                .chunks_exact_mut(K)
                .enumerate()
            {
                row.fill(i32::MAX); // Poison outside logical K.
                row[..k].fill(-1);
                let visible = (start + i + 1) / ratio;
                for (j, id) in [(0, 1), (63, 0), (127, 9), (128, 17), (191, 2), (511, 5)] {
                    if j < k && id < visible {
                        row[j] = id as i32;
                    }
                }
                if k % 64 != 0 && visible != 0 {
                    row[k - 1] = (visible - 1) as i32;
                }
            }
            top
        });
        let mut q = view(device, DType::BF16, &[1, rows, H, D]);
        for (i, query) in q
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(D)
            .enumerate()
        {
            query[0] = bf16::from_f32(9.1875 + (i % 4) as f32 * 3.);
            query[1] = bf16::from_f32(-0.40625);
            query[447] = bf16::from_f32(-0.03125);
            query[511] = bf16::from_f32(0.125);
        }
        let mut sinks = view(device, DType::F32, &[H]);
        for (h, sink) in sinks.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *sink = [-0.625, 1.125, 7.375, 0.125][h % 4];
        }
        let mut phases = view(device, DType::F32, &[rows, 64]);
        for (i, pair) in phases
            .as_mut_slice::<f32>()
            .unwrap()
            .chunks_exact_mut(2)
            .enumerate()
        {
            pair.copy_from_slice(if (i + i / 32) % 2 == 0 {
                &[0.6, 0.8]
            } else {
                &[0.8, 0.6]
            });
        }
        Self {
            p,
            floor: floor as u32,
            k: k as u32,
            q,
            slab,
            window,
            sinks,
            picks,
            phases,
        }
    }

    fn run(
        &self,
        device: &MlxDevice,
        reg: &mut KernelRegistry,
        route: Route,
        bad: bool,
    ) -> Vec<f32> {
        let mut run = |ty| {
            let mut flag = view(device, DType::U32, &[1]);
            flag.as_mut_slice::<u32>().unwrap()[0] = STICKY;
            let mut output = view(device, ty, self.q.shape());
            if ty == DType::BF16 {
                output.as_mut_slice::<bf16>().unwrap().fill(bf16::NAN);
            } else {
                output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            }
            let mut enc = device.command_encoder().unwrap();
            dispatch_deepseek41_prefill(
                &mut enc,
                reg,
                device,
                &self.q,
                &self.slab,
                &self.window,
                &self.sinks,
                self.picks.as_ref(),
                &self.phases,
                &flag,
                &output,
                &self.p,
                self.floor,
                self.k,
                route,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(flag.as_slice::<u32>().unwrap()[0], STICKY | u32::from(bad));
            output
        };
        let full = run(DType::F32);
        let compact = run(DType::BF16);
        let expected = full.as_slice::<f32>().unwrap();
        for (&x, &y) in compact.as_slice::<bf16>().unwrap().iter().zip(expected) {
            assert_eq!(x.to_f32().to_bits(), y.to_bits());
        }
        expected.to_vec()
    }

    fn check(&self, device: &MlxDevice, reg: &mut KernelRegistry, route: Route) -> Vec<f32> {
        let actual = self.run(device, reg, route, false);
        let slab = self.slab.as_slice::<bf16>().unwrap();
        let mut ring: Vec<_> = slab[7 * D..].chunks_exact(D).take(W).collect();
        for (i, kv) in self
            .window
            .as_slice::<bf16>()
            .unwrap()
            .chunks_exact(D)
            .enumerate()
        {
            let t = self.p.start_pos as usize + i;
            ring[t % W] = kv;
            let mut blocks = vec![Vec::new()];
            for pos in (self.floor as usize).max(t.saturating_sub(W - 1))..=t {
                blocks[0].push(ring[pos % W]);
            }
            if let Some(top) = &self.picks {
                for tile in top.as_slice::<i32>().unwrap()[i * K..][..self.k as usize].chunks(W) {
                    blocks.push(
                        tile.iter()
                            .filter(|&&id| id >= 0)
                            .map(|&id| &slab[(141 + id as usize) * D..][..D])
                            .collect(),
                    );
                }
            }
            for h in 0..H {
                let at = (i * H + h) * D;
                let expected = oracle(
                    &blocks,
                    &self.q.as_slice::<bf16>().unwrap()[at..][..D],
                    self.sinks.as_slice::<f32>().unwrap()[h],
                    &self.phases.as_slice::<f32>().unwrap()[64 * i..][..64],
                    route,
                );
                for (d, &x) in expected.iter().enumerate() {
                    assert_eq!(actual[at + d], x, "{route:?} t={t} h={h} d={d}");
                }
            }
        }
        actual
    }
}

fn oracle(blocks: &[Vec<&[bf16]>], q: &[bf16], sink: f32, phase: &[f32], route: Route) -> [f32; D] {
    let wide = route == Route::Wide;
    let scale = (D as f32).sqrt().recip();
    let dot = |key: &&[bf16]| {
        let mut dot = 0.;
        for (a, b) in q.iter().zip(*key) {
            let (mut a, mut b) = (a.to_f32(), b.to_f32());
            if wide {
                a = half(a / 32.);
                b = half(b);
            }
            dot = a.mul_add(b, dot);
        }
        dot
    };
    let score = |key: &&[bf16]| {
        let dot = dot(key);
        if wide {
            half(dot) * (scale * 32.)
        } else {
            dot * scale
        }
    };
    let mut out = [0.; D];
    if route == Route::FlashGrouped {
        let (mut peak, mut mass) = (sink, 1.);
        for block in blocks {
            let next = block.iter().map(score).fold(peak, f32::max);
            let rescale = (peak - next).exp();
            peak = next;
            out.iter_mut().for_each(|v| *v *= rescale);
            let mut extra = 0.;
            for kv in block {
                let e = dot(kv).mul_add(scale, -peak).exp();
                extra += e;
                for (v, x) in out.iter_mut().zip(*kv) {
                    *v = half(e).mul_add(x.to_f32(), *v);
                }
            }
            mass = mass * rescale + extra;
        }
        out.iter_mut().for_each(|v| *v *= mass.recip());
    } else {
        let peak = blocks.iter().flatten().map(score).fold(sink, f32::max);
        let weight = |key| (score(key) - peak).exp();
        let sum = blocks.iter().flatten().map(weight).sum::<f32>() + (sink - peak).exp();
        let mut compressed = [0.; D];
        for (b, block) in blocks.iter().enumerate() {
            for kv in block {
                let p = half(weight(kv) * sum.recip());
                let dst = if wide && b > 0 {
                    &mut compressed
                } else {
                    &mut out
                };
                for (v, x) in dst.iter_mut().zip(*kv) {
                    *v = p.mul_add(if wide { half(x.to_f32()) } else { x.to_f32() }, *v);
                }
            }
        }
        if wide {
            for (v, c) in out.iter_mut().zip(compressed) {
                *v = half(half(*v) + half(c));
            }
        }
    }
    if matches!(route, Route::Gather | Route::Wide) {
        out.iter_mut().for_each(|v| *v = bf(*v));
    }
    for (pair, cs) in out[448..].chunks_exact_mut(2).zip(phase.chunks_exact(2)) {
        let (x, y) = (pair[0], pair[1]);
        pair[0] = x.mul_add(cs[0], y * cs[1]);
        pair[1] = x.mul_add(-cs[1], y * cs[0]);
    }
    out.map(bf)
}

#[test]
fn chronological_tiles_sink_and_rounding_boundaries() {
    let device = MlxDevice::new().unwrap();
    for source in [false, true] {
        let mut reg = KernelRegistry::new();
        if source {
            register(&mut reg);
        }
        // Poisoned pre-floor local rows, older valid global rows, a maximum
        // change at pick 128, a 64-slot final tile and a sink-dominated head.
        let case = Case::new(&device, 189, 3, 187, 1);
        let flash = case.check(&device, &mut reg, Route::FlashGrouped);
        let grouped = case.check(&device, &mut reg, Route::GatherGrouped);
        let plain = case.check(&device, &mut reg, Route::Gather);
        assert_ne!(flash, grouped);
        assert_ne!(plain, grouped);
        for (a, b) in grouped.chunks_exact(D).zip(plain.chunks_exact(D)) {
            assert_eq!(&a[..448], &b[..448]);
        }
        let mut tail = Case::new(&device, 189, 4, 187, 1);
        // Same first three rows as the gather but K=193 selects wide.
        for row in tail
            .picks
            .as_mut()
            .unwrap()
            .as_mut_slice::<i32>()
            .unwrap()
            .chunks_exact_mut(K)
            .take(3)
        {
            row[192] = -1;
        }
        let wide = tail.check(&device, &mut reg, Route::Wide);
        assert_ne!(&wide[..plain.len()], &plain);
    }
}

#[test]
fn causal_prefix_ring_wrap_and_full_k() {
    let device = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for (start, rows, floor, ratio, route) in [
        (0, 3, 0, 0, Route::FlashGrouped),
        (0, 3, 0, 2, Route::Wide),
        (126, 4, 124, 2, Route::Wide),
        (126, 2, 124, 2, Route::GatherGrouped),
        (132, 2, 125, 0, Route::Gather),
        (1024, 2, 1024, 2, Route::FlashGrouped),
    ] {
        Case::new(&device, start, rows, floor, ratio).check(&device, &mut reg, route);
    }
}

#[test]
fn full_k_windows_preserve_span_edges_and_causal_pick_bounds() {
    let device = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    // Each standalone case reconstructs the wrapped prefix, while the merged
    // dispatch addresses those same keys directly in the incoming window.
    // Queries and phases repeat at the span boundary; keys use absolute IDs.
    for (start, ratio) in [(269, 1), (779, 2)] {
        let run = |reg: &mut KernelRegistry, pos, n, fault: Option<usize>| {
            let mut case = Case::new(&device, pos, n, 0, ratio);
            if let Some(row) = fault {
                let picks = case.picks.as_mut().unwrap().as_mut_slice::<i32>().unwrap();
                picks[row * K] = ((pos + row + 1) / ratio) as i32;
            }
            case.run(&device, reg, Route::FlashGrouped, fault.is_some())
        };
        let first = run(&mut reg, start, 256, None);
        for fault in [false, true] {
            let full = run(&mut reg, start, 512, fault.then_some(256));
            let tail = run(&mut reg, start + 256, 256, fault.then_some(0));
            assert_eq!(full.len(), first.len() + tail.len());
            for (i, (&one, &two)) in full.iter().zip(first.iter().chain(&tail)).enumerate() {
                assert_eq!(one.to_bits(), two.to_bits(), "ratio={ratio} element={i}");
            }
        }
    }
}

#[test]
fn wide_prescales_before_half_conversion() {
    let device = MlxDevice::new().unwrap();
    for rows in [1, 3] {
        let mut case = Case::new(&device, 0, rows, 0, 1);
        // 2^17 does not fit in half. Both its prescaled value and the
        // eventual scores do, so casting before prescaling must fail here.
        for query in case.q.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D) {
            query[0] = bf16::from_f32(131072.);
        }
        for kv in case
            .window
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(D)
        {
            kv[0] = bf16::from_f32(1. / 2048.);
        }
        for kv in case.slab.as_mut_slice::<bf16>().unwrap()[141 * D..].chunks_exact_mut(D) {
            kv[0] = bf16::from_f32(1. / 1024.);
        }
        case.check(&device, &mut KernelRegistry::new(), Route::Wide);
    }
}

#[test]
fn faults_are_sticky_and_head_local() {
    let device = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for route in [Route::Wide, Route::FlashGrouped, Route::Gather] {
        let start = if route == Route::Wide { 0 } else { 121 };
        let mut case = Case::new(&device, start, 7, start, 2);
        let picks = case.picks.as_mut().unwrap().as_mut_slice::<i32>().unwrap();
        picks[0] = ((start + 1) / 2) as i32; // allocated, not yet visible
        picks[K + 1] = -2;
        picks[2 * K] = i32::MAX;
        case.q.as_mut_slice::<bf16>().unwrap()[(3 * H + 33) * D + 511] = bf16::NAN;
        case.sinks.as_mut_slice::<f32>().unwrap()[11] = f32::INFINITY;
        case.phases.as_mut_slice::<f32>().unwrap()[4 * 64 + 17] = f32::NAN;
        case.window.as_mut_slice::<bf16>().unwrap()[6 * D + 3] = bf16::NAN;
        let out = case.run(&device, &mut reg, route, true);
        for (i, values) in out.chunks_exact(D).enumerate() {
            let (r, h) = (i / H, i % H);
            let bad = !matches!(r, 3 | 5) || h == 11 || (r == 3 && h == 33);
            assert_eq!(values.iter().all(|&v| v == 0.), bad, "{route:?} {r} {h}");
            assert!(values.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn malformed_routes_extents_and_aliases_fail_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let case = Case::new(&device, 126, 2, 124, 2);
    let mut reg = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let output = view(&device, DType::F32, case.q.shape());
    let flag = view(&device, DType::U32, &[1]);
    let mut reject = |p, floor, k, route, phases: &MlxBuffer, invalid: &MlxBuffer| {
        assert!(dispatch_deepseek41_prefill(
            &mut enc,
            &mut reg,
            &device,
            &case.q,
            &case.slab,
            &case.window,
            &case.sinks,
            case.picks.as_ref(),
            phases,
            invalid,
            &output,
            &p,
            floor,
            k,
            route,
        )
        .is_err());
    };
    let p = case.p;
    let phases = &case.phases;
    let gather = Route::Gather;
    for bad in [
        DeepSeek41AttentionParams { ratio: 3, ..p },
        DeepSeek41AttentionParams {
            start_pos: u32::MAX,
            ..p
        },
        DeepSeek41AttentionParams {
            window_offset: u32::MAX,
            ..p
        },
        DeepSeek41AttentionParams {
            compressed_offset: 130,
            ..p
        },
        DeepSeek41AttentionParams {
            compressed_offset: 142,
            ..p
        },
        DeepSeek41AttentionParams {
            compressed_offset: u32::MAX,
            ..p
        },
    ] {
        reject(bad, 0, 64, gather, phases, &flag);
    }
    reject(p, 127, 64, gather, phases, &flag);
    reject(p, 0, 64, Route::Wide, phases, &flag);
    reject(p, 0, 513, Route::Wide, phases, &flag);
    reject(p, 0, 0, gather, phases, &flag);
    let alias = output.view_dtype(DType::U32).unwrap().slice_view(4, 1);
    reject(p, 0, 64, gather, phases, &alias);
    let alias = phases.view_dtype(DType::U32).unwrap().slice_view(4, 1);
    reject(p, 0, 64, gather, phases, &alias);
    let wrong = view(&device, DType::F32, &[2, 32]);
    reject(p, 0, 64, gather, &wrong, &flag);
    let wrong = view(&device, DType::BF16, &[2, 64]);
    reject(p, 0, 64, gather, &wrong, &flag);
    let short = device.alloc_buffer(4, DType::F32, vec![2, 64]).unwrap();
    reject(p, 0, 64, gather, &short, &flag);
    assert_eq!(reg.cached_count(), 0);
}
