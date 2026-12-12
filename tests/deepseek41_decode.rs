//! Served target and draft attention. Inputs are constructed from absolute
//! positions; the CPU reference never addresses a physical cache slot.
#![cfg(target_vendor = "apple")]

use half::{bf16, f16};
use mlx_native::ops::deepseek41_attention::DeepSeek41AttentionParams;
use mlx_native::ops::deepseek41_decode::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const H: usize = 64;
const D: usize = 512;
const SCALE: f32 = 0.044_194_173;
const STICKY: u32 = 0x80;

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let root = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    root.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

fn round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

fn rotate(mut x: f32, mut y: f32, row: usize, before: bool, after: bool) -> [f32; 2] {
    if before {
        x = round(x);
        y = round(y);
    }
    let (s, c) = (0.41 * (1 + row) as f32).sin_cos();
    let v = [x.mul_add(c, y * s), x.mul_add(-s, y * c)];
    if after {
        v.map(round)
    } else {
        v
    }
}

struct Inputs {
    q: MlxBuffer,
    slab: MlxBuffer,
    block: MlxBuffer,
    sinks: MlxBuffer,
    ids: Option<MlxBuffer>,
    phases: MlxBuffer,
    scratch: MlxBuffer,
    flag: MlxBuffer,
    out: MlxBuffer,
    params: DeepSeek41AttentionParams,
    k: usize,
}

// The first and last channels both participate in QK. The other channels
// have distinct, exactly representable values to expose misplaced PV tiles.
fn value(pos: usize, compressed: bool, d: usize) -> f32 {
    let n = pos + 47 * usize::from(compressed);
    match d {
        0 => (n % 17) as f32 - 8.,
        511 => (n % 7) as f32 - 3.,
        _ => ((n * 13 + d * 7) % 67) as f32 - 30.,
    }
}

fn fill(key: &mut [bf16], pos: usize, compressed: bool) {
    for (d, v) in key.iter_mut().enumerate() {
        *v = bf16::from_f32(value(pos, compressed, d));
    }
}

impl Inputs {
    fn new(dev: &MlxDevice, start: usize, rows: usize, k: usize, draft: bool) -> Self {
        let ratio = if k == 0 { 0 } else { 2 };
        let count = (start + rows).checked_div(ratio).unwrap_or(0);
        let offset = if draft { 0 } else { 3 };
        let capacity = if draft { 128 } else { 137 + count };
        let mut slab = buffer(dev, DType::BF16, &[1, capacity, D]);
        let data = slab.as_mut_slice::<bf16>().unwrap();
        data.fill(bf16::NAN);
        for pos in start.saturating_sub(128)..start {
            let at = (offset + pos % 128) * D;
            fill(&mut data[at..at + D], pos, false);
        }
        for pos in 0..count {
            let at = (137 + pos) * D;
            fill(&mut data[at..at + D], pos, true);
        }
        let mut block = buffer(dev, DType::BF16, &[1, rows, D]);
        let incoming = block.as_mut_slice::<bf16>().unwrap();
        for (i, key) in incoming.chunks_exact_mut(D).enumerate() {
            fill(key, start + i, false);
        }
        let ids = (k > 0).then(|| {
            let mut ids = buffer(dev, DType::I32, &[1, rows, D]);
            let picks = ids.as_mut_slice::<i32>().unwrap();
            for (i, row) in picks.chunks_exact_mut(D).enumerate() {
                let visible = (start + i + 1) / ratio;
                row.fill(i32::MAX); // physical suffix must not be consulted
                for (j, id) in row[..k].iter_mut().enumerate() {
                    *id = if j < visible {
                        (visible - j - 1) as i32
                    } else {
                        -1
                    };
                }
            }
            ids
        });
        let mut q = buffer(dev, DType::BF16, &[1, rows, H, D]);
        let queries = q.as_mut_slice::<bf16>().unwrap();
        for (i, head) in queries.chunks_exact_mut(D).enumerate() {
            head[0] = bf16::from_f32((i % 4 + 1) as f32);
            head[511] = bf16::from_f32(2.);
        }
        let mut sinks = buffer(dev, DType::F32, &[H]);
        for (h, s) in sinks.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *s = [-1.5, 0., 2., 8.][h % 4];
        }
        let mut phases = buffer(dev, DType::F32, &[rows, 64]);
        let table = phases.as_mut_slice::<f32>().unwrap();
        for (i, pair) in table.chunks_exact_mut(2).enumerate() {
            let (s, c) = (0.41 * (1 + i / 32) as f32).sin_cos();
            pair.copy_from_slice(&[c, s]);
        }
        let mut flag = buffer(dev, DType::U32, &[1]);
        flag.as_mut_slice::<u32>().unwrap()[0] = STICKY;
        Self {
            out: buffer(dev, DType::F32, q.shape()),
            scratch: buffer(dev, DType::F32, &[rows, H, 8, 514]),
            q,
            slab,
            block,
            sinks,
            ids,
            phases,
            flag,
            params: DeepSeek41AttentionParams {
                start_pos: start as u32,
                window_offset: offset as u32,
                compressed_offset: 137,
                ratio: ratio as u32,
            },
            k,
        }
    }

    fn run(
        &mut self,
        dev: &MlxDevice,
        reg: &mut KernelRegistry,
        mode: Option<DeepSeek41DecodePolicy>,
        fault: bool,
    ) {
        self.out.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        self.scratch.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut encoder = dev.command_encoder().unwrap();
        if let Some(policy) = mode {
            dispatch_deepseek41_decode(
                &mut encoder,
                reg,
                dev,
                &self.q,
                &self.slab,
                &self.block,
                &self.sinks,
                self.ids.as_ref(),
                &self.phases,
                &self.scratch,
                &self.flag,
                &self.out,
                &self.params,
                self.k as u32,
                policy,
            )
            .unwrap();
        } else {
            dispatch_deepseek41_dspark_decode(
                &mut encoder,
                reg,
                dev,
                &self.q,
                &self.slab,
                &self.block,
                &self.sinks,
                &self.phases,
                &self.flag,
                &self.out,
                self.params.start_pos,
            )
            .unwrap();
        }
        encoder.commit_and_wait().unwrap();
        assert_eq!(
            self.flag.as_slice::<u32>().unwrap(),
            &[STICKY | u32::from(fault)]
        );
    }
}

#[test]
fn logical_splits_empty_padding_and_residual_product() {
    let dev = MlxDevice::new().unwrap();
    if !dev.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    for (start, rows, k) in [
        (0, 1, 0),
        (0, 3, 33),
        (129, 2, 1),
        (243, 3, 100),
        (1100, 1, 512),
    ] {
        let mut case = Inputs::new(&dev, start, rows, k, false);
        case.run(&dev, &mut reg, Some(DeepSeek41DecodePolicy::Fused), false);
        let splits = (4 + k.div_ceil(32)).min(8);
        let work = case.scratch.as_slice::<f32>().unwrap();
        let output = case.out.as_slice::<f32>().unwrap();
        for r in 0..rows {
            let end = start + r + 1;
            let width = end.min(128);
            let chunk = (width + k).div_ceil(splits);
            for h in [0, 17, 34, 63] {
                let sink = case.sinks.as_slice::<f32>().unwrap()[h];
                let base = r * H + h;
                let mut keys = Vec::new();
                for t in 0..width + k {
                    let (pos, comp) = if t < width {
                        (end - width + t, false)
                    } else if t - width < end / 2 {
                        (end / 2 - 1 - (t - width), true)
                    } else {
                        break;
                    };
                    let dot = value(pos, comp, 0) * (1 + h % 4) as f32 + value(pos, comp, 511) * 2.;
                    keys.push((pos, comp, dot * SCALE));
                }
                // Compute split-local probabilities independently in scalar
                // order and combine the partial vectors in double precision.
                let global = keys.iter().fold(sink, |m, key| m.max(key.2));
                let mut denom = f64::from(sink - global).exp();
                let mut expected = [0f64; D];
                for s in 0..splits {
                    let part =
                        &keys[(s * chunk).min(keys.len())..((s + 1) * chunk).min(keys.len())];
                    let m = part.iter().fold(f32::NEG_INFINITY, |m, key| m.max(key.2));
                    let rescale = f64::from(m - global).exp();
                    let mut sum = 0.;
                    for &(pos, comp, score) in part {
                        let w = (score - m).exp();
                        sum += f64::from(w);
                        let hi = f16::from_f32(w).to_f32();
                        let pv = hi + f16::from_f32(w - hi).to_f32();
                        for (d, v) in expected.iter_mut().enumerate() {
                            *v += rescale * f64::from(pv) * f64::from(value(pos, comp, d));
                        }
                    }
                    let meta = (base * 8 + s) * 514 + D;
                    assert_eq!(work[meta], m);
                    assert!((work[meta + 1] as f64 - sum).abs() < 2e-5);
                    denom += sum * rescale;
                }
                for d in (0..D).step_by(2) {
                    let mut pair = [
                        (expected[d] / denom) as f32,
                        (expected[d + 1] / denom) as f32,
                    ];
                    if d >= 448 {
                        pair = rotate(pair[0], pair[1], r, false, false);
                    }
                    for (j, v) in pair.into_iter().enumerate() {
                        let actual = output[base * D + d + j];
                        assert!(
                            (actual - v).abs() < 2e-5,
                            "{start}/{r}/{h}/{d}: {actual} != {v}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sink_and_inverse_precision_change_at_four_rows() {
    let dev = MlxDevice::new().unwrap();
    if !dev.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    register(&mut reg);
    for rows in [3, 4, 5, 6] {
        let mut case = Inputs::new(&dev, 0, rows, 0, false);
        case.q.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
        case.sinks.as_mut_slice::<f32>().unwrap().fill(0.);
        for policy in [
            DeepSeek41DecodePolicy::Fused,
            DeepSeek41DecodePolicy::Unfused,
        ] {
            case.run(&dev, &mut reg, Some(policy), false);
            let before = policy == DeepSeek41DecodePolicy::Unfused;
            let after = before || rows >= 4;
            let output = case.out.as_slice::<f32>().unwrap();
            for (i, head) in output.chunks_exact(D).enumerate() {
                let r = i / H;
                let mean = |d| {
                    let sum: f32 = (0..=r).map(|j| value(j, false, d)).sum();
                    if !before && rows >= 4 {
                        sum * (1. / (r + 2) as f32)
                    } else {
                        sum / (r + 2) as f32
                    }
                };
                let raw = mean(21);
                let pair = rotate(mean(510), mean(511), r, before, after);
                if after {
                    assert_eq!(head[21], round(raw));
                    assert_eq!(head[510..], pair);
                } else {
                    assert!((head[21] - raw).abs() < 2e-6);
                    assert!((head[510] - pair[0]).abs() < 2e-6);
                    assert!((head[511] - pair[1]).abs() < 2e-6);
                }
            }
        }
    }
}

#[test]
fn draft_includes_all_incoming_rows_after_chronological_ring() {
    let dev = MlxDevice::new().unwrap();
    if !dev.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    for (start, rows) in [(0, 2), (13, 5), (128 + 64, 5)] {
        let mut case = Inputs::new(&dev, start, rows, 0, true);
        case.q.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
        case.sinks.as_mut_slice::<f32>().unwrap().fill(0.);
        if start > 128 {
            // Ring slots 64, 112, 32 occur in that order. The two large
            // terms cancel before +1; physical order would lose the +1.
            let ring = case.slab.as_mut_slice::<bf16>().unwrap();
            for row in ring.chunks_exact_mut(D) {
                row[1] = bf16::ZERO;
            }
            ring[64 * D + 1] = bf16::from_f32(1_073_741_824.);
            ring[112 * D + 1] = bf16::from_f32(-1_073_741_824.);
            ring[32 * D + 1] = bf16::ONE;
            let incoming = case.block.as_mut_slice::<bf16>().unwrap();
            for row in incoming.chunks_exact_mut(D) {
                row[1] = bf16::ZERO;
            }
        }
        case.run(&dev, &mut reg, None, false);
        let first = start.saturating_sub(128);
        let denominator = (start + rows - first + 1) as f32;
        let avg = |d| {
            (first..start + rows)
                .map(|j| value(j, false, d))
                .sum::<f32>()
                / denominator
        };
        let output = case.out.as_slice::<f32>().unwrap();
        for (i, head) in output.chunks_exact(D).enumerate() {
            if start > 128 {
                assert_eq!(head[1], round(1. / denominator));
            }
            assert_eq!(head[63], round(avg(63)));
            assert_eq!(head[510..], rotate(avg(510), avg(511), i / H, true, true));
        }
    }
}

#[test]
fn future_pick_and_nonfinite_head_are_isolated_and_sticky() {
    let dev = MlxDevice::new().unwrap();
    if !dev.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    let mut target = Inputs::new(&dev, 128, 2, 64, false);
    // ID 64 exists in the slab, but only the second row can use it.
    target.ids.as_mut().unwrap().as_mut_slice::<i32>().unwrap()[63] = 64;
    target.run(&dev, &mut reg, Some(DeepSeek41DecodePolicy::Fused), true);
    let out = target.out.as_slice::<f32>().unwrap();
    assert!(out[..H * D].iter().all(|&x| x == 0.));
    assert!(out[H * D..].iter().any(|&x| x.is_finite() && x != 0.));
    for draft in [false, true] {
        let mut case = Inputs::new(&dev, 7, 2, 0, draft);
        case.q.as_mut_slice::<bf16>().unwrap()[D + 3] = bf16::NAN;
        case.run(
            &dev,
            &mut reg,
            (!draft).then_some(DeepSeek41DecodePolicy::Fused),
            true,
        );
        let output = case.out.as_slice::<f32>().unwrap();
        for (i, head) in output.chunks_exact(D).enumerate() {
            assert!(head.iter().all(|x| x.is_finite()));
            assert_eq!(head.iter().all(|&x| x == 0.), i == 1);
        }
    }
}

#[test]
fn draft_normalizes_nonuniform_scores_with_sink_in_f32() {
    let dev = MlxDevice::new().unwrap();
    if !dev.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    for rows in [2, 5] {
        let mut case = Inputs::new(&dev, 128, rows, 0, true);
        // Keep PV exact even with reduced-precision tensor operands. Only
        // the final (maximum-score) key has a nonzero payload at channel 33.
        let ring = case.slab.as_mut_slice::<bf16>().unwrap();
        let incoming = case.block.as_mut_slice::<bf16>().unwrap();
        for (t, row) in ring
            .chunks_exact_mut(D)
            .chain(incoming.chunks_exact_mut(D))
            .enumerate()
        {
            row[0] = bf16::from_f32((t % 8) as f32);
            row[511] = bf16::from_f32(-4.);
            row[33] = bf16::ZERO;
        }
        let last = &mut incoming[(rows - 1) * D..];
        last[0] = bf16::from_f32(8.);
        last[511] = bf16::from_f32(8.);
        last[33] = bf16::from_f32(128.);
        for sink in case.sinks.as_mut_slice::<f32>().unwrap() {
            *sink = sink.min(1.);
        }
        case.run(&dev, &mut reg, None, false);
        let output = case.out.as_slice::<f32>().unwrap();
        for (i, head) in output.chunks_exact(D).enumerate() {
            let a = (i % 4 + 1) as f32;
            let peak = (8. * a + 16.) * SCALE;
            let sink = case.sinks.as_slice::<f32>().unwrap()[i % H];
            let denom = (0..128 + rows - 1).fold(1. + (sink - peak).exp(), |sum, t| {
                sum + (((t % 8) as f32 * a - 8.) * SCALE - peak).exp()
            });
            assert_eq!(head[33], round(128. / denom));
        }
    }
}

#[test]
fn reject_alias_bad_logical_width_and_position_overflow() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let case = Inputs::new(&dev, 64, 2, 32, false);
    let alias = case.out.slice_view(0, 128).with_shape(vec![2, 64]).unwrap();
    let mut encoder = dev.command_encoder().unwrap();
    for (k, phases, start) in [
        (32, &alias, 64),
        (513, &case.phases, 64),
        (0, &case.phases, 64),
        (32, &case.phases, u32::MAX - 1),
    ] {
        let p = DeepSeek41AttentionParams {
            start_pos: start,
            ..case.params
        };
        let error = dispatch_deepseek41_decode(
            &mut encoder,
            &mut reg,
            &dev,
            &case.q,
            &case.slab,
            &case.block,
            &case.sinks,
            case.ids.as_ref(),
            phases,
            &case.scratch,
            &case.flag,
            &case.out,
            &p,
            k,
            DeepSeek41DecodePolicy::Fused,
        )
        .unwrap_err();
        assert!(!error.to_string().contains("requires M5"));
    }
}

#[test]
fn compiled_verify_folds_the_sink_once_and_keeps_future_keys_hidden() {
    let dev = MlxDevice::new().unwrap();
    if !dev.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    for (start, rows, k) in [(0, 7, 0), (129, 8, 0), (1192, 15, 512), (132, 16, 512)] {
        let mut c = Inputs::new(&dev, start, rows, k, false);
        c.q.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
        c.sinks.as_mut_slice::<f32>().unwrap().fill(0.);
        c.run(&dev, &mut reg, Some(DeepSeek41DecodePolicy::Unfused), false);
        for (i, head) in c.out.as_slice::<f32>().unwrap().chunks_exact(D).enumerate() {
            let end = start + i / H + 1;
            let lo = end.saturating_sub(128);
            let count = k.min(end / 2);
            let mean = |d| {
                ((lo..end).map(|j| value(j, false, d)).sum::<f32>()
                    + (end / 2 - count..end / 2)
                        .map(|j| value(j, true, d))
                        .sum::<f32>())
                    / (1 + end - lo + count) as f32
            };
            assert_eq!(head[21], round(mean(21)));
            assert_eq!(head[510..], rotate(mean(510), mean(511), i / H, true, true));
        }
        if let Some(ids) = &mut c.ids {
            ids.as_mut_slice::<i32>().unwrap()[0] = ((start + 1) / 2) as i32;
            c.run(&dev, &mut reg, Some(DeepSeek41DecodePolicy::Unfused), true);
            assert!(c.out.as_slice::<f32>().unwrap()[..H * D]
                .iter()
                .all(|v| *v == 0.));
        }
    }
}
