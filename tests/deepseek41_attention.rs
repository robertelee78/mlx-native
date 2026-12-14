//! Real-width V4.1 sparse attention: serial ring oracle and precision witnesses.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_attention::*;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

const H: usize = 64;
const D: usize = 512;
const RING: usize = 128;
const K: usize = 512;
const SLOTS: usize = RING + K;
const STICKY: u32 = 0x80;

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let bytes = dtype.size_of() * n;
    let root = device.alloc_buffer(bytes + 32, dtype, vec![n]).unwrap();
    root.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

struct Case {
    p: DeepSeek41AttentionParams,
    q: MlxBuffer,
    slab: MlxBuffer,
    window: MlxBuffer,
    sinks: MlxBuffer,
    top: Option<MlxBuffer>,
}

// Dyadic inputs make the entire 512-wide dot exact in either reduction order.
// Each 64-key tile has a few competitive logits among much smaller ones.
fn fill_kv(kv: &mut [bf16], pos: usize, compressed: bool) {
    let sign = if compressed { -1.0 } else { 1.0 };
    let code = if matches!(pos % 64, 0 | 63) || (126..130).contains(&pos) {
        (pos / 64) as f32 * 0.5 + (pos % 4) as f32 * 0.125 + u8::from(compressed) as f32
    } else {
        -256.0
    };
    kv[0] = bf16::from_f32(code);
    kv[1] = bf16::from_f32(sign * (pos % 127 + 1) as f32);
    for (i, pair) in kv[2..].chunks_exact_mut(2).enumerate() {
        let x = (1 + (pos + i % 3) % 11) as f32;
        pair[0] = bf16::from_f32(x);
        pair[1] = bf16::from_f32(-x);
    }
}

impl Case {
    fn new(device: &MlxDevice, start: usize, rows: usize, ratio: usize) -> Self {
        let count = (start + rows).checked_div(ratio).unwrap_or(0);
        let p = DeepSeek41AttentionParams {
            start_pos: start as u32,
            window_offset: 3,
            compressed_offset: 136,
            ratio: ratio as u32,
        };
        let mut q = buffer(device, DType::BF16, &[1, rows, H, D]);
        for (i, query) in q.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D).enumerate() {
            let h = i % H;
            query.fill(bf16::from_f32(1.0));
            query[0] = bf16::from_f32((16 + 4 * ((h + i / H) % 4)) as f32);
            query[1] = bf16::ZERO;
        }
        let mut sinks = buffer(device, DType::F32, &[H]);
        for (h, sink) in sinks.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *sink = (h % 4) as f32 - 1.5;
        }
        let capacity = p.compressed_offset as usize + count;
        let mut slab = buffer(device, DType::BF16, &[1, capacity, D]);
        let data = slab.as_mut_slice::<bf16>().unwrap();
        data.fill(bf16::NAN);
        for pos in start.saturating_sub(RING)..start {
            let base = (p.window_offset as usize + pos % RING) * D;
            fill_kv(&mut data[base..base + D], pos, false);
        }
        for pos in 0..count {
            let base = (p.compressed_offset as usize + pos) * D;
            fill_kv(&mut data[base..base + D], pos, true);
        }
        let mut window = buffer(device, DType::BF16, &[1, rows, D]);
        for (r, kv) in window.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D).enumerate() {
            fill_kv(kv, start + r, false);
        }
        let top = (count != 0).then(|| {
            let mut top = buffer(device, DType::I32, &[1, rows, K]);
            for (r, ids) in top.as_mut_slice::<i32>().unwrap().chunks_exact_mut(K).enumerate() {
                let visible = (start + r + 1) / ratio;
                ids.fill(-1);
                for (i, id) in ids.iter_mut().take(visible).enumerate() {
                    // Spread a full selection across noncontiguous physical rows.
                    let pos = if visible > K { i * (visible - 1) / (K - 1) } else { i };
                    *id = pos as i32;
                }
            }
            top
        });
        Self { p, q, slab, window, sinks, top }
    }

    // The two paths must independently publish the fault bit and every output byte.
    fn run(&self, device: &MlxDevice, registry: &mut KernelRegistry, fault: bool) -> (MlxBuffer, MlxBuffer) {
        let rows = self.q.shape()[1];
        let mut scores = buffer(device, DType::F32, &[rows, H, SLOTS]);
        scores.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut run = |workspace: Option<&MlxBuffer>| {
            let mut invalid = buffer(device, DType::U32, &[1]);
            invalid.as_mut_slice::<u32>().unwrap()[0] = STICKY;
            let mut out = buffer(device, DType::BF16, self.q.shape());
            out.as_mut_slice::<bf16>().unwrap().fill(bf16::NAN);
            let mut encoder = device.command_encoder().unwrap();
            dispatch_deepseek41_attention(
                &mut encoder, registry, device, &self.q, &self.slab, &self.window, &self.sinks,
                self.top.as_ref(), workspace, &invalid, &out, &self.p,
            )
            .unwrap();
            encoder.commit_and_wait().unwrap();
            assert_eq!(invalid.as_slice::<u32>().unwrap(), &[STICKY | u32::from(fault)]);
            out
        };
        let matrix = run(Some(&scores));
        let flash = run(None);
        assert_eq!(matrix.as_slice::<u16>().unwrap(), flash.as_slice::<u16>().unwrap());
        (matrix, scores)
    }
}

// Physically overwrite a CPU ring before each independent decode. Unlike the
// GPU, this never computes an age or chooses between two backing stores.
fn check_serial(case: &Case, device: &MlxDevice, registry: &mut KernelRegistry) {
    let p = case.p;
    let before = case.slab.as_slice::<u16>().unwrap().to_vec();
    let (out, scores) = case.run(device, registry, false);
    assert_eq!(case.slab.as_slice::<u16>().unwrap(), before);
    let slab = case.slab.as_slice::<bf16>().unwrap();
    let mut ring: Vec<_> = slab[p.window_offset as usize * D..].chunks_exact(D).take(RING).collect();
    let compressed = &slab[p.compressed_offset as usize * D..];
    let queries = case.q.as_slice::<bf16>().unwrap();
    let sinks = case.sinks.as_slice::<f32>().unwrap();
    let scale = (D as f32).sqrt().recip();
    for (r, kv) in case.window.as_slice::<bf16>().unwrap().chunks_exact(D).enumerate() {
        let t = p.start_pos as usize + r;
        ring[t % RING] = kv;
        let mut selected = Vec::with_capacity(SLOTS);
        if t == 0 {
            selected.push(Some(ring[0]));
        } else {
            let oldest = t % RING + 1;
            for slot in (oldest..RING).chain(0..oldest) {
                selected.push((slot <= t).then_some(ring[slot]));
            }
        }
        if let Some(top) = &case.top {
            for &id in &top.as_slice::<i32>().unwrap()[r * K..(r + 1) * K] {
                selected.push((id != -1).then(|| &compressed[id as usize * D..][..D]));
            }
        }
        for (h, &sink) in sinks.iter().enumerate() {
            let head = r * H + h;
            let q = &queries[head * D..][..D];
            let mut logits = [f32::NEG_INFINITY; SLOTS];
            for (logit, key) in logits.iter_mut().zip(&selected) {
                if let Some(key) = key {
                    *logit = q.iter().zip(*key).map(|(a, b)| a.to_f32() * b.to_f32()).sum::<f32>() * scale;
                }
            }
            assert_eq!(&scores.as_slice::<f32>().unwrap()[head * SLOTS..][..SLOTS], &logits);
            let mut acc = [0.0f32; D];
            let mut maximum = -1e30f32;
            let mut sum = 0.0;
            for (keys, block) in selected.chunks(64).zip(logits.chunks_exact(64)) {
                let prev = maximum;
                maximum = block.iter().copied().fold(prev, f32::max);
                let scale = (prev - maximum).exp();
                for x in &mut acc {
                    *x *= scale;
                }
                let mut tile_sum = 0.0;
                for (key, &logit) in keys.iter().zip(block) {
                    let Some(key) = key else { continue };
                    let weight = (logit - maximum).exp();
                    tile_sum += weight;
                    let rounded = bf16::from_f32(weight).to_f32();
                    if rounded != 0.0 {
                        for (x, value) in acc.iter_mut().zip(*key) {
                            *x += rounded * value.to_f32();
                        }
                    }
                }
                sum = sum * scale + tile_sum;
            }
            sum += (sink - maximum).exp();
            for (d, x) in acc.into_iter().enumerate() {
                let actual = out.as_slice::<bf16>().unwrap()[head * D + d];
                assert_eq!(actual, bf16::from_f32(x / sum), "t={t} h={h} d={d}");
            }
        }
    }
}

#[test]
fn dspark_every_query_reads_the_same_physical_prefix_and_whole_block() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (visible, rows) in [(2, 2), (62, 5), (127, 2), (128, 5)] {
        let mut case = Case::new(&device, visible, rows, 0);
        case.q.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
        case.sinks.as_mut_slice::<f32>().unwrap().fill(0.);
        // Unwritten ring rows are poisoned. One-hot values identify every
        // row read, including the last draft value for the first query.
        let mut ring = case.slab.slice_view(3 * D as u64 * 2, RING * D)
            .with_shape(vec![1, RING, D]).unwrap();
        for (i, row) in ring.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D).take(visible)
            .chain(case.window.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D)).enumerate()
        {
            row.fill(bf16::ZERO);
            row[i] = bf16::ONE;
        }
        let mut invalid = buffer(&device, DType::U32, &[1]);
        invalid.as_mut_slice::<u32>().unwrap()[0] = STICKY;
        let out = buffer(&device, DType::BF16, case.q.shape());
        let mut enc = device.command_encoder().unwrap();
        for count in [0, 129] {
            assert!(dispatch_deepseek41_dspark_attention(
                &mut enc, &mut registry, &device, &case.q, &ring, &case.window, &case.sinks,
                &invalid, &out, count,
            ).is_err());
        }
        dispatch_deepseek41_dspark_attention(
            &mut enc, &mut registry, &device, &case.q, &ring, &case.window, &case.sinks,
            &invalid, &out, visible as u32,
        ).unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(invalid.as_slice::<u32>().unwrap(), &[STICKY]);
        let mut expected = [bf16::ZERO; D];
        expected[..visible + rows].fill(bf16::from_f32(1. / (visible + rows + 1) as f32));
        for row in out.as_slice::<bf16>().unwrap().chunks_exact(D) {
            assert_eq!(row, expected);
        }
    }
}

#[test]
fn serial_ring_wrap_partial_tiles_and_full_selection_on_both_origins() {
    let device = MlxDevice::new().unwrap();
    for explicit in [false, true] {
        let mut registry = KernelRegistry::new();
        if explicit {
            register(&mut registry);
        }
        for (start, rows, ratio) in [(0, 1, 2), (0, 3, 0), (126, 4, 2), (576, 1, 1)] {
            check_serial(&Case::new(&device, start, rows, ratio), &device, &mut registry);
        }
        let runtime = explicit || matches!(
            std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        );
        for kernel in DEEPSEEK41_ATTENTION_KERNELS {
            let id = registry.pipeline_identity(kernel).unwrap();
            assert!(id.precise_fp32_math);
            assert_eq!(id.origin, if runtime {
                KernelPipelineOrigin::RuntimeSource
            } else {
                KernelPipelineOrigin::PrecompiledMetallib
            });
        }
    }
}

#[test]
fn dspark_probability_sum_uses_the_logical_tile_width() {
    // Pinned CPU sparse attention, q[0] = 1. A padded eight-chain
    // reduction gives 0.05224609375, 0.0035858154296875 and 0.0078125.
    let short = [-19, -5, -15, 1, -20, 2, -9, -19, -5, -25, -4, -6];
    check_probability_sum(&short, -2.0625, 0.052001953125);
    let mid: [i32; 48] = std::array::from_fn(|i| ((i * (i + 21) + 28) % 101) as i32 - 85);
    check_probability_sum(&mid, -0.369140625, 0.003570556640625);
    let full: [i32; 64] = std::array::from_fn(|i| ((i * (i + 20) + 5) % 37) as i32 - 32);
    check_probability_sum(&full, 1.646484375, 0.007781982421875);
}

fn check_probability_sum(keys: &[i32], sink: f32, expected: f32) {
    let device = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let visible = keys.len() - 5;
    let mut case = Case::new(&device, visible, 5, 0);
    for q in case.q.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D) {
        q.fill(bf16::ZERO);
        q[0] = bf16::ONE;
    }
    case.sinks.as_mut_slice::<f32>().unwrap().fill(sink);
    let mut ring = case.slab.slice_view(3 * D as u64 * 2, RING * D)
        .with_shape(vec![1, RING, D]).unwrap();
    for (i, row) in ring.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D).take(visible)
        .chain(case.window.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D)).enumerate()
    {
        row.fill(bf16::ZERO);
        row[0] = bf16::from_f32(keys[i] as f32);
        row[1] = if i == 0 { bf16::ONE } else { bf16::ZERO };
    }
    let mut invalid = buffer(&device, DType::U32, &[1]);
    invalid.as_mut_slice::<u32>().unwrap()[0] = 0;
    let out = buffer(&device, DType::BF16, case.q.shape());
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_dspark_attention(
        &mut enc, &mut reg, &device, &case.q, &ring, &case.window, &case.sinks,
        &invalid, &out, visible as u32,
    ).unwrap();
    enc.commit_and_wait().unwrap();
    assert_eq!(invalid.as_slice::<u32>().unwrap(), &[0]);
    for row in out.as_slice::<bf16>().unwrap().chunks_exact(D) {
        assert_eq!(row[1].to_f32(), expected);
    }
}

#[test]
fn diagnostic_qk_retains_k_order_and_rotary_uses_supplied_phases() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    // One-column tiles cancel across the first two half groups before
    // folding lane 1. A multi-column dot loses the 1 before cancellation.
    for (start, expected) in [(0, (D as f32).sqrt().recip()), (1, 0.)] {
        let mut case = Case::new(&device, start, 1, 0);
        case.q.as_mut_slice::<bf16>().unwrap().fill(bf16::ONE);
        let row = case.window.as_mut_slice::<bf16>().unwrap();
        row.fill(bf16::ZERO);
        row[0] = bf16::from_f32(67108864.);
        row[1] = bf16::ONE;
        row[32] = -row[0];
        let (_, scores) = case.run(&device, &mut registry, false);
        let col = if start == 0 { 0 } else { RING - 1 };
        assert_eq!(scores.as_slice::<f32>().unwrap()[col], expected);
    }

    let mut x = buffer(&device, DType::F32, &[1, 1, 1, D]);
    let data = x.as_mut_slice::<f32>().unwrap();
    data.fill(1.);
    data[D - 2..].copy_from_slice(&[-0.78125, -0.482421875]);
    let mut phases = buffer(&device, DType::F32, &[1, 64]);
    let table = phases.as_mut_slice::<f32>().unwrap();
    table.fill(0.);
    let (s, c) = 2.592118978500366_f32.sin_cos();
    table[62..].copy_from_slice(&[c, s]);
    let y = buffer(&device, DType::BF16, x.shape());
    for inverse in [false, true] {
        let mut encoder = device.command_encoder().unwrap();
        dispatch_deepseek41_rotate(&mut encoder, &mut registry, &device, &x, &phases, &y, inverse).unwrap();
        encoder.commit_and_wait().unwrap();
        let out = y.as_slice::<bf16>().unwrap();
        assert_eq!(out[0], bf16::ONE);
        let sine = if inverse { -s } else { s };
        assert_eq!(out[D - 1], bf16::from_f32((-0.78125_f32).mul_add(sine, -0.482421875 * c)));
    }
}

#[test]
fn compact_rope_matches_full_rotation_across_rows_and_heads() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut q = buffer(&device, DType::BF16, &[1, 3, H, D]);
    let mut x = buffer(&device, DType::F32, q.shape());
    let y = buffer(&device, DType::BF16, q.shape());
    for (i, v) in x.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *v = match i {
            0 => -0.,
            1 => f32::INFINITY,
            510 => f32::NAN,
            1022 => f32::NEG_INFINITY,
            _ => (((i * 17) % 509) as f32 - 254.) / 128.,
        };
    }
    for tail in [2, 64, D] {
        let mut phases = buffer(&device, DType::F32, &[3, tail]);
        for (i, pair) in phases.as_mut_slice::<f32>().unwrap().chunks_exact_mut(2).enumerate() {
            let (s, c) = (i as f32 * 0.37).sin_cos();
            pair.copy_from_slice(&[c, s]);
        }
        for (dst, &v) in q.as_mut_slice::<bf16>().unwrap().iter_mut().zip(x.as_slice::<f32>().unwrap()) {
            *dst = bf16::from_f32(v);
        }
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_rotate(&mut enc, &mut registry, &device, &x, &phases, &y, false).unwrap();
        dispatch_deepseek41_rotate_tail_in_place(&mut enc, &mut registry, &device, &q, &phases).unwrap();
        enc.commit_and_wait().unwrap();
        for (&got, &expected) in q.as_slice::<bf16>().unwrap().iter().zip(y.as_slice::<bf16>().unwrap()) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn first_token_rounds_only_unnormalized_pv_weights_and_adds_sink_last() {
    let device = MlxDevice::new().unwrap();
    let mut case = Case::new(&device, 0, 1, 1);
    let q = case.q.as_mut_slice::<bf16>().unwrap();
    q.fill(bf16::ZERO);
    for h in 0..H {
        q[h * D + D - 1] = bf16::from_f32((h + 1) as f32);
    }
    case.window.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
    let key = &mut case.slab.as_mut_slice::<bf16>().unwrap()[case.p.compressed_offset as usize * D..];
    key.fill(bf16::ZERO);
    key[0] = bf16::from_f32(1.0);
    key[D - 1] = bf16::from_f32(-1.0);
    // Four heads straddle a BF16 rounding boundary if the denominator
    // incorrectly uses the rounded value weights rather than F32.
    let sink = 0.25f32;
    case.sinks.as_mut_slice::<f32>().unwrap().fill(sink);
    let (out, scores) = case.run(&device, &mut KernelRegistry::new(), false);
    let round = |x: f32| bf16::from_f32(x).to_f32();
    let mut distinguish = [false; 3];
    for h in 0..H {
        let logit = -((h + 1) as f32) * (D as f32).sqrt().recip();
        let row = &scores.as_slice::<f32>().unwrap()[h * SLOTS..][..SLOTS];
        assert_eq!(&row[..2], &[0.0, logit]);
        assert!(row[2..].iter().all(|&x| x == f32::NEG_INFINITY));
        let w = logit.exp();
        let denom = 1.0 + w + sink.exp();
        let expected = round(round(w) / denom);
        assert_eq!(out.as_slice::<bf16>().unwrap()[h * D].to_f32(), expected);
        distinguish[0] |= expected != round(w / denom);
        distinguish[1] |= expected != round(round(w) / (1.0 + round(w) + sink.exp()));
        let scaled = (logit - sink).exp();
        distinguish[2] |= expected != round(round(scaled) / (1.0 + (-sink).exp() + scaled));
    }
    assert_eq!(distinguish, [true; 3]);
}

#[test]
fn malformed_indices_and_nonfinite_values_fail_only_affected_heads() {
    let device = MlxDevice::new().unwrap();
    let mut case = Case::new(&device, 0, 5, 2);
    let ids = case.top.as_mut().unwrap().as_mut_slice::<i32>().unwrap();
    ids[0] = 0; // In the slab, but not visible to this query yet.
    ids[K + 511] = -2;
    ids[2 * K] = i32::MAX;
    case.q.as_mut_slice::<bf16>().unwrap()[(3 * H + 7) * D] = bf16::NAN;
    case.sinks.as_mut_slice::<f32>().unwrap()[13] = f32::INFINITY;
    case.window.as_mut_slice::<bf16>().unwrap()[4 * D + 511] = bf16::NAN;
    let (out, _) = case.run(&device, &mut KernelRegistry::new(), true);
    for (head, values) in out.as_slice::<u16>().unwrap().chunks_exact(D).enumerate() {
        let failed = head / H != 3 || matches!(head % H, 7 | 13);
        assert_eq!(values.iter().all(|&v| v == 0), failed, "head {head}");
    }
}

#[test]
fn malformed_views_geometry_and_aliases_fail_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let case = Case::new(&device, 126, 2, 1);
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let flag = buffer(&device, DType::U32, &[1]);
    let out = buffer(&device, DType::BF16, case.q.shape());
    let mut reject = |p, top: Option<&MlxBuffer>, scores: Option<&MlxBuffer>, invalid: &MlxBuffer, output: &MlxBuffer| {
        assert!(dispatch_deepseek41_attention(
            &mut enc, &mut registry, &device, &case.q, &case.slab, &case.window, &case.sinks,
            top, scores, invalid, output, &p,
        )
        .is_err());
    };
    let p = case.p;
    let top = case.top.as_ref();
    for bad in [
        DeepSeek41AttentionParams { ratio: 3, ..p },
        DeepSeek41AttentionParams { start_pos: u32::MAX, ..p },
        DeepSeek41AttentionParams { window_offset: u32::MAX, ..p },
        DeepSeek41AttentionParams { compressed_offset: u32::MAX, ..p },
        DeepSeek41AttentionParams { compressed_offset: 130, ..p },
        DeepSeek41AttentionParams { compressed_offset: 137, ..p },
    ] {
        reject(bad, top, None, &flag, &out);
    }
    reject(p, None, None, &flag, &out);
    reject(p, top, None, &flag, &case.q);
    let alias = out.view_dtype(DType::U32).unwrap().slice_view(4, 1);
    reject(p, top, None, &alias, &out);
    let wrong = out.with_shape(vec![2, H, D]).unwrap();
    reject(p, top, None, &flag, &wrong);
    let short = device.alloc_buffer(4, DType::F32, vec![2, H, SLOTS]).unwrap();
    reject(p, top, Some(&short), &flag, &out);
    let scratch = buffer(&device, DType::F32, &[2, H, SLOTS]);
    let alias = scratch.view_dtype(DType::U32).unwrap().slice_view(64, 1);
    reject(p, top, Some(&scratch), &alias, &out);
    let wrong_type = scratch.slice_view(0, 1);
    reject(p, top, None, &wrong_type, &out);
    let unaligned = scratch.view_dtype(DType::U32).unwrap().slice_view(1, 1);
    reject(p, top, None, &unaligned, &out);
    let alias = case.q.view_dtype(DType::F32).unwrap().slice_view(16, 128)
        .with_shape(vec![2, 64]).unwrap();
    for phases in [alias, buffer(&device, DType::F32, &[2, 63]), buffer(&device, DType::F32, &[1, 64])] {
        assert!(dispatch_deepseek41_rotate_tail_in_place(
            &mut enc, &mut registry, &device, &case.q, &phases,
        )
        .is_err());
    }
    assert_eq!(registry.cached_count(), 0);
}
