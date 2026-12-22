use super::*;
use metal::MTLSize;
use mlx_native::ops::kv_cache_copy::dispatch_kv_cache_copy_seq_bf16_to_bf16_head_major;
use mlx_native::{CommandEncoder, KernelArg};
use std::time::Instant;

const START: usize = 66_000;
const ROWS: usize = 256;
const SPANS: usize = 32;
const RING: usize = 7;
const COMPRESSED: usize = 141;

// The first entry is the original staged kernel and its original grid. Use
// the public dispatcher for the candidate, including its geometry checks.
const VARIANTS: [(&str, u64); 3] = [
    ("deepseek41_prefill_flash", 128),
    ("deepseek41_prefill_flash16", 128),
    ("deepseek41_prefill_flash64", 512),
];

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn fill(&mut self, buffer: &mut MlxBuffer) {
        for x in buffer.as_mut_slice::<bf16>().unwrap() {
            *x = bf16::from_f32((self.next() as i32 as f32) * (1.0 / 2147483648.0));
        }
    }
}

struct Span {
    q: MlxBuffer,
    window: MlxBuffer,
    picks: MlxBuffer,
    phases: MlxBuffer,
}

struct Fixture {
    slab: MlxBuffer,
    sinks: MlxBuffer,
    spans: Vec<Span>,
}

impl Fixture {
    fn new(device: &MlxDevice, span_count: usize) -> Self {
        let mut rng = Random(0x70af_4859);
        let capacity = (START + span_count * ROWS) / 2;
        let mut slab = view(device, DType::BF16, &[1, COMPRESSED + capacity, D]);
        rng.fill(&mut slab);
        let mut sinks = view(device, DType::F32, &[H]);
        for (h, x) in sinks.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *x = if h == 63 { 120. } else { h as f32 / 16. - 2. };
        }
        let mut ids: Vec<i32> = (0..(START / 2) as i32).collect();
        let mut spans = Vec::with_capacity(span_count);
        for span in 0..span_count {
            let mut q = view(device, DType::BF16, &[1, ROWS, H, D]);
            let mut window = view(device, DType::BF16, &[1, ROWS, D]);
            let mut phases = view(device, DType::F32, &[ROWS, 64]);
            let mut picks = view(device, DType::I32, &[1, ROWS, K]);
            rng.fill(&mut q);
            rng.fill(&mut window);
            for pair in phases.as_mut_slice::<f32>().unwrap().chunks_exact_mut(2) {
                let (s, c) = (rng.next() as f32 * 1.0e-8).sin_cos();
                pair.copy_from_slice(&[c, s]);
            }
            for (row, top) in picks.as_mut_slice::<i32>().unwrap().chunks_exact_mut(K).enumerate() {
                let visible = (START + span * ROWS + row + 1) / 2;
                if ids.len() < visible {
                    ids.push(ids.len() as i32);
                }
                // Partial shuffle, no duplicates or forward references.
                for (i, pick) in top.iter_mut().enumerate() {
                    ids.swap(i, i + rng.next() as usize % (visible - i));
                    *pick = ids[i];
                }
            }
            spans.push(Span { q, window, picks, phases });
        }
        Self { slab, sinks, spans }
    }

    fn force_maximum_changes(&mut self) {
        // Four successive maximum changes at compressed tile boundaries.
        let span = &mut self.spans[0];
        let q = &mut span.q.as_mut_slice::<bf16>().unwrap()[..D];
        q.fill(bf16::ZERO);
        q[0] = bf16::from_f32(4.);
        let picks = span.picks.as_mut_slice::<i32>().unwrap();
        for tile in 0..4 {
            let index = picks[tile * W] as usize;
            self.slab.as_mut_slice::<bf16>().unwrap()[(COMPRESSED + index) * D] =
                bf16::from_f32(32. + tile as f32 * 16.);
        }
        picks[K..2 * K].fill(-1);
        picks[2 * K + W..2 * K + 2 * W].fill(-1);
        for x in picks[3 * K..].iter_mut().step_by(7) {
            *x = -1;
        }
    }

    fn encode(
        &self,
        enc: &mut CommandEncoder,
        reg: &mut KernelRegistry,
        device: &MlxDevice,
        variant: usize,
        floor: u32,
        outputs: &[MlxBuffer],
        invalid: &MlxBuffer,
    ) {
        let ring = self.slab.slice_view((RING * D * 2) as u64, W * D);
        for (i, (span, out)) in self.spans.iter().zip(outputs).enumerate() {
            let start = (START + i * ROWS) as u32;
            let p = DeepSeek41AttentionParams {
                start_pos: start,
                window_offset: RING as u32,
                compressed_offset: COMPRESSED as u32,
                ratio: 2,
            };
            if variant == 2 {
                dispatch_deepseek41_prefill(
                    enc, reg, device, &span.q, &self.slab, &span.window, &self.sinks,
                    Some(&span.picks), &span.phases, invalid, out, &p, floor, K as u32,
                    Route::FlashGrouped,
                )
                .unwrap();
            } else {
                let (name, threads) = VARIANTS[variant];
                let params = [
                    start, p.window_offset, p.compressed_offset, p.ratio, ROWS as u32,
                    (start - floor).min(W as u32 - 1), K as u32, 1,
                ];
                enc.encode_threadgroups_with_args(
                    reg.get_pipeline(name, device.metal_device()).unwrap(),
                    &[
                        (0, KernelArg::Bytes(bytemuck::bytes_of(&params))),
                        (1, KernelArg::Buffer(&self.slab)),
                        (2, KernelArg::Buffer(&span.window)),
                        (3, KernelArg::Buffer(&span.picks)),
                        (4, KernelArg::Buffer(&span.q)),
                        (5, KernelArg::Buffer(&self.sinks)),
                        (6, KernelArg::Buffer(&span.phases)),
                        (7, KernelArg::Buffer(invalid)),
                        (8, KernelArg::Buffer(out)),
                    ],
                    MTLSize::new(512 / threads, ROWS as u64, 1),
                    MTLSize::new(threads, 1, 1),
                );
                enc.memory_barrier();
            }
            if outputs.len() > 1 {
                dispatch_kv_cache_copy_seq_bf16_to_bf16_head_major(
                    enc, reg, device.metal_device(), &span.window, &ring, 1, D as u32,
                    W as u32, start + (ROWS - W) as u32, W as u32, (ROWS - W) as u32,
                    ROWS as u32,
                )
                .unwrap();
                enc.memory_barrier();
            }
        }
    }
}

fn compare(expected: &[MlxBuffer], actual: &[MlxBuffer], variant: usize) {
    for (span, (a, b)) in expected.iter().zip(actual).enumerate() {
        let a = a.as_slice::<u32>().unwrap();
        let b = b.as_slice::<u32>().unwrap();
        if a != b {
            let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
            panic!(
                "{} span={span} row={} head={} d={} expected={:#010x} actual={:#010x}",
                VARIANTS[variant].0, i / (H * D), i / D % H, i % D, a[i], b[i],
            );
        }
    }
}

fn stats(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    (values[0], values[values.len() / 2], values[values.len() - 1])
}

#[test]
fn fragment_flash_rescales_nonuniform_tiles_before_rotary() {
    let device = MlxDevice::new().unwrap();
    // The incident target supports both fragment geometries. Other devices
    // may legitimately select the public dispatcher's smaller fallback.
    if device.name() != "Apple M5 Ultra" {
        return;
    }
    let mut reg = KernelRegistry::new();
    let flash64 = reg.get_pipeline(VARIANTS[2].0, device.metal_device()).unwrap();
    assert!(flash64.max_total_threads_per_threadgroup() >= VARIANTS[2].1);
    assert!(
        flash64.static_threadgroup_memory_length()
            <= device.metal_device().max_threadgroup_memory_length()
    );
    let mut f = Fixture::new(&device, 1);
    f.force_maximum_changes();
    // Nontrivial phases at every rotated pair, including both tail ends.
    for pair in f.spans[0].phases.as_mut_slice::<f32>().unwrap().chunks_exact_mut(2) {
        pair.copy_from_slice(&[0.6, 0.8]);
    }
    // An empty trailing compressed tile must not retain another row's values.
    f.spans[0].picks.as_mut_slice::<i32>().unwrap()[2 * K + 3 * W..3 * K].fill(-1);
    let mut baseline = [view(&device, DType::F32, &[1, ROWS, H, D])];
    let mut candidate = [view(&device, DType::F32, &[1, ROWS, H, D])];
    let mut flag = view(&device, DType::U32, &[1]);

    let mut check = |f: &Fixture, bad: bool| {
        for variant in 0..VARIANTS.len() {
            let out = if variant == 0 { &mut baseline } else { &mut candidate };
            out[0].as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            flag.as_mut_slice::<u32>().unwrap()[0] = STICKY;
            let mut enc = device.command_encoder().unwrap();
            f.encode(&mut enc, &mut reg, &device, variant, START as u32 - 3, out, &flag);
            enc.commit_and_wait().unwrap();
            assert_eq!(flag.as_slice::<u32>().unwrap()[0], STICKY | u32::from(bad));
            assert!(out[0].as_slice::<f32>().unwrap().iter().all(|v| v.is_finite()));
            if variant != 0 {
                compare(&baseline, &candidate, variant);
            }
        }
    };
    check(&f, false);

    // Future and malformed picks must remain sticky under the same rescaling.
    let picks = f.spans[0].picks.as_mut_slice::<i32>().unwrap();
    picks[0] = (START / 2) as i32;
    picks[K + 127] = -2;
    picks[3 * K - 1] = i32::MAX;
    check(&f, true);
}

#[test]
#[ignore = "Metal 4 full-width staged vs fragment flash parity and GPU time"]
fn full_k_fragment_ab() {
    let device = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for (name, threads) in VARIANTS {
        let p = reg.get_pipeline(name, device.metal_device()).unwrap();
        let bytes = p.static_threadgroup_memory_length();
        let limit = p.max_total_threads_per_threadgroup();
        eprintln!("{name}: threads={threads} max_threads={limit} shared={bytes}");
        assert_eq!(p.thread_execution_width(), 32);
        assert!(threads <= limit && bytes <= device.metal_device().max_threadgroup_memory_length());
    }
    let mut f = Fixture::new(&device, SPANS);
    let ring = RING * D..(RING + W) * D;
    let initial = f.slab.as_slice::<bf16>().unwrap()[ring.clone()].to_vec();
    let mut flag = view(&device, DType::U32, &[1]);
    let allocate = || view(&device, DType::F32, &[1, ROWS, H, D]);
    let mut baseline = vec![allocate()];
    let mut candidate = vec![allocate()];

    // Warm each pipeline and compare every channel, including signed zero,
    // before collecting interleaved samples with no readback in the timer.
    for n in [1, 8, SPANS] {
        baseline.resize_with(n, allocate);
        candidate.resize_with(n, allocate);
        let mut gpu = [const { Vec::new() }; 3];
        let mut wall = [const { Vec::new() }; 3];
        for run in 0..=9 {
            for j in 0..3 {
                let v = (run + j) % 3;
                let out = if v == 0 { &mut baseline } else { &mut candidate };
                if run == 0 {
                    for buf in out.iter_mut() {
                        buf.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
                    }
                }
                f.slab.as_mut_slice::<bf16>().unwrap()[ring.clone()].copy_from_slice(&initial);
                flag.as_mut_slice::<u32>().unwrap()[0] = STICKY;
                let timer = Instant::now();
                let mut enc = device.command_encoder().unwrap();
                f.encode(&mut enc, &mut reg, &device, v, 0, out, &flag);
                let (start, end) = enc.commit_wait_with_gpu_time().unwrap();
                let elapsed = timer.elapsed().as_secs_f64();
                assert!(end > start && start > 0.);
                assert_eq!(flag.as_slice::<u32>().unwrap()[0], STICKY);
                if run == 0 {
                    if v != 0 {
                        compare(&baseline, &candidate, v);
                    }
                    if n > 1 {
                        let window = f.spans[n - 1].window.as_slice::<bf16>().unwrap();
                        let slab = f.slab.as_slice::<bf16>().unwrap();
                        for row in ROWS - W..ROWS {
                            let dst = (RING + (START + row) % W) * D;
                            assert_eq!(&slab[dst..dst + D], &window[row * D..][..D]);
                        }
                    }
                } else {
                    gpu[v].push((end - start) * 1e3);
                    wall[v].push(elapsed * 1e3);
                }
            }
        }
        let times = gpu.map(stats);
        for (v, host) in wall.map(stats).into_iter().enumerate() {
            eprintln!(
                "{} spans={n} dispatches={} syncs=1 samples=9 gpu_ms(min,median,max)={:.4?} wall_ms={host:.4?} gpu_speedup={:.3}x",
                VARIANTS[v].0, if n == 1 { 1 } else { 2 * n }, times[v], times[0].1 / times[v].1,
            );
        }
    }

    baseline.truncate(1);
    candidate.truncate(1);
    f.slab.as_mut_slice::<bf16>().unwrap()[ring].copy_from_slice(&initial);
    let mut check = |f: &Fixture, floor: u32, bad: bool| {
        for v in 0..3 {
            let out = if v == 0 { &mut baseline } else { &mut candidate };
            out[0].as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            flag.as_mut_slice::<u32>().unwrap()[0] = STICKY;
            let mut enc = device.command_encoder().unwrap();
            f.encode(&mut enc, &mut reg, &device, v, floor, out, &flag);
            enc.commit_and_wait().unwrap();
            assert_eq!(flag.as_slice::<u32>().unwrap()[0], STICKY | u32::from(bad));
            if v != 0 {
                compare(&baseline, &candidate, v);
            }
        }
    };
    f.force_maximum_changes();
    check(&f, START as u32 - 3, false);
    let picks = f.spans[0].picks.as_mut_slice::<i32>().unwrap();
    picks[0] = (START / 2) as i32; // allocated but not visible yet
    picks[K + 127] = -2;
    picks[3 * K - 1] = i32::MAX;
    check(&f, 0, true);
    let span = &mut f.spans[0];
    let picks = span.picks.as_mut_slice::<i32>().unwrap();
    for i in [0, K + 127, 3 * K - 1] {
        picks[i] = -1;
    }
    span.q.as_mut_slice::<bf16>().unwrap()[(3 * H + 33) * D + 511] = bf16::NAN;
    span.phases.as_mut_slice::<f32>().unwrap()[4 * 64 + 17] = f32::NAN;
    span.window.as_mut_slice::<bf16>().unwrap()[(ROWS - 1) * D] = bf16::NAN;
    f.sinks.as_mut_slice::<f32>().unwrap()[11] = f32::INFINITY;
    check(&f, 0, true);
}
