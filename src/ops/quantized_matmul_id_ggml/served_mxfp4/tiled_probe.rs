use super::*;
use crate::ops::deepseek41_served_route::dispatch_deepseek41_served_reduce;
use half::bf16;
use std::time::Instant;

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n + 32 / dtype.size_of()])
        .unwrap()
        .slice_view(32, n)
        .with_shape(shape.to_vec())
        .unwrap()
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn banks(device: &MlxDevice, shape: DeepSeek41Shape) -> [MlxBuffer; 3] {
    let n = shape.hidden_dim() * shape.intermediate_dim() / 32 * 17;
    let mut seed = 0x51bc_6f2a_37c8_4095;
    std::array::from_fn(|_| {
        let mut bank = buffer(device, DType::U8, &[shape.experts() * n]);
        let bytes = bank.as_logical_mut_slice::<u8>().unwrap();
        for block in bytes.chunks_exact_mut(17) {
            let a = next(&mut seed);
            let b = next(&mut seed);
            block[0] = 117 + ((a ^ b) & 7) as u8;
            block[1..9].copy_from_slice(&a.to_le_bytes());
            block[9..].copy_from_slice(&b.to_le_bytes());
        }
        if shape == DeepSeek41Shape::SyntheticMain {
            for expert in bytes.chunks_exact_mut(n) {
                for (i, exponent) in [0, 1, 2, 127, 252, 253, 254].into_iter().enumerate() {
                    let block = &mut expert[i * 17..][..17];
                    block[0] = exponent;
                    for q in 0..16u8 {
                        // Both signed zero codes at the large scales; keep the
                        // ordinary comparison finite even at the top of E8M0.
                        block[1 + q as usize] = if exponent >= 252 {
                            (q & 8) | ((15 - q) & 8) << 4
                        } else {
                            q | (15 - q) << 4
                        };
                    }
                }
            }
        }
        bank
    })
}

struct Case {
    shape: DeepSeek41Shape,
    tokens: usize,
    input: MlxBuffer,
    scores: MlxBuffer,
    ids: MlxBuffer,
}

impl Case {
    fn new(device: &MlxDevice, shape: DeepSeek41Shape, counts: &[usize]) -> Self {
        let (h, k) = (shape.hidden_dim(), shape.top_k());
        let rows = counts.iter().sum::<usize>();
        let tokens = rows / k;
        assert_eq!(counts.len(), shape.experts());
        assert_eq!(tokens * k, rows);
        let mut ids = buffer(device, DType::U32, &[tokens, k]);
        let routes = ids.as_logical_mut_slice::<u32>().unwrap();
        // Distribute consecutive occurrences down token columns, then permute
        // tokens and rotate the slots. Each expert occurs at most once per row.
        let mut index = 0;
        for (expert, &count) in counts.iter().enumerate() {
            assert!(count <= tokens);
            for _ in 0..count {
                let token = (index * 73 + 19) % tokens;
                let slot = (index / tokens + token) % k;
                routes[token * k + slot] = expert as u32;
                index += 1;
            }
        }
        let mut input = buffer(device, DType::F32, &[tokens, h]);
        let mut seed = 0xc7a1_d194_5890_c3f2;
        for x in input.as_logical_mut_slice::<f32>().unwrap() {
            *x = (next(&mut seed) as i8) as f32 / 128.;
        }
        let mut scores = buffer(device, DType::F32, &[rows]);
        for (i, s) in scores.as_logical_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *s = if i % 23 == 0 {
                2f32.powi(-32)
            } else {
                1. / (2 + i % 7) as f32
            };
        }
        Self { shape, tokens, input, scores, ids }
    }

    fn outputs(&self, device: &MlxDevice, poison: bool) -> [MlxBuffer; 2] {
        let rows = self.tokens * self.shape.top_k();
        [self.shape.intermediate_dim(), self.shape.hidden_dim()].map(|n| {
            let mut out = buffer(device, DType::F32, &[rows, n]);
            // A missing store must fail in both modes. Poison starts from
            // the allocator's finite zeros, valid results from NaNs.
            if !poison {
                out.as_logical_mut_slice::<f32>().unwrap().fill(f32::NAN);
            }
            out
        })
    }

    fn run<const GATE_ONLY: bool>(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        banks: &[MlxBuffer; 3],
        plan: WidePlan,
        out: &[MlxBuffer; 2],
    ) -> [f64; 2] {
        let start = Instant::now();
        let mut enc = device.command_encoder().unwrap();
        dispatch::<GATE_ONLY>(
            &mut enc,
            registry,
            device,
            &self.input,
            &self.ids,
            &self.scores,
            banks.each_ref(),
            &out[0],
            &out[1],
            self.shape,
            plan,
        )
        .unwrap();
        let (begin, end) = enc.commit_wait_with_gpu_time().unwrap();
        [(end - begin) * 1e3, start.elapsed().as_secs_f64() * 1e3]
    }

    fn check_compact(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        banks: &[MlxBuffer; 3],
        reference: &[MlxBuffer; 2],
        poison: bool,
    ) {
        let (m, k, h) = (self.tokens, self.shape.top_k(), self.shape.hidden_dim());
        let ty = served_expert_input_dtype(m);
        assert_eq!(ty, DType::BF16);
        let mut input = buffer(device, ty, &[m, h]);
        for (dst, &x) in input.as_logical_mut_slice::<bf16>().unwrap().iter_mut()
            .zip(self.input.as_logical_slice::<f32>().unwrap())
        {
            *dst = bf16::from_f32(x);
        }
        let mut activated = buffer(device, ty, &[m * k, self.shape.intermediate_dim()]);
        let mut down = buffer(device, DType::F32, &[m * k, h]);
        let mut rounded = buffer(device, ty, &[m * k, h]);
        if !poison {
            activated.as_logical_mut_slice::<bf16>().unwrap().fill(bf16::NAN);
            down.as_logical_mut_slice::<f32>().unwrap().fill(f32::NAN);
            rounded.as_logical_mut_slice::<bf16>().unwrap().fill(bf16::NAN);
        }
        let mut enc = device.command_encoder().unwrap();
        let mut encode = |a: &MlxBuffer, y: &MlxBuffer| dispatch_deepseek41_served_experts(
            &mut enc, registry, device, &input, &self.ids, &self.scores, banks.each_ref(),
            a, y, self.shape,
        );
        assert!(encode(&reference[0], &down).is_err());
        encode(&activated, &down).unwrap();
        enc.commit_and_wait().unwrap();
        for (&x, &y) in activated.as_logical_slice::<bf16>().unwrap().iter()
            .zip(reference[0].as_logical_slice::<f32>().unwrap())
        {
            assert_eq!(x.to_f32().to_bits(), y.to_bits());
        }
        check_bits("compact raw down", &reference[1], &down, poison);
        // Both exact schedules, whichever the public route took: every tile
        // on its first list, then those under 65 rows on the 64-row kernels.
        for (tile_rows, split_rows) in [(64, 1), (128, 65)] {
            let plan = WidePlan {
                gate: TILED_GATE,
                down: TILED_DOWN,
                tile_rows,
                max_tiles_per_slab: 1,
                threads: 2 * tile_rows as u64,
                down_cols: 64,
                split_rows,
            };
            let mut split = buffer(device, ty, &[m * k, self.shape.intermediate_dim()]);
            let mut raw = buffer(device, DType::F32, &[m * k, h]);
            if !poison {
                split.as_logical_mut_slice::<bf16>().unwrap().fill(bf16::NAN);
                raw.as_logical_mut_slice::<f32>().unwrap().fill(f32::NAN);
            }
            let mut enc = device.command_encoder().unwrap();
            dispatch::<false>(
                &mut enc, registry, device, &input, &self.ids, &self.scores, banks.each_ref(),
                &split, &raw, self.shape, plan,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            for (&x, &y) in split.as_logical_slice::<bf16>().unwrap().iter()
                .zip(activated.as_logical_slice::<bf16>().unwrap())
            {
                assert_eq!(x.to_bits(), y.to_bits(), "split {split_rows} activation");
            }
            check_bits("split raw down", &down, &raw, poison);
        }

        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_experts(
            &mut enc, registry, device, &input, &self.ids, &self.scores, banks.each_ref(),
            &activated, &rounded, self.shape,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        for (&x, &y) in rounded.as_logical_slice::<bf16>().unwrap().iter()
            .zip(reference[1].as_logical_slice::<f32>().unwrap())
        {
            if poison {
                assert!(x.is_nan());
            } else {
                assert_eq!(x.to_bits(), bf16::from_f32(y).to_bits());
            }
        }
        let raw = self.reduce(device, registry, &down, poison);
        let compact = self.reduce(device, registry, &rounded, poison);
        check_bits("rounded product update", &raw, &compact, false);
    }

    fn reduce(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        products: &MlxBuffer,
        poison: bool,
    ) -> MlxBuffer {
        let (m, k, h) = (self.tokens, self.shape.top_k(), self.shape.hidden_dim());
        let mut update = buffer(device, DType::F32, &[m, h]);
        update.as_logical_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut flag = buffer(device, DType::U32, &[1]);
        flag.as_logical_mut_slice::<u32>().unwrap()[0] = 0x80;
        let mut enc = device.command_encoder().unwrap();
        dispatch_deepseek41_served_reduce(
            &mut enc, registry, device, &products.with_shape(vec![m, k, h]).unwrap(),
            &self.input, &update, &flag, self.shape, m,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        assert_eq!(flag.as_logical_slice::<u32>().unwrap()[0], 0x80 | u32::from(poison));
        update
    }

    fn compare(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        banks: &[MlxBuffer; 3],
        poison: bool,
        benchmark: bool,
    ) {
        let plans = [
            WidePlan::DIRECT,
            WidePlan::for_tokens(self.tokens, self.shape, DType::F32, device),
        ];
        assert_ne!(plans[0].gate, plans[1].gate);
        let outputs = plans.map(|_| self.outputs(device, poison));
        let m = self.tokens;
        let updates = [0, 1].map(|i| {
            self.run::<false>(device, registry, banks, plans[i], &outputs[i]);
            self.reduce(device, registry, &outputs[i][1], poison)
        });
        check_bits("activation", &outputs[0][0], &outputs[1][0], poison);
        check_bits("raw down", &outputs[0][1], &outputs[1][1], poison);
        check_bits("update", &updates[0], &updates[1], false);
        if m < 128 {
            assert_eq!(served_expert_input_dtype(m), DType::F32);
        } else {
            self.check_compact(device, registry, banks, &outputs[0], poison);
        }
        if poison {
            assert!(updates[1].as_logical_slice::<f32>().unwrap().iter().all(|x| *x == 0.));
        }
        if benchmark {
            eprintln!("m={m} tile_rows={} parity=bitwise sticky=preserved", plans[1].tile_rows);
            for gate_only in [true, false] {
                let mut samples = [[[0f64; 6]; 3]; 2];
                // Balance all six orders, including the repeated baseline.
                for rep in 0..6 {
                    for step in 0..3 {
                        let arm = (rep / 2 + step * (1 + rep % 2)) % 3;
                        let i = arm % 2;
                        let times = if gate_only {
                            self.run::<true>(device, registry, banks, plans[i], &outputs[i])
                        } else {
                            self.run::<false>(device, registry, banks, plans[i], &outputs[i])
                        };
                        for (metric, ms) in times.into_iter().enumerate() {
                            assert!(ms.is_finite() && ms > 0.);
                            samples[metric][arm][rep] = ms;
                        }
                    }
                }
                let stage = if gate_only { "map+GU" } else { "map+GU+down" };
                for (metric, data) in ["gpu", "wall"].into_iter().zip(samples) {
                    let [a, b, aa] = data.map(|mut runs| {
                        runs.sort_by(f64::total_cmp);
                        [runs[0], (runs[2] + runs[3]) / 2., runs[5]]
                    });
                    eprintln!(
                        "{stage} {metric} ms min/median/max direct={a:.4?} repeat={aa:.4?} tiled={b:.4?} speedup={:.3}x",
                        a[1] / b[1]
                    );
                }
                check_bits("timed activation", &outputs[0][0], &outputs[1][0], false);
                if !gate_only {
                    check_bits("timed raw down", &outputs[0][1], &outputs[1][1], false);
                }
            }
        }
    }
}

fn check_bits(label: &str, a: &MlxBuffer, b: &MlxBuffer, poison: bool) {
    let a = a.as_logical_slice::<f32>().unwrap();
    let b = b.as_logical_slice::<f32>().unwrap();
    assert_eq!(a.len(), b.len());
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()) {
        panic!("{label}[{i}]: direct={:08x} tiled={:08x}", a[i].to_bits(), b[i].to_bits());
    }
    if poison {
        assert!(b.iter().all(|x| x.is_nan()), "{label}: missing poison");
    } else {
        assert!(b.iter().all(|x| x.is_finite()), "{label}: nonfinite");
    }
}

#[test]
fn served_mxfp4_tiled_tails_and_faults() {
    let device = MlxDevice::new().unwrap();
    if !device.name().starts_with("Apple M5") {
        return;
    }
    let mut registry = KernelRegistry::new();
    let shape = DeepSeek41Shape::SyntheticMain;
    let weights = banks(&device, shape);
    // One replay window: direct tiles still benefit from compact storage.
    let mut direct = Case::new(&device, shape, &[8 * shape.top_k(); 16]);
    assert_eq!(direct.tokens, 128);
    assert_eq!(WidePlan::for_tokens(direct.tokens, shape, DType::BF16, &device).gate, GATE);
    for poison in [false, true] {
        if poison {
            direct.ids.as_logical_mut_slice::<u32>().unwrap()[0] = shape.experts() as u32;
        }
        let reference = direct.outputs(&device, poison);
        direct.run::<false>(&device, &mut registry, &weights, WidePlan::DIRECT, &reference);
        direct.check_compact(&device, &mut registry, &weights, &reference, poison);
    }
    for counts in [
        [0, 1, 15, 16, 17, 31, 32, 33, 95, 96, 97, 191, 192, 230, 240, 250],
        [0, 1, 15, 16, 17, 63, 64, 65, 95, 96, 97, 191, 192, 260, 270, 286],
        // 53 descriptors: partial and full 128-row tiles across grid slabs.
        [0, 1, 127, 128, 129, 255, 256, 257, 384, 511, 512, 513, 600, 640, 831, 1000],
    ] {
        let mut case = Case::new(&device, shape, &counts);
        case.compare(&device, &mut registry, &weights, false, false);
        let ids = case.ids.as_logical_mut_slice::<u32>().unwrap();
        ids[0] = ids[1];
        case.compare(&device, &mut registry, &weights, true, false);
        case.ids.as_logical_mut_slice::<u32>().unwrap()[0] = shape.experts() as u32;
        case.compare(&device, &mut registry, &weights, true, false);
    }
}

#[test]
#[ignore = "M5, full 384-expert banks and paired outputs; run alone in release mode"]
fn served_mxfp4_wide_ab() {
    let device = MlxDevice::new().unwrap();
    assert!(device.name().starts_with("Apple M5"));
    let mut registry = KernelRegistry::new();
    let shape = DeepSeek41Shape::Main;
    let weights = banks(&device, shape);
    if device.metal_device().name() == "Apple M5 Ultra" {
        // Short F32 tool suffixes: sparse routes, a partial final tile,
        // and an invalid route at the end of the final token.
        for m in [17, 44, 63, 127] {
            let rows = m * shape.top_k();
            let mut counts = vec![0; shape.experts()];
            for i in 0..rows {
                counts[shape.experts() - 1 - i % shape.experts()] += 1;
            }
            let mut case = Case::new(&device, shape, &counts);
            case.compare(&device, &mut registry, &weights, false, false);
            case.ids.as_logical_mut_slice::<u32>().unwrap()[rows - 1] = shape.experts() as u32;
            case.compare(&device, &mut registry, &weights, true, false);
        }
        // Compare the public compact route with independent direct F32
        // products below the original crossover, including the first tile.
        for m in [128, 512, 2048, 4096] {
            let counts = vec![m * shape.top_k() / shape.experts(); shape.experts()];
            let case = Case::new(&device, shape, &counts);
            let direct = case.outputs(&device, false);
            case.run::<false>(&device, &mut registry, &weights, WidePlan::DIRECT, &direct);
            case.check_compact(&device, &mut registry, &weights, &direct, false);
        }
    }
    for m in [6144, 8192] {
        let mean = m * shape.top_k() / shape.experts();
        for skew in [0, 1] {
            let counts: Vec<_> = (0..shape.experts())
                .map(|e| if e % 2 == 0 { mean - skew } else { mean + skew })
                .collect();
            eprintln!("{} m={m} counts={}/{} one CB+wait per sample", device.name(), counts[0], counts[1]);
            Case::new(&device, shape, &counts).compare(&device, &mut registry, &weights, false, true);
        }
    }
}
