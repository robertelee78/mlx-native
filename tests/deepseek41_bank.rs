//! An independent attention witness. Different channels identify the last
//! real pick, local window, and first and last donor. A second softmax, an
//! omitted column or a fabricated history token changes the expected mass.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_attention::DeepSeek41AttentionParams;
use mlx_native::ops::deepseek41_decode::{self as decode, DeepSeek41DecodePolicy as Policy};
use mlx_native::ops::deepseek41_prefill::{self as prefill, DeepSeek41PrefillRoute as Route};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const D: usize = 512;
const H: usize = 64;
const STICKY: u32 = 128;

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let root = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    root.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

struct Case {
    q: MlxBuffer,
    slab: MlxBuffer,
    window: MlxBuffer,
    picks: Option<MlxBuffer>,
    phases: MlxBuffer,
    sinks: MlxBuffer,
    flag: MlxBuffer,
    output: MlxBuffer,
    scratch: Option<MlxBuffer>,
    bank: MlxBuffer,
    params: DeepSeek41AttentionParams,
    k: usize,
}

impl Case {
    fn new(dev: &MlxDevice, start: usize, rows: usize, ratio: usize, donors: usize) -> Self {
        let bf = |shape: &[usize]| {
            let mut b = buffer(dev, DType::BF16, shape);
            b.as_mut_slice::<bf16>().unwrap().fill(bf16::ZERO);
            b
        };
        let mut q = bf(&[1, rows, H, D]);
        for (i, head) in q
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(D)
            .enumerate()
        {
            head[0] = bf16::from_f32((i % 2) as f32);
        }
        let count = (start + rows) / ratio;
        let k = count.min(512);
        let mut slab = bf(&[1, 137 + count, D]);
        let mut window = bf(&[1, rows, D]);
        for kv in slab
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(D)
            .skip(4)
            .take(128)
            .chain(window.as_mut_slice::<bf16>().unwrap().chunks_exact_mut(D))
        {
            kv[2] = bf16::ONE;
        }
        if count > 0 {
            slab.as_mut_slice::<bf16>().unwrap()[(137 + k - 1) * D + 1] = bf16::from_f32(256.);
        }
        let picks = (k != 0).then(|| {
            let mut b = buffer(dev, DType::I32, &[1, rows, 512]);
            for (r, ids) in b
                .as_mut_slice::<i32>()
                .unwrap()
                .chunks_exact_mut(512)
                .enumerate()
            {
                ids.fill(-1);
                for (i, slot) in ids.iter_mut().take((start + r + 1) / ratio).enumerate() {
                    if r % 2 == 0 || i % 2 == 1 {
                        *slot = i as i32;
                    }
                }
            }
            b
        });
        let mut bank = bf(&[1, donors, D]);
        let values = bank.as_mut_slice::<bf16>().unwrap();
        for kv in values.chunks_exact_mut(D) {
            kv[0] = bf16::from_f32(8.);
        }
        values[3] = bf16::from_f32(256.);
        values[(donors - 1) * D + 4] = bf16::from_f32(-256.);
        let mut phases = buffer(dev, DType::F32, &[rows, 64]);
        for pair in phases.as_mut_slice::<f32>().unwrap().chunks_exact_mut(2) {
            pair.copy_from_slice(&[1., 0.]);
        }
        let mut sinks = buffer(dev, DType::F32, &[H]);
        for (h, sink) in sinks.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *sink = if h < 32 { 0. } else { 5. };
        }
        let mut flag = buffer(dev, DType::U32, &[1]);
        flag.as_mut_slice::<u32>().unwrap()[0] = STICKY;
        Self {
            output: buffer(dev, DType::F32, q.shape()),
            q,
            slab,
            window,
            picks,
            phases,
            sinks,
            flag,
            bank,
            scratch: (rows <= 16).then(|| buffer(dev, DType::F32, &[rows, H, 8, 514])),
            k,
            params: DeepSeek41AttentionParams {
                start_pos: start as u32,
                window_offset: 4,
                compressed_offset: 137,
                ratio: ratio as u32,
            },
        }
    }

    fn dispatch(
        &self,
        dev: &MlxDevice,
        reg: &mut KernelRegistry,
        bank: &MlxBuffer,
        route: Option<Route>,
        floor: u32,
    ) -> bool {
        let mut enc = dev.command_encoder().unwrap();
        let result = if let Some(mode) = route {
            prefill::dispatch_deepseek41_prefill_with_bank(
                &mut enc,
                reg,
                dev,
                &self.q,
                &self.slab,
                &self.window,
                &self.sinks,
                self.picks.as_ref(),
                &self.phases,
                &self.flag,
                &self.output,
                &self.params,
                floor,
                self.k as u32,
                mode,
                Some(bank),
            )
        } else {
            let policy = if self.q.shape()[1] <= 6 {
                Policy::Fused
            } else {
                Policy::Unfused
            };
            decode::dispatch_deepseek41_decode_with_bank(
                &mut enc,
                reg,
                dev,
                &self.q,
                &self.slab,
                &self.window,
                &self.sinks,
                self.picks.as_ref(),
                &self.phases,
                self.scratch.as_ref().unwrap(),
                &self.flag,
                &self.output,
                &self.params,
                self.k as u32,
                policy,
                Some(bank),
            )
        };
        if result.is_err() {
            return false;
        }
        enc.commit_and_wait().unwrap();
        true
    }

    fn check(
        &mut self,
        dev: &MlxDevice,
        reg: &mut KernelRegistry,
        route: Option<Route>,
        floor: u32,
    ) {
        self.output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        assert!(self.dispatch(dev, reg, &self.bank, route, floor));
        assert_eq!(self.flag.as_slice::<u32>().unwrap()[0], STICKY);
        let donors = self.bank.shape()[1] as f64;
        for (i, values) in self
            .output
            .as_slice::<f32>()
            .unwrap()
            .chunks_exact(D)
            .enumerate()
        {
            let (r, h) = (i / H, i % H);
            let end = self.params.start_pos as usize + r + 1;
            let window = (end - floor as usize).min(128) as f64;
            let visible = (end / self.params.ratio as usize).min(512);
            let picks = if r % 2 == 0 { visible } else { visible / 2 };
            let last = self.k > 0 && self.k == visible && (r % 2 == 0 || self.k % 2 == 0);
            let w = (8.0 * (h % 2) as f64 / (D as f64).sqrt()).exp();
            let den =
                window + picks as f64 + w * donors + (if h < 32 { 0.0f64 } else { 5.0f64 }).exp();
            for (j, numerator) in [
                8. * w * donors,
                if last { 256. } else { 0. },
                window,
                256. * w,
                -256. * w,
            ]
            .into_iter()
            .enumerate()
            {
                let expected = numerator / den;
                let got = f64::from(values[j]);
                assert!(
                    (got - expected).abs() <= 0.006 * expected.abs() + 1e-6,
                    "{route:?} row {r} head {h} channel {j}: {got} vs {expected}"
                );
            }
            assert!(values[5..].iter().all(|&x| x == 0.));
        }
    }
}

#[test]
fn always_visible_without_replacing_any_real_pick() {
    let dev = MlxDevice::new().unwrap();
    for source in [false, true] {
        let mut reg = KernelRegistry::new();
        if source {
            decode::register(&mut reg);
            prefill::register(&mut reg);
        }
        for (start, rows, ratio, donors) in [
            (0, 1, 2, 1),
            (0, 1, 1, 4),
            (1, 6, 2, 3),
            (4, 7, 2, 3),
            (126, 1, 1, 128),
            (510, 1, 1, 128),
            (511, 1, 1, 128),
            (1010, 16, 2, 64),
            (533, 256, 1, 128),
        ] {
            let mut c = Case::new(&dev, start, rows, ratio, donors);
            if rows <= 16 {
                c.check(&dev, &mut reg, None, 0);
            }
            if c.k % 64 == 0 {
                c.check(&dev, &mut reg, Some(Route::FlashGrouped), 0);
                c.check(&dev, &mut reg, Some(Route::Gather), start as u32);
            } else {
                c.check(&dev, &mut reg, Some(Route::Wide), start as u32);
            }
        }
    }
}

#[test]
fn prefill_rejects_writing_through_a_donor_alias() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut case = Case::new(&dev, 0, 1, 2, 1);
    case.output = buffer(&dev, DType::BF16, case.q.shape());
    let alias = case
        .output
        .slice_view(0, D)
        .with_shape(vec![1, 1, D])
        .unwrap();
    let route = Some(Route::Gather);
    assert!(case.dispatch(&dev, &mut reg, &case.bank, route, 0));
    assert!(!case.dispatch(&dev, &mut reg, &alias, route, 0));
}

#[test]
fn reject_bad_donor_geometry_and_do_not_clear_faults() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for route in [None, Some(Route::Gather)] {
        let mut case = Case::new(&dev, 0, 1, 2, 3);
        for bad in [
            buffer(&dev, DType::BF16, &[1, 65, D]),
            buffer(&dev, DType::BF16, &[1, 1, D - 1]),
            buffer(&dev, DType::F32, &[1, 1, D]),
        ] {
            assert!(!case.dispatch(&dev, &mut reg, &bad, route, 0));
        }
        let odd = Case::new(&dev, 0, 1, 1, 3);
        assert!(!odd.dispatch(&dev, &mut reg, &odd.bank, route, 0));
        let mut local = Case::new(&dev, 0, 1, 2, 1);
        local.params.ratio = 0;
        assert!(!local.dispatch(&dev, &mut reg, &local.bank, route, 0));
        case.bank.as_mut_slice::<bf16>().unwrap()[2 * D] = bf16::NAN;
        assert!(case.dispatch(&dev, &mut reg, &case.bank, route, 0));
        assert_eq!(case.flag.as_slice::<u32>().unwrap()[0], STICKY | 1);
        assert!(case
            .output
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|&x| x == 0.));
    }
}
