#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41_served_phases::dispatch_deepseek41_served_phases;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn buffer(dev: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let storage = dev
        .alloc_buffer((n + 8) * dtype.size_of(), dtype, vec![n + 8])
        .unwrap();
    storage
        .slice_view(16, n)
        .with_shape(shape.to_vec())
        .unwrap()
}

fn periods(yarn: bool) -> [f32; 32] {
    let base: f32 = if yarn { 160_000. } else { 10_000. };
    let correction =
        |beta: f64| 32. * (65_536. / (beta * std::f64::consts::TAU)).ln() / f64::from(base).ln();
    let low = correction(32.).floor();
    let high = correction(1.).ceil();
    std::array::from_fn(|k| {
        let mut freq = base.powf(k as f32 / 32.).recip();
        if yarn {
            let smooth = 1. - ((k as f64 - low) / (high - low)).clamp(0., 1.) as f32;
            freq = freq / 16. * (1. - smooth) + freq * smooth;
        }
        freq.recip()
    })
}

#[test]
fn forward_pairs_include_completed_odd_start_and_long_context() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut input = buffer(&dev, DType::F32, &[32]);
    for yarn in [false, true] {
        let table = periods(yarn);
        input.as_mut_slice::<f32>().unwrap().copy_from_slice(&table);
        for (start, ratio, positions) in [
            (0, 1, &[0, 1, 2][..]),
            (127, 2, &[126, 128, 130]),
            (1_000_000, 1, &[1_000_000]),
            (1_048_571, 2, &[1_048_570, 1_048_572, 1_048_574]),
        ] {
            let mut output = buffer(&dev, DType::F32, &[positions.len(), 64]);
            output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            let mut enc = dev.command_encoder().unwrap();
            dispatch_deepseek41_served_phases(
                &mut enc, &mut reg, &dev, &input, &output, start, ratio,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            for (&pos, row) in positions
                .iter()
                .zip(output.as_slice::<f32>().unwrap().chunks_exact(64))
            {
                for (k, pair) in row.chunks_exact(2).enumerate() {
                    let angle = f64::from(pos) / f64::from(table[k]);
                    let (sin, cos) = angle.sin_cos();
                    // Fast reciprocal and product each round before range reduction.
                    let tolerance = 2e-6 + 2. * f64::from(f32::EPSILON) * angle;
                    let [c, s] = [f64::from(pair[0]), f64::from(pair[1])];
                    assert!(
                        (c - cos).hypot(s - sin) <= tolerance,
                        "pos={pos} pair={k} yarn={yarn}: {pair:?} expected [{cos}, {sin}]"
                    );
                    assert!((c.hypot(s) - 1.).abs() < 2e-6);
                }
            }
        }
    }
}

#[test]
fn reject_alias_malformed_tables_and_inexact_positions() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut enc = dev.command_encoder().unwrap();
    let input = buffer(&dev, DType::F32, &[32]);
    let output = buffer(&dev, DType::F32, &[2, 64]);
    let alias = output.slice_view(64, 32).with_shape(vec![32]).unwrap();
    let half = buffer(&dev, DType::F16, &[32]);
    let flat = buffer(&dev, DType::F32, &[128]);
    let short = buffer(&dev, DType::F32, &[31]);
    for (periods, phases, start, ratio) in [
        (&alias, &output, 0, 1),
        (&half, &output, 0, 1),
        (&short, &output, 0, 1),
        (&input, &flat, 0, 1),
        (&input, &output, 0, 0),
        (&input, &output, 0, 3),
        (&input, &output, u32::MAX, 1),
        (&input, &output, (1 << 24) - 2, 2),
    ] {
        assert!(dispatch_deepseek41_served_phases(
            &mut enc, &mut reg, &dev, periods, phases, start, ratio
        )
        .is_err());
    }
}
