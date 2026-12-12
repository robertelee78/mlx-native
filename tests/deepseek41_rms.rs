#![cfg(target_os = "macos")]

use mlx_native::ops::deepseek41_rms::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn buffer(device: &MlxDevice, shape: &[usize]) -> MlxBuffer {
    let count = shape.iter().product::<usize>();
    let base = device
        .alloc_buffer(count * 4 + 16, DType::F32, vec![count + 4])
        .unwrap();
    base.slice_view(16, count)
        .with_shape(shape.to_vec())
        .unwrap()
}

// Independent strided CPU calculation. Complete groups of 16 carry into
// the next level, and partial sums at each level fold from small to large.
fn cascade(mut values: Vec<f32>) -> f32 {
    let mut result = 0.0;
    while !values.is_empty() {
        let chunks = values.chunks_exact(16);
        result += chunks.remainder().iter().sum::<f32>();
        values = chunks.map(|c| c.iter().sum()).collect();
    }
    result
}

fn inverse(x: &[f32]) -> f32 {
    let sum = (0..8)
        .map(|lane| {
            (0..4)
                .map(|group| {
                    cascade(
                        x[lane + group * 8..]
                            .iter()
                            .step_by(32)
                            .map(|v| v * v)
                            .collect(),
                    )
                })
                .sum::<f32>()
        })
        .sum::<f32>();
    (sum / x.len() as f32 + 1e-20).sqrt().recip()
}

#[test]
fn reference_rms_and_completed_hc_projection_are_row_exact() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for width in [128, 512, 1024, 1280, 4096, 5120, 20480] {
        let rows = 12;
        let mut x = buffer(&device, &[rows, width]);
        for (i, v) in x
            .as_mut_slice::<f32>()
            .unwrap()
            .iter_mut()
            .enumerate()
            .skip(width)
        {
            let z = (i as u32).wrapping_mul(2654435761);
            *v = f32::from_bits(((119 + (z % 14)) << 23) | (z & 0x807f0000));
        }
        let expected: Vec<_> = x
            .as_slice::<f32>()
            .unwrap()
            .chunks_exact(width)
            .map(inverse)
            .collect();
        for projection in [true, false] {
            let n = if projection { 24 } else { width };
            let mut op = if projection {
                buffer(&device, &[rows, 24])
            } else {
                buffer(&device, &[width])
            };
            for (i, v) in op.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
                *v = 1.0 + (i % 97) as f32 / 256.0;
            }
            let output = buffer(&device, &[rows, n]);
            let mut encoder = device.command_encoder().unwrap();
            let operand = if projection {
                RmsOperand::HcProjection(&op)
            } else {
                RmsOperand::Weights(&op)
            };
            dispatch_deepseek41_rms(
                &mut encoder,
                &mut registry,
                &device,
                &x,
                operand,
                &output,
                1e-20,
            )
            .unwrap();
            encoder.commit_and_wait().unwrap();
            let a = x.as_slice::<f32>().unwrap();
            let b = op.as_slice::<f32>().unwrap();
            for (i, &actual) in output.as_slice::<f32>().unwrap().iter().enumerate() {
                let inv = expected[i / n];
                let reference = if projection {
                    b[i] * inv
                } else {
                    (a[i] * inv) * b[i % n]
                };
                assert_eq!(
                    actual, reference,
                    "width {width}, projection {projection}, index {i}"
                );
            }
        }
    }
}

#[test]
fn overlapping_output_cannot_overwrite_the_normalization_input() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let x = buffer(&device, &[1, 512]);
    let w = buffer(&device, &[512]);
    assert!(dispatch_deepseek41_rms(
        &mut encoder,
        &mut registry,
        &device,
        &x,
        RmsOperand::Weights(&w),
        &x,
        1e-20
    )
    .is_err());
}
