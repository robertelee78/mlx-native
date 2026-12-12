#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_served_markov::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice, MlxError};

fn feature(k: usize) -> f32 {
    match k {
        0..=4 | 64 | 128 | 129 => 1.,
        _ => (k + 1) as f32 / 128.,
    }
}

fn initial_logit(row: usize) -> f32 {
    // Preserve a low bit that would be lost if the add were rounded to BF16.
    (row % 113) as f32 / 32. + 1. / 4096.
}

// Each specified input is one. The unit disappears next to H in F32, so
// these expected biases distinguish reduction orders without replaying a GPU tree.
const H: f32 = 67_108_864.;
const WITNESSES: [(&[(usize, f32)], f32); 7] = [
    (&[(0, H), (1, 1.), (2, -H), (3, 1.)], 1.), // serial within a lane
    (&[(0, H), (128, -H), (129, 1.)], 1.),      // no restart at the second half
    (&[(0, H), (1, 1.), (128, -H)], 0.),        // first four products before the next four
    (&[(0, H), (4, 1.), (64, -H)], 1.),         // lanes 0 and 16 cancel before lane 1
    (&[(0, H), (4, -H), (64, 1.)], 0.),         // lane 16's unit is lost first
    (&[(0, 1.), (1, 1. / 256.)], 1.),           // BF16 half-way, lower neighbor even
    (&[(0, 1.), (1, 3. / 256.)], 1. + 2. / 128.), // lower neighbor odd
];

#[test]
fn biases_every_logit_in_place_including_partial_tiles() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for n in [1, 37, 129_280] {
        // Adjacent views of one allocation: the input guards the left edge.
        let len = 1 + 256 + n + 1;
        let mut arena = device.alloc_buffer(len * 4, DType::F32, vec![len]).unwrap();
        let data = arena.as_mut_slice::<f32>().unwrap();
        for (i, x) in data[1..257].iter_mut().enumerate() {
            *x = feature(i);
        }
        for (r, logit) in data[257..257 + n].iter_mut().enumerate() {
            *logit = initial_logit(r);
        }
        data[len - 1] = -123.;
        let input = arena.slice_view(4, 256).with_shape(vec![1, 256]).unwrap();
        let logits = arena.slice_view(257 * 4, n);
        let mut weight = device
            .alloc_buffer((n * 256 + 2) * 2, DType::BF16, vec![n * 256 + 2])
            .unwrap()
            .slice_view(4, n * 256)
            .with_shape(vec![n, 256])
            .unwrap();
        for (r, row) in weight
            .as_mut_slice::<bf16>()
            .unwrap()
            .chunks_exact_mut(256)
            .enumerate()
        {
            if let Some(&(terms, _)) = WITNESSES.get(r) {
                for &(k, value) in terms {
                    row[k] = bf16::from_f32(value);
                }
            } else if r == WITNESSES.len() {
                row.fill(bf16::from_f32(-1.));
            } else {
                row[r % 256] = bf16::from_f32((r % 251 + 1) as f32 / 128.);
            }
        }
        let mut encoder = device.command_encoder().unwrap();
        dispatch_deepseek41_served_markov(
            &mut encoder,
            &mut registry,
            &device,
            &input,
            &weight,
            &logits,
        )
        .unwrap();
        encoder.commit_and_wait().unwrap();

        let result = arena.as_slice::<f32>().unwrap();
        for (k, &x) in result[1..257].iter().enumerate() {
            assert_eq!(x, feature(k));
        }
        assert_eq!(result[len - 1], -123.);
        for (r, &actual) in result[257..257 + n].iter().enumerate() {
            // The dense and single-coefficient rows are exact binary fractions.
            let bias = if let Some(&(_, expected)) = WITNESSES.get(r) {
                expected
            } else if r == WITNESSES.len() {
                bf16::from_f32(-(0..256).map(feature).sum::<f32>()).to_f32()
            } else {
                bf16::from_f32(feature(r % 256) * (r % 251 + 1) as f32 / 128.).to_f32()
            };
            assert_eq!(
                actual.to_bits(),
                (initial_logit(r) + bias).to_bits(),
                "N={n}, row={r}"
            );
        }
    }
    for name in DEEPSEEK41_SERVED_MARKOV_KERNELS {
        assert!(registry.pipeline_identity(name).unwrap().precise_fp32_math);
    }
}

#[test]
fn rejects_bad_views_and_partial_aliases() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let mut reject = |x: &MlxBuffer, w: &MlxBuffer, y: &MlxBuffer| {
        assert!(matches!(
            dispatch_deepseek41_served_markov(&mut encoder, &mut registry, &device, x, w, y),
            Err(MlxError::InvalidArgument(_))
        ));
    };
    let arena = device.alloc_buffer(260 * 4, DType::F32, vec![260]).unwrap();
    let x = arena.slice_view(0, 256).with_shape(vec![1, 256]).unwrap();
    let y = arena.slice_view(256 * 4, 4);
    let w = device
        .alloc_buffer(4 * 256 * 2, DType::BF16, vec![4, 256])
        .unwrap();
    let alias = w.view_dtype(DType::F32).unwrap();
    reject(&x, &w, &arena.slice_view(255 * 4, 4));
    reject(&x, &w, &alias.slice_view(4, 4));
    reject(
        &alias.slice_view(4, 256).with_shape(vec![1, 256]).unwrap(),
        &w,
        &y,
    );
    reject(
        &arena.slice_view(2, 256).with_shape(vec![1, 256]).unwrap(),
        &w,
        &y,
    );
    reject(&x, &w, &y.slice_view(0, 3));
    reject(&x, &w, &y.with_shape(vec![1, 4]).unwrap());
    reject(
        &x,
        &w.view_dtype(DType::F16)
            .unwrap()
            .with_shape(vec![4, 256])
            .unwrap(),
        &y,
    );
    reject(&x, &w.with_shape(vec![8, 128]).unwrap(), &y);
}
