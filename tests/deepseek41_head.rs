//! Affine group conversion, width-specific head arithmetic and logical views.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_head::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn matrix(d: &MlxDevice, dtype: DType, n: usize, k: usize) -> MlxBuffer {
    let len = n * k;
    let bytes = dtype.size_of();
    d.alloc_buffer((len + 4) * bytes, dtype, vec![len + 4])
        .unwrap()
        .slice_view(4, len)
        .with_shape(vec![n, k])
        .unwrap()
}

struct Head {
    codes: MlxBuffer,
    scales: MlxBuffer,
    biases: MlxBuffer,
    invalid: MlxBuffer,
}

impl Head {
    fn new(d: &MlxDevice, n: usize, k: usize) -> Self {
        let mut invalid = d.alloc_buffer(4, DType::U32, vec![1]).unwrap();
        invalid.as_mut_slice::<u32>().unwrap()[0] = 8;
        Self {
            codes: matrix(d, DType::U32, n, k / 4),
            scales: matrix(d, DType::BF16, n, k / 64),
            biases: matrix(d, DType::BF16, n, k / 64),
            invalid,
        }
    }

    fn quantize(&self, d: &MlxDevice, reg: &mut KernelRegistry, w: &MlxBuffer) {
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_head_quantize(
            &mut enc,
            reg,
            d,
            w,
            &self.codes,
            &self.scales,
            &self.biases,
            &self.invalid,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    }

    fn project(&self, d: &MlxDevice, reg: &mut KernelRegistry, x: &MlxBuffer) -> MlxBuffer {
        let mut y = matrix(d, DType::F32, x.shape()[0], self.codes.shape()[0]);
        y.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut enc = d.command_encoder().unwrap();
        dispatch_deepseek41_head(
            &mut enc,
            reg,
            d,
            x,
            &self.codes,
            &self.scales,
            &self.biases,
            &self.invalid,
            &y,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        y
    }

    fn status(&self) -> u32 {
        self.invalid.as_slice::<u32>().unwrap()[0]
    }
}

fn affine(group: &[bf16]) -> (bf16, bf16, [u32; 16]) {
    let values = || group.iter().copied().map(f32::from);
    let lo = values().fold(f32::INFINITY, f32::min);
    let hi = values().fold(f32::NEG_INFINITY, f32::max);
    let step = ((hi - lo) / 255.).max(1e-7);
    let (bias, scale) = if lo.abs() > hi.abs() {
        (lo, step)
    } else {
        (hi, -step)
    };
    let origin = (bias / scale).round();
    let (bias, scale) = if origin == 0. {
        (0., scale)
    } else {
        (bias, bias / origin)
    };
    let mut words = [0; 16];
    for (i, value) in values().enumerate() {
        let q = ((value - bias) / scale).round().clamp(0., 255.) as u32;
        words[i / 4] |= q << (8 * (i % 4));
    }
    (bf16::from_f32(scale), bf16::from_f32(bias), words)
}

#[test]
fn affine_extrema_ties_and_unrounded_codes() {
    let d = MlxDevice::new().unwrap();
    let mut w = matrix(&d, DType::BF16, 2, 320);
    let h = Head::new(&d, 2, 320);
    let cases = [
        [0.; 4],
        [1.; 4],
        [-1.; 4],
        [1., -1., 0., 0.5],
        [0., 255., 1.5, 2.5],
        [-255., 0., -2.5, -1.5],
        [0.0625, 0.875, 0.25, 0.625],
        [-0.125, -1., -0.5, -0.875],
        [1e-9, -2e-9, 0., 1e-10],
        // The 0.5 code is 126 with the F32 step but 125 with the stored step.
        [-0.015625, 1., 0.5, 0.],
    ];
    for (i, value) in w.as_mut_slice::<bf16>().unwrap().iter_mut().enumerate() {
        *value = bf16::from_f32(cases[i / 64][i % 4]);
    }
    h.quantize(&d, &mut KernelRegistry::new(), &w);
    let words = h.codes.as_logical_slice::<u32>().unwrap();
    let scales = h.scales.as_logical_slice::<bf16>().unwrap();
    let biases = h.biases.as_logical_slice::<bf16>().unwrap();
    for (g, group) in w.as_logical_slice::<bf16>().unwrap().chunks(64).enumerate() {
        let (s, b, codes) = affine(group);
        assert_eq!(scales[g].to_bits(), s.to_bits(), "scale {g}");
        assert_eq!(biases[g].to_bits(), b.to_bits(), "bias {g}");
        assert_eq!(&words[g * 16..g * 16 + 16], &codes, "group {g}");
    }
    assert_eq!(words[9 * 16].to_le_bytes()[2], 126);
    assert_eq!(h.status(), 8);
}

#[test]
fn exact_integer_oracle_across_row_and_column_tails() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let (n, k) = (35, 1088);
    let mut h = Head::new(&d, n, k);
    let code = |i: usize| (i.wrapping_mul(37) ^ (i / 13)) as u8;
    let scale = |g: usize| if g % 3 == 0 { -1.0 } else { 1.0 };
    let bias = |g: usize| (g % 217) as f32;
    let codes = h.codes.as_mut_slice::<u32>().unwrap();
    for (i, q) in codes.iter_mut().enumerate() {
        *q = u32::from_le_bytes(std::array::from_fn(|j| code(i * 4 + j)));
    }
    let scales = h.scales.as_mut_slice::<bf16>().unwrap();
    for (g, s) in scales.iter_mut().enumerate() {
        *s = bf16::from_f32(scale(g));
    }
    let biases = h.biases.as_mut_slice::<bf16>().unwrap();
    for (g, b) in biases.iter_mut().enumerate() {
        *b = bf16::from_f32(bias(g));
    }
    let mut x = matrix(&d, DType::F32, 24, k);
    for (i, a) in x.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *a = (((i * 73) ^ (i / 31)) % 7) as f32 - 3.;
    }
    // Every product and partial sum is exactly representable in F32. The
    // tensor routes alone round each reconstructed weight before multiplying.
    for m in [1, 2, 3, 4, 5, 6, 7, 16, 17, 24] {
        let input = x.slice_view(0, m * k).with_shape(vec![m, k]).unwrap();
        let y = h.project(&d, &mut reg, &input);
        for (i, &actual) in y.as_logical_slice::<f32>().unwrap().iter().enumerate() {
            let row = &x.as_logical_slice::<f32>().unwrap()[(i / n) * k..][..k];
            let mut sum = 0.;
            for (j, &a) in row.iter().enumerate() {
                let offset = (i % n) * k + j;
                let g = offset / 64;
                let w = scale(g) * f32::from(code(offset)) + bias(g);
                let w = if m <= 6 {
                    w
                } else {
                    bf16::from_f32(w).to_f32()
                };
                sum += w * a;
            }
            assert_eq!(actual, bf16::from_f32(sum).to_f32(), "M={m} output {i}");
        }
    }
    assert_eq!(h.status(), 8);
}

#[test]
fn verify_rows_match_single_logits_and_preserve_tensor_cancellation_witnesses() {
    // Independent M5 control: start states of rows 92, 248 and 439 of a
    // 1024 x 5120 head, followed by the state at the first activation row.
    fn sample(seed: &mut u32) -> bf16 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        bf16::from_f32(((*seed >> 8) as i32 - 8388608) as f32 / 8388608.)
    }
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    register(&mut reg);
    let (n, k) = (512, 5120);
    let h = Head::new(&d, n, k);
    let mut w = matrix(&d, DType::BF16, n, k);
    let mut x = matrix(&d, DType::F32, 18, k);
    for (mut seed, row) in [1502366883, 55409827, 3395004579]
        .into_iter()
        .zip(w.as_mut_slice::<bf16>().unwrap().chunks_mut(k))
    {
        row.fill_with(|| sample(&mut seed));
    }
    let mut seed = 3276807331;
    x.as_mut_slice::<f32>()
        .unwrap()
        .fill_with(|| sample(&mut seed).to_f32());
    h.quantize(&d, &mut reg, &w);
    for m in 1..=6 {
        let input = x.slice_view(0, m * k).with_shape(vec![m, k]).unwrap();
        let y = h.project(&d, &mut reg, &input);
        let logits = y.as_logical_slice::<f32>().unwrap();
        assert_eq!(&logits[..3], &[-15.125, -0.00836181640625, -0.0771484375]);
        for (r, row) in logits.chunks_exact(n).enumerate() {
            let one = x
                .slice_view((r * k * 4) as u64, k)
                .with_shape(vec![1, k])
                .unwrap();
            let expected = h.project(&d, &mut reg, &one);
            assert_eq!(
                row,
                expected.as_logical_slice::<f32>().unwrap(),
                "M={m} r={r}"
            );
        }
    }
    // The matrix units read rounded weights. A row's sums do not depend on how
    // many rows there are.
    let wide = h.project(&d, &mut reg, &x);
    let wide = wide.as_logical_slice::<f32>().unwrap();
    assert_eq!(&wide[..3], &[-15.1875, 0.037841796875, -0.00168609619140625]);
    assert_eq!(wide[n], -4.9375);
    for m in 7..18 {
        let input = x.slice_view(0, m * k).with_shape(vec![m, k]).unwrap();
        let y = h.project(&d, &mut reg, &input);
        assert_eq!(y.as_logical_slice::<f32>().unwrap(), &wide[..m * n], "M={m}");
    }
    assert_eq!(h.status(), 8);
}

#[test]
fn nonfinite_groups_and_logits_set_sticky_bit_and_zero_results() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let h = Head::new(&d, 1, 64);
    let mut w = matrix(&d, DType::BF16, 1, 64);
    w.as_mut_slice::<bf16>().unwrap().fill(bf16::ONE);
    w.as_mut_slice::<bf16>().unwrap()[63] = bf16::NAN;
    h.quantize(&d, &mut reg, &w);
    assert_eq!(h.status(), 9);
    assert_eq!(h.biases.as_logical_slice::<bf16>().unwrap(), &[bf16::ZERO]);
    assert_eq!(h.scales.as_logical_slice::<bf16>().unwrap(), &[bf16::ZERO]);
    assert_eq!(h.codes.as_logical_slice::<u32>().unwrap(), &[0; 16]);
    for m in [1, 5, 6, 24] {
        let h = Head::new(&d, 1, 64);
        let mut x = matrix(&d, DType::F32, m, 64);
        x.as_mut_slice::<f32>().unwrap()[m * 64 - 1] = f32::INFINITY;
        let y = h.project(&d, &mut reg, &x);
        assert_eq!(h.status(), 9);
        assert_eq!(y.as_logical_slice::<f32>().unwrap()[m - 1], 0.);
    }
}

#[test]
fn rejects_bad_layouts_before_resolving_pipelines() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut enc = d.command_encoder().unwrap();
    let h = Head::new(&d, 64, 64);
    let w = matrix(&d, DType::BF16, 64, 64);
    let x = matrix(&d, DType::F32, 1, 64);
    let y = matrix(&d, DType::F32, 1, 64);
    assert!(dispatch_deepseek41_head_quantize(
        &mut enc, &mut reg, &d, &w, &h.codes, &h.scales, &h.scales, &h.invalid,
    )
    .is_err());
    let mut reject = |input: &MlxBuffer, codes: &MlxBuffer, out: &MlxBuffer| {
        assert!(dispatch_deepseek41_head(
            &mut enc, &mut reg, &d, input, codes, &h.scales, &h.biases, &h.invalid, out,
        )
        .is_err());
    };
    reject(&x, &h.codes, &x);
    reject(&x, &matrix(&d, DType::F32, 64, 16), &y);
    reject(&x, &h.codes, &y.with_shape(vec![64, 1]).unwrap());
    reject(
        &x,
        &d.alloc_buffer(4, DType::U32, vec![64, 16]).unwrap(),
        &y,
    );
    reject(&matrix(&d, DType::F32, 1, 65), &h.codes, &y);
    reject(
        &matrix(&d, DType::F32, 25, 64),
        &h.codes,
        &matrix(&d, DType::F32, 25, 64),
    );
    assert_eq!(reg.cached_count(), 0);
}
