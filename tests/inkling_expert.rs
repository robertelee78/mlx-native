//! Independent numeric checks on logical source rows, not dequantized GPU output.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::inkling_expert::*;
use mlx_native::{
    CommandEncoder, DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice,
};

#[path = "inkling_expert/guards.rs"]
mod guards;
#[path = "inkling_expert/projection.rs"]
mod projection;

fn alloc(d: &MlxDevice, ty: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    d.alloc_buffer(n * ty.size_of() + 32, ty, vec![n])
        .unwrap()
        .slice_view(16, n)
        .with_shape(shape.to_vec())
        .unwrap()
}
fn fill<T: bytemuck::Pod>(x: &mut MlxBuffer, mut f: impl FnMut(usize) -> T) {
    for (i, v) in x.as_mut_slice::<T>().unwrap().iter_mut().enumerate() {
        *v = f(i);
    }
}
fn u(x: &MlxBuffer) -> &[u32] {
    x.as_slice().unwrap()
}
fn f(x: &MlxBuffer) -> &[f32] {
    x.as_slice().unwrap()
}
fn b(x: &MlxBuffer) -> &[bf16] {
    x.as_slice().unwrap()
}
fn origin(r: &KernelRegistry, name: &str) {
    let id = r.pipeline_identity(name).unwrap();
    let runtime = matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0" | "off" | "false")
    );
    assert_eq!(
        id.origin,
        if runtime {
            KernelPipelineOrigin::RuntimeSource
        } else {
            KernelPipelineOrigin::PrecompiledMetallib
        },
        "{name}"
    );
    assert!(id.precise_fp32_math, "{name}");
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

#[test]
fn full_router_masked_lanes_correction_and_unbiased_weights() {
    const K: usize = 2304;
    const E: usize = 128;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let valid = [8, 0, 3, 1];
    let live = |row: usize| row % 8 < valid[row / 8] as usize;
    let batch = Batch::new(8, &valid).unwrap();
    let mut x = alloc(&d, DType::BF16, &[32, K]);
    let mut router = alloc(&d, DType::BF16, &[E, K]);
    let mut bias = alloc(&d, DType::F32, &[E]);
    let logits = alloc(&d, DType::F32, &[32, E]);
    let ids = alloc(&d, DType::U32, &[32, 8]);
    let weights = alloc(&d, DType::F32, &[32, 8]);
    let status = alloc(&d, DType::U32, &[1]);
    fill(&mut x, |i| {
        if live(i / K) {
            bf16::from_f32(((i * 13 % 47) as f32 - 23.) / 128.)
        } else {
            bf16::NAN
        }
    });
    fill(&mut router, |i| {
        bf16::from_f32(((i * 31 % 67) as f32 - 33.) / 128.)
    });
    fill(&mut bias, |i| if i == 127 { 2f32 } else { i as f32 / 512. });
    let mut e = d.command_encoder().unwrap();
    batch
        .dispatch_router(&mut e, &mut r, &d, &x, &router, &logits, &status)
        .unwrap();
    batch
        .dispatch_top8(&mut e, &mut r, &d, &logits, &bias, &ids, &weights, &status)
        .unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(u(&status), &[0]);
    origin(&r, "inkling_expert_router");
    origin(&r, "inkling_expert_top8");
    for row in 0..32 {
        let selected = &u(&ids)[row * 8..][..8];
        let got = &f(&weights)[row * 8..][..8];
        let log = &f(&logits)[row * E..][..E];
        if !live(row) {
            assert_eq!(log, &[0.; E]);
            assert_eq!(selected, &[0; 8]);
            assert_eq!(got, &[0.; 8]);
            continue;
        }
        let mut scores = [0.; E];
        for (id, s) in scores.iter_mut().enumerate() {
            let dot: f32 = b(&x)[row * K..][..K]
                .iter()
                .zip(&b(&router)[id * K..])
                .map(|(x, y)| x.to_f32() * y.to_f32())
                .sum();
            assert_eq!(log[id], dot);
            *s = sigmoid(dot);
        }
        let mut order: Vec<_> = (0..E).collect();
        let rank = |i: usize| scores[i] + f(&bias)[i];
        order.sort_by(|&i, &j| rank(j).total_cmp(&rank(i)));
        let sum = order[..8].iter().map(|&i| scores[i]).sum::<f32>() + 1e-20;
        for (slot, &id) in order[..8].iter().enumerate() {
            assert_eq!(selected[slot] as usize, id);
            assert!((got[slot] - scores[id] / sum * 8.).abs() < 1e-6);
        }
    }
}

#[test]
fn router_retries_whole_simd_on_subnormal_in_a_ragged_tail() {
    const K: usize = 65;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut x = alloc(&d, DType::BF16, &[2, K]);
    let mut matrix = alloc(&d, DType::BF16, &[8, K]);
    let out = alloc(&d, DType::F32, &[2, 8]);
    let status = alloc(&d, DType::U32, &[1]);
    fill(&mut x, |i| {
        if i == 2 * K - 1 {
            bf16::from_bits(1)
        } else {
            bf16::from_f32(1.)
        }
    });
    fill(&mut matrix, |i| match i % K {
        0 => bf16::from_f32(8.),
        32 => bf16::from_f32(-8.),
        64 if i / K < 4 => bf16::from_bits(1 + (i / K) as u16),
        64 => bf16::from_f32(-1.),
        _ => bf16::from_bits(0x8000),
    });
    let mut e = d.command_encoder().unwrap();
    Batch::new(2, &[2])
        .unwrap()
        .dispatch_router(&mut e, &mut r, &d, &x, &matrix, &out, &status)
        .unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(u(&status), &[0]);
    for (i, value) in f(&out).iter().enumerate() {
        let want = b(&x)[i / 8 * K + 64].to_f32() * b(&matrix)[i % 8 * K + 64].to_f32();
        assert_eq!(value.to_bits(), want.to_bits());
    }
}

#[test]
fn router_preserves_the_normal_lattice_boundary_after_unrolling() {
    // (1+2^-7)^2 - (1+2^-6) = 2^-14. With both exponents -56 the
    // residual is exactly F32::MIN_POSITIVE; lowering either exponent
    // by one requires the precise path even though both inputs are normal.
    const K: usize = 32 * 8 + 1;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut x = alloc(&d, DType::BF16, &[2, K]);
    let mut w = alloc(&d, DType::BF16, &[8, K]);
    let logits = alloc(&d, DType::F32, &[2, 8]);
    let status = alloc(&d, DType::U32, &[1]);
    fill(&mut x, |i| {
        let base = (71 - (i / K) as u16) << 7;
        bf16::from_bits(match i % K {
            0 => base + 1,
            256 => base,
            _ => 0,
        })
    });
    fill(&mut w, |i| {
        let col = i / K;
        let base = (71 - (col % 2) as u16) << 7;
        let sign = ((col / 2 % 2) as u16) << 15;
        bf16::from_bits(
            sign ^ match i % K {
                0 => base + 1,
                256 => (base + 2) | 0x8000,
                _ => 0,
            },
        )
    });
    let mut e = d.command_encoder().unwrap();
    Batch::new(2, &[2])
        .unwrap()
        .dispatch_router(&mut e, &mut r, &d, &x, &w, &logits, &status)
        .unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(u(&status), &[0]);
    for (i, v) in f(&logits).iter().enumerate() {
        let expected = ((i as u32 / 2 % 2) << 31) | (0x0080_0000u32 >> (i / 8 + i % 2));
        assert_eq!(v.to_bits(), expected, "row {}, expert {}", i / 8, i % 8);
    }
}

#[test]
fn top8_eighth_boundary_ties_one_ulp_and_zero_mass() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(2, &[2]).unwrap();
    let mut logits = alloc(&d, DType::F32, &[2, 128]);
    fill(&mut logits, |i| if i < 128 { 0f32 } else { -1000. });
    let mut bias = alloc(&d, DType::F32, &[128]);
    let ids = alloc(&d, DType::U32, &[2, 8]);
    let weights = alloc(&d, DType::F32, &[2, 8]);
    let status = alloc(&d, DType::U32, &[1]);
    for (perturb, last) in [(0., 7), (2f32.powi(-25), 7), (2f32.powi(-24), 127)] {
        fill(&mut bias, |i| {
            if i < 7 {
                1.
            } else if i == 127 {
                perturb
            } else {
                0.
            }
        });
        let mut e = d.command_encoder().unwrap();
        batch
            .dispatch_top8(&mut e, &mut r, &d, &logits, &bias, &ids, &weights, &status)
            .unwrap();
        e.commit_and_wait().unwrap();
        assert_eq!(u(&status), &[0]);
        assert_eq!(&u(&ids)[..8], &[0, 1, 2, 3, 4, 5, 6, last]);
        assert_eq!(&f(&weights)[..8], &[1.; 8]);
        assert_eq!(&f(&weights)[8..], &[0.; 8]);
    }
}

#[test]
fn gate_uses_raw_sigmoid_both_caps_interleave_and_bf16() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1, 0, 1, 1]).unwrap();
    let mut input = alloc(&d, DType::BF16, &[32, 2304]);
    let output = alloc(&d, DType::BF16, &[32, 1152]);
    let status = alloc(&d, DType::U32, &[1]);
    let pairs = [
        [8., -100.],
        [-9., 43.],
        [0., 0.],
        [-0., 25.],
        [1.0625, 3.75],
        [300., -800.],
        [f32::from_bits(0x10000), 4.],
    ];
    fill(&mut input, |i| {
        if i / 2304 / 8 == 1 {
            bf16::NAN
        } else {
            bf16::from_f32(pairs[(i / 2) % pairs.len()][i % 2])
        }
    });
    let mut e = d.command_encoder().unwrap();
    batch
        .dispatch_swiglu(&mut e, &mut r, &d, &input, &output, &status)
        .unwrap();
    e.commit_and_wait().unwrap();
    origin(&r, "inkling_expert_swiglu");
    assert_eq!(u(&status), &[0]);
    for (i, y) in b(&output).iter().enumerate() {
        let [g, u] = pairs[i % pairs.len()];
        let cap = |v: f32, c: f32| (v / c).tanh() * c;
        let want = if i / 1152 / 8 == 1 {
            0.
        } else {
            cap(g, 4.) * sigmoid(g) * cap(u, 25.)
        };
        assert_eq!(y.to_bits(), bf16::from_f32(want).to_bits(), "pair {i}");
    }
}

#[test]
fn reduce_orders_by_id_not_score_and_rounds_only_after_sum() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(3, &[2]).unwrap();
    let mut ids = alloc(&d, DType::U32, &[3, 8]);
    let mut weights = alloc(&d, DType::F32, &[3, 8]);
    let mut down = alloc(&d, DType::BF16, &[24, 2304]);
    let accumulated = alloc(&d, DType::F32, &[3, 2304]);
    let out = alloc(&d, DType::BF16, &[3, 2304]);
    let status = alloc(&d, DType::U32, &[1]);
    fill(&mut ids, |i| {
        if i >= 16 {
            u32::MAX
        } else {
            [127, 1, 9, 7, 15, 90, 10, 30][i % 8]
        }
    });
    fill(&mut weights, |i| {
        if i >= 16 {
            f32::NAN
        } else {
            [1., 1., 1., 1., 0.01, 0.5, 0.1, 0.125][i % 8]
        }
    });
    fill(&mut down, |i| {
        if i / 2304 >= 16 {
            bf16::NAN
        } else {
            bf16::from_f32([33554432., 1., -33554432., 3., 4., 5., 6., 7.][i / 2304 % 8])
        }
    });
    let mut e = d.command_encoder().unwrap();
    batch
        .dispatch_reduce(
            &mut e,
            &mut r,
            &d,
            &ids,
            &weights,
            &down,
            &accumulated,
            &out,
            &status,
        )
        .unwrap();
    e.commit_and_wait().unwrap();
    origin(&r, "inkling_expert_reduce");
    assert_eq!(u(&status), &[0]);
    for i in 0..3 * 2304 {
        let want = if i / 2304 == 2 {
            0.
        } else {
            3.0f32 * 0.1 + 4. * 0.01 + 5. * 0.125 + 6. * 0.5 + 7.
        };
        assert_eq!(f(&accumulated)[i], want);
        assert_eq!(b(&out)[i], bf16::from_f32(want));
    }
}

#[test]
fn invalid_routes_and_nonfinite_stages_are_sticky() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    let mut status = alloc(&d, DType::U32, &[1]);
    let mut ids = alloc(&d, DType::U32, &[1, 8]);
    let mut w = alloc(&d, DType::F32, &[1, 8]);
    let mut x = alloc(&d, DType::BF16, &[1, 2]);
    let gate = alloc(&d, DType::BF16, &[1, 1]);
    let matrix = alloc(&d, DType::BF16, &[8, 2]);
    let logits = alloc(&d, DType::F32, &[1, 8]);
    let mut bias = alloc(&d, DType::F32, &[8]);
    let down = alloc(&d, DType::BF16, &[8, 1]);
    let sum = alloc(&d, DType::F32, &[1, 1]);
    fill(&mut x, |_| bf16::INFINITY);
    fill(&mut bias, |_| f32::NAN);
    for stage in 0..6 {
        fill(&mut status, |_| 0x80000000u32);
        fill(&mut ids, |i| match stage {
            3 => 0,
            4 if i == 7 => 128,
            _ => i as u32,
        });
        fill(&mut w, |_| if stage == 5 { f32::NAN } else { 1. });
        let mut e = d.command_encoder().unwrap();
        match stage {
            0 => batch.dispatch_router(&mut e, &mut r, &d, &x, &matrix, &logits, &status),
            1 => batch.dispatch_top8(&mut e, &mut r, &d, &logits, &bias, &ids, &w, &status),
            2 => batch.dispatch_swiglu(&mut e, &mut r, &d, &x, &gate, &status),
            _ => batch.dispatch_reduce(&mut e, &mut r, &d, &ids, &w, &down, &sum, &gate, &status),
        }
        .unwrap();
        e.commit_and_wait().unwrap();
        assert!(u(&status)[0] > 0x80000000, "stage {stage}");
    }
}

#[test]
fn paired_top8_pack_rejects_cross_aliases_and_keeps_both_error_sources() {
    use mlx_native::ops::inkling_activation::Planes;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    let mut logits = alloc(&d, DType::F32, &[1, 8]);
    let bias = alloc(&d, DType::F32, &[8]);
    let ids = alloc(&d, DType::U32, &[1, 8]);
    let weights = alloc(&d, DType::F32, &[1, 8]);
    let mut x = alloc(&d, DType::BF16, &[1, 2304]);
    let codes = alloc(&d, DType::U8, &[1, 1152]);
    let scales = alloc(&d, DType::U8, &[1, 144]);
    let outer = alloc(&d, DType::F32, &[1]);
    let mut status = alloc(&d, DType::U32, &[1]);
    let mut e = d.command_encoder().unwrap();
    e.start_capture();
    for sibling in [&weights, &bias] {
        let alias = sibling.slice_view(0, 1).with_shape(vec![1]).unwrap();
        let out = Planes {
            codes: &codes,
            scales: &scales,
            outer: Some(&alias),
        };
        assert!(batch
            .dispatch_top8_and_pack(
                &mut e, &mut r, &d, &logits, &bias, &ids, &weights, &x, out, &status
            )
            .is_err());
    }
    assert!(e.take_capture().unwrap().is_empty());
    let out = Planes {
        codes: &codes,
        scales: &scales,
        outer: Some(&outer),
    };
    for (router_bad, input_bad) in [(false, false), (false, true), (true, false), (true, true)] {
        fill(&mut logits, |_| if router_bad { f32::NAN } else { 0.0 });
        fill(&mut x, |_| if input_bad { bf16::NAN } else { bf16::ONE });
        fill(&mut status, |_| 0x8000_0000u32);
        let mut e = d.command_encoder().unwrap();
        batch
            .dispatch_top8_and_pack(
                &mut e, &mut r, &d, &logits, &bias, &ids, &weights, &x, out, &status,
            )
            .unwrap();
        e.commit_and_wait().unwrap();
        assert_eq!(u(&status)[0] & 0x8000_0000, 0x8000_0000);
        assert_eq!(u(&status)[0] != 0x8000_0000, router_bad || input_bad);
        if !router_bad {
            assert_eq!(u(&ids), &[0, 1, 2, 3, 4, 5, 6, 7]);
        }
        if !input_bad {
            assert_eq!(f(&outer), &[1.0 / 1536.0]);
        }
    }
}
