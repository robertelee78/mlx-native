use super::*;

// One nonzero term, or two with exact-real cancellation. Exercise decoding
// and the final BF16 boundary independently of the activation producer.
#[test]
fn isolated_linear_scale_order_extremes_and_invalid_codes() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    let mut codes = alloc(&d, DType::U8, &[1, 32]);
    let mut outer = alloc(&d, DType::F32, &[1]);
    let mut factor = alloc(&d, DType::F32, &[1]);
    let mut out = alloc(&d, DType::BF16, &[1, 1]);
    let mut status = alloc(&d, DType::U32, &[1]);
    for nv in [false, true] {
        let mut scales = alloc(&d, DType::U8, &[1, if nv { 4 } else { 1 }]);
        let mut data = alloc(&d, DType::U8, &[1, 1, if nv { 36 } else { 33 }]);
        let cases: &[(u8, u8, u8, u8, u8, f32, f32, Option<u16>)] = if nv {
            &[
                // Both products before factors would exceed the F16 range.
                (
                    126,
                    7,
                    0,
                    126,
                    7,
                    1. / 128.,
                    1. / 64.,
                    Some(bf16::from_f32(2688. * 2688. / 8192.).to_bits()),
                ),
                // Factoring out either outer scale would produce zero instead.
                (
                    40,
                    1,
                    11,
                    40,
                    0x13,
                    13. / 71.,
                    260. * (1. / 1536.),
                    Some(0xaf00),
                ),
                (56, 2, 0, 56, 2, f32::from_bits(0x10000), 1., Some(1)),
                (56, 2, 0, 56, 2, 1., f32::from_bits(0x10000), Some(1)),
                (56, 2, 0, 56, 2, 0., 1., Some(0)),
                (56, 2, 0, 56, 2, -1., 1., None),
                (56, 2, 0, 56, 2, 1., -1., None),
                (56, 2, 0, 56, 2, f32::NAN, 1., None),
                (56, 2, 0, 56, 2, 1., f32::INFINITY, None),
                (56, 2, 0, 56, 2, f32::MAX, 1., None), // finite F32, BF16 overflow
                (126, 7, 0, 56, 0, f32::MAX, 1., None), // decode overflow even if x=0
                (56, 0, 0, 126, 7, 1., f32::MAX, None),
                (127, 0, 0, 56, 2, 1., 1., None),
                (128, 0, 0, 56, 2, 1., 1., None),
                (56, 2, 0, 255, 0, 1., 1., None),
            ]
        } else {
            &[
                (0, 56, 0, 127, 56, 0., 0., Some(0x0040)),
                (136, 56, 0, 0, 1, 0., 0., Some(0x0040)),
                (127, 184, 0, 127, 56, 0., 0., Some(0xbf80)),
                (254, 56, 0, 0, 56, 0., 0., Some(0x3f80)),
                (127, 0, 0, 127, 0, 0., 0., Some(0)),
                (255, 56, 0, 127, 56, 0., 0., None),
                (127, 56, 0, 255, 56, 0., 0., None),
                (127, 127, 0, 127, 56, 0., 0., None),
                (127, 255, 0, 127, 56, 0., 0., None),
                (127, 56, 0, 127, 127, 0., 0., None),
                (127, 56, 0, 127, 255, 0., 0., None),
                (254, 64, 0, 127, 0, 0., 0., None),
                (127, 0, 0, 254, 64, 0., 0., None),
                (254, 56, 0, 128, 56, 0., 0., None),
            ]
        };
        for &(ws, w0, w1, xs, x0, wf, xf, want) in cases {
            let wire = data.as_mut_slice::<u8>().unwrap();
            wire[0] = ws;
            let start = if nv { 4 } else { 1 };
            wire[start] = w0;
            wire[start + 1] = w1;
            codes.as_mut_slice::<u8>().unwrap()[0] = x0;
            scales.as_mut_slice::<u8>().unwrap()[0] = xs;
            fill(&mut outer, |_| xf);
            fill(&mut factor, |_| wf);
            let packed = if nv {
                Packed::Nvfp4 {
                    weights: &data,
                    factors: &factor,
                }
            } else {
                Packed::Mxfp8(&data)
            };
            for (dispatch, mode) in [Batch::dispatch_project, Batch::dispatch_ordered_project]
                .into_iter()
                .zip(["legacy", "ordered"])
            {
                fill(&mut out, |_| bf16::NAN);
                fill(&mut status, |_| 0x40000000u32);
                let mut e = d.command_encoder().unwrap();
                dispatch(
                    &batch,
                    &mut e,
                    &mut r,
                    &d,
                    Projection::Linear(packed),
                    &[127],
                    Routing::Single(127),
                    Activation {
                        codes: &codes,
                        scales: &scales,
                        outer: nv.then_some(&outer),
                    },
                    &out,
                    &status,
                )
                .unwrap();
                e.commit_and_wait().unwrap();
                assert_eq!(u(&status)[0] & 0x40000000, 0x40000000);
                let got = (u(&status)[0] == 0x40000000).then(|| b(&out)[0].to_bits());
                assert_eq!(
                    got, want,
                    "{mode} nv={nv} weight=({ws},{w0},{w1},{wf}) activation=({xs},{x0},{xf})"
                );
            }
        }
    }
}

#[test]
fn ordered_linear_preserves_fma_residue_and_chunk_boundaries() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    let mut check = |bank: Packed<'_>, x: Activation<'_>, legacy: &[f32], ordered: &[f32]| {
        for (dispatch, want) in [Batch::dispatch_project, Batch::dispatch_ordered_project]
            .into_iter()
            .zip([legacy, ordered])
        {
            let mut out = alloc(&d, DType::BF16, &[1, want.len()]);
            fill(&mut out, |_| bf16::NAN);
            let status = alloc(&d, DType::U32, &[1]);
            let mut e = d.command_encoder().unwrap();
            dispatch(
                &batch,
                &mut e,
                &mut r,
                &d,
                Projection::Linear(bank),
                &[7],
                Routing::Single(7),
                x,
                &out,
                &status,
            )
            .unwrap();
            e.commit_and_wait().unwrap();
            assert_eq!(u(&status), &[0]);
            for (v, &expected) in b(&out).iter().zip(want) {
                assert_eq!(v.to_bits(), bf16::from_f32(expected).to_bits());
            }
        }
    };

    // At j=0 and 64 the product is ±(1 + 2^-11 + 2^-24). The first
    // rounds down at a tie; fusing the second leaves exactly -2^-24.
    let mut factor = alloc(&d, DType::F32, &[1]);
    fill(&mut factor, |_| 1f32 + 1. / 4096.);
    let mut codes = alloc(&d, DType::U8, &[1, 64]);
    let mut scales = alloc(&d, DType::U8, &[1, 8]);
    fill(&mut codes, |i| if i % 32 == 0 { 2u8 } else { 0 });
    fill(&mut scales, |_| 56u8);
    let mut data = alloc(&d, DType::U8, &[1, 1, 72]);
    let w = data.as_mut_slice::<u8>().unwrap();
    w[0] = 56;
    w[4] = 2;
    w[36] = 56;
    w[40] = 10;
    check(
        Packed::Nvfp4 {
            weights: &data,
            factors: &factor,
        },
        Activation {
            codes: &codes,
            scales: &scales,
            outer: Some(&factor),
        },
        &[0.],
        &[-2f32.powi(-24)],
    );

    // MX products at 0,64 are 1 and 1/2 in units of the smallest F32.
    // Separate rounding leaves 1; FMA gives 2. Add 32768 at 33 and -1 at
    // 2 so the difference crosses the first BF16 midpoint (ties to zero).
    let half = 2f32.powi(-75);
    let unit = f32::from_bits(1);
    let finish = |a: f32| bf16::from_f32((a + f32::from_bits(32768)) - unit).to_bits();
    assert_eq!(finish(half.mul_add(half, unit)), 1);
    assert_eq!(finish(super::projection::ordered_mac(half, half, unit)), 0);
    let mut codes = alloc(&d, DType::U8, &[1, 96]);
    let mut scales = alloc(&d, DType::U8, &[1, 3]);
    fill(&mut codes, |_| 56u8);
    fill(&mut scales, |i| [52u8, 60, 52][i]);
    let mut data = alloc(&d, DType::U8, &[1, 1, 99]);
    let w = data.as_mut_slice::<u8>().unwrap();
    w.fill(0);
    w[0] = 53;
    w[1] = 56;
    w[3] = 184;
    w[33] = 60;
    w[35] = 56;
    w[66] = 52;
    w[67] = 56;
    check(
        Packed::Mxfp8(&data),
        Activation {
            codes: &codes,
            scales: &scales,
            outer: None,
        },
        &[0.],
        &[0.],
    );

    // All x=1. Large terms (±2^26) absorb a unit before cancellation.
    // K=2080 leaves only the low 32 lanes populated in the last chunk.
    let mut codes = alloc(&d, DType::U8, &[1, 2080]);
    let mut scales = alloc(&d, DType::U8, &[1, 65]);
    fill(&mut codes, |_| 56u8);
    fill(&mut scales, |_| 127u8);
    let mut data = alloc(&d, DType::U8, &[1, 6, 65 * 33]);
    let w = data.as_mut_slice::<u8>().unwrap();
    let mut term = |row: usize, j: usize, exponent: i32, negative: bool| {
        let start = (row * 65 + j / 32) * 33;
        w[start] = (127 + exponent) as u8;
        w[start + 1 + j % 32] = if negative { 184 } else { 56 };
    };
    term(0, 0, 26, false); // 64-way rather than 32-way accumulation
    term(0, 32, 0, false);
    term(0, 64, 26, true);
    term(1, 1, 26, false); // left-to-right last four, not pairwise
    term(1, 2, 26, true);
    term(1, 35, 0, false);
    term(2, 0, 26, false); // last lane of the tail, reduced independently
    term(2, 3, 26, true);
    term(2, 2079, 0, false);
    term(3, 0, 0, false); // no BF16 rounding between chunks
    term(3, 32, -9, false);
    term(3, 2048, 0, true);
    term(4, 0, 26, false); // fold distance 32 before distance 16
    term(4, 32, 26, true);
    term(4, 80, 0, false);
    term(5, 0, -127, false); // subnormal accumulator, then normal cancellation
    term(5, 64, -126, false);
    term(5, 128, -126, true);
    let tiny = f32::from_bits(0x0040_0000);
    check(
        Packed::Mxfp8(&data),
        Activation {
            codes: &codes,
            scales: &scales,
            outer: None,
        },
        &[0., 0., 0., 1. / 512., 1., tiny],
        &[1., 1., 1., 1. / 512., 1., tiny],
    );
}

#[test]
fn bad_ids_do_not_index_outside_the_resident_bank() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    let codes = alloc(&d, DType::U8, &[1, 32]);
    let scales = alloc(&d, DType::U8, &[1, 1]);
    let mut ids = alloc(&d, DType::U32, &[1, 8]);
    let data = alloc(&d, DType::U8, &[8, 1, 33]);
    let out = alloc(&d, DType::BF16, &[8, 1]);
    let mut status = alloc(&d, DType::U32, &[1]);
    let projection = Projection::Linear(Packed::Mxfp8(&data));
    let bank = &[0, 1, 2, 3, 4, 5, 6, 7];
    let activation = Activation {
        codes: &codes,
        scales: &scales,
        outer: None,
    };
    for dispatch in [Batch::dispatch_project, Batch::dispatch_ordered_project] {
        for id in [0, 8, 127, 128, u32::MAX] {
            fill(&mut ids, |j| if j == 7 { id } else { j as u32 });
            fill(&mut status, |_| 0u32);
            let mut e = d.command_encoder().unwrap();
            dispatch(
                &batch,
                &mut e,
                &mut r,
                &d,
                projection,
                bank,
                Routing::Top8(&ids),
                activation,
                &out,
                &status,
            )
            .unwrap();
            e.commit_and_wait().unwrap();
            assert_ne!(u(&status), &[0], "id={id}");
        }
        let mut e = d.command_encoder().unwrap();
        assert!(dispatch(
            &batch,
            &mut e,
            &mut r,
            &d,
            projection,
            bank,
            Routing::Top8(&ids),
            activation,
            &out,
            &ids.slice_view(4, 1),
        )
        .is_err());
    }
}

#[test]
fn malformed_metadata_and_overlaps_are_rejected_before_encoding() {
    for (stride, valid) in [
        (0, &[1][..]),
        (4097, &[1][..]),
        (1, &[][..]),
        (1, &[0][..]),
        (1, &[2][..]),
        (1, &[1; 5][..]),
    ] {
        assert!(Batch::new(stride, valid).is_err());
    }
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut e = d.command_encoder().unwrap();
    let batch = Batch::new(1, &[1]).unwrap();
    let codes = alloc(&d, DType::U8, &[1, 32]);
    let scales = alloc(&d, DType::U8, &[1, 4]);
    let outer = alloc(&d, DType::F32, &[1]);
    let data = alloc(&d, DType::U8, &[1, 1, 36]);
    let factor = alloc(&d, DType::F32, &[1]);
    let out = alloc(&d, DType::BF16, &[1, 1]);
    let status = alloc(&d, DType::U32, &[1]);
    let packed = Packed::Nvfp4 {
        weights: &data,
        factors: &factor,
    };
    let projection = Projection::Linear(packed);
    let activation = Activation {
        codes: &codes,
        scales: &scales,
        outer: Some(&outer),
    };
    let mut project =
        |p: Projection<'_>, ids: &[u32], a: Activation<'_>, out: &MlxBuffer, status: &MlxBuffer| {
            let [legacy, ordered] = [Batch::dispatch_project, Batch::dispatch_ordered_project]
                .map(|dispatch| {
                    dispatch(
                        &batch,
                        &mut e,
                        &mut r,
                        &d,
                        p,
                        ids,
                        Routing::Single(7),
                        a,
                        out,
                        status,
                    )
                });
            assert_eq!(legacy.is_err(), ordered.is_err());
            legacy
        };
    for ids in [&[][..], &[7, 7], &[128], &[6], &[7; 129]] {
        assert!(project(projection, ids, activation, &out, &status).is_err());
    }
    for p in [
        Projection::W13(packed),
        Projection::W2(packed),
        Projection::W13Split {
            gate: packed,
            up: packed,
        },
        Projection::Linear(Packed::Mxfp8(&data)),
    ] {
        assert!(project(p, &[7], activation, &out, &status).is_err());
    }
    let wrong = data.clone().with_shape(vec![1, 36]).unwrap();
    assert!(project(
        Projection::Linear(Packed::Nvfp4 {
            weights: &wrong,
            factors: &factor
        }),
        &[7],
        activation,
        &out,
        &status
    )
    .is_err());
    let shifted = alloc(&d, DType::F32, &[2]).slice_view(2, 1);
    for a in [
        Activation {
            outer: None,
            ..activation
        },
        Activation {
            outer: Some(&shifted),
            ..activation
        },
        Activation {
            scales: &codes,
            ..activation
        },
        Activation {
            codes: &data,
            ..activation
        },
    ] {
        assert!(project(projection, &[7], a, &out, &status).is_err());
    }
    assert!(project(projection, &[7], activation, &out, &outer).is_err());
    assert!(project(projection, &[7], activation, &outer, &status).is_err());
    project(projection, &[7], activation, &out, &status).unwrap();
    let logits = alloc(&d, DType::F32, &[1, 8]);
    let bias = alloc(&d, DType::F32, &[8]);
    let ids = alloc(&d, DType::U32, &[1, 8]);
    let weights = alloc(&d, DType::F32, &[1, 8]);
    assert!(batch
        .dispatch_top8(&mut e, &mut r, &d, &logits, &bias, &ids, &logits, &status)
        .is_err());
    assert!(batch
        .dispatch_top8(
            &mut e,
            &mut r,
            &d,
            &logits,
            &bias,
            &ids,
            &weights,
            &ids.slice_view(4, 1)
        )
        .is_err());
    let gate = alloc(&d, DType::BF16, &[1, 2]);
    let overlap = gate.slice_view(2, 1).with_shape(vec![1, 1]).unwrap();
    assert!(batch
        .dispatch_swiglu(&mut e, &mut r, &d, &gate, &overlap, &status)
        .is_err());
    let down = alloc(&d, DType::BF16, &[8, 1]);
    let first = down.slice_view(0, 1).with_shape(vec![1, 1]).unwrap();
    let sum = alloc(&d, DType::F32, &[1, 1]);
    assert!(batch
        .dispatch_reduce(&mut e, &mut r, &d, &ids, &weights, &down, &sum, &first, &status)
        .is_err());
    let router = alloc(&d, DType::BF16, &[8, 2]);
    assert!(batch
        .dispatch_router(&mut e, &mut r, &d, &gate, &router, &weights, &outer)
        .is_err());
    e.commit_and_wait().unwrap();
    assert_eq!(u(&status), &[0]);
    assert_eq!(b(&out), &[bf16::ZERO]);
}

#[test]
fn ordered_nv_last_column_reads_the_final_activation_and_reports_bad_scales() {
    // Seventeen columns leave one SIMD active in the second tile. The last
    // K element is decoded by another SIMD. Both the half-unit level and
    // the smallest block scale exercise exponent-zero widening.
    const N: usize = 17;
    const K: usize = 2304;
    const BYTES: usize = K / 64 * 36;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    let mut codes = alloc(&d, DType::U8, &[1, K / 2]);
    let mut scales = alloc(&d, DType::U8, &[1, K / 16]);
    let mut factor = alloc(&d, DType::F32, &[1]);
    let mut data = alloc(&d, DType::U8, &[1, N, BYTES]);
    let mut out = alloc(&d, DType::BF16, &[1, N]);
    let mut status = alloc(&d, DType::U32, &[1]);
    fill(&mut codes, |_| 0u8);
    fill(&mut scales, |_| 0u8);
    fill(&mut data, |_| 0u8);
    fill(&mut factor, |_| 1.0f32);
    codes.as_mut_slice::<u8>().unwrap()[K / 2 - 1] = 0x10;
    for (j, row) in data
        .as_mut_slice::<u8>()
        .unwrap()
        .chunks_exact_mut(BYTES)
        .enumerate()
    {
        row[BYTES - 36 + 3] = 1;
        row[BYTES - 1] = if j == N - 1 { 0x10 } else { 0x20 };
    }
    for scale in [1, 127] {
        scales.as_mut_slice::<u8>().unwrap()[K / 16 - 1] = scale;
        fill(&mut out, |_| bf16::NAN);
        fill(&mut status, |_| 0u32);
        let mut e = d.command_encoder().unwrap();
        batch
            .dispatch_ordered_project(
                &mut e,
                &mut r,
                &d,
                Projection::Linear(Packed::Nvfp4 {
                    weights: &data,
                    factors: &factor,
                }),
                &[3],
                Routing::Single(3),
                Activation {
                    codes: &codes,
                    scales: &scales,
                    outer: Some(&factor),
                },
                &out,
                &status,
            )
            .unwrap();
        e.commit_and_wait().unwrap();
        if scale == 1 {
            assert_eq!(u(&status)[0], 0);
            for (i, x) in b(&out).iter().take(N).enumerate() {
                let expected = if i == N - 1 {
                    1.0 / 1048576.0
                } else {
                    1.0 / 524288.0
                };
                assert_eq!(*x, bf16::from_f32(expected), "column {i}");
            }
        } else {
            assert_ne!(u(&status)[0], 0);
        }
    }
}
