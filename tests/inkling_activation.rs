//! Run once per MLX_PRECOMPILED_METALLIB=0,1. The isolated control kernels
//! expose every decision; the serving contract takes only BF16 producer rows.
#![cfg(target_vendor = "apple")]
use half::bf16;
use metal::MTLSize;
use mlx_native::ops::inkling_activation::{Batch, Planes};
use mlx_native::{
    CommandEncoder, DType, KernelArg, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice,
};
use std::time::Instant;

#[path = "inkling_activation/oracle.rs"]
mod oracle;
#[path = "inkling_activation/replay.rs"]
mod replay;
use oracle::{reference, Reference};

fn origin(registry: &KernelRegistry, name: &str) {
    let id = registry.pipeline_identity(name).unwrap();
    let expected = match std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() {
        Ok("0" | "false" | "off") => KernelPipelineOrigin::RuntimeSource,
        _ => KernelPipelineOrigin::PrecompiledMetallib,
    };
    assert_eq!(id.origin, expected, "{name}");
    assert!(id.precise_fp32_math, "{name}");
}

fn buf(d: &MlxDevice, ty: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let mut root = d.alloc_buffer(n * ty.size_of() + 32, ty, vec![n]).unwrap();
    root.as_mut_slice::<u8>().unwrap().fill(0xcd);
    root.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

struct Case {
    input: MlxBuffer,
    codes: MlxBuffer,
    scales: MlxBuffer,
    outer: Option<MlxBuffer>,
    status: MlxBuffer,
}

fn exact<T: Eq + std::fmt::Debug>(name: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{name}");
    if let Some(i) = got.iter().zip(want).position(|(x, y)| x != y) {
        panic!("{name}[{i}]: got {:?}, expected {:?}", got[i], want[i]);
    }
}

impl Case {
    fn new(d: &MlxDevice, input: &[f32], k: usize, nv: bool, probe_f32: bool) -> Self {
        let n = input.len() / k;
        assert_eq!(n * k, input.len());
        let ty = if probe_f32 { DType::F32 } else { DType::BF16 };
        let mut src = buf(d, ty, &[n, k]);
        if probe_f32 {
            src.as_mut_slice::<f32>().unwrap().copy_from_slice(input);
        } else {
            for (dst, &value) in src.as_mut_slice::<bf16>().unwrap().iter_mut().zip(input) {
                assert_eq!(value.to_bits() & 0xffff, 0, "not a BF16 producer value");
                *dst = bf16::from_bits((value.to_bits() >> 16) as u16);
            }
        }
        let mut status = buf(d, DType::U32, &[1]);
        status.as_mut_slice::<u32>().unwrap()[0] = 0;
        Self {
            input: src,
            codes: buf(d, DType::U8, &[n, if nv { k / 2 } else { k }]),
            scales: buf(d, DType::U8, &[n, k / if nv { 16 } else { 32 }]),
            outer: nv.then(|| buf(d, DType::F32, &[n])),
            status,
        }
    }

    fn planes(&self) -> Planes<'_> {
        Planes {
            codes: &self.codes,
            scales: &self.scales,
            outer: self.outer.as_ref(),
        }
    }

    fn check(&self, expected: &Reference) {
        exact("status", self.status.as_slice::<u32>().unwrap(), &[0]);
        exact("codes", self.codes.as_slice().unwrap(), &expected.codes);
        exact("scales", self.scales.as_slice().unwrap(), &expected.scales);
        if let Some(outer) = &self.outer {
            exact("outer", outer.as_slice().unwrap(), &expected.outer);
        }
    }

    fn dispatch(&self, e: &mut CommandEncoder, r: &mut KernelRegistry, d: &MlxDevice, b: Batch) {
        b.dispatch(e, r, d, &self.input, self.planes(), &self.status)
            .unwrap();
    }

    fn run(&self, d: &MlxDevice, r: &mut KernelRegistry, b: Batch) {
        let mut e = d.command_encoder().unwrap();
        self.dispatch(&mut e, r, d, b);
        e.commit_and_wait().unwrap();
        origin(
            r,
            if self.outer.is_some() {
                "inkling_activation_nvfp4"
            } else {
                "inkling_activation_mxfp8"
            },
        );
    }
}

// Bind the diagnostic entry points separately: no F32 override or debug
// storage is ever passed to Batch::dispatch.
fn control(
    d: &MlxDevice,
    r: &mut KernelRegistry,
    input: &[f32],
    k: usize,
    nv: bool,
    want: &Reference,
) {
    let c = Case::new(d, input, k, nv, !nv);
    let n = input.len() / k;
    let params = [n as u32, k as u32, n as u32, n as u32, 0, 0, 0];
    let values = buf(d, DType::U32, &[n, k]);
    let trace = nv.then(|| buf(d, DType::U32, &[n, k / 16, 26]));
    let mut args = vec![
        (0, KernelArg::Bytes(bytemuck::bytes_of(&params))),
        (1, KernelArg::Buffer(&c.input)),
        (2, KernelArg::Buffer(&c.codes)),
        (3, KernelArg::Buffer(&c.scales)),
        (4, KernelArg::Buffer(&c.status)),
    ];
    let (name, groups, threads) = if nv {
        args.push((5, KernelArg::Buffer(c.outer.as_ref().unwrap())));
        args.push((6, KernelArg::Buffer(trace.as_ref().unwrap())));
        (
            "inkling_activation_nvfp4_control",
            MTLSize::new(n as u64, 1, 1),
            256,
        )
    } else {
        (
            "inkling_activation_mxfp8_control",
            MTLSize::new((k / 32) as u64, n as u64, 1),
            32,
        )
    };
    args.push((args.len() as u64, KernelArg::Buffer(&values)));
    let mut e = d.command_encoder().unwrap();
    let pipeline = r.get_pipeline(name, d.metal_device()).unwrap();
    e.encode_threadgroups_with_args(pipeline, &args, groups, MTLSize::new(threads, 1, 1));
    e.commit_and_wait().unwrap();
    origin(r, name);
    if let Some(trace) = trace {
        exact("NV decisions", trace.as_slice().unwrap(), &want.trace);
    }
    exact("reconstruction", values.as_slice().unwrap(), &want.values);
    c.check(want);
}

fn wide(raw: u16) -> f32 {
    f32::from_bits((raw as u32) << 16)
}

fn edge_rows(nv: bool) -> Vec<f32> {
    let mut rows = Vec::new();
    let k: u16 = if nv { 16 } else { 32 };
    for bits in [
        0, 1, 2, 3, 0x3f, 0x40, 0x7f, 0x80, 0x81, 0x1ff, 0x2ff, 0x300, 0x301, 0x47f, 0x480, 0x4ff,
        0x500, 0x57f, 0x580, 0x581, 0x600, 0x3f82, 0x4382, 0x7f70,
    ] {
        rows.extend((0..k).map(|j| wide((bits - (j % 8).min(bits)) | ((j % 2) << 15))));
    }
    if nv {
        rows.extend([
            0., -0., 0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5., -5., 6., -6., 1., 2., 3., 4.,
        ]);
        rows.extend([
            1., -0.46875, 0.484375, -0.515625, -0.234375, 0.9375, 0.953125, -0.875, -0.796875,
            0.0625, -0.96875, -0.609375, 0.140625, -0.28125, 0.96875, 0.515625,
        ]);
        rows.extend([1., 0.75].repeat(8));
        rows.extend([260., 0.5, -0.25, 0.125].repeat(4));
        rows.extend([wide(0x7f7f), -wide(0x7f7f)].repeat(8));
        // Ordinary NV trial bounds and their immediate BF16 neighbors.
        for bits in [0x28ff, 0x2900, 0x2901, 0x55ff, 0x5600, 0x5601] {
            let x = wide(bits);
            rows.extend([x, -x, 0., -0.].repeat(4));
        }
    } else {
        // Unit exponent, every adjacent E4M3 midpoint and both signs.
        let level = |code: usize| {
            if code < 8 {
                code as f32 / 512.
            } else {
                (1. + (code % 8) as f32 / 8.) * 2f32.powi((code / 8) as i32 - 7)
            }
        };
        for i in 0..126 {
            let tie = (level(i) + level(i + 1)) / 2.;
            rows.extend([448., -0., tie, -tie].repeat(8));
        }
    }
    rows
}

#[test]
fn direct_w13_keeps_the_selected_signed_reconstruction() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut run = |row: &[f32]| {
        let mut c = Case::new(&d, row, 2304, true, false);
        c.status.as_mut_slice::<u32>().unwrap()[0] = 0x40;
        c.codes = buf(&d, DType::F32, &[1, 2304]);
        let mut e = d.command_encoder().unwrap();
        c.dispatch(&mut e, &mut r, &d, Batch::new(1, &[1]).unwrap());
        e.commit_and_wait().unwrap();
        origin(&r, "inkling_activation_reconstruct");
        if row.iter().any(|x| !x.is_finite()) {
            exact("status", c.status.as_slice::<u32>().unwrap(), &[0x41]);
            exact("cleared", c.codes.as_slice::<u32>().unwrap(), &[0; 2304]);
            exact("scales", c.scales.as_slice::<u8>().unwrap(), &[0; 144]);
            exact("outer", c.outer.unwrap().as_slice::<u32>().unwrap(), &[0]);
            return;
        }
        let want = reference(row, 2304, true);
        exact("status", c.status.as_slice::<u32>().unwrap(), &[0x40]);
        exact("selected", c.codes.as_slice().unwrap(), &want.values);
        exact("scales", c.scales.as_slice().unwrap(), &want.scales);
        exact("outer", c.outer.unwrap().as_slice().unwrap(), &want.outer);
    };
    let mut row = vec![0.; 2304];
    for block in edge_rows(true).chunks_exact(16) {
        row[2288..].copy_from_slice(block);
        run(&row);
    }
    let mut mixed = samples(2304, 1, &[1]);
    run(&mixed);
    mixed[1201] = f32::NAN;
    run(&mixed);
}

#[test]
fn isolated_rounding_decisions_and_full_width_planes() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for nv in [false, true] {
        let mut x = edge_rows(nv);
        // Traverse the entire finite BF16 exponent range, including the
        // encoder clamp and both ends of the subnormal decoder interval.
        let sweep: Vec<_> = (0..255u16)
            .flat_map(|e| (0..32u16).map(move |j| wide((e << 7) | (3 * j) | ((j % 2) << 15))))
            .collect();
        control(&d, &mut r, &sweep, 32, nv, &reference(&sweep, 32, nv));
        let block = if nv { 16 } else { 32 };
        control(&d, &mut r, &x, block, nv, &reference(&x, block, nv));
        for k in [2304, 1152] {
            let slots = if k == 1152 { 8 } else { 1 };
            let n = (x.len() / block).next_multiple_of(slots);
            let mut full = vec![0.; n * k];
            for (row, source) in full.chunks_exact_mut(k).zip(x.chunks_exact(block)) {
                row[k - block..].copy_from_slice(source);
            }
            if nv {
                // Reciprocal of the rounded decoder and reciprocal of the outer
                // differ at an E2M1 midpoint in the second block of this row.
                full[0] = 1.015625;
                full[16] = wide(0x3702);
                full[17] = wide(0x3582);
                // One SIMD contains a tiny nonzero operand, while the next
                // has a zero block scale at the largest ordinary row peak.
                let row = &mut full[k..2 * k];
                row[0] = wide(0x5600);
                // A zero block scale maps this subnormal to a nonzero E2M1
                // magnitude via F32::MAX. Flushing it would change the code.
                row[47] = -wide(0x0040);
                row[63] = -wide(0x28ff);
                row[64] = wide(0x2900);
                row[65] = -0.;
                row[66] = -wide(0x2901);
            }
            let batch = Batch::new((n / slots) as u32, &[(n / slots) as u32]).unwrap();
            let c = Case::new(&d, &full, k, nv, false);
            c.run(&d, &mut r, batch);
            let want = reference(&full, k, nv);
            c.check(&want);
            if nv {
                assert_eq!(want.trace[26 + 10] >> 4, 2);
                control(&d, &mut r, &full, k, true, &want);
            }
        }
        if !nv {
            x.extend([f32::from_bits(448f32.to_bits() + 1); 32]);
            control(&d, &mut r, &x, 32, false, &reference(&x, 32, false));
        }
    }
}

fn samples(k: usize, stride: usize, valid: &[u32]) -> Vec<f32> {
    let slots = if k == 1152 { 8 } else { 1 };
    let mut state = 0x37a8_69b5u32;
    (0..k * slots * stride * valid.len())
        .map(|i| {
            let token = i / k / slots;
            if token % stride >= valid[token / stride] as usize {
                return f32::NAN;
            }
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let sign = (state >> 16) as u16 & 0x8000;
            let exp = 101 + ((state >> 7) % 31) as u16;
            wide(sign | (exp << 7) | (state as u16 & 127))
        })
        .collect()
}

#[test]
fn slotted_swiglu_matches_materialized_bf16_before_packing() {
    use mlx_native::ops::inkling_expert;
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (stride, valid, prior, bad) in [
        (1, &[1][..], 0, false),
        (4, &[4], 0x80000000, false),
        (5, &[5], 0, false),
        (7, &[7, 2, 0, 5], 0, false),
        (7, &[7, 2, 0, 5], 0x80000000, true),
        (127, &[127], 0, false),
    ] {
        let x = samples(1152, stride, valid);
        let mut w13 = buf(&d, DType::BF16, &[x.len() / 1152, 2304]);
        let pairs = w13.as_mut_slice::<u16>().unwrap();
        for (row, src) in pairs.chunks_exact_mut(2304).zip(x.chunks_exact(1152)) {
            for (i, pair) in row.chunks_exact_mut(2).enumerate() {
                pair[0] = (src[i].to_bits() >> 16) as u16;
                pair[1] = (src[1151 - i].to_bits() >> 16) as u16;
            }
        }
        pairs[..10].copy_from_slice(&[
            0, 0x8000, 0x8001, 0x4080, 0x7f7f, 0xff7f, 0x0080, 0x3f80, 0xc080, 0x0001,
        ]);
        if bad {
            pairs[2303] = 0x7f80;
            pairs[2304] = 0x7fc0;
        }
        let before = pairs.to_vec();
        let mut split = Case::new(&d, &x, 1152, true, false);
        let mut fused = Case::new(&d, &x, 1152, true, false);
        split.status.as_mut_slice::<u32>().unwrap()[0] = prior;
        fused.status.as_mut_slice::<u32>().unwrap()[0] = prior;
        let b = Batch::new(stride as u32, valid).unwrap();
        let mut e = d.command_encoder().unwrap();
        inkling_expert::Batch::new(stride as u32, valid)
            .unwrap()
            .dispatch_swiglu(&mut e, &mut r, &d, &w13, &split.input, &split.status)
            .unwrap();
        split.dispatch(&mut e, &mut r, &d, b);
        b.dispatch_swiglu_nvfp4(&mut e, &mut r, &d, &w13, fused.planes(), &fused.status)
            .unwrap();
        e.commit_and_wait().unwrap();
        origin(&r, "inkling_activation_swiglu_nvfp4");
        if stride == 1 {
            let materialized: Vec<_> = split
                .input
                .as_slice::<bf16>()
                .unwrap()
                .iter()
                .map(|x| x.to_f32())
                .collect();
            let want = reference(&materialized, 1152, true);
            let mut direct = Case::new(&d, &x, 1152, true, false);
            direct.codes = buf(&d, DType::F32, &[8, 1152]);
            let mut e = d.command_encoder().unwrap();
            b.dispatch_swiglu_nvfp4(&mut e, &mut r, &d, &w13, direct.planes(), &direct.status)
                .unwrap();
            e.commit_and_wait().unwrap();
            origin(&r, "inkling_activation_direct_swiglu");
            exact("status", direct.status.as_slice::<u32>().unwrap(), &[0]);
            exact(
                "slotted reconstruction",
                direct.codes.as_slice().unwrap(),
                &want.values,
            );
            exact("scales", direct.scales.as_slice().unwrap(), &want.scales);
            exact(
                "outer",
                direct.outer.unwrap().as_slice().unwrap(),
                &want.outer,
            );
        }
        for c in [&split, &fused] {
            exact(
                "status",
                c.status.as_slice::<u32>().unwrap(),
                &[prior | u32::from(bad)],
            );
        }
        exact("W13", w13.as_slice::<u16>().unwrap(), &before);
        exact(
            "codes",
            fused.codes.as_slice::<u8>().unwrap(),
            split.codes.as_slice().unwrap(),
        );
        exact(
            "scales",
            fused.scales.as_slice::<u8>().unwrap(),
            split.scales.as_slice().unwrap(),
        );
        exact(
            "outer",
            fused.outer.unwrap().as_slice::<u32>().unwrap(),
            split.outer.unwrap().as_slice().unwrap(),
        );
    }
}

#[test]
fn swiglu_rejects_wrong_source_and_aliased_planes_before_dispatch() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut e = d.command_encoder().unwrap();
    let batch = Batch::new(1, &[1]).unwrap();
    let c = Case::new(&d, &[0.; 8 * 1152], 1152, true, false);
    let w13 = buf(&d, DType::BF16, &[8, 2304]);
    let overlap = c
        .codes
        .slice_view(16, 8 * 72)
        .with_shape(vec![8, 72])
        .unwrap();
    for (input, out) in [
        (&c.input, c.planes()),
        (
            &w13,
            Planes {
                outer: None,
                ..c.planes()
            },
        ),
        (
            &w13,
            Planes {
                scales: &overlap,
                ..c.planes()
            },
        ),
    ] {
        assert!(batch
            .dispatch_swiglu_nvfp4(&mut e, &mut r, &d, input, out, &c.status)
            .is_err());
    }
    c.dispatch(&mut e, &mut r, &d, batch);
    e.commit_and_wait().unwrap();
    c.check(&reference(&[0.; 8 * 1152], 1152, true));
}

#[test]
fn decode_verify_and_prefill_skip_poisoned_slotted_tails() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (stride, valid) in [
        (1, &[1][..]),
        (1, &[1, 0, 1, 1]),
        (5, &[4]),
        (32, &[32]),
        (33, &[31]),
        (7, &[7, 2, 0, 5]),
        (8, &[8]),
        (19, &[19]),
    ] {
        let batch = Batch::new(stride, valid).unwrap();
        for k in [2304, 1152] {
            let x = samples(k, stride as usize, valid);
            let clean = x
                .iter()
                .map(|&v| if v.is_nan() { 0. } else { v })
                .collect::<Vec<_>>();
            for nv in [false, true] {
                let c = Case::new(&d, &x, k, nv, false);
                c.run(&d, &mut r, batch);
                c.check(&reference(&clean, k, nv));
            }
        }
    }
}

#[test]
fn sticky_nonfinite_and_selected_overflow() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let batch = Batch::new(1, &[1]).unwrap();
    for nv in [false, true] {
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, wide(0x7f7f)] {
            let mut x = vec![0.; 2304];
            x[2303] = bad;
            let mut c = Case::new(&d, &x, 2304, nv, false);
            c.status.as_mut_slice::<u32>().unwrap()[0] = 0x40;
            c.run(&d, &mut r, batch);
            let expected = if nv && bad.is_finite() { 0x40 } else { 0x41 };
            assert_eq!(c.status.as_slice::<u32>().unwrap(), &[expected]);
            c.input.as_mut_slice::<bf16>().unwrap()[2303] = bf16::ZERO;
            c.run(&d, &mut r, batch);
            assert_eq!(c.status.as_slice::<u32>().unwrap(), &[expected]);
        }
    }
}

#[test]
fn rejects_malformed_views_before_dispatch() {
    for (stride, valid) in [
        (0, &[1][..]),
        (1, &[]),
        (1, &[0]),
        (2, &[3]),
        (4097, &[1]),
        (1, &[1; 5]),
    ] {
        assert!(Batch::new(stride, valid).is_err());
    }
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut e = d.command_encoder().unwrap();
    let batch = Batch::new(1, &[1]).unwrap();
    let c = Case::new(&d, &[0.; 2304], 2304, true, false);
    let mut reject = |input: &MlxBuffer, out: Planes<'_>, status: &MlxBuffer| {
        assert!(batch
            .dispatch(&mut e, &mut r, &d, input, out, status)
            .is_err());
    };
    for input in [
        buf(&d, DType::F32, &[1, 2304]),
        buf(&d, DType::BF16, &[1, 1152]),
        buf(&d, DType::BF16, &[1, 32]),
        buf(&d, DType::BF16, &[1, 1, 2304]),
        buf(&d, DType::BF16, &[2305])
            .slice_view(1, 2304)
            .with_shape(vec![1, 2304])
            .unwrap(),
    ] {
        reject(&input, c.planes(), &c.status);
    }
    let overlap = c
        .codes
        .slice_view(16, 144)
        .with_shape(vec![1, 144])
        .unwrap();
    reject(
        &c.input,
        Planes {
            scales: &overlap,
            ..c.planes()
        },
        &c.status,
    );
    reject(
        &c.input,
        Planes {
            outer: None,
            ..c.planes()
        },
        &c.status,
    );
    reject(
        &c.input,
        Planes {
            outer: Some(&c.status),
            ..c.planes()
        },
        &c.status,
    );
    reject(&c.input, c.planes(), &buf(&d, DType::U32, &[2]));
    c.dispatch(&mut e, &mut r, &d, batch);
    e.commit_and_wait().unwrap();
    c.check(&reference(&[0.; 2304], 2304, true));
}

#[test]
#[ignore = "bounded activation preparation and execution evidence; run with --test-threads=1"]
fn activation_cost() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for nv in [false, true] {
        for k in [2304, 1152] {
            for (stride, valid) in [(1, &[1][..]), (7, &[7, 2, 0, 5]), (16, &[16])] {
                let x = samples(k, stride, valid);
                let start = Instant::now();
                let b = Batch::new(stride as u32, valid).unwrap();
                let c = Case::new(&d, &x, k, nv, false);
                let bytes = c.input.data_byte_len()
                    + c.codes.data_byte_len()
                    + c.scales.data_byte_len()
                    + c.outer.as_ref().map_or(0, MlxBuffer::data_byte_len)
                    + 4;
                eprintln!(
                    "nv={nv} k={k} stride={stride} valid={valid:?} bytes={bytes} prep_us={}",
                    start.elapsed().as_secs_f64() * 1e6
                );
                c.run(&d, &mut r, b);
                let mut gpu = [0.; 5];
                let mut wall = [0.; 5];
                for i in 0..5 {
                    let counts = || {
                        [
                            mlx_native::dispatch_count(),
                            mlx_native::commit_count(),
                            mlx_native::sync_count(),
                        ]
                    };
                    let before = counts();
                    let start = Instant::now();
                    let mut e = d.command_encoder().unwrap();
                    c.dispatch(&mut e, &mut r, &d, b);
                    let (s, end) = e.commit_wait_with_gpu_time().unwrap();
                    wall[i] = start.elapsed().as_secs_f64() * 1e6;
                    gpu[i] = (end - s) * 1e6;
                    assert!(gpu[i] > 0.);
                    assert_eq!(counts(), before.map(|n| n + 1));
                }
                assert_eq!(c.status.as_slice::<u32>().unwrap(), &[0]);
                gpu.sort_by(f64::total_cmp);
                wall.sort_by(f64::total_cmp);
                eprintln!("dispatches_commits_waits=1/1/1 gpu_us={gpu:?} wall_us={wall:?}");
            }
        }
    }
}
