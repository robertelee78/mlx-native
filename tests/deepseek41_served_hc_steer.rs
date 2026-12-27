//! The joined expansion and GLP projection against the separate steps.
//! Run separately with MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::graph::GraphExecutor;
use mlx_native::ops::deepseek41_served_hc::{
    dispatch_served_hc_post, dispatch_served_hc_post_steered, ServedHcSteer,
};
use mlx_native::ops::glp_projection::dispatch_glp_projection;
use mlx_native::{CapturedNode, DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

struct Noise(u64);
impl Noise {
    // Both signs over twelve binades, so that another order of a sum shows.
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.0 >> 32) as u32;
        f32::from_bits((bits & 0x807f_ffff) | ((118 + (bits >> 23) % 12) << 23))
    }
}

fn buffer(device: &MlxDevice, shape: Vec<usize>, mut f: impl FnMut(usize) -> f32) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let mut b = device.alloc_buffer(n * 4, DType::F32, shape).unwrap();
    for (i, v) in b.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *v = f(i);
    }
    b
}

/// The same values in BF16; F32 values are rounded.
fn narrow(device: &MlxDevice, b: &MlxBuffer) -> MlxBuffer {
    let mut out = device
        .alloc_buffer(b.element_count() * 2, DType::BF16, b.shape().to_vec())
        .unwrap();
    let values = b.as_slice::<f32>().unwrap();
    for (o, v) in out.as_mut_slice::<bf16>().unwrap().iter_mut().zip(values) {
        *o = bf16::from_f32(*v);
    }
    out
}

fn bits(b: &MlxBuffer) -> Vec<u32> {
    if b.dtype() == DType::BF16 {
        return b
            .as_slice::<bf16>()
            .unwrap()
            .iter()
            .map(|v| v.to_f32().to_bits())
            .collect();
    }

    b.as_slice::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn joined_steering_has_the_bits_of_the_separate_steps() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    let mut noise = Noise(7);
    let mut moved = 0;
    for width in [1usize, 255, 256, 257, 5119, 5120] {
        for rows in [1usize, 2, 4, 6, 33] {
            for case in 0..12usize {
                let (relu, own_probe) = (case & 1 == 1, case & 2 == 2);
                let biased = case & 4 == 4;
                let dose = match case {
                    0..=7 => 0.7,
                    8 | 9 => 0.,
                    _ => -0.,
                };
                // Without strength nothing of the direction may arrive.
                let poison = |v: f32| if dose == 0. { f32::NAN } else { v };
                let y: Vec<f32> = (0..rows * width).map(|_| noise.next()).collect();
                let residual = buffer(&device, vec![rows, 4, width], |_| noise.next());
                let post = buffer(&device, vec![rows, 4], |_| noise.next().abs());
                let comb = buffer(&device, vec![rows, 4, 4], |_| noise.next().abs());
                let scale = 1. / (width as f32).sqrt();
                let direction = buffer(&device, vec![1, width], |_| poison(noise.next() * scale));
                let probe = buffer(&device, vec![1, width], |_| poison(noise.next() * scale));
                let bias = buffer(&device, vec![1], |_| if biased { 0.03 } else { 0. });
                let strength = buffer(&device, vec![1], |_| dose);
                let probe = own_probe.then_some(&probe);
                for (streams, compact) in
                    [(false, false), (false, true), (true, false), (true, true)]
                {
                    let x = buffer(&device, vec![rows, width], |i| y[i]);
                    let stored = (streams && compact).then(|| narrow(&device, &residual));
                    let residual = match &stored {
                        Some(b) => {
                            let v = b.as_slice::<bf16>().unwrap();
                            buffer(&device, vec![rows, 4, width], |i| v[i].to_f32())
                        }
                        None => residual.clone(),
                    };
                    let plain = buffer(&device, vec![rows, 4, width], |_| f32::NAN);
                    let split = buffer(&device, vec![rows, 4, width], |_| f32::NAN);
                    let mut joined = buffer(&device, vec![rows, 4, width], |_| f32::NAN);
                    if compact && !streams {
                        joined = narrow(&device, &joined);
                    }
                    let coeff = buffer(&device, vec![rows, 1], |_| f32::NAN);
                    let mut s = executor.begin().unwrap();
                    let (r, w) = (rows as u32, width as u32);
                    dispatch_served_hc_post(
                        s.encoder_mut(),
                        &mut registry,
                        &device,
                        &x,
                        &residual,
                        &post,
                        &comb,
                        &plain,
                        r,
                        w,
                    )
                    .unwrap();
                    dispatch_served_hc_post_steered(
                        s.encoder_mut(),
                        &mut registry,
                        &device,
                        &x,
                        stored.as_ref().unwrap_or(&residual),
                        &post,
                        &comb,
                        &joined,
                        ServedHcSteer {
                            direction: &direction,
                            probe,
                            bias: &bias,
                            strength: &strength,
                            relu,
                            streams,
                        },
                        r,
                        w,
                    )
                    .unwrap();
                    s.barrier();
                    if !streams {
                        dispatch_glp_projection(
                            &mut s,
                            &mut registry,
                            &device,
                            &x,
                            &direction,
                            probe.unwrap_or(&direction),
                            &bias,
                            &strength,
                            &coeff,
                            r,
                            w,
                            1,
                            1,
                            relu,
                        )
                        .unwrap();
                        s.barrier();
                    }
                    dispatch_served_hc_post(
                        s.encoder_mut(),
                        &mut registry,
                        &device,
                        &x,
                        &residual,
                        &post,
                        &comb,
                        &split,
                        r,
                        w,
                    )
                    .unwrap();
                    s.barrier();
                    if streams {
                        dispatch_glp_projection(
                            &mut s,
                            &mut registry,
                            &device,
                            &split,
                            &direction,
                            probe.unwrap_or(&direction),
                            &bias,
                            &strength,
                            &coeff,
                            r,
                            w,
                            4,
                            1,
                            relu,
                        )
                        .unwrap();
                    }
                    s.finish().unwrap();
                    assert_eq!(
                        bits(&joined),
                        bits(&split),
                        "width {width}, rows {rows}, case {case}, streams {streams}, compact {compact}"
                    );
                    let steered = bits(&joined) != bits(&plain);
                    assert!(!steered || dose != 0., "strength zero changed a bit");
                    moved += usize::from(steered);
                }
            }
        }
    }
    let expected = match std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() {
        Ok("0" | "false" | "off") => KernelPipelineOrigin::RuntimeSource,
        _ => KernelPipelineOrigin::PrecompiledMetallib,
    };
    for kernel in ["update", "update_bf16", "streams", "streams_bf16"] {
        let kernel = format!("deepseek41_served_hc_steer_{kernel}");
        let identity = registry.pipeline_identity(&kernel).unwrap();
        assert_eq!(identity.origin, expected, "{kernel}");
    }
    assert!(moved > 600, "steering changed only {moved} of 960 results");
}

/// GLP_REPEATS sets how often; a run on another Mac asks for many.
#[test]
fn every_run_gives_the_same_bits() {
    let repeats = std::env::var("GLP_REPEATS").map_or(20, |n| n.parse().unwrap());
    let (rows, width) = (64usize, 5120usize);
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    let mut noise = Noise(29);
    let x = buffer(&device, vec![rows, width], |_| noise.next());
    let residual = buffer(&device, vec![rows, 4, width], |_| noise.next());
    let stored = narrow(&device, &residual);
    let post = buffer(&device, vec![rows, 4], |_| noise.next().abs());
    let comb = buffer(&device, vec![rows, 4, 4], |_| noise.next().abs());
    let direction = buffer(&device, vec![1, width], |_| noise.next() / 71.5);
    let (bias, strength) = (
        buffer(&device, vec![1], |_| 0.03),
        buffer(&device, vec![1], |_| 0.7),
    );
    // Every kernel once: (steer the streams, store in BF16).
    let mut run = || -> Vec<Vec<u8>> {
        let mut s = executor.begin().unwrap();
        let out = [(false, false), (false, true), (true, false), (true, true)].map(
            |(streams, compact)| {
                let mut out = buffer(&device, vec![rows, 4, width], |_| f32::NAN);
                if compact && !streams {
                    out = narrow(&device, &out);
                }
                dispatch_served_hc_post_steered(
                    s.encoder_mut(),
                    &mut registry,
                    &device,
                    &x,
                    if streams && compact {
                        &stored
                    } else {
                        &residual
                    },
                    &post,
                    &comb,
                    &out,
                    ServedHcSteer {
                        direction: &direction,
                        probe: None,
                        bias: &bias,
                        strength: &strength,
                        relu: false,
                        streams,
                    },
                    rows as u32,
                    width as u32,
                )
                .unwrap();
                out
            },
        );
        s.finish().unwrap();
        out.iter()
            .map(|b| b.as_slice::<u8>().unwrap().to_vec())
            .collect()
    };
    let first = run();
    let changed = |r: &[Vec<u8>]| r != first;
    let mut other = first.clone();
    other[3][777] ^= 1;
    assert!(changed(&other), "the comparison misses a changed bit");
    let differ = (0..repeats).filter(|_| changed(&run())).count();
    println!("LOOP {differ} of {repeats} repeats differ");
    assert_eq!(differ, 0);
}

#[test]
fn joined_steering_rejects_what_it_cannot_do() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    let zeros = |shape| buffer(&device, shape, |_| 0.);
    let mut run = |width: usize, alias: bool| {
        let (x, residual, out) = (
            zeros(vec![1, width]),
            zeros(vec![1, 4, width]),
            zeros(vec![1, 4, width]),
        );
        let (post, comb, d) = (
            zeros(vec![1, 4]),
            zeros(vec![1, 4, 4]),
            zeros(vec![1, width]),
        );
        let (bias, strength) = (zeros(vec![1]), zeros(vec![1]));
        let own = out.slice_view(0, width).with_shape(vec![1, width]).unwrap();
        let steer = ServedHcSteer {
            direction: &d,
            probe: alias.then_some(&own),
            bias: &bias,
            strength: &strength,
            relu: false,
            streams: true,
        };
        let mut s = executor.begin().unwrap();
        let r = dispatch_served_hc_post_steered(
            s.encoder_mut(),
            &mut registry,
            &device,
            &x,
            &residual,
            &post,
            &comb,
            &out,
            steer,
            1,
            width as u32,
        );
        s.finish().unwrap();
        r.is_ok()
    };
    assert!(run(5120, false));
    assert!(!run(5121, false));
    assert!(!run(5120, true));
}

/// A replayed graph is ordered by these ranges; one left out is a race.
#[test]
fn every_buffer_is_recorded_for_replay() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let zeros = |shape| buffer(&device, shape, |_| 0.);
    let (x, residual, post, comb) = (
        zeros(vec![2, 8]),
        zeros(vec![2, 4, 8]),
        zeros(vec![2, 4]),
        zeros(vec![2, 4, 4]),
    );
    let (direction, probe, bias, strength) = (
        zeros(vec![1, 8]),
        zeros(vec![1, 8]),
        zeros(vec![1]),
        zeros(vec![1]),
    );
    let out = zeros(vec![2, 4, 8]);
    let range = |b: &MlxBuffer| {
        let start = b.contents_ptr() as usize + b.byte_offset() as usize;
        (start, start + b.element_count() * 4)
    };
    for own in [false, true] {
        let mut encoder = device.command_encoder().unwrap();
        encoder.start_capture();
        dispatch_served_hc_post_steered(
            &mut encoder,
            &mut registry,
            &device,
            &x,
            &residual,
            &post,
            &comb,
            &out,
            ServedHcSteer {
                direction: &direction,
                probe: own.then_some(&probe),
                bias: &bias,
                strength: &strength,
                relu: false,
                streams: true,
            },
            2,
            8,
        )
        .unwrap();
        let nodes = encoder.take_capture().unwrap();
        let CapturedNode::Dispatch { reads, writes, .. } = &nodes[0] else {
            panic!("expected a dispatch");
        };
        let mut want = vec![&x, &residual, &post, &comb, &direction, &bias, &strength];
        if own {
            want.push(&probe);
        }
        assert_eq!(*reads, want.into_iter().map(range).collect::<Vec<_>>());
        assert_eq!(*writes, vec![range(&out)]);
    }
}
