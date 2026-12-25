//! Run separately with MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::graph::GraphExecutor;
use mlx_native::ops::glp_projection::{dispatch_glp_projection, GLP_PROJECTION_KERNELS};
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

// Each binding is offset and has a poisoned inactive suffix. Shapes describe
// capacity for state/scratch, so dispatch must honor its explicit active prefix.
fn upload(
    device: &MlxDevice,
    dtype: DType,
    shape: Vec<usize>,
    values: &[f32],
    prefix_capacity: bool,
) -> MlxBuffer {
    let n = values.len();
    let mut root = device
        .alloc_buffer((n + 64) * dtype.size_of(), dtype, vec![n + 64])
        .unwrap();
    if dtype == DType::F32 {
        let data = root.as_mut_slice::<f32>().unwrap();
        data.fill(f32::from_bits(0x7fc12345));
        data[16..16 + n].copy_from_slice(values);
    } else {
        let data = root.as_mut_slice::<bf16>().unwrap();
        data.fill(bf16::from_bits(0x7fc1));
        for (dst, src) in data[16..16 + n].iter_mut().zip(values) {
            *dst = bf16::from_f32(*src);
        }
    }
    let count = if prefix_capacity { n + 16 } else { n };
    root.slice_view((16 * dtype.size_of()) as u64, count)
        .with_shape(if prefix_capacity { vec![count] } else { shape })
        .unwrap()
}
fn read(buf: &MlxBuffer) -> Vec<f32> {
    if buf.dtype() == DType::F32 {
        buf.as_slice::<f32>().unwrap().to_vec()
    } else {
        buf.as_slice::<bf16>()
            .unwrap()
            .iter()
            .map(|v| v.to_f32())
            .collect()
    }
}
fn bits(buf: &MlxBuffer) -> Vec<u32> {
    if buf.dtype() == DType::F32 {
        buf.as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    } else {
        buf.as_slice::<bf16>()
            .unwrap()
            .iter()
            .map(|v| u32::from(v.to_bits()))
            .collect()
    }
}
// Deliberately scalar F64 math; no SIMD partition, kernel helper or bank
// normalization shared with the implementation.
fn oracle(
    state: &[f32],
    directions: &[f32],
    probes: &[f32],
    bias: &[f32],
    strength: &[f32],
    rows: usize,
    width: usize,
    streams: usize,
    relu: bool,
    dtype: DType,
) -> (Vec<f32>, Vec<f32>) {
    let mut output = state.to_vec();
    let mut coeff = vec![0.; rows * strength.len()];
    for row in 0..rows {
        for j in 0..strength.len() {
            if strength[j] == 0. {
                continue;
            }
            let mut dot = 0f64;
            for col in 0..width {
                let mean = (0..streams)
                    .map(|s| f64::from(state[(row * streams + s) * width + col]))
                    .sum::<f64>()
                    / streams as f64;
                dot += mean * f64::from(probes[j * width + col]);
            }
            let z = dot - f64::from(bias[j]);
            coeff[row * strength.len() + j] =
                (f64::from(strength[j]) * if relu { z.max(0.) } else { z }) as f32;
        }
        if strength.iter().all(|v| *v == 0.) {
            continue;
        }
        for col in 0..width {
            let delta = (0..strength.len())
                .filter(|j| strength[*j] != 0.)
                .map(|j| {
                    f64::from(coeff[row * strength.len() + j])
                        * f64::from(directions[j * width + col])
                })
                .sum::<f64>();
            for s in 0..streams {
                let i = (row * streams + s) * width + col;
                let value = (f64::from(state[i]) - delta) as f32;
                output[i] = if dtype == DType::BF16 {
                    bf16::from_f32(value).to_f32()
                } else {
                    value
                };
            }
        }
    }
    (output, coeff)
}
fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * (1. + e.abs()),
            "index {i}: actual {a}, expected {e}"
        );
    }
}
#[test]
fn public_projection_matches_independent_oracle_and_reuses_scratch() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    for dtype in [DType::F32, DType::BF16] {
        for streams in [1usize, 4] {
            // A thread reads 32 values at once, or 8 of each of four streams.
            for width in [1usize, 33, 259, 2049, 8193] {
                for relu in [false, true] {
                    for rank in [1usize, 3] {
                        let rows = 3usize;
                        let input: Vec<f32> = (0..rows * streams * width)
                            .map(|i| ((i * 7 % 29) as f32 - 14.) / 16.)
                            .collect();
                        let directions: Vec<f32> = (0..rank * width)
                            .map(|i| ((i * 3 % 11) as f32 - 5.) / 64.)
                            .collect();
                        let probes: Vec<f32> = (0..rank * width)
                            .map(|i| ((i * 5 % 13) as f32 - 6.) / 32.)
                            .collect();
                        let bias = &[0., -0.25, 0.25][..rank];
                        let strength = &[0.5, -0.25, 0.][..rank];
                        let state = upload(&device, dtype, vec![], &input, true);
                        let dir =
                            upload(&device, DType::F32, vec![rank, width], &directions, false);
                        let probe = upload(&device, DType::F32, vec![rank, width], &probes, false);
                        let bias_buf = upload(&device, DType::F32, vec![rank], &bias, false);
                        let scale = upload(&device, DType::F32, vec![rank], &strength, false);
                        let scratch = upload(
                            &device,
                            DType::F32,
                            vec![],
                            &vec![f32::NAN; rows * rank],
                            true,
                        );
                        let state_tail = bits(&state)[input.len()..].to_vec();
                        let scratch_tail = bits(&scratch)[rows * rank..].to_vec();
                        let mut expected = read(&state)[..input.len()].to_vec();
                        for _ in 0..2 {
                            let (next, c) = oracle(
                                &expected,
                                &directions,
                                &probes,
                                &bias,
                                &strength,
                                rows,
                                width,
                                streams,
                                relu,
                                dtype,
                            );
                            let mut session = executor.begin().unwrap();
                            dispatch_glp_projection(
                                &mut session,
                                &mut registry,
                                &device,
                                &state,
                                &dir,
                                &probe,
                                &bias_buf,
                                &scale,
                                &scratch,
                                rows as u32,
                                width as u32,
                                streams as u32,
                                rank as u32,
                                relu,
                            )
                            .unwrap();
                            session.finish().unwrap();
                            close(
                                &read(&state)[..input.len()],
                                &next,
                                if dtype == DType::BF16 { 0.008 } else { 2e-6 },
                            );
                            close(&read(&scratch)[..rows * rank], &c, 2e-6);
                            assert_eq!(bits(&state)[input.len()..], state_tail);
                            assert_eq!(bits(&scratch)[rows * rank..], scratch_tail);
                            expected = next;
                        }
                    }
                }
            }
        }
    }
    // `glp_projection_keep_norm.rs` runs the two that restore the length.
    for name in GLP_PROJECTION_KERNELS
        .into_iter()
        .filter(|name| !name.contains("_norm_"))
    {
        let identity = registry.pipeline_identity(name).unwrap();
        assert!(identity.precise_fp32_math);
        let runtime = matches!(
            std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
            Ok("0" | "false" | "off")
        );
        assert_eq!(
            identity.origin,
            if runtime {
                KernelPipelineOrigin::RuntimeSource
            } else {
                KernelPipelineOrigin::PrecompiledMetallib
            }
        );
    }
}
// 2^24 + 1 rounds to 2^24, so another order of the sums gives 1. `first` is the
// first column after a full batch of 32 or 8 blocks. Once it takes the 2^24
// away again. Once it and the block after it each add a 1, and the next thread
// takes the 2^24 away: a subtotal per batch would keep the 2.
#[test]
fn coefficient_sums_blocks_in_order_across_batches() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    for dtype in [DType::F32, DType::BF16] {
        for (streams, first, ones, minus) in [
            (1usize, 8192usize, vec![256usize], 8192usize),
            (4, 2048, vec![256], 2048),
            (1, 8192, vec![8192, 8448], 8193),
            (4, 2048, vec![2048, 2304], 2049),
        ] {
            let width = first + 257;
            let mut input = vec![0f32; streams * width];
            for s in 0..streams {
                input[s * width] = 16_777_216.;
                for &one in &ones {
                    input[s * width + one] = 1.;
                }
                input[s * width + minus] = -16_777_216.;
            }
            let state = upload(&device, dtype, vec![], &input, true);
            let direction = upload(&device, DType::F32, vec![1, width], &vec![0.; width], false);
            let probe = upload(&device, DType::F32, vec![1, width], &vec![1.; width], false);
            let bias = upload(&device, DType::F32, vec![1], &[0.], false);
            let strength = upload(&device, DType::F32, vec![1], &[1.], false);
            let scratch = upload(&device, DType::F32, vec![], &[f32::NAN], true);
            let mut session = executor.begin().unwrap();
            dispatch_glp_projection(
                &mut session,
                &mut registry,
                &device,
                &state,
                &direction,
                &probe,
                &bias,
                &strength,
                &scratch,
                1,
                width as u32,
                streams as u32,
                1,
                false,
            )
            .unwrap();
            session.finish().unwrap();
            assert_eq!(
                read(&scratch)[0],
                0.,
                "{dtype:?}, {streams} streams, {ones:?}"
            );
        }
    }
}
#[test]
fn zero_strength_identity_alias_and_clamp_boundary() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    for dtype in [DType::F32, DType::BF16] {
        // Includes negative zero and nonfinite payloads. Disabled projection
        // must not evaluate even poisoned banks or round/write activations.
        let input = [-0., f32::from_bits(0x7fc12345), f32::INFINITY, -2.];
        let state = upload(&device, dtype, vec![], &input, true);
        let original = bits(&state);
        let dir = upload(
            &device,
            DType::F32,
            vec![2, 1],
            &[f32::NAN, f32::NAN],
            false,
        );
        let bias = upload(&device, DType::F32, vec![2], &[f32::NAN, f32::NAN], false);
        let scale = upload(&device, DType::F32, vec![2], &[0., -0.], false);
        let scratch = upload(&device, DType::F32, vec![], &[f32::NAN; 2], true);
        let mut session = executor.begin_recorded().unwrap();
        dispatch_glp_projection(
            &mut session,
            &mut registry,
            &device,
            &state,
            &dir,
            &dir,
            &bias,
            &scale,
            &scratch,
            1,
            1,
            4,
            2,
            true,
        )
        .unwrap();
        session.finish().unwrap();
        assert_eq!(bits(&state), original);
        assert_eq!(&bits(&scratch)[..2], &[0, 0]);
    }
    // Exactly at and either side of the affine ReLU boundary, same-bank
    // probes, and nonidentical copies distinguish mean from per-stream math.
    let state = upload(&device, DType::F32, vec![], &[-2., 0., 2., 4.], true);
    let dir = upload(&device, DType::F32, vec![3, 1], &[1., 1., 1.], false);
    let bias = upload(&device, DType::F32, vec![3], &[1., 1.25, 0.75], false);
    let scale = upload(&device, DType::F32, vec![3], &[1., 1., 2.], false);
    let scratch = upload(&device, DType::F32, vec![], &[f32::NAN; 3], true);
    let mut session = executor.begin().unwrap();
    dispatch_glp_projection(
        &mut session,
        &mut registry,
        &device,
        &state,
        &dir,
        &dir,
        &bias,
        &scale,
        &scratch,
        1,
        1,
        4,
        3,
        true,
    )
    .unwrap();
    session.finish().unwrap();
    assert_eq!(&read(&scratch)[..3], &[0., 0., 0.5]);
    assert_eq!(&read(&state)[..4], &[-2.5, -0.5, 1.5, 3.5]);
    // Two dependent calls in one graph must see the updated activation, not
    // stale coefficients or a second computation from the original mean.
    let mut session = executor.begin().unwrap();
    for _ in 0..2 {
        dispatch_glp_projection(
            &mut session,
            &mut registry,
            &device,
            &state,
            &dir,
            &dir,
            &bias,
            &scale,
            &scratch,
            1,
            1,
            4,
            3,
            false,
        )
        .unwrap();
    }
    session.finish().unwrap();
    // mean .5 -> coefficients [-.5,-.75,-.5], update -1.75;
    // mean 2.25 -> [1.25,1.,3.], update 5.25; net update +3.5.
    assert_eq!(&read(&state)[..4], &[-6., -4., -2., 0.]);
    assert_eq!(&read(&scratch)[..3], &[1.25, 1., 3.]);
}
#[test]
fn rejects_invalid_geometry_and_writable_aliases_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    let state = upload(&device, DType::F32, vec![], &[1.; 8], true);
    let bank = upload(&device, DType::F32, vec![1, 2], &[1., 2.], false);
    let scalar = upload(&device, DType::F32, vec![1], &[0.], false);
    let scratch = upload(&device, DType::F32, vec![], &[f32::NAN], true);
    let original = bits(&state);
    for (rows, width, streams, rank) in [
        (0, 2, 4, 1),
        (1, 0, 4, 1),
        (1, 2, 2, 1),
        (1, 2, 4, 0),
        (u32::MAX, u32::MAX, 4, u32::MAX),
        (100, 2, 4, 1),
    ] {
        let mut session = executor.begin().unwrap();
        assert!(dispatch_glp_projection(
            &mut session,
            &mut registry,
            &device,
            &state,
            &bank,
            &bank,
            &scalar,
            &scalar,
            &scratch,
            rows,
            width,
            streams,
            rank,
            false
        )
        .is_err());
        session.finish().unwrap();
    }
    let bad_dtype = upload(&device, DType::BF16, vec![1, 2], &[1., 2.], false);
    let wrong_shape = bank.with_shape(vec![2]).unwrap();
    let alias_scratch = state.slice_view(0, 1);
    let alias_bank = state.slice_view(0, 2).with_shape(vec![1, 2]).unwrap();
    for (direction, coefficients) in [
        (&bad_dtype, &scratch),
        (&wrong_shape, &scratch),
        (&bank, &alias_scratch),
        (&alias_bank, &scratch),
    ] {
        let mut session = executor.begin().unwrap();
        assert!(dispatch_glp_projection(
            &mut session,
            &mut registry,
            &device,
            &state,
            direction,
            &bank,
            &scalar,
            &scalar,
            coefficients,
            1,
            2,
            4,
            1,
            false
        )
        .is_err());
        session.finish().unwrap();
    }
    assert_eq!(bits(&state), original);
}
