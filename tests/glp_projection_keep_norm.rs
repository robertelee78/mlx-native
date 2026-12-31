//! GLP `preserve_norm`: the projection, then each changed row gets its old
//! length back. The reference below is scalar F64 and follows the arithmetic
//! that the format's v4 engines publish.
//! Run separately with MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::graph::GraphExecutor;
use mlx_native::ops::glp_projection::{dispatch_glp_projection_keep_norm, GLP_PROJECTION_KERNELS};
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

/// Largest accepted distance between a computed and a reference row, relative
/// to the row's length. Fixed before the first run.
const ROW_TOLERANCE: f64 = 4e-6;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2. * (1. - self.next()).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
}

fn upload(device: &MlxDevice, dtype: DType, shape: Vec<usize>, values: &[f32]) -> MlxBuffer {
    let n = values.len();
    let mut buffer = device
        .alloc_buffer(n * dtype.size_of(), dtype, shape)
        .unwrap();
    if dtype == DType::F32 {
        buffer
            .as_mut_slice::<f32>()
            .unwrap()
            .copy_from_slice(values);
    } else {
        for (dst, src) in buffer
            .as_mut_slice::<bf16>()
            .unwrap()
            .iter_mut()
            .zip(values)
        {
            *dst = bf16::from_f32(*src);
        }
    }
    buffer
}

fn read(buffer: &MlxBuffer) -> Vec<f32> {
    if buffer.dtype() == DType::F32 {
        buffer.as_slice::<f32>().unwrap().to_vec()
    } else {
        let values = buffer.as_slice::<bf16>().unwrap();
        values.iter().map(|v| v.to_f32()).collect()
    }
}

/// Projects `state` in place. The buffers live until the GPU is done.
#[allow(clippy::too_many_arguments)]
fn project(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    state: &MlxBuffer,
    [directions, probes, bias, strength]: [&[f32]; 4],
    rows: usize,
    width: usize,
    streams: usize,
    relu: bool,
) {
    let rank = bias.len();
    let bank = |values| upload(device, DType::F32, vec![rank, width], values);
    let each = |values| upload(device, DType::F32, vec![rank], values);
    let (directions, probes) = (bank(directions), bank(probes));
    let (bias, strength) = (each(bias), each(strength));
    let doses = upload(device, DType::F32, vec![rows, rank], &vec![0.; rows * rank]);
    let executor = GraphExecutor::new(device.clone());
    let mut session = executor.begin().unwrap();
    dispatch_glp_projection_keep_norm(
        &mut session,
        registry,
        device,
        state,
        &directions,
        &probes,
        &bias,
        &strength,
        &doses,
        rows as u32,
        width as u32,
        streams as u32,
        rank as u32,
        relu,
    )
    .unwrap();
    session.finish().unwrap();
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Unit directions at right angles, and probes with probe_i . direction_j = 1
/// for i = j and 0 otherwise.
fn bank(random: &mut Lcg, rank: usize, width: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut directions: Vec<Vec<f64>> = Vec::new();
    for _ in 0..rank {
        let mut row: Vec<f64> = (0..width).map(|_| random.normal()).collect();
        for other in &directions {
            let part = dot(&row, other);
            row.iter_mut().zip(other).for_each(|(v, o)| *v -= part * o);
        }
        let length = dot(&row, &row).sqrt();
        row.iter_mut().for_each(|v| *v /= length);
        directions.push(row);
    }
    let probes = directions
        .iter()
        .map(|direction| {
            let mut noise: Vec<f64> = (0..width)
                .map(|_| random.normal() / (width as f64).sqrt())
                .collect();
            for other in &directions {
                let part = dot(&noise, other);
                noise
                    .iter_mut()
                    .zip(other)
                    .for_each(|(v, o)| *v -= part * o);
            }
            direction.iter().zip(noise).map(|(d, n)| d + n).collect()
        })
        .collect();
    (directions, probes)
}

/// One row as the format defines it. Returns whether any direction acted.
fn reference(
    row: &mut [f64],
    directions: &[Vec<f64>],
    probes: &[Vec<f64>],
    bias: &[f32],
    strength: &[f32],
    relu: bool,
) -> bool {
    let doses: Vec<f64> = (0..bias.len())
        .map(|j| {
            let read = dot(row, &probes[j]) - f64::from(bias[j]);
            f64::from(strength[j]) * if relu { read.max(0.) } else { read }
        })
        .collect();
    if doses.iter().all(|dose| *dose == 0.) {
        return false;
    }
    let before = dot(row, row).sqrt();
    for (dose, direction) in doses.iter().zip(directions) {
        row.iter_mut()
            .zip(direction)
            .for_each(|(v, d)| *v -= dose * d);
    }
    let after = dot(row, row).sqrt();
    if before > 1e-6 && after > 1e-6 {
        row.iter_mut().for_each(|v| *v *= before / after);
    }
    true
}

fn flat(rows: &[Vec<f64>]) -> Vec<f32> {
    rows.iter().flatten().map(|v| *v as f32).collect()
}
fn wide(rows: &[f32], width: usize) -> Vec<Vec<f64>> {
    rows.chunks_exact(width)
        .map(|row| row.iter().map(|v| f64::from(*v)).collect())
        .collect()
}

#[test]
fn joined_streams_match_the_reference_and_untouched_rows_keep_their_bits() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut random = Lcg(11);
    let (mut worst, mut touched, mut left) = (0f64, 0, 0);
    for dtype in [DType::F32, DType::BF16] {
        for width in [1usize, 255, 257, 4096, 20_480] {
            for rank in [1usize, 2] {
                if width < rank {
                    continue;
                }
                for relu in [false, true] {
                    let rows = 24;
                    let (directions, probes) = bank(&mut random, rank, width);
                    let (directions, probes) = (flat(&directions), flat(&probes));
                    let bias: Vec<f32> = (0..rank).map(|_| random.normal() as f32).collect();
                    let strength = &[1., 0.65][..rank];
                    // Lengths from 0.01 to 10,000, as residuals grow by layer.
                    let input: Vec<f32> = (0..rows)
                        .flat_map(|row| {
                            let size = 10f64.powf(row as f64 / 4. - 2.) / (width as f64).sqrt();
                            (0..width)
                                .map(|_| (random.normal() * size) as f32)
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    let state = upload(&device, dtype, vec![rows, width], &input);
                    let input = read(&state);
                    project(
                        &device,
                        &mut registry,
                        &state,
                        [&directions, &probes, &bias, strength],
                        rows,
                        width,
                        1,
                        relu,
                    );
                    let output = read(&state);
                    let (directions, probes) = (wide(&directions, width), wide(&probes, width));
                    for row in 0..rows {
                        let span = row * width..(row + 1) * width;
                        let (before, after) = (&input[span.clone()], &output[span]);
                        let mut want = wide(before, width).remove(0);
                        let length = dot(&want, &want).sqrt();
                        if !reference(&mut want, &directions, &probes, &bias, strength, relu) {
                            assert!(before
                                .iter()
                                .zip(after)
                                .all(|(a, b)| a.to_bits() == b.to_bits()));
                            left += 1;
                            continue;
                        }
                        touched += 1;
                        // A bias larger than the row makes the update the larger number.
                        let scale = length.max(1.);
                        if dtype == DType::F32 {
                            let error = want
                                .iter()
                                .zip(after)
                                .map(|(w, a)| (w - f64::from(*a)).powi(2))
                                .sum::<f64>()
                                .sqrt()
                                / scale;
                            worst = worst.max(error);
                            assert!(
                                error <= ROW_TOLERANCE,
                                "width {width} rank {rank} relu {relu} row {row}: {error:e}"
                            );
                        } else {
                            // One rounding to BF16, at a value that may sit
                            // ROW_TOLERANCE away from the reference.
                            for (w, a) in want.iter().zip(after) {
                                let bound = w.abs() / 256. + 2. * ROW_TOLERANCE * scale;
                                assert!((w - f64::from(*a)).abs() <= bound);
                            }
                        }
                    }
                }
            }
        }
    }
    println!("rows changed {touched}, left alone {left}, worst F32 row error {worst:e}");
    assert!(touched > 200 && left > 20);
    let runtime = matches!(
        std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
        Ok("0" | "false" | "off")
    );
    for name in GLP_PROJECTION_KERNELS
        .into_iter()
        .filter(|name| name.contains("_norm_"))
    {
        let identity = registry.pipeline_identity(name).unwrap();
        assert!(identity.precise_fp32_math);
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

#[test]
fn every_stream_gets_its_own_length_back() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    // Mean 2 along the first axis, so 2 leaves every stream.
    let input = [3., 4., 1., 0., 4., 3., 0., 5.];
    let state = upload(&device, DType::F32, vec![4, 2], &input);
    project(
        &device,
        &mut registry,
        &state,
        [&[1., 0.], &[1., 0.], &[0.], &[1.]],
        1,
        2,
        4,
        true,
    );
    for (stream, (before, after)) in input.chunks(2).zip(read(&state).chunks(2)).enumerate() {
        let moved = [before[0] - 2., before[1]];
        let scale = before[0].hypot(before[1]) / moved[0].hypot(moved[1]);
        for (a, m) in after.iter().zip(moved) {
            assert!((a - m * scale).abs() <= 2e-6, "stream {stream}: {after:?}");
        }
    }
}

#[test]
fn a_row_that_vanishes_is_not_blown_up() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let state = upload(&device, DType::F32, vec![2, 2], &[5., 0., 0., 0.]);
    project(
        &device,
        &mut registry,
        &state,
        [&[1., 0.], &[1., 0.], &[0.], &[1.]],
        2,
        2,
        1,
        false,
    );
    assert_eq!(read(&state), [0.; 4]);
}

/// One stream, width 2, direction and probe [1, 0], dose 1.
fn first_axis(rows: &[f32], bias: f32, relu: bool) -> Vec<f32> {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let count = rows.len() / 2;
    let state = upload(&device, DType::F32, vec![count, 2], rows);
    project(
        &device,
        &mut registry,
        &state,
        [&[1., 0.], &[1., 0.], &[bias], &[1.]],
        count,
        2,
        1,
        relu,
    );
    read(&state)
}

#[test]
fn lengths_up_to_a_millionth_are_left_alone() {
    let output = first_axis(&[5., 0.9e-6, 5., 1.1e-6], 0., false);
    assert_eq!(output[..3], [0., 0.9e-6, 0.]);
    assert!((output[3] - 5.).abs() <= 2e-6, "{output:?}");
    // The bias acts on a row of zeros, which has no length to give back.
    assert_eq!(first_axis(&[0., 0.], -1., false), [-1., 0.]);
    // Nor has a row that is shorter than that before the bias acts.
    assert_eq!(first_axis(&[0., 0.5e-6], -1., false), [-1., 0.5e-6]);
}

#[test]
fn far_apart_lengths_are_restored_and_overflowing_ones_are_not() {
    let output = first_axis(&[1e14, 2e-6, 1e20, 3., 3., 1e20], 0., false);
    assert_eq!(output[0], 0.);
    assert!((output[1] / 1e14 - 1.).abs() <= 1e-6, "{output:?}");
    assert_eq!(output[2..], [0., 3., 0., 1e20]);
    // Only the square of the new length overflows: the scale must not be 0.
    assert_eq!(first_axis(&[3., 0.], 1e20, false), [1e20, 0.]);
}

#[test]
fn a_row_without_an_active_direction_keeps_its_bits() {
    // A NaN spreads into the row's coefficient, so there the strength is 0. The
    // other row has a strength, but its reading is negative and relu makes it
    // 0; arithmetic would flush its subnormal value.
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let nan = f32::from_bits(0x7fc1_2345);
    let nan_bf16 = bf16::from_bits(0x7fc1).to_f32();
    let small = bf16::from_bits(0x0011).to_f32();
    for (dtype, row, strength) in [
        (DType::F32, [nan, -0., 7., -0.], 0.),
        (DType::BF16, [nan_bf16, -0., 7., -0.], 0.),
        (DType::F32, [-7., small, -0., 3.], 1.),
        (DType::BF16, [-7., small, -0., 3.], 1.),
    ] {
        let state = upload(&device, dtype, vec![1, 4], &row);
        let bits = |buffer: &MlxBuffer| -> Vec<u32> {
            match buffer.dtype() {
                DType::F32 => buffer.as_slice::<u32>().unwrap().to_vec(),
                _ => {
                    let stored = buffer.as_slice::<u16>().unwrap();
                    stored.iter().map(|v| u32::from(*v)).collect()
                }
            }
        };
        let before = bits(&state);
        project(
            &device,
            &mut registry,
            &state,
            [&[1., 0., 0., 0.], &[1., 0., 0., 0.], &[0.], &[strength]],
            1,
            4,
            1,
            strength != 0.,
        );
        assert_eq!(bits(&state), before);
    }
}
