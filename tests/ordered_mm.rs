//! Run with MLX_PRECOMPILED_METALLIB=1 and =0 in separate processes.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::ordered_mm::{ordered_mm, Reduction};
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};
use Reduction::{Four, ThirtyTwo};

fn flush(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

// Read each column of the reduction independently. Keep the tree explicit:
// the last two additions in Four are not the pairwise finish in ThirtyTwo.
fn dot(x: &[f32], y: &[f32], reduction: Reduction) -> f32 {
    let k = x.len();
    let add = |a, b| flush(a + b);
    let lane = |first: usize, end: usize, stride: usize| {
        (first..end)
            .step_by(stride)
            .fold(0.0f32, |sum, i| add(sum, flush(flush(x[i]) * flush(y[i]))))
    };
    match reduction {
        Four => {
            let s = |i| lane(i, k, 4);
            add(add(add(s(0), s(1)), s(2)), s(3))
        }
        ThirtyTwo => {
            let end = k / 32 * 32;
            let half = |i| add(lane(i, end, 32), lane(i + 16, end, 32));
            let quarter = |i| add(half(i), half(i + 8));
            let v = |i| add(quarter(i), quarter(i + 4));
            let main = add(add(v(0), v(1)), add(v(2), v(3)));
            let t = |i: usize| lane(end + i, k, 4);
            add(main, add(add(t(0), t(1)), add(t(2), t(3))))
        }
    }
}

fn alloc(device: &MlxDevice, shape: &[usize]) -> MlxBuffer {
    let len = shape.iter().product::<usize>();
    device
        .alloc_buffer(4 * len.max(1), DType::F32, shape.to_vec())
        .unwrap()
}

fn fill(input: &mut MlxBuffer, mut seed: u32) {
    // Widen finite BF16 values with enough exponent spread to expose both
    // reassociation and unwanted low-precision intermediates.
    for value in input.as_logical_mut_slice::<f32>().unwrap() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let bits = (seed >> 16) as u16;
        let exponent = 120 + ((bits >> 7) & 15);
        *value = bf16::from_bits((bits & 0x807f) | (exponent << 7)).to_f32();
    }
}

fn matrices(
    device: &MlxDevice,
    batch: Option<usize>,
    m: usize,
    n: usize,
    k: usize,
) -> [MlxBuffer; 3] {
    let matrix = |rows, cols| match batch {
        Some(b) => alloc(device, &[b, rows, cols]),
        None => alloc(device, &[rows, cols]),
    };
    let mut left = matrix(m, k);
    let mut right = matrix(n, k);
    fill(&mut left, 0xd43d_8915);
    fill(&mut right, 0x721c_a1e3);
    [left, right, matrix(m, n)]
}

fn check([left, right, dst]: &[MlxBuffer; 3], reduction: Reduction) {
    let shape = dst.shape();
    let m = shape[shape.len() - 2];
    let n = shape[shape.len() - 1];
    let k = *left.shape().last().unwrap();
    let x = left.as_logical_slice::<f32>().unwrap();
    let y = right.as_logical_slice::<f32>().unwrap();
    for (i, actual) in dst.as_logical_slice::<f32>().unwrap().iter().enumerate() {
        let batch = i / (m * n);
        let a = (i / n) * k;
        let b = (batch * n + i % n) * k;
        let expected = dot(&x[a..a + k], &y[b..b + k], reduction);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{reduction:?} dst={shape:?} k={k} at flat index {i}: {actual} vs {expected}"
        );
    }
}

fn run(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    [left, right, dst]: &[MlxBuffer; 3],
    reduction: Reduction,
) {
    let mut enc = device.command_encoder().unwrap();
    ordered_mm(&mut enc, registry, device, left, right, dst, reduction).unwrap();
    enc.commit_and_wait().unwrap();
}

fn witness(registry: &KernelRegistry, reduction: Reduction) {
    let name = match reduction {
        Four => "ordered_mm_four",
        ThirtyTwo => "ordered_mm_thirty_two",
    };
    let id = registry.pipeline_identity(name).unwrap();
    assert!(id.precise_fp32_math, "{name}");
    match std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() {
        Ok("0" | "false" | "off") => assert_eq!(id.origin, KernelPipelineOrigin::RuntimeSource),
        Ok("1") => assert_eq!(id.origin, KernelPipelineOrigin::PrecompiledMetallib),
        _ => (),
    }
    println!("{}", serde_json::to_string(&id).unwrap());
}

#[test]
fn subnormal_operands_products_and_partial_sums() {
    const K: usize = 72;
    const MIN: f32 = f32::MIN_POSITIVE;
    let tiny = f32::from_bits(0x10000);
    let cases: &[&[(usize, f32)]] = &[
        &[(0, tiny)],
        &[(0, -tiny)],
        &[(2, tiny)],  // a subnormal input scaled back into normal range
        &[(3, 128.0)], // subnormal on the left
        &[(1, MIN)],
        &[(1, -MIN)],
        &[(1, MIN), (33, MIN)],
        &[(0, MIN), (32, -1.5 * MIN)],
        &[(0, MIN), (32, -1.5 * MIN), (64, -MIN)],
        &[(64, MIN), (68, -1.5 * MIN)],
        &[(0, 0.0)],
        &[(0, -0.0)],
        &[(0, f32::INFINITY)],
        &[(64, f32::NEG_INFINITY)],
    ];
    let device = MlxDevice::new().unwrap();
    let mut left = alloc(&device, &[1, K]);
    let x = left.as_mut_slice::<f32>().unwrap();
    x.fill(1.0);
    x[1] = 0.5;
    x[33] = 0.5;
    x[2] = 128.0;
    x[3] = tiny;
    let mut right = alloc(&device, &[cases.len(), K]);
    let y = right.as_mut_slice::<f32>().unwrap();
    y.fill(0.0);
    for (row, terms) in cases.iter().enumerate() {
        for &(i, value) in *terms {
            y[row * K + i] = value;
        }
    }
    let buffers = [left, right, alloc(&device, &[1, cases.len()])];
    for reduction in [Four, ThirtyTwo] {
        let mut registry = KernelRegistry::new();
        run(&device, &mut registry, &buffers, reduction);
        witness(&registry, reduction);
        let values = buffers[2].as_slice::<f32>().unwrap();
        println!("{reduction:?} underflow: {values:?}");
        check(&buffers, reduction);
    }
}

#[test]
fn cancellation_tail_order_and_unrounded_ties() {
    let device = MlxDevice::new().unwrap();
    const K: usize = 120;
    const H: f32 = 33_554_432.0;
    const T: f32 = 1.0 / 256.0;
    // (nonzero terms, Four, ThirtyTwo). Hand-computed outputs also anchor
    // the CPU oracle. The last 24 terms are outside the 32-lane tree.
    let cases: &[(&[(usize, f32)], f32, f32)] = &[
        (&[(0, H), (1, 1.), (2, -H), (3, 1.)], 1., 0.),
        (&[(0, H), (4, 1.), (16, -H)], 0., 1.),
        (&[(0, H), (32, -H), (64, 1.)], 1., 1.),
        (&[(0, H), (1, -H), (96, 1.)], 0., 1.),
        (&[(96, H), (97, 1.), (98, -H), (99, 1.)], 1., 0.),
        (&[(96, H), (97, 1.), (116, -H)], 1., 1.),
        (&[(0, 1.), (119, T)], 1. + T, 1. + T),
        (&[(0, 1.), (119, 3. * T)], 1. + 3. * T, 1. + 3. * T),
        // In the same lane, -1 + (1 + eps) * (1 - eps) is +0 with
        // separate F32 operations, but -eps^2 with a contracted multiply.
        (&[(31, -1.), (63, 1. - f32::EPSILON)], 0., 0.),
        (&[(63, 1.)], 1. + f32::EPSILON, 1. + f32::EPSILON),
    ];
    let mut left = alloc(&device, &[1, K]);
    let x = left.as_mut_slice::<f32>().unwrap();
    x.fill(1.);
    x[63] += f32::EPSILON;
    let mut right = alloc(&device, &[cases.len(), K]);
    let y = right.as_mut_slice::<f32>().unwrap();
    for (j, &(terms, _, _)) in cases.iter().enumerate() {
        for &(i, value) in terms {
            y[j * K + i] = value;
        }
    }
    let buffers = [left, right, alloc(&device, &[1, cases.len()])];
    for reduction in [Four, ThirtyTwo] {
        let mut registry = KernelRegistry::new();
        run(&device, &mut registry, &buffers, reduction);
        witness(&registry, reduction);
        check(&buffers, reduction);
        let output = buffers[2].as_slice::<f32>().unwrap();
        for (j, &(_, four, thirty_two)) in cases.iter().enumerate() {
            let expected = match reduction {
                Four => four,
                ThirtyTwo => thirty_two,
            };
            assert_eq!(output[j].to_bits(), expected.to_bits(), "{reduction:?} {j}");
        }
    }
}

#[test]
fn bitwise_rectangular_batched_and_boundary_shapes() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (batch, m, n, k) in [
        (None, 1, 1, 4),
        (None, 9, 17, 36),
        (None, 1, 1, 8),
        (Some(1), 3, 1, 16),
        (Some(3), 1, 7, 24),
        (None, 31, 33, 32),
        (Some(2), 17, 65, 40),
        (None, 33, 31, 48),
        (Some(3), 5, 19, 56),
        (Some(16), 7, 129, 128),
        (Some(16), 7, 128, 136),
        (Some(2), 1, 32_769, 8),
        (None, 1, 2048, 2048),
        (None, 3, 37, 4096),
    ] {
        let mut buffers = matrices(&device, batch, m, n, k);
        for reduction in [Four, ThirtyTwo] {
            if matches!(reduction, ThirtyTwo) && k % 8 != 0 {
                continue;
            }
            buffers[2].as_mut_slice::<f32>().unwrap().fill(f32::NAN);
            run(&device, &mut registry, &buffers, reduction);
            check(&buffers, reduction);
        }
    }
}

fn view(root: &MlxBuffer, offset_bytes: u64, shape: &[usize]) -> MlxBuffer {
    root.slice_view(offset_bytes, shape.iter().product())
        .with_shape(shape.to_vec())
        .unwrap()
}

#[test]
fn disjoint_offset_views_preserve_output_guards() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let (b, m, n, k) = (2, 5, 7, 56);
    let right_start = 1 + b * m * k;
    let dst_start = right_start + b * n * k + 2;
    let end = dst_start + b * m * n;
    let mut root = alloc(&device, &[end + 8]);
    root.as_mut_slice::<f32>().unwrap().fill(-987_654.);
    let mut left = view(&root, 4, &[b, m, k]);
    let mut right = view(&root, (4 * right_start) as u64, &[b, n, k]);
    let dst = view(&root, (4 * dst_start) as u64, &[b, m, n]);
    fill(&mut left, 7919);
    fill(&mut right, 9199);
    let buffers = [left, right, dst];
    let prefix = root.as_slice::<f32>().unwrap()[..dst_start].to_vec();
    for reduction in [Four, ThirtyTwo] {
        run(&device, &mut registry, &buffers, reduction);
        let all = root.as_slice::<f32>().unwrap();
        assert_eq!(&all[..dst_start], prefix);
        assert_eq!(&all[end..], &[-987_654.; 8]);
        check(&buffers, reduction);
    }
}

#[test]
fn rejects_invalid_layouts_and_overlaps_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    enc.start_capture();
    let f = |shape: &[usize]| alloc(&device, shape);
    let mut reject = |a: &MlxBuffer, b: &MlxBuffer, out: &MlxBuffer, mode| {
        assert!(
            ordered_mm(&mut enc, &mut registry, &device, a, b, out, mode).is_err(),
            "accepted {mode:?}: {a:?}, {b:?}, {out:?}"
        );
    };
    reject(&f(&[2, 6]), &f(&[3, 6]), &f(&[2, 3]), Four);
    reject(&f(&[2, 12]), &f(&[3, 12]), &f(&[2, 3]), ThirtyTwo);
    for mode in [Four, ThirtyTwo] {
        let (a, b, out) = (f(&[2, 8]), f(&[3, 8]), f(&[2, 3]));
        reject(&f(&[16]), &b, &out, mode);
        reject(&a, &f(&[1, 3, 8]), &out, mode);
        reject(&a, &b, &f(&[1, 2, 3]), mode);
        reject(&a, &b, &f(&[3, 2]), mode);
        reject(&a, &f(&[3, 16]), &out, mode);
        reject(&f(&[0, 8]), &b, &f(&[0, 3]), mode);
        reject(&a, &f(&[0, 8]), &f(&[2, 0]), mode);
        reject(&f(&[2, 0]), &f(&[3, 0]), &out, mode);
        for (ba, bb, bo) in [(0, 0, 0), (1, 2, 2), (2, 1, 2), (2, 2, 1)] {
            reject(&f(&[ba, 2, 8]), &f(&[bb, 3, 8]), &f(&[bo, 2, 3]), mode);
        }
        let tiny = |shape| device.alloc_buffer(4, DType::F32, shape).unwrap();
        reject(
            &tiny(vec![usize::MAX, 8]),
            &b,
            &tiny(vec![usize::MAX, 3]),
            mode,
        );

        let shape = [8, 8];
        let (x, y, z) = (f(&shape), f(&shape), f(&shape));
        let root = f(&[127]);
        for bad in [
            device
                .alloc_buffer(256, DType::BF16, shape.to_vec())
                .unwrap(),
            device
                .alloc_buffer(256, DType::U32, shape.to_vec())
                .unwrap(),
            device
                .alloc_buffer(252, DType::F32, shape.to_vec())
                .unwrap(),
            view(&root, 2, &shape),
        ] {
            reject(&bad, &y, &z, mode);
            reject(&x, &bad, &z, mode);
            reject(&x, &y, &bad, mode);
        }
        reject(&x, &y, &x, mode);
        reject(&x, &y, &y, mode);
        // A single overlapping F32, in either direction, is still a race.
        let first = view(&root, 0, &shape);
        let last = view(&root, 63 * 4, &shape);
        reject(&first, &y, &last, mode);
        reject(&x, &last, &first, mode);
    }
    assert!(enc.take_capture().unwrap().is_empty());
}

#[test]
#[ignore = "warm primitive measurements; run alone with --ignored --nocapture --test-threads=1"]
fn representative_cost() {
    use mlx_native::{commit_count, dispatch_count, sync_count};
    use std::time::Instant;

    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for (batch, m, n, k) in [(None, 1, 2048, 2048), (Some(16), 8, 512, 128)] {
        let buffers = matrices(&device, batch, m, n, k);
        let [left, right, dst] = &buffers;
        for reduction in [Four, ThirtyTwo] {
            run(&device, &mut registry, &buffers, reduction);
            witness(&registry, reduction);
            let mut wall = [0u64; 9];
            let mut gpu = [0u64; 9];
            let before = (dispatch_count(), commit_count(), sync_count());
            for i in 0..wall.len() {
                let start = Instant::now();
                let mut enc = device.command_encoder().unwrap();
                ordered_mm(
                    &mut enc,
                    &mut registry,
                    &device,
                    left,
                    right,
                    dst,
                    reduction,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
                wall[i] = start.elapsed().as_nanos() as u64;
                gpu[i] = enc.completed_gpu_interval_ns();
            }
            let counts = (
                dispatch_count() - before.0,
                commit_count() - before.1,
                sync_count() - before.2,
            );
            check(&buffers, reduction);
            wall.sort_unstable();
            gpu.sort_unstable();
            println!(
                "{} {reduction:?} dst={:?} k={k} samples=9 dispatch_commit_wait={counts:?} \
                 wall_ns_median={} wall_ns_iqr={} gpu_ns_median={} gpu_ns_iqr={}",
                device.name(),
                dst.shape(),
                wall[4],
                wall[6] - wall[2],
                gpu[4],
                gpu[6] - gpu[2]
            );
        }
    }
}
