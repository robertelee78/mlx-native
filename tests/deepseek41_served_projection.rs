//! Fused target decode's output-A boundary, including the R=3/4 transition.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_served_projection::*;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

const D: usize = 512;
const INPUT: usize = 64 * D;

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let base = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    base.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

fn check(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    rows: usize,
    groups: usize,
    rank: usize,
) {
    let k = INPUT / groups;
    let width = groups * rank;
    let mut x = buffer(device, DType::F32, &[rows, INPUT]);
    let mut w = buffer(device, DType::BF16, &[width, k]);
    let mut out = buffer(device, DType::F32, &[rows, width]);
    out.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    let values = x.as_mut_slice::<f32>().unwrap();
    for (r, row) in values.chunks_exact_mut(INPUT).enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            *v = (((i * 71 + r * 19) % 127) as f32 - 63.0) / 16.0;
        }
        for head in row.chunks_exact_mut(D).take(4) {
            head[..17].fill(1.0);
        }
        // An F32 residual visible in vector decode but lost in a BF16 operand.
        row[32] = 1.0 + 1.0 / 1024.0;
    }
    let weights = w.as_mut_slice::<bf16>().unwrap();
    weights.fill(bf16::ZERO);
    let mut expected = vec![0.0; rows * width];
    for (col, weight) in weights.chunks_exact_mut(k).enumerate().skip(7) {
        let offset = col / rank * k;
        // A dense dot at the last column of each group and one impulse per
        // head elsewhere. All terms are small dyadic values, so the scalar
        // reference is exact regardless of how the hardware groups lanes.
        let mut term = |i: usize| {
            let scalar = (((col * 29 + i * 13) % 31) as f32 - 15.0) / 8.0;
            weight[i] = bf16::from_f32(scalar);
            for r in 0..rows {
                let mut v = values[r * INPUT + offset + i];
                if rows >= 4 {
                    v = bf16::from_f32(v).to_f32();
                }
                expected[r * width + col] += v * scalar;
            }
        };
        if col % rank == rank - 1 {
            for i in 0..k {
                term(i);
            }
        } else {
            for h in 0..k / D {
                term(h * D + (col * 53 + h * 17) % D);
            }
        }
    }
    let big = 67_108_864.0;
    let mut put = |column: usize, i: usize, value: f32| {
        weights[column * k + i] = bf16::from_f32(value);
    };
    // Ordered head sum: ((big + 1) - big) + 1, not pairs or a tree.
    for (h, v) in [big, 1.0, -big, 1.0].into_iter().enumerate() {
        put(0, h * D, v);
    }
    // Complete head 1 before combining: a flat K sum would retain the unit.
    put(1, 0, big);
    put(1, D, -big);
    put(1, D + 16, 1.0);
    put(2, 32, 1.0);
    put(2, 0, -1.0);
    // No BF16 rounding of individual partials.
    put(3, 0, 1.0);
    put(3, 4, 1.0 / 1024.0);
    put(3, D, -1.0);
    // Both BF16 midpoint directions at output.
    for col in [4, 5] {
        put(col, 0, 1.0);
        put(col, D, if col == 4 { 1.0 } else { 3.0 } / 256.0);
    }
    // Vector lane 0 cancels first; native tensor K interleaving instead
    // adds channels 0 and 16 before channel 4 and loses the unit.
    put(6, 0, big);
    put(6, 4, -big);
    put(6, 16, 1.0);
    for row in expected.chunks_exact_mut(width) {
        row[..7].copy_from_slice(&[
            1.0,
            0.0,
            if rows <= 3 { 1.0 / 1024.0 } else { 0.0 },
            1.0 / 1024.0,
            1.0,
            1.0 + 2.0 / 128.0,
            if rows <= 3 { 1.0 } else { 0.0 },
        ]);
    }
    let weight = if rows % 2 == 0 {
        w.with_shape(vec![groups, rank, k]).unwrap()
    } else {
        w
    };
    let mut enc = device.command_encoder().unwrap();
    dispatch_deepseek41_served_projection(&mut enc, registry, device, &x, &weight, &out).unwrap();
    enc.commit_and_wait().unwrap();
    let result = out.as_logical_slice::<f32>().unwrap();
    for (i, v) in expected.into_iter().enumerate() {
        assert_eq!(
            result[i],
            bf16::from_f32(v).to_f32(),
            "R={rows} groups={groups} rank={rank} row={} column={}",
            i / width,
            i % width
        );
    }
}

#[test]
fn ordered_grouped_output_at_decode_and_verify_widths() {
    let device = MlxDevice::new().unwrap();
    for explicit in [false, true] {
        let mut registry = KernelRegistry::new();
        if explicit {
            register(&mut registry);
        }
        for (rows, groups, rank) in [
            (1, 8, 64),
            (2, 4, 128),
            (3, 8, 1024),
            (4, 8, 1024),
            (5, 4, 128),
            (6, 16, 128),
        ] {
            if rows <= 3 || device.name().starts_with("Apple M5") {
                check(&device, &mut registry, rows, groups, rank);
            }
        }
    }
}

#[test]
fn invalid_views_and_geometries_fail_before_pipeline_lookup() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut enc = device.command_encoder().unwrap();
    let x = buffer(&device, DType::F32, &[3, INPUT]);
    let w = buffer(&device, DType::BF16, &[512, 4096]);
    let out = buffer(&device, DType::F32, &[3, 512]);
    let mut reject = |a: &MlxBuffer, b: &MlxBuffer, dst: &MlxBuffer| {
        assert!(
            dispatch_deepseek41_served_projection(&mut enc, &mut registry, &device, a, b, dst)
                .is_err()
        );
    };
    // Rank 64 is legal only on the vector path.
    reject(
        &buffer(&device, DType::F32, &[4, INPUT]),
        &w,
        &buffer(&device, DType::F32, &[4, 512]),
    );
    reject(
        &buffer(&device, DType::F32, &[7, INPUT]),
        &buffer(&device, DType::BF16, &[1024, 4096]),
        &buffer(&device, DType::F32, &[7, 1024]),
    );
    reject(&x, &w.with_shape(vec![4, 128, 4096]).unwrap(), &out);
    reject(&x, &buffer(&device, DType::BF16, &[512, 1536]), &out);
    reject(&x, &buffer(&device, DType::F16, w.shape()), &out);
    reject(&buffer(&device, DType::BF16, x.shape()), &w, &out);
    reject(&x, &w, &buffer(&device, DType::BF16, out.shape()));
    reject(&x, &w, &out.with_shape(vec![512, 3]).unwrap());
    reject(&x.with_shape(vec![3, 64, D]).unwrap(), &w, &out);
    let short = device
        .alloc_buffer(4, DType::BF16, w.shape().to_vec())
        .unwrap();
    reject(&x, &short, &out);
    let alias = x.slice_view(4, 3 * 512).with_shape(vec![3, 512]).unwrap();
    reject(&x, &w, &alias);
    let misaligned = buffer(&device, DType::BF16, &[w.element_count() + 1])
        .slice_view(1, w.element_count())
        .with_shape(w.shape().to_vec())
        .unwrap();
    reject(&x, &misaligned, &out);
    assert_eq!(registry.cached_count(), 0);
}
