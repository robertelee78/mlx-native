//! Four-stream V4.1 diagnostics: exact split coefficients and BF16 boundaries.
#![cfg(target_vendor = "apple")]

use half::bf16;
use mlx_native::ops::deepseek41_hc::*;
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice};

fn buffer(device: &MlxDevice, shape: &[usize]) -> MlxBuffer {
    let count = shape.iter().product::<usize>();
    let root = device
        .alloc_buffer(count * 4 + 32, DType::F32, vec![count])
        .unwrap();
    let mut buf = root
        .slice_view(4, count)
        .with_shape(shape.to_vec())
        .unwrap();
    buf.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
    buf
}

fn input(device: &MlxDevice, shape: &[usize], data: &[f32]) -> MlxBuffer {
    let mut buf = buffer(device, shape);
    buf.as_mut_slice::<f32>().unwrap().copy_from_slice(data);
    buf
}

fn exact(buf: &MlxBuffer, bits: &[u32]) {
    assert_eq!(buf.as_slice::<u32>().unwrap(), bits);
}

fn round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

// Torch 2.15.0 CPU (arm64), hc_split_sinkhorn with each generated row as
// [1, 1, 24]. Post lane 0 distinguishes scalar expf from correctly rounded
// exp; the second combination matrix distinguishes the vector exponential.
const PRE: [u32; 8] = [
    0x3e773c3b, 0x3f151c51, 0x3ee06793, 0x3ec29d27, 0x3e9db4cc, 0x3f293f50, 0x3f059570, 0x3eec5d90,
];
const POST: [u32; 8] = [
    0x3f3eb900, 0x3f31ad47, 0x3f0b0bb6, 0x3f95d54e, 0x3f3eb900, 0x3fbf1dd7, 0x3fac834d, 0x3eaac462,
];
const COMB: [u32; 32] = [
    0x3da5bcc6, 0x3f4dbf24, 0x3badfc04, 0x3de169ea, 0x3f22b993, 0x3db6ede3, 0x3e59c182, 0x3d7f83ef,
    0x3e7687f8, 0x3d9c76d0, 0x3ed24d4c, 0x3e8b50e0, 0x3d2ecc56, 0x3cfa8682, 0x3ebe19e4, 0x3f0e3203,
    0x3ecca3b1, 0x3dcc4c3f, 0x3ebe21ea, 0x3e044e68, 0x3dcc4d46, 0x3d664c0e, 0x3ef2011d, 0x3ebe21ee,
    0x3ebe2224, 0x3ef20009, 0x3d664d57, 0x3dcc501f, 0x3e044d73, 0x3ebe2345, 0x3dcc4cad, 0x3ecca2b4,
];

fn check_split_and_mix(device: &MlxDevice, registry: &mut KernelRegistry, width: usize) {
    let mixes = std::array::from_fn::<_, 48, _>(|i| {
        let j = i % 24;
        if j == 4 {
            0.0
        } else {
            (((j * j * 37 + i / 24 * 73) % 137) as f32 - 65.0) / 37.0
        }
    });
    let mut bias = std::array::from_fn::<_, 24, _>(|i| ((i * 17 % 23) as f32 - 11.0) / 13.0);
    bias[4] = -0.521484375;
    let mixes = input(device, &[2, 24], &mixes);
    let scale = input(device, &[3], &[0.17, -0.99, 1.37]);
    let base = input(device, &[24], &bias);
    let pre = buffer(device, &[2, 4]);
    let post = buffer(device, &[2, 4]);
    let comb = buffer(device, &[2, 4, 4]);
    let mut stream = buffer(device, &[2, 4, width]);
    for (i, x) in stream.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *x = round(((i * 79 % 509) as f32 - 254.0) / 113.0);
    }
    let collapsed = buffer(device, &[2, width]);
    let expanded = buffer(device, &[2, 4, width]);
    let mut encoder = device.command_encoder().unwrap();
    dispatch_hc_split_sinkhorn(
        &mut encoder,
        registry,
        device,
        &mixes,
        &scale,
        &base,
        &pre,
        &post,
        &comb,
        2,
    )
    .unwrap();
    dispatch_hc_pre(
        &mut encoder,
        registry,
        device,
        &stream,
        &pre,
        &collapsed,
        2,
        width as u32,
    )
    .unwrap();
    dispatch_hc_post(
        &mut encoder,
        registry,
        device,
        &collapsed,
        &stream,
        &post,
        &comb,
        &expanded,
        2,
        width as u32,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    exact(&pre, &PRE);
    exact(&post, &POST);
    exact(&comb, &COMB);

    let x = stream.as_slice::<f32>().unwrap();
    let before = collapsed.as_slice::<f32>().unwrap();
    let after = expanded.as_slice::<f32>().unwrap();
    for token in 0..2 {
        for d in 0..width {
            let idx = |lane| (token * 4 + lane) * width + d;
            let mix = |weights: [f32; 4]| {
                let [a, b, c, e] = std::array::from_fn(|s| x[idx(s)] * weights[s]);
                ((a + b) + c) + e
            };
            let y = round(mix(std::array::from_fn(|s| {
                f32::from_bits(PRE[token * 4 + s])
            })));
            assert_eq!(
                before[token * width + d].to_bits(),
                y.to_bits(),
                "pre {token}/{d}"
            );
            for dst in 0..4 {
                let residual = mix(std::array::from_fn(|s| {
                    f32::from_bits(COMB[token * 16 + s * 4 + dst])
                }));
                let update = f32::from_bits(POST[token * 4 + dst]) * y;
                assert_eq!(
                    after[idx(dst)].to_bits(),
                    round(update + residual).to_bits(),
                    "post {token}/{dst}/{d}"
                );
            }
        }
    }
}

fn check_cancellation(device: &MlxDevice, registry: &mut KernelRegistry) {
    // Row 0: ((H + 1) - H) + 1 == 1. A pairwise sum yields 0 or 2;
    // inserting the post update before that reduction loses it entirely.
    // Row 1: rounded (2/3) * 1.5 == 1, but fusing the subtraction leaves
    // 2^-25, still nonzero in BF16. Exercise both residual and update FMAs.
    let h = 67108864.0;
    let c = 2.0 / 3.0;
    let stream = input(device, &[2, 4, 1], &[h, 1., -h, 1., -1., 1.5, 0., 0.]);
    let pre = input(device, &[2, 4], &[1., 1., 1., 1., 1., c, 0., 0.]);
    let post = input(device, &[2, 4], &[1., 0., 2., 3., 0., c, 1., 0.]);
    let comb = input(
        device,
        &[2, 4, 4],
        &[
            1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0., c, 0.,
            c, 1., 0., 0., 0., 0., 0., 0., 0., 0.,
        ],
    );
    let x = input(device, &[2, 1], &[1., 1.5]);
    let collapsed = buffer(device, &[2, 1]);
    let expanded = buffer(device, &[2, 4, 1]);
    let mut encoder = device.command_encoder().unwrap();
    dispatch_hc_pre(
        &mut encoder,
        registry,
        device,
        &stream,
        &pre,
        &collapsed,
        2,
        1,
    )
    .unwrap();
    dispatch_hc_post(
        &mut encoder,
        registry,
        device,
        &x,
        &stream,
        &post,
        &comb,
        &expanded,
        2,
        1,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    exact(&collapsed, &[1., 0.].map(f32::to_bits));
    exact(
        &expanded,
        &[2., 1., 3., 4., 0., 0., 1.5, 1.5].map(f32::to_bits),
    );
}

fn check_overflow(device: &MlxDevice, registry: &mut KernelRegistry) {
    // All inputs are finite. One overflowing affine entry invalidates only its token.
    let mut values = [0.0; 48];
    values[24 + 8] = f32::MAX;
    let mixes = input(device, &[2, 24], &values);
    let scale = input(device, &[3], &[1., 1., 2.]);
    let base = input(device, &[24], &[0.; 24]);
    let pre = input(device, &[2, 4], &[0.; 8]);
    let post = input(device, &[2, 4], &[0.; 8]);
    let comb = input(device, &[2, 4, 4], &[0.; 32]);
    let max = bf16::MAX.to_f32();
    let stream = input(device, &[1, 4, 1], &[max, max, 0., 0.]);
    let weights = input(device, &[1, 4], &[0.75; 4]);
    let residual_weights = input(device, &[1, 4, 4], &[0.75; 16]);
    let x = input(device, &[1, 1], &[0.]);
    let collapsed = buffer(device, &[1, 1]);
    let expanded = buffer(device, &[1, 4, 1]);
    let mut encoder = device.command_encoder().unwrap();
    dispatch_hc_split_sinkhorn(
        &mut encoder,
        registry,
        device,
        &mixes,
        &scale,
        &base,
        &pre,
        &post,
        &comb,
        2,
    )
    .unwrap();
    dispatch_hc_pre(
        &mut encoder,
        registry,
        device,
        &stream,
        &weights,
        &collapsed,
        1,
        1,
    )
    .unwrap();
    dispatch_hc_post(
        &mut encoder,
        registry,
        device,
        &x,
        &stream,
        &weights,
        &residual_weights,
        &expanded,
        1,
        1,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    for buf in [&pre, &post, &comb] {
        let data = buf.as_slice::<f32>().unwrap();
        let (valid, invalid) = data.split_at(data.len() / 2);
        assert!(valid.iter().all(|v| v.is_finite() && *v > 0.));
        assert!(invalid.iter().all(|v| v.is_nan()));
    }
    exact(&collapsed, &[f32::INFINITY.to_bits()]);
    exact(&expanded, &[f32::INFINITY.to_bits(); 4]);
}

fn check_draft_block(device: &MlxDevice, registry: &mut KernelRegistry) {
    // Trained pre-gate input where the CPU vector and scalar sigmoid
    // differ by one ULP. Exercise both gates and the exact tail boundary.
    let base = input(device, &[24], &[f32::from_bits(0xc091ed75); 24]);
    let scale = input(device, &[3], &[1.; 3]);
    for (rows, draft) in [(5, true), (5, false), (2, true), (4, true)] {
        let mixes = input(device, &[rows, 24], &vec![0.; rows * 24]);
        let pre = buffer(device, &[rows, 4]);
        let post = buffer(device, &[rows, 4]);
        let comb = buffer(device, &[rows, 4, 4]);
        let mut encoder = device.command_encoder().unwrap();
        let split = if draft {
            dispatch_hc_dspark_split_sinkhorn
        } else {
            dispatch_hc_split_sinkhorn
        };
        let result = split(
            &mut encoder,
            registry,
            device,
            &mixes,
            &scale,
            &base,
            &pre,
            &post,
            &comb,
            rows as u32,
        );
        if rows == 4 {
            assert!(result.is_err());
            continue;
        }
        result.unwrap();
        encoder.commit_and_wait().unwrap();
        for i in 0..rows * 4 {
            let vector = u32::from(draft && rows == 5 && i < 16);
            assert_eq!(pre.as_slice::<u32>().unwrap()[i], 0x3c299cc1 + vector);
            assert_eq!(post.as_slice::<u32>().unwrap()[i], 0x3ca9988f + vector);
        }
    }
}

#[test]
fn same_input_split_and_ordered_cancellation_on_both_origins() {
    let device = MlxDevice::new().unwrap();
    for explicit in [false, true] {
        let mut registry = KernelRegistry::new();
        if explicit {
            register(&mut registry);
        }
        check_cancellation(&device, &mut registry);
        check_overflow(&device, &mut registry);
        check_draft_block(&device, &mut registry);
        for width in [131, 1024, 5120] {
            check_split_and_mix(&device, &mut registry, width);
        }
        let runtime = explicit
            || matches!(
                std::env::var("MLX_PRECOMPILED_METALLIB").as_deref(),
                Ok("0" | "false" | "off")
            );
        for name in DEEPSEEK41_HC_KERNELS
            .into_iter()
            .chain(["deepseek41_hc_dspark_split_sinkhorn_f32"])
        {
            let id = registry.pipeline_identity(name).unwrap();
            assert!(id.precise_fp32_math);
            assert_eq!(
                id.origin,
                if runtime {
                    KernelPipelineOrigin::RuntimeSource
                } else {
                    KernelPipelineOrigin::PrecompiledMetallib
                }
            );
        }
    }
}

#[test]
fn rejects_overlaps_and_invalid_views_before_encoding() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let mixes = buffer(&device, &[2, 24]);
    let scale = buffer(&device, &[3]);
    let base = buffer(&device, &[24]);
    let pre = buffer(&device, &[2, 4]);
    let comb = buffer(&device, &[2, 4, 4]);
    let x = buffer(&device, &[2, 5]);
    let residual = buffer(&device, &[2, 4, 5]);
    let alias = mixes.slice_view(4, 8).with_shape(vec![2, 4]).unwrap();
    for post in [&pre, &alias] {
        assert!(dispatch_hc_split_sinkhorn(
            &mut encoder,
            &mut registry,
            &device,
            &mixes,
            &scale,
            &base,
            &pre,
            post,
            &comb,
            2
        )
        .is_err());
    }
    let wrong = pre
        .view_dtype(DType::U32)
        .unwrap()
        .with_shape(vec![2, 4])
        .unwrap();
    let short = device.alloc_buffer(4, DType::F32, vec![2, 4]).unwrap();
    let unaligned = mixes.slice_view(1, 8).with_shape(vec![2, 4]).unwrap();
    for weights in [&wrong, &short, &unaligned, &base] {
        assert!(dispatch_hc_pre(
            &mut encoder,
            &mut registry,
            &device,
            &residual,
            weights,
            &x,
            2,
            5
        )
        .is_err());
    }
    assert!(dispatch_hc_post(
        &mut encoder,
        &mut registry,
        &device,
        &x,
        &residual,
        &pre,
        &comb,
        &residual,
        2,
        5
    )
    .is_err());
    assert_eq!(registry.cached_count(), 0);
}
