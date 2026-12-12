//! Served vision: real widths, offset views, tail tiles, and BF16 boundaries.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41_vision::served;
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

fn buffer(device: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let n = shape.iter().product::<usize>();
    let base = device
        .alloc_buffer(n * dtype.size_of() + 32, dtype, vec![n])
        .unwrap();
    base.slice_view(16, n).with_shape(shape.to_vec()).unwrap()
}

fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}
#[test]
fn attention_sees_last_key_in_all_query_tiles_without_padding_or_head_leaks() {
    let d = MlxDevice::new().unwrap();
    if !d.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    let mut enc = d.command_encoder().unwrap();
    let matrix = || buffer(&d, DType::F32, &[65, 1024]);
    let (mut q, mut k, mut v, y) = (matrix(), matrix(), matrix(), matrix());
    q.as_mut_slice::<f32>().unwrap().fill(0.);
    k.as_mut_slice::<f32>().unwrap().fill(0.);
    for row in 0..65 {
        for head in 0..16 {
            let c = 64 * head + head;
            if (head + row) % 2 == 1 {
                q.as_mut_slice::<f32>().unwrap()[row * 1024 + c] = 16.;
            }
            k.as_mut_slice::<f32>().unwrap()[64 * 1024 + c] = 16.;
        }
    }
    for (i, x) in v.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *x = (i / 1024 + i % 127) as f32;
    }
    assert!(served::attention(&mut enc, &mut reg, d.metal_device(), [&q, &k, &v], &k).is_err());
    served::attention(&mut enc, &mut reg, d.metal_device(), [&q, &k, &v], &y).unwrap();
    enc.commit_and_wait().unwrap();
    for (i, &x) in y.as_logical_slice::<f32>().unwrap().iter().enumerate() {
        let row = i / 1024;
        let col = i % 1024;
        let want = if (col / 64 + row) % 2 == 1 {
            (64 + (64 * 1024 + col) % 127) as f32
        } else {
            bf((0..65).map(|r| r + (r * 1024 + col) % 127).sum::<usize>() as f32 / 65.)
        };
        assert_eq!(x, want, "row={row} col={col}");
    }
}
#[test]
fn patch_tail_and_round_before_bias() {
    let d = MlxDevice::new().unwrap();
    if !d.name().starts_with("Apple M5") {
        return;
    }
    let mut reg = KernelRegistry::new();
    let mut enc = d.command_encoder().unwrap();
    let mut x = buffer(&d, DType::F32, &[17, 588]);
    let mut w = buffer(&d, DType::F32, &[1024, 588]);
    let mut b = buffer(&d, DType::F32, &[1024]);
    let y = buffer(&d, DType::F32, &[17, 1024]);
    x.as_mut_slice::<f32>().unwrap().fill(1.);
    w.as_mut_slice::<f32>().unwrap().fill(0.);
    x.as_mut_slice::<f32>().unwrap()[17 * 588 - 1] = 4.;
    b.as_mut_slice::<f32>().unwrap().fill(-1.);
    for row in w.as_mut_slice::<f32>().unwrap().chunks_exact_mut(588) {
        row[0] = 1.;
        row[587] = 1. / 256.;
    }
    assert!(served::linear(&mut enc, &mut reg, d.metal_device(), &x, &w, Some(&x), &y).is_err());
    served::linear(&mut enc, &mut reg, d.metal_device(), &x, &w, Some(&b), &y).unwrap();
    enc.commit_and_wait().unwrap();
    for (i, &val) in y.as_logical_slice::<f32>().unwrap().iter().enumerate() {
        assert_eq!(val, if i / 1024 == 16 { 1. / 64. } else { 0. });
    }
}
#[test]
fn nonlinear_partial_tile_preserves_intermediate_rounding() {
    let d = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let mut enc = d.command_encoder().unwrap();
    let make = || buffer(&d, DType::F32, &[257]);
    let (mut x, mut up, y, z) = (make(), make(), make(), make());
    for (i, g) in x.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
        *g = (i as f32 - 128.) / 32.;
    }
    up.as_mut_slice::<f32>().unwrap().fill(1.5);
    served::swiglu(&mut enc, &mut reg, d.metal_device(), &x, &up, &y).unwrap();
    served::gelu(&mut enc, &mut reg, d.metal_device(), &x, &z).unwrap();
    enc.commit_and_wait().unwrap();
    for (i, &g) in x.as_logical_slice::<f32>().unwrap().iter().enumerate() {
        let tail = bf(1. / bf(1. + bf(g.abs().exp())));
        let p = if g < 0. { tail } else { bf(1. - tail) };
        assert_eq!(
            y.as_logical_slice::<f32>().unwrap()[i],
            bf(bf(g * p) * 1.5),
            "{g}"
        );
    }
    let gelu = z.as_logical_slice::<f32>().unwrap();
    assert_eq!(
        [gelu[0], gelu[96], gelu[128], gelu[160], gelu[256]],
        [0., -0.158203125, 0., 0.84375, 4.]
    );
}

// With fast-math contraction the two paths diverge on trained attention
// rows even though zero queries and saturated peaks still agree.
#[test]
fn tiled_softmax_matches_precise_runtime_source() {
    let d = MlxDevice::new().unwrap();
    if !d.name().starts_with("Apple M5") {
        return;
    }
    let shape = [513, 1024];
    let mut state = 0x9165ab43u32;
    let mut matrix = || {
        let mut x = buffer(&d, DType::F32, &shape);
        for v in x.as_mut_slice::<f32>().unwrap() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = bf((state as i32) as f32 / 1073741824.);
        }
        x
    };
    let (q, k, v) = (matrix(), matrix(), matrix());
    let project = |reg: &mut KernelRegistry| {
        let out = buffer(&d, DType::F32, &shape);
        let mut enc = d.command_encoder().unwrap();
        served::attention(&mut enc, reg, d.metal_device(), [&q, &k, &v], &out).unwrap();
        enc.commit_and_wait().unwrap();
        out
    };
    let got = project(&mut KernelRegistry::new());
    let mut source = KernelRegistry::new();
    // Override just this entry to force source compilation without changing
    // the process-wide metallib setting or affecting parallel tests.
    source.register_source(
        "deepseek41_vision_served_attention",
        concat!(
            include_str!("../src/shaders/deepseek41_vision_served.metal"),
            "\n"
        ),
    );
    let expected = project(&mut source);
    for (i, (&a, &b)) in got
        .as_logical_slice::<f32>()
        .unwrap()
        .iter()
        .zip(expected.as_logical_slice::<f32>().unwrap())
        .enumerate()
    {
        assert_eq!(a, b, "index {i}");
    }
}
