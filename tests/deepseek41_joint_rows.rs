//! A graph of up to twelve rows gives each row the bits it gets alone.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::deepseek41_served_linear::DeepSeek41DecodeWeights;
use mlx_native::ops::quantized_matmul_id_ggml::served_mxfp4::{
    dispatch_deepseek41_served_decode_experts, dispatch_deepseek41_served_joint_experts, SharedWeights,
};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000. - 1.
    }
}

fn empty(d: &MlxDevice, dtype: DType, shape: &[usize]) -> MlxBuffer {
    let bytes = shape.iter().product::<usize>() * dtype.size_of();
    d.alloc_buffer(bytes, dtype, shape.to_vec()).unwrap()
}

/// Rows `first..first + n` of a matrix, whole or in a buffer of their own.
fn rows(x: &MlxBuffer, first: usize, n: usize) -> MlxBuffer {
    let mut shape = x.shape().to_vec();
    let width: usize = shape[1..].iter().product();
    shape[0] = n;
    let at = first * width * x.dtype().size_of();
    x.slice_view(at as u64, n * width).with_shape(shape).unwrap()
}

fn same(name: &str, m: usize, joint: &MlxBuffer, alone: &MlxBuffer) {
    let bytes = |b: &MlxBuffer| match b.dtype() {
        DType::BF16 => b.as_slice::<u16>().unwrap().iter().map(|&v| u32::from(v)).collect::<Vec<_>>(),
        _ => b.as_slice::<u32>().unwrap().to_vec(),
    };
    let (joint, alone) = (bytes(joint), bytes(alone));
    let nonzero = alone.iter().filter(|&&v| v != 0).count();
    assert!(nonzero > alone.len() / 2, "{name}: the reference is mostly zero");
    assert!(joint == alone, "{name}: {m} joint rows differ from single rows");
}

#[test]
fn joint_rows_match_single_rows() {
    let d = MlxDevice::new().unwrap();
    if !d.name().starts_with("Apple M5") || !(d.name().ends_with("Ultra") || d.name().ends_with("Max")) {
        return;
    }
    let mut reg = KernelRegistry::new();
    let mut random = Random(88172645463325252);
    let mut weight = |reg: &mut KernelRegistry, n: usize, k: usize, grouped: bool| {
        if grouped {
            let mut b = empty(&d, DType::BF16, &[n, k]);
            for v in b.as_mut_slice::<bf16>().unwrap() {
                *v = bf16::from_f32(((random.next() % 15) as f32 - 7.) / 512.);
            }
            return DeepSeek41DecodeWeights::try_pack_grouped(reg, &d, &b).unwrap().unwrap();
        }
        let mut b = empty(&d, DType::F32, &[n, k]);
        for v in b.as_mut_slice::<f32>().unwrap() {
            *v = ((random.next() % 15) as f32 - 7.) / 512.;
        }
        DeepSeek41DecodeWeights::try_pack(reg, &d, &b).unwrap().unwrap().1
    };
    let linears = [
        ("input", weight(&mut reg, 1280, 5120, false), 5120, 1280, DType::F32, DType::F32),
        ("window", weight(&mut reg, 512, 5120, false), 5120, 512, DType::F32, DType::F32),
        ("query", weight(&mut reg, 32768, 1280, false), 1280, 32768, DType::F32, DType::F32),
        ("engram", weight(&mut reg, 25600, 6144, false), 6144, 25600, DType::F32, DType::F32),
        ("output a", weight(&mut reg, 8192, 4096, true), 32768, 8192, DType::F32, DType::BF16),
        ("output b", weight(&mut reg, 5120, 8192, false), 8192, 5120, DType::BF16, DType::F32),
    ];
    let shape = DeepSeek41Shape::Main;
    let (e, h, n) = (shape.experts(), shape.hidden_dim(), shape.intermediate_dim());
    let shared = [(n, h), (n, h), (h, n)].map(|(a, b)| weight(&mut reg, a, b, false));
    let mut random = Random(362436069);
    let banks: [MlxBuffer; 3] = std::array::from_fn(|_| {
        let mut b = empty(&d, DType::U8, &[e * n * h / 32 * 17]);
        for (i, block) in b.as_mut_slice::<u8>().unwrap().chunks_mut(17).enumerate() {
            let r = random.next().to_le_bytes();
            block.iter_mut().enumerate().for_each(|(i, v)| *v = r[i % 8] ^ (i as u8).wrapping_mul(37));
            block[0] = 119 + (i % 5) as u8;
        }
        b
    });
    for m in 7..=12 {
        for (name, w, k, columns, from, to) in &linears {
            let mut x = empty(&d, *from, &[m, *k]);
            if *from == DType::BF16 {
                x.as_mut_slice::<bf16>().unwrap().iter_mut().for_each(|v| *v = bf16::from_f32(random.unit()));
            } else {
                x.as_mut_slice::<f32>().unwrap().iter_mut().for_each(|v| *v = bf16::from_f32(random.unit()).to_f32());
            }
            // Rows of tiny values: products may be lost, but the same ones.
            for r in (1..m).step_by(3) {
                let tiny = |i: usize| f32::from_bits(0x0081_0000 + ((i % 9) << 23) as u32);
                match from {
                    DType::BF16 => x.as_mut_slice::<bf16>().unwrap()[r * k..][..*k].iter_mut().enumerate().for_each(|(i, v)| *v = bf16::from_f32(tiny(i))),
                    _ => x.as_mut_slice::<f32>().unwrap()[r * k..][..*k].iter_mut().enumerate().for_each(|(i, v)| *v = tiny(i)),
                }
            }
            let (joint, alone) = (empty(&d, *to, &[m, *columns]), empty(&d, *to, &[m, *columns]));
            let mut enc = d.command_encoder().unwrap();
            w.dispatch(&mut enc, &mut reg, &d, &x, &joint).unwrap();
            for r in (0..m).step_by(2) {
                // Two rows are the fewest that write and read BF16.
                let first = r.min(m - 2);
                w.dispatch(&mut enc, &mut reg, &d, &rows(&x, first, 2), &rows(&alone, first, 2)).unwrap();
            }
            enc.commit_and_wait().unwrap();
            same(name, m, &joint, &alone);
            // One row reads and writes F32. Rounded, it has the same bits.
            for r in 0..m {
                let (mut one, y) = (empty(&d, DType::F32, &[1, *k]), empty(&d, DType::F32, &[1, *columns]));
                let wide = one.as_mut_slice::<f32>().unwrap();
                match from {
                    DType::BF16 => wide.iter_mut().zip(&x.as_slice::<bf16>().unwrap()[r * k..]).for_each(|(v, x)| *v = x.to_f32()),
                    _ => wide.copy_from_slice(&x.as_slice::<f32>().unwrap()[r * k..][..*k]),
                }
                let mut enc = d.command_encoder().unwrap();
                w.dispatch(&mut enc, &mut reg, &d, &one, &y).unwrap();
                enc.commit_and_wait().unwrap();
                let y = y.as_slice::<f32>().unwrap();
                let equal = match to {
                    DType::BF16 => joint.as_slice::<bf16>().unwrap()[r * columns..].iter().zip(y).all(|(a, b)| a.to_bits() == bf16::from_f32(*b).to_bits()),
                    _ => joint.as_slice::<f32>().unwrap()[r * columns..].iter().zip(y).all(|(a, b)| bf16::from_f32(*a).to_bits() == bf16::from_f32(*b).to_bits()),
                };
                assert!(equal, "{name}: row {r} of {m} against one row");
            }
        }
        let mut x = empty(&d, DType::BF16, &[m, h]);
        x.as_mut_slice::<bf16>().unwrap().iter_mut().for_each(|v| *v = bf16::from_f32(random.unit()));
        let mut ids = empty(&d, DType::U32, &[m, 6]);
        // Neighbours share about half of their experts.
        for (i, id) in ids.as_mut_slice::<u32>().unwrap().iter_mut().enumerate() {
            let (r, k) = (i / 6, i % 6);
            // All rows share one, others two in three, and one row repeats two.
            *id = match (r, k) {
                (_, 0) => 7,
                (1, 5) => 100,
                (_, 2) => 100,
                _ => (k * 50 + if (r + k) % 2 == 0 { 0 } else { r }) as u32,
            };
        }
        let mut scores = empty(&d, DType::F32, &[m * 6]);
        scores.as_mut_slice::<f32>().unwrap().iter_mut().for_each(|v| *v = random.unit().abs());
        let mut invalid = empty(&d, DType::U32, &[1]);
        invalid.as_mut_slice::<u32>().unwrap()[0] = 0;
        let (joint, alone) = (empty(&d, DType::F32, &[m, h]), empty(&d, DType::F32, &[m, h]));
        let mut run = |x: &MlxBuffer, ids: &MlxBuffer, scores: &MlxBuffer, out: &MlxBuffer| {
            let act = empty(&d, DType::BF16, &[x.shape()[0], 7, n]);
            let mut enc = d.command_encoder().unwrap();
            let codes = shared.each_ref();
            if x.shape()[0] > 6 {
                let sums = empty(&d, DType::F32, &[m, 7, h]);
                dispatch_deepseek41_served_joint_experts(
                    &mut enc, &mut reg, &d, x, ids, scores, banks.each_ref(), codes, &act, &sums, out, &invalid,
                )
                .unwrap();
            } else {
                dispatch_deepseek41_served_decode_experts(
                    &mut enc, &mut reg, &d, x, ids, scores, banks.each_ref(), SharedWeights::Packed(codes), &act,
                    out, &invalid, shape,
                )
                .unwrap();
            }
            enc.commit_and_wait().unwrap();
        };
        run(&x, &ids, &scores, &joint);
        for r in 0..m {
            run(&rows(&x, r, 1), &rows(&ids, r, 1), &scores.slice_view(r as u64 * 24, 6).with_shape(vec![6]).unwrap(), &rows(&alone, r, 1));
        }
        assert_eq!(invalid.as_slice::<u32>().unwrap()[0], 0);
        same("experts", m, &joint, &alone);
    }
}
