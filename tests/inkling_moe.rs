//! Developer replay of the two independent, real-width activation control sites.
//! This tests the experimental arithmetic, not training or full-model equivalence.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::ops::{inkling_activation as aq, inkling_expert as expert};
use mlx_native::{DType, KernelRegistry, MlxBuffer, MlxDevice};
use std::io::Read;
use std::process::Command;

const K: usize = 2304;
const H: usize = 1152;
const S: usize = 8;

fn buf(d: &MlxDevice, t: DType, shape: &[usize]) -> MlxBuffer {
    d.alloc_buffer(
        shape.iter().product::<usize>() * t.size_of(),
        t,
        shape.to_vec(),
    )
    .unwrap()
}

fn floats(input: &mut &[u8], n: usize) -> Vec<f32> {
    let mut f = vec![0.; n];
    input.read_exact(bytemuck::cast_slice_mut(&mut f)).unwrap();
    f
}

fn bf(d: &MlxDevice, shape: &[usize], values: &[f32]) -> MlxBuffer {
    let mut x = buf(d, DType::BF16, shape);
    assert_eq!(x.element_count(), values.len());
    for (slot, &value) in x.as_mut_slice::<bf16>().unwrap().iter_mut().zip(values) {
        *slot = bf16::from_f32(value);
        assert_eq!(slot.to_f32().to_bits(), value.to_bits());
    }
    x
}

fn compare(site: &str, x: &MlxBuffer, expected: &[f32]) {
    let mut error = 0.;
    let mut norm = 0.;
    let mut delta = 0f64;
    let mut peak = 0f64;
    let mut first = None;
    assert_eq!(x.element_count(), expected.len());
    let bf = (x.dtype() == DType::BF16).then(|| x.as_slice::<bf16>().unwrap());
    let fp = (x.dtype() == DType::F32).then(|| x.as_slice::<f32>().unwrap());
    for (i, &y) in expected.iter().enumerate() {
        let got = bf.map_or_else(|| fp.unwrap()[i], |data| data[i].to_f32());
        if first.is_none() && got.to_bits() != y.to_bits() {
            first = Some((i, got, y));
        }
        assert!(got.is_finite() && y.is_finite(), "{site} nonfinite at {i}");
        let diff = (got as f64 - y as f64).abs();
        error += diff * diff;
        norm += (y as f64).powi(2);
        delta = delta.max(diff);
        peak = peak.max(y.abs() as f64);
    }
    eprintln!(
        "{site} bitwise_first={first:?} L2={}/{} peak={delta}/{peak}",
        error.sqrt(),
        norm.sqrt()
    );
    assert!(
        error.sqrt() <= 0.006 * norm.sqrt() && delta <= 0.003 * peak,
        "{site}"
    );
}

struct Planes {
    codes: MlxBuffer,
    scales: MlxBuffer,
    outer: Option<MlxBuffer>,
}

impl Planes {
    fn new(d: &MlxDevice, nv: bool, rows: usize, width: usize) -> Self {
        Self {
            codes: buf(d, DType::U8, &[rows, if nv { width / 2 } else { width }]),
            scales: buf(d, DType::U8, &[rows, width / if nv { 16 } else { 32 }]),
            outer: nv.then(|| buf(d, DType::F32, &[rows])),
        }
    }
    fn output(&self) -> aq::Planes<'_> {
        aq::Planes {
            codes: &self.codes,
            scales: &self.scales,
            outer: self.outer.as_ref(),
        }
    }
    fn input(&self) -> expert::Activation<'_> {
        expert::Activation {
            codes: &self.codes,
            scales: &self.scales,
            outer: self.outer.as_ref(),
        }
    }
    fn check(&self, tape: &mut &[u8]) {
        for (name, x) in [("codes", &self.codes), ("scales", &self.scales)] {
            let (expected, rest) = tape.split_at(x.element_count());
            *tape = rest;
            for (i, (&a, &b)) in x.as_slice::<u8>().unwrap().iter().zip(expected).enumerate() {
                assert_eq!(a, b, "{name} byte {i}");
            }
        }
        if let Some(x) = &self.outer {
            for (&a, b) in x
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(floats(tape, x.element_count()))
            {
                assert_eq!(a.to_bits(), b.to_bits(), "outer");
            }
        }
    }
}

fn replay(d: &MlxDevice, r: &mut KernelRegistry, physical: u32) {
    let raw = Command::new(std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into()))
        .arg("-B")
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/inkling_moe/replay.py"
        ))
        .arg(std::env::var_os("ADR070_SCRIPTS").expect("B2 scripts directory"))
        .arg(std::env::var_os("ADR070_TAPE").expect("B2 control.npz"))
        .arg(physical.to_string())
        .env("OMP_NUM_THREADS", "1")
        .env("VECLIB_MAXIMUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        raw.status.success(),
        "{}",
        String::from_utf8_lossy(&raw.stderr)
    );
    let mut tape = raw.stdout.as_slice();
    let nv = physical == 11;
    let x = bf(d, &[1, K], &floats(&mut tape, K));
    let router = bf(d, &[128, K], &floats(&mut tape, 128 * K));
    let mut bias = buf(d, DType::F32, &[128]);
    tape.read_exact(bytemuck::cast_slice_mut(
        bias.as_mut_slice::<f32>().unwrap(),
    ))
    .unwrap();
    let ref_logits = floats(&mut tape, 128);
    let mut physical_ids = [0u32; S];
    tape.read_exact(bytemuck::cast_slice_mut(&mut physical_ids))
        .unwrap();
    let ref_weights = floats(&mut tape, S);
    let ref_w13 = floats(&mut tape, S * K);
    let ref_mid = floats(&mut tape, S * H);
    let ref_down = floats(&mut tape, S * K);
    let ref_accum = floats(&mut tape, K);
    let row_bytes = |width| if nv { width / 64 * 36 } else { width / 32 * 33 };
    let (mut planes, mut banks) = tape.split_at(tape.len() - S * K * (row_bytes(K) + row_bytes(H)));
    let mut bank = |width| {
        let mut b = buf(d, DType::U8, &[S, K, row_bytes(width)]);
        banks.read_exact(b.as_mut_slice::<u8>().unwrap()).unwrap();
        b
    };
    let first = bank(K);
    let second = bank(H);
    assert!(banks.is_empty());
    let factors = nv.then(|| {
        let mut f = buf(d, DType::F32, &[S]);
        f.as_mut_slice::<f32>().unwrap().fill(5. / 512.);
        f
    });
    let packed = |weights| match &factors {
        Some(factors) => expert::Packed::Nvfp4 { weights, factors },
        None => expert::Packed::Mxfp8(weights),
    };
    let mut status = buf(d, DType::U32, &[1]);
    status.as_mut_slice::<u32>().unwrap()[0] = 0;
    let a = Planes::new(d, nv, 1, K);
    let b = Planes::new(d, nv, S, H);
    let logits = buf(d, DType::F32, &[1, 128]);
    let ids = buf(d, DType::U32, &[1, S]);
    let weights = buf(d, DType::F32, &[1, S]);
    let w13 = buf(d, DType::BF16, &[S, K]);
    let mid = buf(d, DType::BF16, &[S, H]);
    let down = buf(d, DType::BF16, &[S, K]);
    let accum = buf(d, DType::F32, &[1, K]);
    let result = buf(d, DType::BF16, &[1, K]);
    let expert = expert::Batch::new(1, &[1]).unwrap();
    let quant = aq::Batch::new(1, &[1]).unwrap();
    let routing = expert::Routing::Top8(&ids);
    let mut e = d.command_encoder().unwrap();
    expert
        .dispatch_router(&mut e, r, d, &x, &router, &logits, &status)
        .unwrap();
    expert
        .dispatch_top8(&mut e, r, d, &logits, &bias, &ids, &weights, &status)
        .unwrap();
    quant
        .dispatch(&mut e, r, d, &x, a.output(), &status)
        .unwrap();
    expert
        .dispatch_project(
            &mut e,
            r,
            d,
            expert::Projection::W13(packed(&first)),
            &physical_ids,
            routing,
            a.input(),
            &w13,
            &status,
        )
        .unwrap();
    expert
        .dispatch_swiglu(&mut e, r, d, &w13, &mid, &status)
        .unwrap();
    quant
        .dispatch(&mut e, r, d, &mid, b.output(), &status)
        .unwrap();
    expert
        .dispatch_project(
            &mut e,
            r,
            d,
            expert::Projection::W2(packed(&second)),
            &physical_ids,
            routing,
            b.input(),
            &down,
            &status,
        )
        .unwrap();
    expert
        .dispatch_reduce(
            &mut e, r, d, &ids, &weights, &down, &accum, &result, &status,
        )
        .unwrap();
    e.commit_wait_with_gpu_time().unwrap();
    assert_eq!(status.as_slice::<u32>().unwrap(), &[0]);
    eprintln!("physical {physical} expected score order={physical_ids:?}");
    compare("router", &logits, &ref_logits);
    assert_eq!(ids.as_slice::<u32>().unwrap(), physical_ids);
    compare("weights", &weights, &ref_weights);
    a.check(&mut planes);
    compare("w13", &w13, &ref_w13);
    compare("intermediate", &mid, &ref_mid);
    b.check(&mut planes);
    assert!(planes.is_empty());
    compare("down", &down, &ref_down);
    compare("accumulated", &accum, &ref_accum);
    for (&got, &raw) in result
        .as_slice::<bf16>()
        .unwrap()
        .iter()
        .zip(accum.as_slice::<f32>().unwrap())
    {
        assert_eq!(got.to_bits(), bf16::from_f32(raw).to_bits());
    }
    compare(
        "result",
        &result,
        &ref_accum
            .iter()
            .map(|&v| bf16::from_f32(v).to_f32())
            .collect::<Vec<_>>(),
    );
}

#[test]
#[ignore = "requires the sealed real-width B2 tape and developer environment"]
fn per_token_packed_expert_replay() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for p in [11, 20] {
        replay(&d, &mut r, p);
    }
}
