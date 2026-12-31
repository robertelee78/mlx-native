//! GLP on an output that its caller spreads over four joined streams. The
//! scalar F64 reference follows the equations that the format's author
//! publishes for the attention output of DeepSeek V4.1:
//!
//! ```text
//! contribution = post_mix[:, :, None] * attn_out[:, None, :]
//! flat_contribution = contribution.reshape(tokens, 4 * width)
//! coeff = flat_contribution @ probe - bias
//! edited_contribution = flat_contribution - alpha * coeff[:, None] * direction
//! folded = folded - contribution + edited_contribution
//! ```
//!
//! With several directions each reads the unedited contribution. A file that
//! asks for `preserve_norm` gets `edited_contribution` back at the length of
//! `flat_contribution`; that step is hf2q's reading of the format, whose author
//! publishes it for the folded state.
//! Run separately with MLX_PRECOMPILED_METALLIB=1 and =0.
#![cfg(target_vendor = "apple")]
use half::bf16;
use mlx_native::graph::{GraphExecutor, GraphSession};
use mlx_native::ops::glp_projection::{
    dispatch_glp_projection_lifted, dispatch_glp_projection_lifted_keep_norm,
    GLP_PROJECTION_LIFTED_KERNEL, GLP_PROJECTION_LIFTED_NORM_KERNELS,
};
use mlx_native::{DType, KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice, Result};

/// Largest accepted distance between a computed and a reference row, relative
/// to the lengths of the state and of the contribution. Fixed before the
/// first run. BF16 keeps eight significant bits, so storing one value moves it by
/// up to 1/256 of itself; the narrowest rows here have only four values.
const F32_TOLERANCE: f64 = 4e-6;
const BF16_TOLERANCE: f64 = 1. / 256. + F32_TOLERANCE;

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
    fn fill(&mut self, count: usize, scale: f64) -> Vec<f32> {
        (0..count).map(|_| (self.normal() * scale) as f32).collect()
    }
}

fn upload(device: &MlxDevice, dtype: DType, shape: Vec<usize>, values: &[f32]) -> MlxBuffer {
    let bytes = values.len() * dtype.size_of();
    let mut buffer = device.alloc_buffer(bytes, dtype, shape).unwrap();
    if dtype == DType::F32 {
        let target = buffer.as_mut_slice::<f32>().unwrap();
        target.copy_from_slice(values);
    } else {
        let target = buffer.as_mut_slice::<bf16>().unwrap();
        for (to, from) in target.iter_mut().zip(values) {
            *to = bf16::from_f32(*from);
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

fn bits(buffer: &MlxBuffer) -> Vec<u32> {
    if buffer.dtype() == DType::F32 {
        buffer.as_slice::<u32>().unwrap().to_vec()
    } else {
        let values = buffer.as_slice::<u16>().unwrap();
        values.iter().map(|v| u32::from(*v)).collect()
    }
}

/// The values of one case. `width` is that of one stream.
#[derive(Clone)]
struct Case {
    rows: usize,
    width: usize,
    relu: bool,
    keep_norm: bool,
    folded: Vec<f32>,
    attn_out: Vec<f32>,
    post_mix: Vec<f32>,
    directions: Vec<f32>,
    probes: Vec<f32>,
    bias: Vec<f32>,
    alpha: Vec<f32>,
}

impl Case {
    /// Unequal streams, unequal mix weights of both signs, probes that differ
    /// from their directions.
    fn random(random: &mut Lcg, rows: usize, width: usize, rank: usize, relu: bool) -> Self {
        let mut folded = Vec::with_capacity(rows * 4 * width);
        for _ in 0..rows {
            for scale in [0.5, 1., 3., 7.] {
                folded.extend(random.fill(width, scale));
            }
        }
        let unit = 1. / (4. * width as f64).sqrt();
        Self {
            rows,
            width,
            relu,
            keep_norm: false,
            folded,
            attn_out: random.fill(rows * width, 2.),
            post_mix: random.fill(rows * 4, 1.),
            directions: random.fill(rank * 4 * width, unit),
            probes: random.fill(rank * 4 * width, unit),
            bias: random.fill(rank, 0.5),
            alpha: random.fill(rank, 1.),
        }
    }

    fn run(&self, device: &MlxDevice, registry: &mut KernelRegistry, dtype: DType) -> MlxBuffer {
        let shape = vec![self.rows, 4, self.width];
        let state = upload(device, dtype, shape, &self.folded);
        self.dispatch(device, registry, &state).unwrap();
        state
    }

    fn dispatch(
        &self,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        state: &MlxBuffer,
    ) -> Result<()> {
        let shape = vec![self.rows, self.width];
        let output = upload(device, DType::F32, shape, &self.attn_out);
        let executor = GraphExecutor::new(device.clone());
        let mut session = executor.begin()?;
        self.encode(&mut session, device, registry, state, &output)?;
        session.finish()
    }

    fn encode(
        &self,
        session: &mut GraphSession<'_>,
        device: &MlxDevice,
        registry: &mut KernelRegistry,
        state: &MlxBuffer,
        output: &MlxBuffer,
    ) -> Result<()> {
        let (rows, width, rank) = (self.rows, self.width, self.bias.len());
        let up = |shape, values: &[f32]| upload(device, DType::F32, shape, values);
        let dispatch = if self.keep_norm {
            dispatch_glp_projection_lifted_keep_norm
        } else {
            dispatch_glp_projection_lifted
        };
        dispatch(
            session,
            registry,
            device,
            state,
            output,
            &up(vec![rows, 4], &self.post_mix),
            &up(vec![rank, 4 * width], &self.directions),
            &up(vec![rank, 4 * width], &self.probes),
            &up(vec![rank], &self.bias),
            &up(vec![rank], &self.alpha),
            &up(vec![rows, rank], &vec![f32::NAN; rows * rank]),
            rows as u32,
            width as u32,
            rank as u32,
            self.relu,
        )
    }

    /// The published equations for one row, and the length that its error is
    /// measured against. `folded` is the row as stored, before the edit.
    fn reference(&self, row: usize, folded: &[f32]) -> (Vec<f64>, f64) {
        let (width, joined) = (self.width, 4 * self.width);
        let wide = |values: &[f32]| values.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
        let folded = wide(folded);
        let attn_out = wide(&self.attn_out[row * width..][..width]);
        let post_mix = wide(&self.post_mix[row * 4..][..4]);
        let mut contribution = Vec::with_capacity(joined);
        for weight in post_mix {
            contribution.extend(attn_out.iter().map(|value| weight * value));
        }
        let mut edited = contribution.clone();
        let mut acts = false;
        for j in 0..self.bias.len() {
            let probe = wide(&self.probes[j * joined..][..joined]);
            let direction = wide(&self.directions[j * joined..][..joined]);
            let product: f64 = contribution.iter().zip(&probe).map(|(c, p)| c * p).sum();
            let mut coeff = product - f64::from(self.bias[j]);
            if self.relu && coeff < 0. {
                coeff = 0.;
            }
            acts |= f64::from(self.alpha[j]) * coeff != 0.;
            for (value, d) in edited.iter_mut().zip(&direction) {
                *value -= f64::from(self.alpha[j]) * coeff * d;
            }
        }
        let length = |values: &[f64]| values.iter().map(|v| v * v).sum::<f64>().sqrt();
        let (old, new) = (length(&contribution), length(&edited));
        // The edited contribution may be longer: a bias alone moves it.
        let scale = length(&folded) + old + new;
        if self.keep_norm && acts && old > 1e-6 && new > 1e-6 {
            edited.iter_mut().for_each(|v| *v *= old / new);
        }
        let row = (0..joined)
            .map(|i| folded[i] - contribution[i] + edited[i])
            .collect();
        (row, scale)
    }

    /// Worst error of a row, relative to its scale.
    fn worst(&self, before: &[f32], after: &[f32]) -> f64 {
        let joined = 4 * self.width;
        let mut worst: f64 = 0.;
        for (row, (before, after)) in before.chunks(joined).zip(after.chunks(joined)).enumerate() {
            let (expected, scale) = self.reference(row, before);
            let squares: f64 = after
                .iter()
                .zip(&expected)
                .map(|(a, e)| (f64::from(*a) - e).powi(2))
                .sum();
            assert!(squares.is_finite());
            worst = worst.max(squares.sqrt() / scale);
        }
        worst
    }
}

#[test]
fn an_attention_output_is_projected_as_the_format_defines_it() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut random = Lcg(1377);
    for (dtype, limit) in [(DType::F32, F32_TOLERANCE), (DType::BF16, BF16_TOLERANCE)] {
        let mut worst: f64 = 0.;
        // Widths around the blocks the kernel reads, and the served one.
        for width in [1, 31, 255, 256, 257, 2047, 2049, 5120] {
            for (rows, rank) in [(1, 1), (5, 1), (3, 3)] {
                for (relu, keep_norm) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let mut case = Case::random(&mut random, rows, width, rank, relu);
                    case.keep_norm = keep_norm;
                    if dtype == DType::BF16 {
                        let round = |v: &mut f32| *v = bf16::from_f32(*v).to_f32();
                        case.folded.iter_mut().for_each(round);
                    }
                    let after = read(&case.run(&device, &mut registry, dtype));
                    worst = worst.max(case.worst(&case.folded, &after));
                }
            }
        }
        println!("{dtype:?}: worst row error {worst:e}");
        assert!(worst <= limit, "{dtype:?}: {worst:e}");
    }
    let expected = match std::env::var("MLX_PRECOMPILED_METALLIB").as_deref() {
        Ok("0" | "false" | "off") => KernelPipelineOrigin::RuntimeSource,
        _ => KernelPipelineOrigin::PrecompiledMetallib,
    };
    for name in [GLP_PROJECTION_LIFTED_KERNEL]
        .into_iter()
        .chain(GLP_PROJECTION_LIFTED_NORM_KERNELS)
    {
        let identity = registry.pipeline_identity(name).unwrap();
        assert!(identity.precise_fp32_math);
        assert_eq!(identity.origin, expected);
    }
}

#[test]
fn small_numbers_worked_out_by_hand() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    // The contribution is 2, 4, 6, 8. The probe reads 2 + 0 + 3 - 2 = 3.
    let mut run = |bias: f32, alpha: f32, relu: bool| {
        let case = Case {
            rows: 1,
            width: 1,
            relu,
            keep_norm: false,
            folded: vec![10., 20., 30., 40.],
            attn_out: vec![2.],
            post_mix: vec![1., 2., 3., 4.],
            directions: vec![1., 0., -1., 2.],
            probes: vec![1., 0., 0.5, -0.25],
            bias: vec![bias],
            alpha: vec![alpha],
        };
        read(&case.run(&device, &mut registry, DType::F32))
    };
    assert_eq!(run(0., 1., false), [7., 20., 33., 34.]);
    // 3 - 1 = 2, twice.
    assert_eq!(run(1., 2., false), [6., 20., 34., 32.]);
    // 3 - 5 = -2 acts without a clamp and does nothing with relu.
    assert_eq!(run(5., 1., false), [12., 20., 28., 44.]);
    assert_eq!(run(5., 1., true), [10., 20., 30., 40.]);
}

/// The contribution is 3, 4, 0, 0 and loses its 3; the 4 grows to 5.
#[test]
fn the_contribution_gets_its_length_back_and_the_rest_stays() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let case = Case {
        rows: 1,
        width: 1,
        relu: true,
        keep_norm: true,
        folded: vec![10., 20., 30., 40.],
        attn_out: vec![1.],
        post_mix: vec![3., 4., 0., 0.],
        directions: vec![1., 0., 0., 0.],
        probes: vec![1., 0., 0., 0.],
        bias: vec![0.],
        alpha: vec![1.],
    };
    let after = read(&case.run(&device, &mut registry, DType::F32));
    assert_eq!(after, [7., 21., 30., 40.]);
}

/// All but a small part of the contribution goes, and that part grows 2^26 times.
#[test]
fn the_removed_part_stays_removed_when_the_rest_grows_far() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let large = 67_108_864.;
    let case = Case {
        rows: 1,
        width: 1,
        relu: false,
        keep_norm: true,
        folded: vec![large, 1., 0., 0.],
        attn_out: vec![1.],
        post_mix: vec![large, 1., 0., 0.],
        directions: vec![1., 0., 0., 0.],
        probes: vec![1., 0., 0., 0.],
        bias: vec![0.],
        alpha: vec![1.],
    };
    let after = read(&case.run(&device, &mut registry, DType::F32));
    assert_eq!(after, [0., large, 0., 0.]);
}

#[test]
fn a_bias_is_not_lost_between_large_sums() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let case = Case {
        rows: 1,
        width: 1,
        relu: false,
        keep_norm: false,
        folded: vec![0.; 4],
        attn_out: vec![1.],
        post_mix: vec![1.; 4],
        directions: vec![1., 0., 0., 0.],
        probes: vec![33_554_432., -33_554_432., 0., 0.],
        bias: vec![-1.],
        alpha: vec![1.],
    };
    let after = read(&case.run(&device, &mut registry, DType::F32));
    assert_eq!(after, [-1., 0., 0., 0.]);
}

/// As in a model: one session, each step reads what the step before wrote, and
/// the buffers are parts of larger ones.
#[test]
fn steps_of_one_session_see_each_other() {
    const GUARD: usize = 64;
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut random = Lcg(41);
    let first = Case::random(&mut random, 1, 5120, 2, false);
    let mut second = Case::random(&mut random, 1, 5120, 2, false);
    // A switched-off direction must not be read.
    second.alpha[1] = 0.;
    second.probes[4 * 5120..].fill(f32::NAN);
    second.directions[4 * 5120..].fill(f32::NAN);

    // Step by step, with a read on the CPU between: the second output is
    // stream 0 of the first state.
    let one = read(&first.run(&device, &mut registry, DType::F32));
    second.attn_out = one[..5120].to_vec();
    let two = read(&second.run(&device, &mut registry, DType::F32));
    let mut third = second.clone();
    third.folded = two;
    let expected = [one, read(&third.run(&device, &mut registry, DType::F32))];

    let guarded = |values: &[f32]| {
        let mut all = vec![7.; GUARD];
        all.extend(values);
        all.extend([7.; GUARD]);
        let whole = upload(&device, DType::F32, vec![all.len()], &all);
        let part = whole.slice_view(4 * GUARD as u64, values.len());
        (whole, part)
    };
    let states = [guarded(&first.folded), guarded(&second.folded)];
    let shaped = |state: &MlxBuffer| state.with_shape(vec![1, 4, 5120]).unwrap();
    let (a, b) = (shaped(&states[0].1), shaped(&states[1].1));
    let output = guarded(&first.attn_out)
        .1
        .with_shape(vec![1, 5120])
        .unwrap();
    let written = states[0]
        .1
        .slice_view(0, 5120)
        .with_shape(vec![1, 5120])
        .unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut session = executor.begin().unwrap();
    for (case, state, output) in [
        (&first, &a, &output),
        (&second, &b, &written),
        (&second, &b, &written),
    ] {
        case.encode(&mut session, &device, &mut registry, state, output)
            .unwrap();
    }
    session.finish().unwrap();
    for ((whole, _), expected) in states.iter().zip(&expected) {
        let all = read(whole);
        let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
        assert!(all[GUARD..][..20480].iter().zip(expected).all(same));
        assert!(all[..GUARD]
            .iter()
            .chain(&all[GUARD + 20480..])
            .all(|v| *v == 7.));
    }
}

#[test]
fn without_strength_every_bit_stays() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let mut random = Lcg(7);
    for (dtype, keep_norm) in [
        (DType::F32, false),
        (DType::BF16, false),
        (DType::F32, true),
        (DType::BF16, true),
    ] {
        let mut case = Case::random(&mut random, 3, 300, 2, false);
        case.keep_norm = keep_norm;
        case.alpha = vec![0.; 2];
        case.folded[0] = f32::NAN;
        case.folded[1] = -0.;
        case.attn_out[5] = f32::INFINITY;
        let before = bits(&upload(&device, dtype, vec![3, 4, 300], &case.folded));
        assert_eq!(bits(&case.run(&device, &mut registry, dtype)), before);
    }
}

#[test]
fn a_row_does_not_depend_on_its_neighbours() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for keep_norm in [false, true] {
        let mut case = Case::random(&mut Lcg(11), 6, 5120, 2, false);
        case.keep_norm = keep_norm;
        let together = bits(&case.run(&device, &mut registry, DType::F32));
        for row in 0..case.rows {
            let mut single = case.clone();
            single.rows = 1;
            single.folded = case.folded[row * 20480..][..20480].to_vec();
            single.attn_out = case.attn_out[row * 5120..][..5120].to_vec();
            single.post_mix = case.post_mix[row * 4..][..4].to_vec();
            let alone = bits(&single.run(&device, &mut registry, DType::F32));
            assert_eq!(alone, together[row * 20480..][..20480], "row {row}");
        }
    }
}

#[test]
fn a_state_that_does_not_fit_is_refused() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let case = Case::random(&mut Lcg(3), 2, 8, 1, false);
    let short = upload(&device, DType::F32, vec![2, 3, 8], &case.folded[..48]);
    assert!(case.dispatch(&device, &mut registry, &short).is_err());
    assert_eq!(read(&short), case.folded[..48]);
}

/// GLP_REPEATS sets how often; a run on another Mac asks for many.
#[test]
fn every_run_gives_the_same_bits() {
    let repeats = std::env::var("GLP_REPEATS").map_or(20, |n| n.parse().unwrap());
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    let case = Case::random(&mut Lcg(29), 64, 5120, 1, false);
    let first = bits(&case.run(&device, &mut registry, DType::F32));
    let changed = |run: Vec<u32>| run != first;
    let mut other = first.clone();
    other[777] ^= 1;
    assert!(changed(other), "the comparison misses a changed bit");
    let differ = (0..repeats)
        .filter(|_| changed(bits(&case.run(&device, &mut registry, DType::F32))))
        .count();
    println!("LOOP {differ} of {repeats} repeats differ");
    assert_eq!(differ, 0);
}
