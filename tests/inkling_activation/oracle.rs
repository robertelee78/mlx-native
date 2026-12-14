//! Scalar binary32 control. Codebooks and midpoint comparisons are independent
//! of the device's significand arithmetic. Float outputs are compared as bits.
const E2: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

fn e4(code: usize) -> f32 {
    if code < 8 {
        code as f32 / 512.
    } else {
        (8 + code % 8) as f32 * 2f32.powi((code / 8) as i32 - 10)
    }
}

fn nearest(x: f32, table: &[f32], sign: u8) -> u8 {
    let mut lo = 0;
    let mut hi = table.len() - 1;
    while lo < hi {
        let i = (lo + hi) / 2;
        let mid = (table[i] + table[i + 1]) / 2.;
        if x.abs() > mid || (x.abs() == mid && i % 2 == 1) {
            lo = i + 1;
        } else {
            hi = i;
        }
    }
    lo as u8 | if x.is_sign_negative() { sign } else { 0 }
}

fn signed(code: u8, table: &[f32], sign: u8) -> f32 {
    let x = table[(code & (sign - 1)) as usize];
    if code & sign == 0 {
        x
    } else {
        -x
    }
}

fn peak(x: &[f32]) -> f32 {
    x.iter().map(|x| x.abs()).fold(0., f32::max)
}

struct Trial {
    scale: u8,
    inverse: f32,
    codes: [u8; 8],
    values: [f32; 16],
    error: f32,
}

#[derive(Default)]
pub(super) struct Reference {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub outer: Vec<u32>,
    pub values: Vec<u32>,
    pub trace: Vec<u32>,
}

pub(super) fn reference(input: &[f32], width: usize, nv: bool) -> Reference {
    assert!(input.iter().all(|x| x.is_finite()));
    assert_eq!(input.len() % width, 0);
    assert_eq!(width % if nv { 16 } else { 32 }, 0);
    let mut out = Reference::default();
    let e4: [f32; 127] = std::array::from_fn(e4);
    if !nv {
        for block in input.chunks_exact(32) {
            let raw = peak(block) * (1. / 448.);
            let mut exponent = 0u8;
            let mut unit = f32::from_bits(0x0040_0000);
            while unit < raw && exponent < 254 {
                unit *= 2.;
                exponent += 1;
            }
            out.scales.push(exponent);
            for &x in block {
                let c = nearest(x * (1. / unit), &e4, 128);
                out.codes.push(c);
                out.values.push((signed(c, &e4, 128) * unit).to_bits());
            }
        }
        return out;
    }
    for row in input.chunks_exact(width) {
        let a = peak(row);
        let encoder = (1536. / a).min(f32::MAX);
        let decoder = 1. / encoder;
        let outer = a * (1. / 1536.);
        out.outer.push(outer.to_bits());
        for block in row.chunks_exact(16) {
            let trial = |k: f32| {
                let scale = nearest(peak(block) * (encoder * (1. / k)), &e4, 128);
                let unit = e4[scale as usize];
                let inverse = (1. / (unit * decoder)).min(f32::MAX);
                let mut codes = [0; 8];
                let mut values = [0.; 16];
                let mut errors = [0.; 16];
                for (i, &x) in block.iter().enumerate() {
                    let c = nearest(x * inverse, &E2, 8);
                    codes[i / 2] |= c << (4 * (i % 2));
                    values[i] = (signed(c, &E2, 8) * unit) * outer;
                    errors[i] = (values[i] - x).abs();
                }
                for n in [8, 4, 2, 1] {
                    for j in 0..n {
                        errors[j] = errors[2 * j] + errors[2 * j + 1];
                    }
                }
                Trial {
                    scale,
                    inverse,
                    codes,
                    values,
                    error: errors[0],
                }
            };
            let six = trial(6.);
            let four = trial(4.);
            let choose = four.error < six.error;
            let best = if choose { &four } else { &six };
            out.codes.extend(best.codes);
            out.scales.push(best.scale);
            out.values.extend(best.values.map(f32::to_bits));
            out.trace.extend([
                a.to_bits(),
                encoder.to_bits(),
                decoder.to_bits(),
                six.inverse.to_bits(),
                six.error.to_bits(),
                four.inverse.to_bits(),
                four.error.to_bits(),
                choose as u32,
                six.scale.into(),
                four.scale.into(),
            ]);
            out.trace.extend(six.codes.map(u32::from));
            out.trace.extend(four.codes.map(u32::from));
        }
    }
    out
}

#[test]
fn discriminating_rows() {
    let tie = [
        1., -0.46875, 0.484375, -0.515625, -0.234375, 0.9375, 0.953125, -0.875, -0.796875, 0.0625,
        -0.96875, -0.609375, 0.140625, -0.28125, 0.96875, 0.515625,
    ];
    let t = reference(&tie, 16, true);
    assert_eq!(
        (t.trace[4], t.trace[6], t.trace[7]),
        (0x3f28_0000, 0x3f28_0000, 0)
    );
    assert_eq!(t.codes, [215, 213, 123, 247, 30, 239, 178, 87]);
    let t = reference(&[260., 0.5, -0.25, 0.125].repeat(4), 16, true);
    assert_eq!((t.trace[2], t.outer[0]), (0x3e2d_5555, 0x3e2d_5556));
    let t = reference(&[1., 0.75].repeat(8), 16, true);
    assert_eq!((t.trace[7], t.scales[0], t.codes[0]), (1, 124, 0x56));
    let t = reference(&[0., -0.].repeat(8), 16, true);
    assert_eq!(t.codes, [0x80; 8]);
    assert_eq!(t.trace[2], 0x0020_0000);
    assert_eq!(t.trace[3], f32::MAX.to_bits());
    let rows = [
        0.,
        f32::from_bits(0x0040_0000),
        448.,
        f32::from_bits(448f32.to_bits() + 1),
    ];
    let t = reference(&rows.map(|x| [x; 32]).concat(), 32, false);
    assert_eq!(t.scales, [0, 0, 127, 128]);
    assert_eq!(t.codes[32], 56);
    assert_eq!(t.values[32], 0x0040_0000);
}
