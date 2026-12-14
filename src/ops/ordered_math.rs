//! Host arithmetic for ordered, widened BF16 graphs. A one-ulp change in a
//! rotary coefficient or probability can change the following BF16 cast.
//!
//! Polynomial coefficients and range reductions adapted from SLEEF 3.9.0,
//! `src/libm/sleefsimdsp.c` (xexpf, xsinf_u1, xcosf_u1).
//! Copyright Naoki Shibata and contributors 2010 - 2025.
//! Boost Software License 1.0 (see LICENSE-BOOST-sleef).

/// Exponential of a max-subtracted attention score. The polynomial matches
/// the F32 FMA order of the vector evaluation; keep subnormal probabilities.
#[inline]
pub fn softmax_exp(x: f32) -> f32 {
    if x < -104.0 {
        return 0.0;
    }
    if x > 0.0 {
        return x.exp();
    }
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-1.428_606_8e-6, n.mul_add(-0.693_145_75, x));
    let p = 0.000_198_527_62_f32.mul_add(r, 0.001_393_043_6);
    let p = p.mul_add(r, 0.008_333_361);
    let p = p.mul_add(r, 0.041_666_485);
    let p = p.mul_add(r, 0.166_666_67);
    let p = p.mul_add(r, 0.5);
    let exp = 1.0 + (r * r).mul_add(p, r);
    let scale = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
    let half = (n as i32) >> 1;
    exp * scale(half) * scale(n as i32 - half)
}

/// Return `(sin, cos)` for an F32 axial rotary angle in radians. The small
/// argument path retains the rounded square used by the vector polynomial;
/// use the wider residual for the compensated terms. Outside its range use
/// full-range libm reduction rather than losing bits in a large pi product.
pub fn rotary_sin_cos(angle: f32) -> (f32, f32) {
    if angle.abs() >= 125.0 || !angle.is_finite() {
        return angle.sin_cos();
    }
    let eval = |offset: f32| {
        let k = (angle * std::f32::consts::FRAC_1_PI - offset).round_ties_even();
        let q = k + offset;
        let head = ((angle - q * 3.141_479_5) - q * 0.000_113_159_42) - q * 1.984_187_3e-9;
        let z = head * head;
        let p = 2.608_316e-6_f32.mul_add(z, -0.000_198_106_91);
        let p = p.mul_add(z, 0.008_333_079);
        let c = f64::from(-0.166_666_6_f32) + f64::from(p * z);
        let d = f64::from(angle) - f64::from(q) * std::f64::consts::PI;
        let y = (d * (1.0 + d * d * c)) as f32;
        if (k as i32 & 1 != 0) ^ (offset != 0.0) {
            -y
        } else {
            y
        }
    };
    (eval(0.0), eval(0.5))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_rounding_and_subnormal_scores() {
        // Independently captured arm64 F32 vectors, including values for
        // which correctly rounding the exact transcendental differs.
        for (x, sin, cos, exp) in [
            (0x3991e2e1, 0x3991e2e1, 0x3f800000, 0x3f7fedc4),
            (0x3f000000, 0x3ef57744, 0x3f60a940, 0x3f1b4598),
            (0x3f800000, 0x3f576aa4, 0x3f0a5141, 0x3ebc5ab2),
            (0x409e90fe, 0xbf787d93, 0x3e7633a6, 0x3be6e7ce),
            (0x41200000, 0xbf0b44f8, 0xbf56cd64, 0x383e6bce),
            (0x41f00000, 0xbf7cefa4, 0x3e1df418, 0x29d2b706),
            (0x42c00000, 0x3f7bcc68, 0xbe38c2c3, 0x000005a9),
        ] {
            let a = f32::from_bits(x);
            let (s, c) = rotary_sin_cos(a);
            assert_eq!(
                (s.to_bits(), c.to_bits(), softmax_exp(-a).to_bits()),
                (sin, cos, exp),
                "angle {a}"
            );
            assert_eq!(rotary_sin_cos(-a), (-s, c));
        }
        assert_eq!(softmax_exp(f32::NEG_INFINITY), 0.0);
        assert_eq!(softmax_exp(0.0), 1.0);
    }
}
