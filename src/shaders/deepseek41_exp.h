#ifndef MLX_DEEPSEEK41_EXP
#define MLX_DEEPSEEK41_EXP
#include <metal_stdlib>
using namespace metal;

// Match the arm64 CPU vector exponential at the BF16 rounding boundaries.
// Coefficients: SLEEF src/libm/sleefsimdsp.c,
// Copyright Naoki Shibata and contributors 2010 - 2025.
// Boost Software License 1.0 (see LICENSE-BOOST-sleef).
inline float ds41_exp(float x) {
    if (x < -104.0f) return 0.0f;
    if (x > 89.0f) return INFINITY;
    const float n = rint(x * 1.4426950408889634f);
    const float r = fma(n, -1.4286068202862268e-6f, fma(-n, 0.693145751953125f, x));
    float poly = fma(0.00019852761761285365f, r, 0.0013930435525253415f);
    poly = fma(poly, r, 0.008333360776305199f);
    poly = fma(poly, r, 0.041666485369205475f);
    poly = fma(poly, r, 0.1666666716337204f);
    poly = fma(poly, r, 0.5f);
    return ldexp(1.0f + fma(poly, r * r, r), int(n));
}
#endif
