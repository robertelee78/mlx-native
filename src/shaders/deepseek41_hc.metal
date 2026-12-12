// V4.1 full-forward diagnostic. Do not contract the affine, reduction or
// residual expressions. Explicit FMAs below are internal to exp only.
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

constant float HC41_EPS = 1.0e-6f;

// The four-wide CPU sigmoid uses scalar expf, not the vector exponential
// used for softmax. Reduce x = n*log(2)/128 + r, |r| <= log(2)/256.
// Factor 2^(n/128) into two small tables of (nearest F32, remainder):
// 2^(i/16), 2^(j/128). Keep the low part through the quadratic so that
// nearly halfway exponentials round before the addition of 1 in sigmoid.
constant float2 HC41_SIXTEENTHS[16] = {
    float2(1.0f, 0.0f),
    float2(1.04427373f, 4.83347016e-08f),
    float2(1.09050775f, -1.30775399e-08f),
    float2(1.13878858f, 5.38622231e-08f),
    float2(1.18920708f, 3.79763527e-08f),
    float2(1.24185777f, 4.4968381e-08f),
    float2(1.29683959f, -4.01899953e-08f),
    float2(1.35425556f, -1.01233493e-08f),
    float2(1.41421354f, 2.4203235e-08f),
    float2(1.47682619f, -4.50089885e-08f),
    float2(1.54221082f, 8.07090483e-09f),
    float2(1.61049032f, 9.83621717e-09f),
    float2(1.68179286f, -2.47553267e-08f),
    float2(1.75625217f, -9.23577037e-09f),
    float2(1.8340081f, -1.1239278e-08f),
    float2(1.91520655f, 9.84532811e-09f),
};
constant float2 HC41_FRACTIONS[8] = {
    float2(1.0f, 0.0f),
    float2(1.00542986f, 3.71830531e-08f),
    float2(1.01088929f, -5.71160541e-09f),
    float2(1.01637828f, 3.14102806e-08f),
    float2(1.0218972f, -4.81155986e-08f),
    float2(1.02744591f, 3.67576192e-08f),
    float2(1.03302491f, -2.80908932e-08f),
    float2(1.03863406f, 4.01480236e-08f),
};

inline float hc41_sigmoid(float value) {
    const float x = -value;
    if (x <= -17.0f) return 1.0f;
    if (x >= 88.72283935546875f) return 0.0f;
    const float n = rint(x * 184.6649652337873f);
    const int index = int(n);
    const float2 a = HC41_SIXTEENTHS[(index >> 3) & 15];
    const float2 b = HC41_FRACTIONS[index & 7];
    const float hi = a.x * b.x;
    const float lo = fma(a.x, b.x, -hi) + (a.x * b.y + a.y * b.x);
    const float r0 = fma(-n, 0.005415201187133789f, x);
    const float r = fma(n, -1.1160990783486147e-8f, r0);
    const float dr = fma(n, -1.1160990783486147e-8f, r0 - r) - n * 4.2934406030425976e-16f;
    // Minimax linear correction (log(2)/128)^2 / 32 to the Taylor slope.
    const float tail = lo * (1.0f + r) + (hi * r) * fma(r, 0.5f, 9.163913992e-7f) + dr * hi;
    const float rounded = hi + fma(hi, r, tail);
    const float corrected = rounded + (fma(hi, r, hi - rounded) + tail);
    const float exponential = ldexp(corrected, index >> 7);
    return precise::divide(1.0f, 1.0f + exponential);
}

// The vector exp rounds expm1(r) before adding one. A scalar exp, even a
// correctly rounded one, changes some rows before the Sinkhorn iterations.
// Exponential coefficients: SLEEF src/libm/sleefsimdsp.c,
// Copyright Naoki Shibata and contributors 2010 - 2025.
// Boost Software License 1.0 (see LICENSE-BOOST-sleef).
inline float hc41_softmax_exp(float x) {
    if (x < -88.0f) return 0.0f; // Too small to survive the epsilon addition.
    const float n = rint(x * 1.4426950408889634f);
    const float r = fma(n, -1.4286068202862268e-6f, fma(-n, 0.693145751953125f, x));
    float poly = fma(0.00019852761761285365f, r, 0.0013930435525253415f);
    poly = fma(poly, r, 0.008333360776305199f);
    poly = fma(poly, r, 0.041666485369205475f);
    poly = fma(poly, r, 0.1666666716337204f);
    poly = fma(poly, r, 0.5f);
    return ldexp(1.0f + fma(poly, r * r, r), int(n));
}

inline float hc41_normalize(float x, ushort first, ushort stride) {
    float sum = simd_shuffle(x, first);
    sum += simd_shuffle(x, first + stride);
    sum += simd_shuffle(x, first + 2 * stride);
    sum += simd_shuffle(x, first + 3 * stride);
    return precise::divide(x, sum + HC41_EPS);
}

kernel void deepseek41_hc_split_sinkhorn_f32(
        device const float *mixes [[buffer(0)]],
        device const float *scale [[buffer(1)]],
        device const float *base  [[buffer(2)]],
        device float *pre         [[buffer(3)]],
        device float *post        [[buffer(4)]],
        device float *comb        [[buffer(5)]],
        uint token                [[threadgroup_position_in_grid]],
        ushort lane               [[thread_index_in_simdgroup]]) {
    // One SIMD group per token. Lanes 0..15 hold [source, destination],
    // followed by the four pre and four post entries.
    const uint k = lane < 16 ? lane + 8 : lane - 16;
    float value = 0.0f;
    if (lane < 24) {
        const float product = mixes[ulong(token) * 24 + k] * scale[min(k / 4, 2u)];
        value = product + base[k];
    }
    const bool invalid = simd_any(!isfinite(value));
    if (lane >= 16) {
        if (lane < 24) {
            const float weight = hc41_sigmoid(invalid ? 0.0f : value);
            const ulong offset = ulong(token) * 4 + (lane & 3);
            if (lane < 20) pre[offset] = invalid ? 0.0f : weight + HC41_EPS;
            else post[offset] = invalid ? 0.0f : 2.0f * weight;
        }
        return;
    }
    const ulong offset = ulong(token) * 16 + lane;
    if (invalid) {
        comb[offset] = 0.0f;
        return;
    }

    // Unlike torch.sum below, the four-wide softmax reduces even and odd
    // lanes first, then multiplies by the rounded reciprocal of their sum.
    const ushort row = lane & 12;
    const ushort col = lane & 3;
    float maximum = max(value, simd_shuffle_xor(value, 1));
    maximum = max(maximum, simd_shuffle_xor(maximum, 2));
    value = hc41_softmax_exp(value - maximum);
    const float pair = value + simd_shuffle_xor(value, 2);
    const float sum = pair + simd_shuffle_xor(pair, 1);
    value = value * precise::divide(1.0f, sum) + HC41_EPS;
    value = hc41_normalize(value, col, 4);
    for (uint i = 1; i < 20; ++i) {
        value = hc41_normalize(value, row, 1);
        value = hc41_normalize(value, col, 4);
    }
    comb[offset] = value;
}

kernel void deepseek41_hc_pre_f32(
        constant uint &width        [[buffer(0)]],
        device const float *x       [[buffer(1)]],
        device const float *weights [[buffer(2)]],
        device float *output        [[buffer(3)]],
        uint2 tid                   [[thread_position_in_grid]]) {
    if (tid.x >= width) return;
    const ulong first = ulong(tid.y) * 4;
    float sum = 0.0f;
    for (uint source = 0; source < 4; ++source) {
        const ulong row = first + source;
        const float product = weights[row] * x[row * width + tid.x];
        sum += product;
    }
    output[ulong(tid.y) * width + tid.x] = isfinite(sum) ? float(bfloat(sum)) : 0.0f;
}

kernel void deepseek41_hc_post_f32(
        constant uint &width         [[buffer(0)]],
        device const float *x        [[buffer(1)]],
        device const float *residual [[buffer(2)]],
        device const float *post     [[buffer(3)]],
        device const float *comb     [[buffer(4)]],
        device float *output         [[buffer(5)]],
        uint2 tid                    [[thread_position_in_grid]]) {
    if (tid.x >= width) return;
    const ulong first = ulong(tid.y) * 4;
    const float y = x[ulong(tid.y) * width + tid.x];
    float4 sum = 0.0f;
    for (uint source = 0; source < 4; ++source) {
        const ulong row = first + source;
        const float h = residual[row * width + tid.x];
        for (uint dest = 0; dest < 4; ++dest) {
            const float product = comb[4 * row + dest] * h;
            sum[dest] += product;
        }
    }
    for (uint dest = 0; dest < 4; ++dest) {
        const ulong row = first + dest;
        const float update = post[row] * y;
        const float result = update + sum[dest];
        output[row * width + tid.x] = isfinite(result) ? float(bfloat(result)) : 0.0f;
    }
}
