#ifndef MLX_INKLING_EXPERT_H
#include "inkling_expert.h"
#endif

struct InkActivation {
    uint stride, width, rows, valid[4];
};

inline bool ia_active(constant InkActivation &p, uint row) {
    return row % p.stride < p.valid[row / p.stride];
}

// Nonnegative finite binary32 magnitudes travel as bits. Neither fast math
// settings nor the device's treatment of float denormals can change the wire.
// A subnormal m represents m * 2^-149. Rebase its exact integer significand.
inline int ia_normalize(thread uint &x) {
    if (x >= 0x00800000u) return int(x >> 23);
    x = as_type<uint>(float(x));
    return int(x >> 23) - 149;
}

inline uint ia_mul(uint a, uint b) {
    if (a == 0 || b == 0) return 0;
    if (a >= 0x00800000u && b >= 0x00800000u && (a >> 23) + (b >> 23) > 127u)
        return as_type<uint>(as_type<float>(a) * as_type<float>(b));

    // Underflow must round once, directly from the 48-bit exact product.
    int e = ia_normalize(a) + ia_normalize(b) - 127;
    const ulong product = ulong((a & 0x7fffffu) | 0x800000u) * ((b & 0x7fffffu) | 0x800000u);
    const uint carry = uint(product >> 47);
    e += int(carry);
    if (e < -24) return 0;
    const uint shift = 23u + carry + uint(max(1 - e, 0));
    const ulong halfway = 1ul << (shift - 1u);
    const ulong rounded = product + halfway - 1ul + ((product >> shift) & 1ul);
    return (uint(max(e - 1, 0)) << 23) + uint(rounded >> shift);
}

// RN-even min(numerator / denominator, FMAX), numerator either 1 or 1536.
// Estimate in units of the final ULP, correcting the reciprocal with FMA.
// Resolve the last bit from the exact residual against half the denominator;
// this also rounds directly on the subnormal grid at the decoder boundary.
inline uint ia_div(uint denominator, bool encoder = false) {
    if (denominator == 0) return 0x7f7fffffu;
    int e = (encoder ? 264 : 254) - ia_normalize(denominator);
    const float d = as_type<float>((denominator & 0x7fffffu) | 0x3f800000u);
    float n = encoder ? 1.5f : 1.0f;
    if (n < d) { n *= 2.0f; --e; }
    if (e >= 255) return 0x7f7fffffu;
    n *= as_type<float>(uint(150 - max(1 - e, 0)) << 23);
    const float inv = precise::divide(1.0f, d);
    const float estimate = n * inv;
    float q = rint(fma(fma(-estimate, d, n), inv, estimate));
    const float r = fma(-q, d, n);
    if (fabs(r) > 0.5f * d || (fabs(r) == 0.5f * d && (uint(q) & 1u)))
        q += r > 0 ? 1.0f : -1.0f;
    return min(0x7f7fffffu, (uint(max(e - 1, 0)) << 23) + uint(q));
}

inline float ia_lift(uint x) {
    return x < 0x00800000u ? float(x) * 0x1p-125f : as_type<float>(x + (24u << 23));
}

// The reconstruction always has the input sign. A small difference, or a
// sum containing a denormal, is computed 24 powers of two higher. Below the
// normal range its result is an exact integer multiple of the minimum unit.
inline uint ia_error(uint a, uint b, bool difference = false) {
    if (max(a, b) >= (26u << 23)) {
        const float x = as_type<float>(a), y = as_type<float>(b);
        return as_type<uint>(difference ? fabs(x - y) : x + y);
    }
    const float x = ia_lift(a), y = ia_lift(b);
    const float z = difference ? fabs(x - y) : x + y;
    const uint bits = as_type<uint>(z);
    return bits >= (25u << 23) ? bits - (24u << 23) : uint(z * 0x1p125f);
}

inline uint ia_e4(uint x) {
    if (x < 0x3c800000u) return uint(rint(as_type<float>(x) * 512.0f));
    const uint rounded = x + 0x7ffffu + ((x >> 20) & 1u);
    return min(126u, (rounded >> 20) - 960u);
}

inline uint ia_decode4(uint code) {
    return code < 8 ? as_type<uint>(float(code) / 512.0f) : (code + 960u) << 20;
}

inline uint ia_e2(uint magnitude) {
    const float x = as_type<float>(magnitude);
    return uint(x > 0.25f) + uint(x >= 0.75f) + uint(x > 1.25f) + uint(x >= 1.75f)
         + uint(x > 2.5f) + uint(x >= 3.5f) + uint(x > 5.0f);
}

struct InkTrial {
    uint scale, inverse, packed, error;
    uint2 reconstructed;
};

// Eight lanes own one block. Each starts with a consecutive pair. The XOR
// exchanges then reproduce the adjacent-pair 8 -> 4 -> 2 -> 1 MAE tree.
template<bool NORMAL>
inline InkTrial ia_trial(uint2 raw, uint peak, uint encoder, uint decoder, uint outer, float reciprocal) {
    constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    InkTrial t;
    const float block_encoder = as_type<float>(encoder) * reciprocal;
    t.scale = ia_e4(NORMAL ? as_type<uint>(as_type<float>(peak) * block_encoder)
                           : ia_mul(peak, as_type<uint>(block_encoder)));
    const uint scale = ia_decode4(t.scale);
    t.inverse = ia_div(NORMAL ? as_type<uint>(as_type<float>(scale) * as_type<float>(decoder))
                              : ia_mul(scale, decoder));
    t.packed = 0;
    uint2 errors;
    for (uint i = 0; i < 2; ++i) {
        const uint x = raw[i] & 0x7fffffffu;
        const uint code = ia_e2(NORMAL ? as_type<uint>(as_type<float>(x) * as_type<float>(t.inverse))
                                      : ia_mul(x, t.inverse));
        t.packed |= (code | ((raw[i] >> 28) & 8u)) << (4 * i);
        const float base = levels[code] * as_type<float>(scale);
        const uint y = NORMAL ? as_type<uint>(base * as_type<float>(outer))
                              : ia_mul(as_type<uint>(base), outer);
        t.reconstructed[i] = y | (raw[i] & 0x80000000u);
        errors[i] = NORMAL ? as_type<uint>(fabs(as_type<float>(y) - as_type<float>(x)))
                           : ia_error(y, x, true);
    }
    if (NORMAL) {
        float error = as_type<float>(errors.x) + as_type<float>(errors.y);
        for (ushort step = 1; step < 8; step *= 2)
            error += simd_shuffle_xor(error, step);
        t.error = as_type<uint>(error);
    } else {
        t.error = ia_error(errors.x, errors.y);
        for (ushort step = 1; step < 8; step *= 2)
            t.error = ia_error(t.error, simd_shuffle_xor(t.error, step));
    }
    return t;
}

template<bool CONTROL, bool SWIGLU = false, bool Direct = false>
inline void ia_nv(constant InkActivation &p, device const ushort *input,
                  device uchar *codes, device uchar *scales, device atomic_uint *status,
                  device uint *outer, device uint *trace, device uint *values,
                  threadgroup ushort *row, threadgroup uint *peaks, uint r, uint tid, uint threads) {
    if (r >= p.rows || (SWIGLU ? p.width != 1152 : p.width > 2304) || p.width % 16 != 0) return;
    const uint base = r * p.width;
    const bool active = ia_active(p, r);
    uint peak = 0;
    for (uint i = tid; i < p.width; i += threads) {
        const ushort x = active ? (SWIGLU ? ie_mid(input, base + i, status) : input[base + i])
                                : ushort(0);
        row[i] = x;
        peak = max(peak, uint(x) & 0x7fffu);
    }
    peak = simd_max(peak);
    if ((tid & 31) == 0) peaks[tid / 32] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every SIMD reads every written peak; duplicate the last for spare lanes.
    const uint a = simd_max(peaks[min(tid & 31u, threads / 32 - 1)]) << 16;
    if (!active || a >= 0x7f800000u) {
        if (tid == 0) {
            if (active) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            outer[r] = 0;
        }
        if (tid < p.width / 16) scales[base / 16 + tid] = 0;
        if constexpr (Direct) {
            for (uint i = tid; i < p.width; i += threads) ((device uint *)codes)[base + i] = 0;
        } else {
            for (uint i = tid; i < p.width / 2; i += threads) codes[base / 2 + i] = 0;
        }
        return;
    }
    const uint encoder = ia_div(a, true);
    const uint decoder = ia_div(encoder);
    const uint factor = ia_mul(a, 0x3a2aaaabu); // RN(1/1536)
    if (tid == 0) outer[r] = factor;
    for (uint i = tid * 2; i < p.width; i += 2 * threads) {
        const uint2 raw = uint2(row[i], row[i + 1]) << 16;
        uint m = max(raw.x & 0x7fffffffu, raw.y & 0x7fffffffu);
        for (ushort step = 1; step < 8; step *= 2) m = max(m, simd_shuffle_xor(m, step));
        // Row peak and nonzero operands in [2^-45,2^45]: a nonzero scale
        // is at least 2^-9, so reconstruction is zero or >= 2^-66. Even a
        // one-ULP difference then stays normal. Keep the same reciprocal,
        // midpoint and MAE order; replay exceptional SIMD groups together.
        constexpr uint low = (127u - 45u) << 23, high = (127u + 45u) << 23;
        const uint2 mag = raw & 0x7fffffffu;
        const bool ordinary = a >= low && a <= high && all((mag == 0u) | (mag >= low));
        InkTrial six, four;
        if (simd_all(ordinary)) {
            six = ia_trial<true>(raw, m, encoder, decoder, factor, as_type<float>(0x3e2aaaabu));
            four = ia_trial<true>(raw, m, encoder, decoder, factor, 0.25f);
        } else {
            six = ia_trial<false>(raw, m, encoder, decoder, factor, as_type<float>(0x3e2aaaabu));
            four = ia_trial<false>(raw, m, encoder, decoder, factor, 0.25f);
        }
        const bool use4 = four.error < six.error;
        const InkTrial best = use4 ? four : six;
        const uint j = base + i;
        const uint lane = (i / 2) & 7;
        if (any((best.reconstructed & 0x7fffffffu) >= 0x7f800000u))
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        if (lane == 0) scales[j / 16] = uchar(best.scale);
        if constexpr (Direct) {
            // The reconstruction used for MAE already includes the outer factor and sign.
            ((device uint *)codes)[j] = best.reconstructed.x;
            ((device uint *)codes)[j + 1] = best.reconstructed.y;
        } else {
            codes[j / 2] = uchar(best.packed);
        }
        if (CONTROL) {
            device uint *t = trace + (j / 16) * 26;
            if (lane == 0) {
                t[0] = a; t[1] = encoder; t[2] = decoder;
                t[3] = six.inverse; t[4] = six.error;
                t[5] = four.inverse; t[6] = four.error; t[7] = uint(use4);
                t[8] = six.scale; t[9] = four.scale;
            }
            t[10 + lane] = six.packed;
            t[18 + lane] = four.packed;
            values[j] = best.reconstructed.x;
            values[j + 1] = best.reconstructed.y;
        }
    }
}

kernel void inkling_activation_nvfp4(
        constant InkActivation &p [[buffer(0)]], device const ushort *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], device uint *outer [[buffer(5)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    threadgroup ushort row[2304];
    threadgroup uint peaks[32];
    ia_nv<false>(p, input, codes, scales, status, outer, nullptr, nullptr, row, peaks, r, tid, size);
}

kernel void inkling_activation_reconstruct(
        constant InkActivation &p [[buffer(0)]], device const ushort *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], device uint *outer [[buffer(5)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    threadgroup ushort row[2304];
    threadgroup uint peaks[32];
    ia_nv<false, false, true>(p, input, codes, scales, status, outer, nullptr, nullptr, row, peaks, r, tid, size);
}

kernel void inkling_activation_direct_swiglu(
        constant InkActivation &p [[buffer(0)]], device const ushort *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], device uint *outer [[buffer(5)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    threadgroup ushort row[1152];
    threadgroup uint peaks[32];
    ia_nv<false, true, true>(p, input, codes, scales, status, outer, nullptr, nullptr, row, peaks, r, tid, size);
}

kernel void inkling_activation_swiglu_nvfp4(
        constant InkActivation &p [[buffer(0)]], device const ushort *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], device uint *outer [[buffer(5)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    threadgroup ushort row[1152];
    threadgroup uint peaks[32];
    ia_nv<false, true>(p, input, codes, scales, status, outer, nullptr, nullptr, row, peaks, r, tid, size);
}

// Diagnostic specialization exposes the decision inputs without burdening
// expert execution with additional buffers, branches or stores.
kernel void inkling_activation_nvfp4_control(
        constant InkActivation &p [[buffer(0)]], device const ushort *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], device uint *outer [[buffer(5)]],
        device uint *trace [[buffer(6)]], device uint *values [[buffer(7)]],
        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort row[2304];
    threadgroup uint peaks[8];
    ia_nv<true>(p, input, codes, scales, status, outer, trace, values, row, peaks, r, tid, 256);
}

template<bool CONTROL>
inline void ia_mx(constant InkActivation &p, device const ushort *input, device const uint *probe,
                  device uchar *codes, device uchar *scales, device atomic_uint *status,
                  device uint *values, uint2 group, uint lane) {
    if (group.y >= p.rows || group.x >= p.width / 32) return;
    const uint j = group.y * p.width + group.x * 32 + lane;
    uint raw = 0;
    if (ia_active(p, group.y)) raw = CONTROL ? probe[j] : uint(input[j]) << 16;
    const uint x = raw & 0x7fffffffu;
    const uint peak = simd_max(x);
    if (peak >= 0x7f800000u) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            scales[j / 32] = 0;
        }
        codes[j] = 0;
        return;
    }
    const uint product = ia_mul(peak, 0x3b124925u); // RN(1/448)
    const uint e = product <= 0x00400000u ? 0 : min(254u, (product + 0x7fffffu) >> 23);
    const uint code = ia_e4(ia_mul(x, (254u - e) << 23));
    // Scaling by a power of two can only overflow at unbiased exponent
    // (code >> 3) - 7 + e - 127 >= 128. E4M3 subnormals cannot overflow.
    if ((code >> 3) + e >= 262u) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    if (lane == 0) scales[j / 32] = uchar(e);
    codes[j] = uchar(code | ((raw >> 24) & 128u));
    if (CONTROL) {
        const uint unit = e == 0 ? 0x00400000u : e << 23;
        values[j] = ia_mul(ia_decode4(code), unit) | (raw & 0x80000000u);
    }
}

kernel void inkling_activation_mxfp8(
        constant InkActivation &p [[buffer(0)]], device const ushort *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    ia_mx<false>(p, input, nullptr, codes, scales, status, nullptr, group, lane);
}

// The successor of 448 is not representable in BF16. Probe that rounding
// boundary with F32 bits in isolation, never by changing the producer dtype.
kernel void inkling_activation_mxfp8_control(
        constant InkActivation &p [[buffer(0)]], device const uint *input [[buffer(1)]],
        device uchar *codes [[buffer(2)]], device uchar *scales [[buffer(3)]],
        device atomic_uint *status [[buffer(4)]], device uint *values [[buffer(5)]],
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    ia_mx<true>(p, nullptr, input, codes, scales, status, values, group, lane);
}
