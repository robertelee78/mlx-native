#ifndef MLX_INKLING_EXPERT_H
#define MLX_INKLING_EXPERT_H
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct InkExpert {
    uint valid[4], stride, rows, k, n, slots, experts, split, slotted, single;
    uchar bank[128];
};

inline bool ie_active(constant InkExpert &p, uint row) {
    return row < p.rows && row % p.stride < p.valid[row / p.stride];
}
inline void ie_error(device atomic_uint *status) {
    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
inline uint ie_mag(float x) { return as_type<uint>(x) & 0x7fffffffu; }
inline bool ie_finite(float x) { return ie_mag(x) < 0x7f800000u; }
inline bool ie_factor(float x) {
    return as_type<uint>(x) < 0x7f800000u || ie_mag(x) == 0;
}
inline float ie_bf(ushort x) { return as_type<float>(uint(x) << 16); }
inline ushort ie_round(float x, device atomic_uint *status) {
    const uint bits = as_type<uint>(x);
    const ushort result = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    if (!ie_finite(x) || (result & 0x7fffu) >= 0x7f80u) {
        ie_error(status);
        return 0;
    }
    return result;
}

// The two W13 buffers split the interleaved output at its midpoint.
// Only the byte address depends on this split; factors follow column parity.
template<bool Panel>
inline device const uchar *ie_column(constant InkExpert &p, device const uchar *weights,
        device const uchar *up, uint phys, uint col, uint bytes) {
    const uint width = p.split ? p.n / 2 : p.n;
    if (Panel) {
        const bool second = col >= width;
        const uint local_col = second ? col - width : col;
        return (second ? up : weights) +
               (phys * width + (local_col & ~3u)) * bytes + (local_col & 3u);
    }
    return (p.split && (col & 1u) ? up : weights) +
           (phys * width + (p.split ? col / 2 : col)) * bytes;
}

// Encode E2M1 ×256 so the product with E4M3 ×2^-8 needs no rescale.
// Both the levels and every decoded pair fit exactly in half: nonzero
// magnitudes are in [2^-10, 2688], with at most six significant bits.
constexpr uint ie_level(uint c) {
    const uint m = c & 7u;
    return ((c & 8u) << 12u) | (m == 0 ? 0u : m == 1 ? 0x5800u : 0x5800u + (m << 9u));
}
constexpr uint ie_levels(uint hi, uint lo) { return (ie_level(hi) << 16u) | ie_level(lo); }
#define IE_FOUR(h, l) ie_levels(h, l), ie_levels(h, l+1), ie_levels(h, l+2), ie_levels(h, l+3)
#define IE_ROW(h) IE_FOUR(h, 0), IE_FOUR(h, 4), IE_FOUR(h, 8), IE_FOUR(h, 12)
static constant uint ie_pair_bits[256] = {
    IE_ROW(0), IE_ROW(1), IE_ROW(2), IE_ROW(3),
    IE_ROW(4), IE_ROW(5), IE_ROW(6), IE_ROW(7),
    IE_ROW(8), IE_ROW(9), IE_ROW(10), IE_ROW(11),
    IE_ROW(12), IE_ROW(13), IE_ROW(14), IE_ROW(15)
};
#undef IE_ROW
#undef IE_FOUR

inline half2 ie_panel_base(uchar byte, uchar scale, thread bool &bad) {
    bad |= scale >= 127;
    const half2 levels = as_type<half2>(ie_pair_bits[byte]);
    const half factor = as_type<half>(ushort((scale & 127u) << 7u));
    return levels * factor;
}

inline float2 ie_panel_pair(uchar byte, uchar scale, float outer, thread bool &bad) {
    return float2(ie_panel_base(byte, scale, bad)) * outer;
}

// Sum of ceil(hits/16) <= (8*128 + 15*128)/16.
struct InkPanelHits { uint bank, count, dst[16]; };
struct InkPanelMap { uint size; InkPanelHits tiles[184]; };
constant ushort ie_retry = 0x7fc1u;

inline bool ie_bounded(float x) { return x >= 0x1p-24f && x <= 0x1p24f; }

// The portable panel projection and the Metal 4 retry must use the same
// ordered fold, including exceptional inputs and gradual underflow.
// Float arithmetic can flush subnormal inputs or results even in precise
// mode. Only the exceptional exponent range needs the exact significand
// product. Round directly to binary32, including a carry out of bit 23.
inline float ie_mul(float x, float y) {
    const uint a = ie_mag(x), b = ie_mag(y), ea = a >> 23, eb = b >> 23;
    if ((ea && eb && ea + eb >= 128) || ea == 255 || eb == 255) return x * y;
    const uint sign = (as_type<uint>(x) ^ as_type<uint>(y)) & 0x80000000u;
    if (!a || !b) return as_type<float>(sign);
    const int power = int(max(ea, 1u) + max(eb, 1u)) - 300;
    const ulong product = ulong((a & 0x7fffffu) | (ea ? 0x800000u : 0u)) *
                                 ((b & 0x7fffffu) | (eb ? 0x800000u : 0u));
    const uint high = uint(product >> 32);
    const int lead = high ? 63 - int(clz(high)) : 31 - int(clz(uint(product)));
    const int shift = max(lead - 23, -149 - power);
    if (shift > 48) return as_type<float>(sign);
    uint m = uint(product >> shift);
    if (shift > 0) {
        const ulong mid = 1ul << (shift - 1);
        const ulong tail = product & ((mid << 1) - 1ul);
        m += uint(tail > mid || (tail == mid && (m & 1u)));
    }
    const uint exponent = uint(max(0, power + lead + 126));
    return as_type<float>(sign | ((exponent << 23) + m));
}

inline float ie_sigmoid(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

inline float ie_cap(float x, uint cap) {
    const uint a = ie_mag(x), e = a >> 23;
    // In this range tanh is the identity at F32 precision. Preserve the
    // rounded subnormal quotient before multiplying the cap back in.
    if (e <= (cap == 4 ? 2u : 5u)) {
        const uint m = e ? ((a & 0x7fffffu) | 0x800000u) << (e - 1) : a;
        const uint q = m / cap, rem = (m % cap) * 2;
        const uint rounded = q + uint(rem > cap || (rem == cap && (q & 1u)));
        return ie_mul(as_type<float>((as_type<uint>(x) & 0x80000000u) | rounded), float(cap));
    }
    return precise::tanh(precise::divide(x, float(cap))) * float(cap);
}

inline ushort ie_mid(device const ushort *w13, uint i, device atomic_uint *status) {
    const float gate = ie_bf(w13[i * 2]), up = ie_bf(w13[i * 2 + 1]);
    if (!ie_finite(gate) || !ie_finite(up)) { ie_error(status); return 0; }
    const float gated = ie_mul(ie_cap(gate, 4), ie_sigmoid(gate));
    return ie_round(ie_mul(gated, ie_cap(up, 25)), status);
}

// When cancellation could produce a subnormal (or a subnormal addend
// could affect rounding), sum in units 2^32 larger. A subnormal result is
// already an integral number of binary32 minimum steps.
inline float ie_lift(float v) {
    const uint bits = as_type<uint>(v);
    if (ie_mag(v) >= 0x800000u) return as_type<float>(bits + (32u << 23));
    const float scaled = float(ie_mag(v)) * 0x1p-117f;
    return as_type<float>(as_type<uint>(scaled) | (bits & 0x80000000u));
}
inline float ie_add(float a, float b) {
    const uint magnitude = max(ie_mag(a), ie_mag(b));
    if (magnitude >= (27u << 23) || magnitude == 0) return a + b;
    const float lifted = ie_lift(a) + ie_lift(b);
    const uint bits = as_type<uint>(lifted), e = ie_mag(lifted) >> 23;
    if (e > 32) return as_type<float>(bits - (32u << 23));
    if (!e) return lifted;
    return as_type<float>((bits & 0x80000000u) | (((bits & 0x7fffffu) | 0x800000u) >> (33u - e)));
}

inline float ie_e4(uint code) {
    const uint e = (code & 127u) >> 3, m = code & 7u;
    const uint magnitude = e ? ((e + 120u) << 23) | (m << 20)
                             : as_type<uint>(float(m) * 0.001953125f);
    return as_type<float>(magnitude | ((code & 128u) << 24));
}
inline float ie_nv_base(uint code, uint scale) {
    constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float value = (code & 8u) ? -levels[code & 7u] : levels[code & 7u];
    return value * ie_e4(scale);
}

inline float ie_nv(uint code, uint scale, float outer, thread bool &bad) {
    const float decoded = ie_mul(ie_nv_base(code, scale), outer);
    bad |= scale >= 127 || !ie_finite(decoded);
    return decoded;
}

// Fuse ordinary steps. If a nonzero product might consume or produce a
// subnormal, or the running sum is subnormal, round the product separately
// before adding. Cancellation can also flush a fused result to zero, so a
// tiny result from a nonzero sum needs the same two-rounding path.
inline float ie_ordered_mac(float x, float w, float sum) {
    const uint a = ie_mag(x), b = ie_mag(w), c = ie_mag(sum);
    const bool tiny_product = a && b &&
        (min(a, b) < 0x800000u || (a >> 23) + (b >> 23) < 128u);
    if (!tiny_product && (!c || c >= 0x800000u)) {
        const float next = fma(x, w, sum);
        if (!c || ie_mag(next) >= 0x800000u) return next;
    }
    return ie_add(sum, ie_mul(x, w));
}

// Only lane zero consumes the result. Keep the four surviving partials
// intact while gathering them for the final left-to-right additions.
inline float ie_ordered_sum(float lo, float hi) {
    float x = ie_add(lo, hi);
    for (ushort step = 16; step >= 4; step >>= 1)
        x = ie_add(x, simd_shuffle_xor(x, step));
    float sum = x;
    for (ushort i = 1; i < 4; ++i) sum = ie_add(sum, simd_shuffle(x, i));
    return sum;
}

inline float ie_pair_sum(float2 v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    float s = v.x + v.y;
    s += simd_shuffle_xor(s, 4);
    const float a = simd_shuffle(s, 1);
    const float b = simd_shuffle(s, 2);
    const float c = simd_shuffle(s, 3);
    return ((s + a) + b) + c;
}

// Outside the normal lattice, evaluate each dot in original K order,
// including gradual underflow and cancellation at every fold.
template<bool Panel, bool Factored = false, bool Direct = false, typename Pairs>
inline float ie_unbounded_dot(uint k, device const uchar *w, float factor,
        Pairs x, uint lane, thread bool &bad, float outer = 1.f) {
    constexpr uint stride = Panel ? 4 : 1;
    float result = 0;
    for (uint base = 0; base < k; base += 2048) {
        float lo = 0, hi = 0;
        const uint end = min(base + 2048, k);
        for (uint i = base + lane; i < end; i += 32) {
            device const uchar *block = w + (i / 64) * 36 * stride;
            const uint sub = ((i / 16) & 3u) * 8 + (i & 7u);
            const uint code = block[(4 + sub) * stride] >> ((i & 8u) / 2);
            const float weight = ie_nv(code, block[(sub / 8) * stride], factor, bad);
            float value;
            if constexpr (Direct) value = x[i];
            else value = x[(i / 64) * 32 + sub][(i >> 3) & 1u];
            if constexpr (Factored) {
                value = ie_mul(value, outer);
                bad |= !ie_finite(value);
            }
            if (i & 32u) hi = ie_ordered_mac(value, weight, hi);
            else lo = ie_ordered_mac(value, weight, lo);
        }
        result = ie_add(result, ie_ordered_sum(lo, hi));
    }
    return result;
}
#endif
