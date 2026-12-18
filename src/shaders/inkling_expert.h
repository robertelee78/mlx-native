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
#endif
