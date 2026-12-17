#ifndef MLX_INKLING_EXPERT_H
#include "inkling_expert.h"
#endif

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
inline float ie_sum(float x) {
    for (ushort step = 16; step; step >>= 1)
        x = ie_add(x, simd_shuffle_xor(x, step));
    return x;
}
inline float ie_sigmoid(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// BF16 values with exponent in [-56,56] are multiples of 2^-63 and
// smaller than 2^57. Their products and all rounded partials are on the
// 2^-126 lattice; even 2304 terms cannot overflow. Retry the entire
// SIMD reduction for exceptional inputs, including nonzero subnormals.
// Encode [-56,56] as [0,112]. Unsigned wrap rejects smaller nonzero
// magnitudes too. Zero of either sign is safe.
inline uint ie_router_range(ushort bits) {
    const uint mag = bits & 0x7fffu;
    return mag ? (mag >> 7) - 71u : 0u;
}

kernel void inkling_expert_router(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const ushort *x [[buffer(2)]], device const ushort *router [[buffer(3)]],
        device float *logits [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (g.x >= p.n || g.y >= p.rows) return;
    float sum = 0;
    if (ie_active(p, g.y)) {
        uint range = 0;
#pragma unroll(24)
        for (uint j = lane; j < p.k; j += 32) {
            const ushort a = x[g.y * p.k + j], b = router[g.x * p.k + j];
            range = max(range, max(ie_router_range(a), ie_router_range(b)));
            // The product of two in-range BF16 values is exact in F32.
            sum = fma(float(as_type<bfloat>(a)), float(as_type<bfloat>(b)), sum);
        }
        if (simd_any(range > 112u)) {
            sum = 0;
            for (uint j = lane; j < p.k; j += 32)
                sum = ie_add(sum, ie_mul(ie_bf(x[g.y * p.k + j]), ie_bf(router[g.x * p.k + j])));
            sum = ie_sum(sum);
        } else {
            for (ushort step = 16; step; step >>= 1)
                sum += simd_shuffle_xor(sum, step);
        }
    }
    if (!lane) {
        if (!ie_finite(sum)) ie_error(status);
        logits[g.y * p.n + g.x] = ie_finite(sum) ? sum : 0.0f;
    }
}

// Finite floats in ascending order, both zeros equal; zero key means absent.
inline uint ie_order(float v) {
    const uint bits = ie_mag(v) ? as_type<uint>(v) : 0u;
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}
kernel void inkling_expert_top8(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const float *logits [[buffer(2)]], device const float *bias [[buffer(3)]],
        device uint *ids [[buffer(4)]], device float *weights [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    const bool live = ie_active(p, row);
    float scores[4] = {};
    uint keys[4] = {};
    bool bad = false;
    for (uint i = 0; i < 4; ++i) {
        const uint id = i * 32 + lane;
        if (!live || id >= p.n) continue;
        const float x = logits[row * p.n + id];
        scores[i] = ie_sigmoid(x);
        const float rank = ie_add(scores[i], bias[id]);
        bad |= !ie_finite(x) || !ie_finite(rank);
        keys[i] = ie_order(rank);
    }
    const bool failed = simd_any(bad);
    if (!live || failed) {
        if (failed && !lane) ie_error(status);
        if (lane < 8) { ids[row * 8 + lane] = 0; weights[row * 8 + lane] = 0; }
        return;
    }
    float total = 0, selected = 0;
    for (uint slot = 0; slot < 8; ++slot) {
        uint index = 0;
        for (uint i = 1; i < 4; ++i) if (keys[i] > keys[index]) index = i;
        const uint best = simd_max(keys[index]);
        const uint id = simd_min(keys[index] == best ? index * 32 + lane : 128u);
        const float score = simd_shuffle(scores[index], ushort(id & 31u));
        if ((id & 31u) == lane) keys[index] = 0;
        if (lane == slot) { ids[row * 8 + slot] = id; selected = score; }
        total = ie_add(total, score);
    }
    if (lane < 8) weights[row * 8 + lane] = precise::divide(selected, total + 1e-20f) * 8.0f;
}

// The first eight lanes compute their rank in increasing expert id. Reject
// duplicate/out-of-range ids before indexing a bank, even for direct callers.
inline uint ie_rank(device const uint *ids, uint lane, thread uint &id) {
    id = lane < 8 ? ids[lane] : 128u;
    uint rank = 0;
    bool bad = id >= 128;
    for (ushort i = 0; i < 8; ++i) {
        const uint other = simd_shuffle(id, i);
        bad |= (other == id && i != lane);
        rank += uint(other < id);
    }
    return simd_any(lane < 8 && bad) ? 128u : rank;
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
inline float ie_nv_normal(uint code, uint scale, float outer, thread bool &bad) {
    bad |= scale >= 127;
    // Shift E2M1 and E4M3 into the low exponent fields of binary16,
    // keeping each sign. Even exponent-zero fractions map exactly: the
    // biases leave factors 2^-14 and 2^-8 respectively. Widen both
    // halves BEFORE multiplying; only the final outer product rounds.
    const ushort level = ushort(((code & 7u) << 9u) | ((code & 8u) << 12u));
    const ushort block = ushort(((scale & 127u) << 7u) | ((scale & 128u) << 8u));
    const float2 pair = float2(as_type<half2>(ushort2(level, block)));
    return (pair.x * pair.y) * (outer * 0x1p22f);
}
inline float ie_nv(uint code, uint scale, float outer, thread bool &bad) {
    const float decoded = ie_mul(ie_nv_base(code, scale), outer);
    bad |= scale >= 127 || !ie_finite(decoded);
    return decoded;
}
inline float ie_mx(uint code, uint scale, thread bool &bad) {
    const float factor = as_type<float>(scale ? scale << 23 : 0x400000u);
    const float decoded = ie_mul(ie_e4(code), factor);
    bad |= scale == 255 || (code & 127u) == 127 || !ie_finite(decoded);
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

// Bounded paths have a normal lattice even after cancellation. Keep
// the same tree without emulating gradual underflow at each addition.
inline float ie_normal_sum(float lo, float hi) {
    float s = lo + hi;
    s += simd_shuffle_xor(s, 16);
    s += simd_shuffle_xor(s, 8);
    s += simd_shuffle_xor(s, 4);
    const float a = simd_shuffle(s, 1);
    const float b = simd_shuffle(s, 2);
    const float c = simd_shuffle(s, 3);
    return ((s + a) + b) + c;
}

// Paired lanes hold K positions eight apart. Preserve the same K tree
// for a single staged activation and for a tile of grouped expert hits.
inline float2 ie_weight_pair(device const uchar *block, uint lane, float outer,
        thread bool &bad) {
    const uint byte = block[4 + lane];
    const uint scale = block[lane / 8];
    bad |= scale >= 127;
    const ushort2 code = ushort2(byte, byte >> 4);
    const ushort2 bits = ((code & 7u) << 9u) | ((code & 8u) << 12u);
    const float2 levels = float2(as_type<half2>(bits));
    const float factor = float(as_type<half>(ushort((scale & 127u) << 7u)));
    return (levels * factor) * (outer * 0x1p22f);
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

// Load four adjacent output columns together for panel banks.
template<bool Panel>
inline void ie_four_weights(device const uchar *thread *bank, uint b, uint lane,
        thread const float *sf, thread float2 *weight, thread bool &bad) {
    if (Panel) {
        device const uchar4 *block = (device const uchar4 *)bank[0] + b * 36;
        const uchar4 bytes = block[4 + lane], scales = block[lane / 8];
        for (uint c = 0; c < 4; ++c)
            weight[c] = ie_panel_pair(bytes[c], scales[c], sf[c], bad);
    } else {
        for (uint c = 0; c < 4; ++c)
            weight[c] = ie_weight_pair(bank[c] + b * 36, lane, sf[c], bad);
    }
}

// One SIMD group per output channel and sorted slot. Unordered tiles reuse
// the decoded weight across equal expert hits without requiring that rows
// agree on routing. The tile can cross lane boundaries and end in padding.
template<bool NV, uint M, bool Ordered, bool Single, bool Panel>
inline void ie_project(constant InkExpert &p, device atomic_uint *status,
        device const uchar *codes, device const uchar *scales, device const float *outer,
        device const uchar *weights, device const float *factors, device const uchar *up,
        device const float *up_factors, device const uint *ids, device ushort *out,
        uint3 g, uint lane, threadgroup float *staged, uint tid, uint threads) {
    const uint token = Single ? 0 : g.y;
    const uint hit = token * p.slots + g.z;
    if (NV && Ordered && M == 1) {
        // All columns of one row and sorted slot in this group share
        // the same activation (the sorted slot for W2, broadcast for W13).
        // Even the final partial tile participates before any lane returns.
        const uint row = p.slotted ? hit : token;
        // Padded rows must not read or validate an inactive scale.
        const float factor = (Single || ie_active(p, token)) ? outer[row] : 0.0f;
        if (factor >= 0x1p-24f && factor <= 0x1p24f) {
            bool invalid = false;
            for (uint k = tid; k < p.k; k += threads) {
                const uint j = row * p.k + k;
                const uint code = codes[j / 2] >> ((j & 1u) * 4);
                staged[k] = ie_nv_normal(code, scales[j / 16], factor, invalid);
            }
            if (simd_any(invalid) && !lane) ie_error(status);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        g.x = g.x * (threads / 32) + tid / 32;
    }
    if (g.x >= p.n || g.y * M >= p.rows || g.z >= p.slots) return;
    const bool use_up = p.split && (g.x & 1u);
    const uint bytes = NV ? (p.k / 64) * 36 : (p.k / 32) * 33;
    constexpr uint stride = Panel ? 4 : 1;
    uint physical[M], input[M];
    float sf[M] = {}, af[M] = {}, sum[M] = {};
    bool bad = false, any_live = false;
    for (uint i = 0; i < M; ++i) {
        const uint row = g.y * M + i;
        physical[i] = 128;
        if (row >= p.rows) continue;
        const uint slot = row * p.slots + g.z;
        if (!ie_active(p, row)) {
            if (!lane) out[slot * p.n + g.x] = 0;
            continue;
        }
        uint id = p.single;
        if (p.slots == 8) {
            uint current;
            const uint rank = ie_rank(ids + row * 8, lane, current);
            id = simd_min(rank == g.z ? current : 128u);
        }
        if (id >= 128 || p.bank[id] >= p.experts) {
            if (!lane) { ie_error(status); out[slot * p.n + g.x] = 0; }
            continue;
        }
        any_live = true;
        physical[i] = p.bank[id];
        input[i] = p.slotted ? slot : row;
        if (NV) {
            sf[i] = use_up ? up_factors[physical[i]] : factors[physical[i]];
            af[i] = outer[input[i]];
            bad |= !ie_factor(sf[i]) || !ie_factor(af[i]);
        }
    }
    if (!any_live) return;
    // Both factors are common to a whole dot. In this range, a nonzero
    // E2M1 × E4M3 value (at least 2^-10) decodes to at least 2^-34.
    // Hence both F32 operands are multiples of 2^-57, and every product,
    // rounded partial and cancellation is a multiple of 2^-114. No tiny
    // intermediate is possible. A fused zero means exact cancellation.
    // Even 2304 products of the largest magnitudes sum to less than 2^84.
    if (NV && Ordered && M == 1 && sf[0] >= 0x1p-24f && sf[0] <= 0x1p24f &&
            af[0] >= 0x1p-24f && af[0] <= 0x1p24f) {
        device const uchar *w = ie_column<Panel>(p, weights, up, physical[0], g.x, bytes);
        // Each packed byte owns K lanes eight apart. Adjacent groups
        // of eight lanes cover successive 16-wide scale blocks.
        const uint group = lane / 8;
        const uint sub = group * 16 + (lane & 7u);
        float result = 0;
        for (uint base = 0; base < p.k; base += 2048) {
            float2 pair = 0;
            const uint end = min(base + 2048, p.k);
            for (uint k = base + sub; k < end; k += 64) {
                device const uchar *block = w + (k / 64) * 36 * stride;
                const float2 weight = Panel
                    ? ie_panel_pair(block[(4 + lane) * stride], block[(lane / 8) * stride], sf[0], bad)
                    : ie_weight_pair(block, lane, sf[0], bad);
                pair = fma(float2(staged[k], staged[k + 8]), weight, pair);
            }
            result += ie_pair_sum(pair);
        }
        if (simd_any(bad) && !lane) ie_error(status);
        if (!lane) out[hit * p.n + g.x] = ie_round(result, status);
        return;
    }
    // In an ordinary MX block both scales are powers in [-47,47].
    // E4M3 values are multiples of 2^-9 below 2^9 in magnitude, so
    // products lie on a 2^-112 lattice and a 2304-term sum stays below
    // 2^124. Retry the entire SIMD dot with gradual underflow if any
    // block is outside these bounds; do not publish speculative faults.
    if (!NV && Ordered && M == 1) {
        device const uchar *w = ie_column<Panel>(p, weights, up, physical[0], g.x, bytes);
        const uint offset = input[0] * p.k;
        bool retry = false, invalid = false;
        float result = 0;
        for (uint base = 0; base < p.k; base += 2048) {
            float lo = 0, hi = 0;
            const uint end = min(base + 2048, p.k);
            for (uint k = base + lane; k < end; k += 32) {
                device const uchar *block = w + (k / 32) * 33;
                const uint sw = block[0], sx = scales[(offset + k) / 32];
                const uint cw = block[1 + lane], cx = codes[offset + k];
                retry |= sw - 80u > 94u || sx - 80u > 94u;
                invalid |= (cw & 127u) == 127u || (cx & 127u) == 127u;
                // E4M3 exponent and fraction occupy the low four exponent
                // and high three fraction bits of binary16. Its bias is
                // eight higher, including at exponent zero. Widen before
                // restoring the two powers of two; no half arithmetic.
                const ushort2 code = ushort2(cw, cx);
                const ushort2 bits = ((code & 127u) << 7u) | ((code & 128u) << 8u);
                const float2 decoded = float2(as_type<half2>(bits));
                const float weight = decoded.x * as_type<float>((sw + 8u) << 23);
                const float x = decoded.y * as_type<float>((sx + 8u) << 23);
                if (k & 32u) hi = fma(x, weight, hi);
                else lo = fma(x, weight, lo);
            }
            result += ie_normal_sum(lo, hi);
        }
        if (!simd_any(retry)) {
            if (simd_any(invalid) && !lane) ie_error(status);
            if (!lane) out[hit * p.n + g.x] = ie_round(result, status);
            return;
        }
    }
    // Each SIMD32 lane owns two independent chains in an ordered chunk.
    // A final 32-wide half block leaves the other chain untouched.
    const uint chunk = Ordered ? 2048u : p.k;
    for (uint base = 0; base < p.k; base += chunk) {
        const uint end = min(base + chunk, p.k);
        float lo[M] = {}, hi[M] = {};
        for (uint k = base + lane; k < end; k += 32) {
            uint previous = 128;
            float weight = 0;
            for (uint i = 0; i < M; ++i) {
                if (physical[i] >= 128) continue;
                if (physical[i] != previous) {
                    device const uchar *w = ie_column<Panel>(p, weights, up, physical[i], g.x, bytes);
                    if (NV) {
                        device const uchar *block = w + (k / 64) * 36 * stride;
                        const uint group = (k / 16) & 3u;
                        const uint pair = block[(4 + group * 8 + (k & 7u)) * stride];
                        weight = ie_nv(pair >> ((k & 8u) / 2), block[group * stride], sf[i], bad);
                    } else {
                        device const uchar *block = w + (k / 32) * 33;
                        weight = ie_mx(block[1 + lane], block[0], bad);
                    }
                    previous = physical[i];
                }
                const uint j = input[i] * p.k + k;
                const float x = NV ? ie_nv(uint(codes[j / 2]) >> (4 * (j & 1u)), scales[j / 16], af[i], bad)
                                   : ie_mx(codes[j], scales[j / 32], bad);
                if (!Ordered) sum[i] = ie_add(sum[i], ie_mul(x, weight));
                else if (k & 32u) hi[i] = ie_ordered_mac(x, weight, hi[i]);
                else lo[i] = ie_ordered_mac(x, weight, lo[i]);
            }
        }
        if (Ordered) {
            for (uint i = 0; i < M; ++i) {
                if (physical[i] >= 128) continue;
                const float partial = ie_ordered_sum(lo[i], hi[i]);
                if (!lane) sum[i] = ie_add(sum[i], partial);
            }
        }
    }
    if (simd_any(bad) && !lane) ie_error(status);
    for (uint i = 0; i < M; ++i) {
        if (physical[i] >= 128) continue;
        const uint slot = (g.y * M + i) * p.slots + g.z;
        const float value = Ordered ? sum[i] : ie_sum(sum[i]);
        if (!lane) out[slot * p.n + g.x] = ie_round(value, status);
    }
}

#define IE_PROJECT(NAME, NV, M, ORDERED, SINGLE, PANEL) \
kernel void NAME(constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]], \
        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
        device const float *outer [[buffer(4)]], device const uchar *weights [[buffer(5)]], \
        device const float *factors [[buffer(6)]], device const uchar *up [[buffer(7)]], \
        device const float *up_factors [[buffer(8)]], device const uint *ids [[buffer(9)]], \
        device ushort *out [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
        uint3 size [[threads_per_threadgroup]]) { \
    threadgroup float staged[(NV && M == 1 && ORDERED) ? 2304 : 1]; \
    ie_project<NV, M, ORDERED, SINGLE, PANEL>(p, status, codes, scales, outer, weights, factors, up, up_factors, \
                               ids, out, g, lane, staged, tid, size.x); \
}
IE_PROJECT(inkling_expert_nvfp4_mv, true, 1, false, true, false)
IE_PROJECT(inkling_expert_nvfp4_mm, true, 4, false, false, false)
IE_PROJECT(inkling_expert_mxfp8_mv, false, 1, false, true, false)
IE_PROJECT(inkling_expert_mxfp8_mm, false, 4, false, false, false)
IE_PROJECT(inkling_expert_nvfp4_ordered_mv, true, 1, true, true, false)
IE_PROJECT(inkling_expert_nvfp4_ordered_mm, true, 1, true, false, false)
IE_PROJECT(inkling_expert_mxfp8_ordered_mv, false, 1, true, true, false)
IE_PROJECT(inkling_expert_mxfp8_ordered_mm, false, 1, true, false, false)
IE_PROJECT(inkling_expert_panel_mixed, true, 1, true, false, true)
#undef IE_PROJECT

// Compact logical-expert tiles for fully active ordered W13/W2 batches.
// One entry per four hits, at most one per hit. Destinations are slots
// in logical-id order; retain the original score-order IDs for reduction.
struct InkHits { uint bank, count, dst[4]; };
struct InkMap { uint size; InkHits tiles[1024]; };

struct InkRank { uchar rank[128][128]; uint start[128]; };

template<uint Hits, typename Map>
inline void ie_map(constant InkExpert &p, device atomic_uint *status,
        device const uint *ids, device Map &map, uint i, threadgroup InkRank &s) {
    for (uint id = 0; id < 128; ++id) s.rank[id][i] = 0;
    if (i < p.rows) {
        device const uint *row = ids + i * 8;
        for (uint j = 0; j < 8; ++j) {
            const uint id = row[j];
            if (id >= 128 || p.bank[id] >= p.experts || s.rank[id][i]) {
                ie_error(status);
                continue;
            }
            uint slot = 0;
            for (uint k = 0; k < 8; ++k) slot += uint(row[k] < id);
            s.rank[id][i] = uchar(slot + 1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count = 0;
    for (uint j = 0; j < p.rows; ++j) count += uint(s.rank[i][j] != 0);
    s.start[i] = (count + Hits - 1) / Hits;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        uint total = 0;
        for (uint j = 0; j < 128; ++j) {
            const uint n = s.start[j];
            s.start[j] = total;
            total += n;
        }
        map.size = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = 0;
    for (uint j = 0; j < p.rows; ++j) {
        const uint one = s.rank[i][j];
        if (!one) continue;
        device auto &tile = map.tiles[s.start[i] + n / Hits];
        if (n % Hits == 0) {
            tile.bank = p.bank[i];
            tile.count = min(Hits, count - n);
        }
        tile.dst[n % Hits] = j * 8 + one - 1;
        ++n;
    }
}

kernel void inkling_expert_mxfp8_gather(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const uint *ids [[buffer(9)]], device InkMap &map [[buffer(11)]],
        uint i [[thread_index_in_threadgroup]]) {
    threadgroup InkRank s;
    ie_map<4>(p, status, ids, map, i, s);
}

kernel void inkling_expert_nvfp4_gather(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
        device const float *outer [[buffer(4)]], device const uint *ids [[buffer(9)]],
        device InkMap &map [[buffer(11)]], device packed_float2 *prepared [[buffer(12)]],
        uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup InkRank s;
    if (g.y != 0) {
        // Decode each unique source row once, not once per hit or column.
        // Pair the two K positions sharing a byte in the weight bank.
        const uint j = g.x * 128 + i;
        if (j >= p.k / 2) return;
        const uint row = g.y - 1;
        const uint at = row * p.k + (j / 8) * 16 + (j & 7u);
        const uint scale = scales[at / 16];
        const uint shift = (at & 1u) * 4;
        const float factor = outer[row];
        bool bad = !ie_factor(factor);
        const float x = ie_nv(codes[at / 2] >> shift, scale, factor, bad);
        const float y = ie_nv(codes[at / 2 + 4] >> shift, scale, factor, bad);
        prepared[row * (p.k / 2) + j] = packed_float2(x, y);
        if (bad) ie_error(status);
        return;
    }
    if (!g.x) ie_map<4>(p, status, ids, map, i, s);
}

// Outside the normal lattice, evaluate each dot in original K order,
// including gradual underflow and cancellation at every fold.
template<bool Panel, bool Factored = false, typename Pairs>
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
            float value = x[(i / 64) * 32 + sub][(i >> 3) & 1u];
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

// Pair positions eight apart, just like the ordered panel. Keep the
// common block scale, but defer the F32 row factor until the consumer.
kernel void inkling_expert_tensor_gather(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
        device const uint *ids [[buffer(9)]], device InkPanelMap &map [[buffer(11)]],
        device half2 *prepared [[buffer(12)]], uint2 g [[threadgroup_position_in_grid]],
        uint i [[thread_index_in_threadgroup]]) {
    threadgroup InkRank tmp;
    if (!g.y) {
        if (!g.x) ie_map<16>(p, status, ids, map, i, tmp);
        return;
    }
    const uint j = g.x * 128 + i;
    if (j >= p.k / 2) return;
    const uint row = g.y - 1, at = row * p.k + (j / 8) * 16 + (j & 7u);
    const uint scale = scales[at / 16], shift = (at & 1u) * 4;
    const uint a = codes[at / 2] >> shift, b = codes[at / 2 + 4] >> shift;
    bool bad = false;
    prepared[row * (p.k / 2) + j] = ie_panel_base((a & 15u) | (b << 4), scale, bad);
    if (bad) ie_error(status);
}

// Independent columns share an activation load, not an accumulator. Each
// has the same 2048-element split, left-to-right FMAs and final fold.
template<uint First, uint Count, uint Columns>
inline void ie_repair_chunk(device const half2 *input, device const uchar *thread *bank,
        float factor, thread const float *sf, uint lane, thread bool &bad, thread float *result) {
    float2 sum[Columns] = {};
#pragma unroll 4
    for (uint pos = First; pos < First + Count; ++pos) {
        const float2 x = float2(input[pos * 32 + lane]) * factor;
        for (uint j = 0; j < Columns; ++j) {
            device const uchar *block = bank[j] + pos * 144;
            const float2 w = ie_panel_pair(block[16 + 4 * lane], block[4 * (lane / 8)], sf[j], bad);
            sum[j] = fma(x, w, sum[j]);
        }
    }
    for (uint j = 0; j < Columns; ++j) result[j] += ie_pair_sum(sum[j]);
}

template<uint Columns>
inline void ie_repair_columns(constant InkExpert &p, device atomic_uint *status,
        device const uchar *weights, device const uchar *up, device ushort *out,
        device const half2 *input, float factor, float gate, float upper,
        uint phys, uint base, uint lane, thread uint &flags) {
    device const uchar *bank[Columns];
    uint at[Columns];
    float sf[Columns], result[Columns] = {};
    bool bad = !ie_factor(factor);
    for (uint j = 0; j < Columns; ++j) {
        at[j] = base + ctz(flags);
        flags &= flags - 1;
        bank[j] = ie_column<true>(p, weights, up, phys, at[j] % p.n, p.k / 64 * 36);
        sf[j] = (at[j] & 1u) ? upper : gate;
        bad |= !ie_factor(sf[j]);
    }
    // Pairs are admitted only if both scales are bounded. Otherwise each
    // column selects its own arithmetic, including a mixed gate/up pair.
    if (Columns == 1 && (!ie_bounded(factor) || !ie_bounded(sf[0]))) {
        result[0] = ie_unbounded_dot<true, true>(p.k, bank[0], sf[0], input, lane, bad, factor);
    } else if (p.split) {
        ie_repair_chunk<0, 32, Columns>(input, bank, factor, sf, lane, bad, result);
        ie_repair_chunk<32, 4, Columns>(input, bank, factor, sf, lane, bad, result);
    } else {
        ie_repair_chunk<0, 18, Columns>(input, bank, factor, sf, lane, bad, result);
    }
    if (simd_any(bad) && !lane) ie_error(status);
    if (!lane) for (uint j = 0; j < Columns; ++j) out[at[j]] = ie_round(result[j], status);
}

// Walk the same 16-hit tiles as the tensor producer. Adjacent SIMD groups
// revisit the same bank and 32 columns for different hits. Each group owns
// one row of that tile and reads all in-band retry flags before writing.
kernel void inkling_expert_tensor_repair(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const float *outer [[buffer(4)]], device const uchar *weights [[buffer(5)]],
        device const float *factors [[buffer(6)]], device const uchar *up [[buffer(7)]],
        device const float *up_factors [[buffer(8)]], device ushort *out [[buffer(10)]],
        device const InkPanelMap &map [[buffer(11)]], device const half2 *prepared [[buffer(12)]],
        uint2 g [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (g.y >= map.size) return;
    device const InkPanelHits &tile = map.tiles[g.y];
    const uint simd = g.x / 32, hit = simd % 16, col = (simd / 16) * 32;
    if (hit >= tile.count || col >= p.n) return;
    const uint slot = tile.dst[hit], phys = tile.bank;
    const uint base = slot * p.n + col;
    uint flags = simd_or(out[base + lane] == ie_retry ? 1u << lane : 0u);
    if (!flags) return;
    const uint row = p.slotted ? slot : slot / 8;
    const float factor = outer[row], gate = factors[phys];
    const float upper = p.split ? up_factors[phys] : gate;
    device const half2 *input = prepared + row * (p.k / 2);
    if (p.split && ie_bounded(factor) && ie_bounded(gate) && ie_bounded(upper)) {
        while (popcount(flags) >= 2u)
            ie_repair_columns<2>(p, status, weights, up, out, input, factor, gate, upper,
                                 phys, base, lane, flags);
    }
    while (flags)
        ie_repair_columns<1>(p, status, weights, up, out, input, factor, gate, upper,
                             phys, base, lane, flags);
}

// Fully ordered top-eight NV matvec. Stage adjacent pairs in the same
// layout as the packed weight bytes. Each SIMD reuses one such pair
// across eight columns; even the final SIMD must help stage the row.
template<bool Panel>
inline void ie_row8(constant InkExpert &p, device atomic_uint *status,
        device const uchar *codes, device const uchar *scales, device const float *outer,
        device const uchar *weights, device const float *factors, device const uchar *up,
        device const float *up_factors, device const uint *ids, device ushort *out,
        uint3 g, uint lane, uint tid, uint3 size, threadgroup float2 *staged) {
    constexpr uint C = 8;
    const uint row = p.slotted ? g.z : 0;
    const uint base_col = (g.x * (size.x / 32) + tid / 32) * C;
    uint current;
    const uint rank = ie_rank(ids, lane, current);
    const uint id = simd_min(rank == g.z ? current : 128u);
    if (id >= 128 || p.bank[id] >= p.experts) {
        if (!lane) ie_error(status);
        return;
    }
    const float factor = outer[row];
    const bool bounded = factor >= 0x1p-24f && factor <= 0x1p24f;
    bool bad = !ie_factor(factor);
    for (uint j = tid; j < p.k / 2; j += size.x) {
        const uint at = row * p.k + (j / 8) * 16 + (j & 7u);
        const uint scale = scales[at / 16];
        const uint shift = (at & 1u) * 4;
        const uint a = codes[at / 2] >> shift, b = codes[at / 2 + 4] >> shift;
        const float x = bounded ? ie_nv_normal(a, scale, factor, bad) : ie_nv(a, scale, factor, bad);
        const float y = bounded ? ie_nv_normal(b, scale, factor, bad) : ie_nv(b, scale, factor, bad);
        staged[j] = float2(x, y);
    }
    if (simd_any(bad) && !lane) ie_error(status);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base_col >= p.n) return;
    out += g.z * p.n + base_col;
    const uint phys = p.bank[id];
    device const uchar *bank[C];
    float sf[C];
    bool normal = bounded;
    for (uint i = 0; i < C; ++i) {
        const uint col = base_col + i;
        const bool upper = p.split && (col & 1u);
        bank[i] = ie_column<Panel>(p, weights, up, phys, col, (p.k / 64) * 36);
        sf[i] = (upper ? up_factors : factors)[phys];
        bad |= !ie_factor(sf[i]);
        normal &= sf[i] >= 0x1p-24f && sf[i] <= 0x1p24f;
    }
    if (!normal) {
        for (uint c = 0; c < C; ++c) {
            const float y = ie_unbounded_dot<Panel>(p.k, bank[c], sf[c], staged, lane, bad);
            if (!lane) out[c] = ie_round(y, status);
        }
    } else {
        float result[C] = {};
        for (uint base = 0; base < p.k / 64; base += 32) {
            float2 acc[C] = {};
            const uint end = min(base + 32, p.k / 64);
            for (uint b = base; b < end; ++b) {
                const float2 x = staged[b * 32 + lane];
                for (uint q = 0; q < C; q += 4) {
                    float2 w[4];
                    ie_four_weights<Panel>(bank + q, b, lane, sf + q, w, bad);
                    for (uint c = 0; c < 4; ++c)
                        acc[q + c] = fma(x, w[c], acc[q + c]);
                }
            }
            for (uint c = 0; c < C; ++c) result[c] += ie_pair_sum(acc[c]);
        }
        if (!lane) for (uint c = 0; c < C; ++c) out[c] = ie_round(result[c], status);
    }
    if (simd_any(bad) && !lane) ie_error(status);
}

#define IE_ROW8(NAME, PANEL, MULTI) \
kernel void NAME(constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]], \
        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]], \
        device const float *outer [[buffer(4)]], device const uchar *weights [[buffer(5)]], \
        device const float *factors [[buffer(6)]], device const uchar *up [[buffer(7)]], \
        device const float *up_factors [[buffer(8)]], device const uint *ids [[buffer(9)]], \
        device ushort *out [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
        uint3 size [[threads_per_threadgroup]]) { \
    threadgroup float2 staged[1152]; \
    if (MULTI) { \
        const uint input = p.slotted ? 8 * g.y : g.y; \
        codes += input * (p.k / 2); \
        scales += input * (p.k / 16); \
        outer += input; \
        ids += 8 * g.y; \
        out += 8 * g.y * p.n; \
    } \
    ie_row8<PANEL>(p, status, codes, scales, outer, weights, factors, up, up_factors, \
                   ids, out, g, lane, tid, size, staged); \
}
IE_ROW8(inkling_expert_nvfp4_row8, false, false)
IE_ROW8(inkling_expert_panel_row8, true, false)
IE_ROW8(inkling_expert_panel_rows8, true, true)
#undef IE_ROW8

// Keep one SIMD per four columns. Partial tiles perform only live dots.
template<uint H, bool Panel>
inline void ie_nv_hits(constant InkExpert &p, device atomic_uint *status,
        device const InkHits &tile, thread const uint *offset,
        device const uchar *thread *bank, thread const float *sf, device const packed_float2 *prepared, bool bad,
        device ushort *out, uint2 g, uint lane) {
    float result[4 * H] = {};
    for (uint base = 0; base < p.k / 64; base += 32) {
        float2 accum[4 * H] = {};
        const uint end = min(base + 32, p.k / 64);
        for (uint b = base; b < end; ++b) {
            float2 weight[4];
            ie_four_weights<Panel>(bank, b, lane, sf, weight, bad);
            for (uint j = 0; j < H; ++j) {
                const float2 x = float2(prepared[offset[j] + b * 32 + lane]);
                for (uint c = 0; c < 4; ++c)
                    accum[j * 4 + c] = fma(x, weight[c], accum[j * 4 + c]);
            }
        }
        for (uint j = 0; j < 4 * H; ++j) result[j] += ie_pair_sum(accum[j]);
    }
    if (simd_any(bad) && !lane) ie_error(status);
    if (!lane) for (uint j = 0; j < H; ++j)
        for (uint c = 0; c < 4; ++c)
            out[tile.dst[j] * p.n + g.x * 4 + c] = ie_round(result[j * 4 + c], status);
}

template<bool Panel>
inline void ie_nv_grouped(constant InkExpert &p, device atomic_uint *status,
        device const float *outer, device const uchar *weights, device const float *factors,
        device const uchar *up, device const float *up_factors, device ushort *out,
        device const InkMap &map, device const packed_float2 *prepared, uint2 g, uint lane) {
    if (g.y >= map.size || g.x >= p.n / 4) return;
    device const InkHits &tile = map.tiles[g.y];
    device const uchar *bank[4];
    float sf[4];
    uint offset[4];
    bool bad = false, normal = true;
    for (uint i = 0; i < 4; ++i) {
        const uint col = g.x * 4 + i;
        const bool upper = p.split && (col & 1u);
        bank[i] = ie_column<Panel>(p, weights, up, tile.bank, col, (p.k / 64) * 36);
        sf[i] = (upper ? up_factors : factors)[tile.bank];
        bad |= !ie_factor(sf[i]);
        // All columns need a factor. Only live offsets are consumed below.
        const uint dst = tile.dst[i < tile.count ? i : 0];
        const uint row = p.slotted ? dst : dst / 8;
        offset[i] = row * (p.k / 2);
        normal &= sf[i] >= 0x1p-24f && sf[i] <= 0x1p24f &&
                  outer[row] >= 0x1p-24f && outer[row] <= 0x1p24f;
    }
    if (!normal) {
        for (uint j = 0; j < tile.count; ++j) {
            for (uint c = 0; c < 4; ++c) {
                const float y = ie_unbounded_dot<Panel>(p.k, bank[c], sf[c], prepared + offset[j], lane, bad);
                if (!lane) out[tile.dst[j] * p.n + g.x * 4 + c] = ie_round(y, status);
            }
        }
        if (simd_any(bad) && !lane) ie_error(status);
        return;
    }
    switch (tile.count) {
        case 1: ie_nv_hits<1, Panel>(p, status, tile, offset, bank, sf, prepared, bad, out, g, lane); break;
        case 2: ie_nv_hits<2, Panel>(p, status, tile, offset, bank, sf, prepared, bad, out, g, lane); break;
        case 3: ie_nv_hits<3, Panel>(p, status, tile, offset, bank, sf, prepared, bad, out, g, lane); break;
        case 4: ie_nv_hits<4, Panel>(p, status, tile, offset, bank, sf, prepared, bad, out, g, lane); break;
    }
}

#define IE_NV_GROUPED(NAME, PANEL) \
kernel void NAME(constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]], \
        device const float *outer [[buffer(4)]], device const uchar *weights [[buffer(5)]], \
        device const float *factors [[buffer(6)]], device const uchar *up [[buffer(7)]], \
        device const float *up_factors [[buffer(8)]], device ushort *out [[buffer(10)]], \
        device const InkMap &map [[buffer(11)]], device const packed_float2 *prepared [[buffer(12)]], \
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
        uint tid [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]]) { \
    if (PANEL) g.x = g.x * (size.x / 32) + tid / 32; \
    ie_nv_grouped<PANEL>(p, status, outer, weights, factors, up, up_factors, out, map, prepared, g, lane); \
}
IE_NV_GROUPED(inkling_expert_nvfp4_grouped, false)
IE_NV_GROUPED(inkling_expert_panel_packed, true)
#undef IE_NV_GROUPED

// E4M3 is exact in F32. Share a single table across activations and
// weights; E8M0 supplies a power of two. Both NaN codes are screened
// below and never published from this fast path.
constexpr float ie_mx_level(uint x) {
    const uint e = (x >> 3) & 15u, m = x & 7u;
    const float level = e ? float((8u + m) << e) * 0x1p-10f : float(m) * 0x1p-9f;
    return (x & 128u) ? -level : level;
}
#define IE_MX4(i) ie_mx_level(i), ie_mx_level(i+1), ie_mx_level(i+2), ie_mx_level(i+3)
#define IE_MX16(i) IE_MX4(i), IE_MX4(i+4), IE_MX4(i+8), IE_MX4(i+12)
static constant float ie_mx_values[256] = {
    IE_MX16(0),   IE_MX16(16),  IE_MX16(32),  IE_MX16(48),
    IE_MX16(64),  IE_MX16(80),  IE_MX16(96),  IE_MX16(112),
    IE_MX16(128), IE_MX16(144), IE_MX16(160), IE_MX16(176),
    IE_MX16(192), IE_MX16(208), IE_MX16(224), IE_MX16(240)
};
#undef IE_MX16
#undef IE_MX4

inline float ie_mx_normal(uint x, uint scale, thread uint2 &limits) {
    // Underflow of the unsigned difference also forces ordered replay.
    limits = max(limits, uint2(x & 127u, scale - 80u));
    return ie_mx_values[x] * as_type<float>(scale << 23u);
}

inline float ie_mx_ordered_dot(uint k, device const uchar *w, device const uchar *codes,
        device const uchar *scales, uint lane, thread bool &bad) {
    float result = 0;
    for (uint base = 0; base < k; base += 2048) {
        float lo = 0, hi = 0;
        const uint end = min(base + 2048, k);
        for (uint i = base + lane; i < end; i += 32) {
            device const uchar *block = w + (i / 32) * 33;
            const float weight = ie_mx(block[1 + lane], block[0], bad);
            const float x = ie_mx(codes[i], scales[i / 32], bad);
            if (i & 32u) hi = ie_ordered_mac(x, weight, hi);
            else lo = ie_ordered_mac(x, weight, lo);
        }
        result = ie_add(result, ie_ordered_sum(lo, hi));
    }
    return result;
}

// Adjacent MX blocks feed independent lo and hi chains for each live hit.
template<uint H>
inline void ie_mx_hits(constant InkExpert &p, device atomic_uint *status,
        thread const uint *dst, thread const uint *offset,
        device const uchar *thread *bank, device const uchar *codes, device const uchar *scales,
        device ushort *out, uint2 g, uint lane) {
    uint2 limits = 0;
    float result[4 * H] = {};
    for (uint base = 0; base < p.k / 32; base += 64) {
        float2 acc[4 * H] = {};
        const uint end = min(base + 64, p.k / 32);
        for (uint b = base; b < end; b += 2) {
            float2 weight[4];
            for (uint i = 0; i < 4; ++i) {
                device const uchar *a = bank[i] + b * 33;
                weight[i] = float2(ie_mx_normal(a[1 + lane], a[0], limits),
                                   ie_mx_normal(a[34 + lane], a[33], limits));
            }
            for (uint j = 0; j < H; ++j) {
                const uint at = offset[j] + b * 32 + lane;
                const float2 x = float2(ie_mx_normal(codes[at], scales[at / 32], limits),
                                        ie_mx_normal(codes[at + 32], scales[at / 32 + 1], limits));
                for (uint c = 0; c < 4; ++c)
                    acc[j * 4 + c] = fma(x, weight[c], acc[j * 4 + c]);
            }
        }
        for (uint i = 0; i < 4 * H; ++i) result[i] += ie_normal_sum(acc[i].x, acc[i].y);
    }
    if (simd_any(any(limits > uint2(126, 94)))) {
        bool bad = false;
        for (uint j = 0; j < H; ++j)
            for (uint c = 0; c < 4; ++c)
                result[j * 4 + c] = ie_mx_ordered_dot(p.k, bank[c], codes + offset[j],
                                                      scales + offset[j] / 32, lane, bad);
        if (simd_any(bad) && !lane) ie_error(status);
    }
    if (!lane) for (uint j = 0; j < H; ++j)
        for (uint c = 0; c < 4; ++c)
            out[dst[j] * p.n + g.x * 4 + c] = ie_round(result[j * 4 + c], status);
}

// One to four fully active rows: decode the input once per four
// adjacent columns without materializing the grouped expert map.
kernel void inkling_expert_mxfp8_rows4(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
        device const uchar *weights [[buffer(5)]], device const uchar *up [[buffer(7)]],
        device const uint *ids [[buffer(9)]], device ushort *out [[buffer(10)]],
        uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint current;
    const uint rank = ie_rank(ids + g.y * 8, lane, current);
    const uint id = simd_min(rank == g.z ? current : 128u);
    const uint hit = g.y * 8 + g.z;
    if (id >= 128 || p.bank[id] >= p.experts) {
        if (!lane) {
            ie_error(status);
            for (uint c = 0; c < 4; ++c) out[hit * p.n + g.x * 4 + c] = 0;
        }
        return;
    }
    device const uchar *bank[4];
    for (uint c = 0; c < 4; ++c)
        bank[c] = ie_column<false>(p, weights, up, p.bank[id], g.x * 4 + c, (p.k / 32) * 33);
    const uint offset = (p.slotted ? hit : g.y) * p.k;
    ie_mx_hits<1>(p, status, &hit, &offset, bank, codes, scales, out, g.xy, lane);
}

kernel void inkling_expert_mxfp8_grouped(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const uchar *codes [[buffer(2)]], device const uchar *scales [[buffer(3)]],
        device const uchar *weights [[buffer(5)]], device const uchar *up [[buffer(7)]],
        device ushort *out [[buffer(10)]], device const InkMap &map [[buffer(11)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (g.y >= map.size) return;
    device const InkHits &tile = map.tiles[g.y];
    device const uchar *bank[4];
    uint offset[4], dst[4];
    const uint width = p.split ? p.n / 2 : p.n;
    for (uint i = 0; i < 4; ++i) {
        const uint col = g.x * 4 + i;
        const bool upper = p.split && (col & 1u);
        bank[i] = (upper ? up : weights) +
            (tile.bank * width + (p.split ? col / 2 : col)) * (p.k / 32) * 33;
        const uint hit = tile.dst[i < tile.count ? i : 0];
        dst[i] = hit;
        offset[i] = (p.slotted ? hit : hit / 8) * p.k;
    }
    switch (tile.count) {
        case 1: ie_mx_hits<1>(p, status, dst, offset, bank, codes, scales, out, g, lane); break;
        case 2: ie_mx_hits<2>(p, status, dst, offset, bank, codes, scales, out, g, lane); break;
        case 3: ie_mx_hits<3>(p, status, dst, offset, bank, codes, scales, out, g, lane); break;
        case 4: ie_mx_hits<4>(p, status, dst, offset, bank, codes, scales, out, g, lane); break;
    }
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

kernel void inkling_expert_swiglu(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const ushort *w13 [[buffer(2)]], device ushort *mid [[buffer(3)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint col = g.x * 32 + lane;
    if (col >= p.n || g.y >= p.rows * p.slots) return;
    const uint i = g.y * p.n + col;
    if (!ie_active(p, g.y / p.slots)) { mid[i] = 0; return; }
    const float gate = ie_bf(w13[i * 2]), up = ie_bf(w13[i * 2 + 1]);
    if (!ie_finite(gate) || !ie_finite(up)) { ie_error(status); mid[i] = 0; return; }
    const float gated = ie_mul(ie_cap(gate, 4), ie_sigmoid(gate));
    mid[i] = ie_round(ie_mul(gated, ie_cap(up, 25)), status);
}

kernel void inkling_expert_reduce(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const uint *ids [[buffer(2)]], device const float *weights [[buffer(3)]],
        device const ushort *down [[buffer(4)]], device float *accum [[buffer(5)]],
        device ushort *out [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    const uint col = g.x * 32 + lane;
    if (g.y >= p.rows || g.x * 32 >= p.n) return;
    float result = 0;
    if (ie_active(p, g.y)) {
        uint id;
        const uint rank = ie_rank(ids + g.y * 8, lane, id);
        const float weight = lane < 8 ? weights[g.y * 8 + lane] : 0;
        const bool bad = simd_any(!ie_factor(weight) || weight > 8.0f || rank == 128);
        if (bad) {
            if (!lane) ie_error(status);
        } else {
            for (uint i = 0; i < 8; ++i) {
                const uint src = simd_min(rank == i ? lane : 32u);
                const float w = simd_shuffle(weight, ushort(src));
                if (col < p.n) {
                    const float x = ie_bf(down[(g.y * 8 + i) * p.n + col]);
                    result = ie_add(result, ie_mul(x, w));
                }
            }
        }
    }
    if (col < p.n) {
        const uint j = g.y * p.n + col;
        accum[j] = result;
        out[j] = ie_round(result, status);
    }
}
