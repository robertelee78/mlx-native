// Metal 4 only. Portable gather and non-tensor projection live in inkling_expert.metal.
#ifndef MLX_INKLING_EXPERT_H
#include "inkling_expert.h"
#endif

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template<bool HalfRows>
inline void ie_certify(constant InkExpert &p, device atomic_uint *status,
        device const float *outer, device const uchar *weights, device const float *factors,
        device const uchar *up, device const float *up_factors, device ushort *out,
        device const InkPanelHits &tile, device const half4 *prepared, uint col, uint lane) {
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pack = (lane & 1) | ((lane >> 2) & 2);
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                     remove_addrspace_t<decltype(b)>, float>();

    // Vector loads need contiguous quartets. Check the actual operand
    // coordinates before using this layout, including transposed B.
    bool compatible = a.get_capacity() == 8 && b.get_capacity() == 16 && acc.get_capacity() == 16;
#pragma unroll
    for (ushort i = 0; i < b.get_capacity(); ++i) {
        const auto w = b.get_multidimensional_index(i);
        compatible &= w[0] == pack * 4 + i % 4 && w[1] == r + (i / 4) * 8;
        if (i < a.get_capacity()) {
            const auto x = a.get_multidimensional_index(i);
            compatible &= x[0] == w[0] && x[1] == w[1];
        }
    }
    if (!simd_all(compatible)) {
        for (uint i = 0; i < tile.count; ++i) out[tile.dst[i] * p.n + col + lane] = ie_retry;
        return;
    }

    uint base[2];
    for (uint j = 0; j < 2; ++j) {
        const uint slot = tile.dst[min(r + j * 8, tile.count - 1)];
        base[j] = (p.slotted ? slot : slot / 8) * (p.k / 4) + pack;
    }
    // Cooperative B columns r + 8*j belong to the same lane. Feed them
    // from adjacent physical columns 4*r + j so one uchar4 fetch serves
    // all four. Undo this permutation before selecting the output scale.
    device const uchar4 *bank = (device const uchar4 *)ie_column<true>(
        p, weights, up, tile.bank, col + r * 4, p.k / 64 * 36);

    // Each K16 operand is an integer of magnitude <= 12*15 times its
    // block's power of two. Even the sum of absolute products fits in
    // 19 bits. Start each strict F32 tensor contraction at zero so the
    // next block's exponent cannot participate in this reduction.
    float result[16] = {}, radius[16] = {};
    bool bad = false;
    for (uint pos = 0; pos < p.k / 64; ++pos) {
        // Two input products, remaining FMAs and four butterfly folds.
        // Write the last three adds as a=s0+s1, b=a+s2, c=b+s3. Charge
        // a to its leaves, b to |c| and the disjoint s3 leaves, c to |c|.
        // That costs one extra leaf charge plus 2|c|. For split W13,
        // |head| <= |total| + |tail| to first order: charge both pairs
        // of |tail| terms to the tail leaves and the split add to |total|.
        const uint remain = min((pos / 32 + 1) * 32, p.k / 64) - pos;
        const uint reference = 2 + remain + (pos < 32 ? 5 : 9);
#pragma unroll
        for (uint h = 0; h < 4; ++h) {
            const float scale = (float(reference) + 0x1p-4f) * 0x1p-24f;
            for (uint j = 0; j < 2; ++j) {
                // MPP requires M >= 16 with two cooperative inputs. The
                // second octet has no consumers on a half-live tile.
                const half4 v = HalfRows && j ? half4(0) : prepared[base[j] + pos * 16 + h * 4];
                for (uint i = 0; i < 4; ++i) a[j * 4 + i] = v[i];
            }
            device const uchar4 *ptr = bank + pos * 36;
            const uchar4 scales = ptr[h];
            const uint off = 4 + h * 8 + pack * 2;
            const uchar4 low = ptr[off], high = ptr[off + 1];
            bad |= any(scales >= uchar4(127));
            const half4 block_scale = as_type<half4>((ushort4(scales) & 127u) << 7u);
            for (uint j = 0; j < 4; ++j) {
                const half2 lo = as_type<half2>(ie_pair_bits[low[j]]) * block_scale[j];
                const half2 hi = as_type<half2>(ie_pair_bits[high[j]]) * block_scale[j];
                b[j * 4] = lo.x;
                b[j * 4 + 1] = lo.y;
                b[j * 4 + 2] = hi.x;
                b[j * 4 + 3] = hi.y;
            }
            for (uint j = 0; j < 16; ++j) acc[j] = 0.f;
            op.run(a, b, acc);
            for (uint j = 0; j < 16; ++j) {
                if (HalfRows && acc.get_multidimensional_index(j)[1] >= 8) continue;
                result[j] += acc[j];
                radius[j] = fma(abs(result[j]), 0x1p-24f, radius[j]);
            }
            for (uint j = 0; j < 8; ++j) a[j] = abs(half(a[j]));
            for (uint j = 0; j < 16; ++j) {
                b[j] = abs(half(b[j]));
                acc[j] = 0.f;
            }
            op.run(a, b, acc);
            for (uint j = 0; j < 16; ++j) {
                if (HalfRows && acc.get_multidimensional_index(j)[1] >= 8) continue;
                radius[j] = fma(float(acc[j]), scale, radius[j]);
            }
        }
    }
    if (simd_any(bad) && !lane) ie_error(status);
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        const auto index = acc.get_multidimensional_index(i);
        if (index[1] >= tile.count) continue;
        const uint slot = tile.dst[index[1]];
        const uint channel = col + (index[0] & 7u) * 4 + index[0] / 8;
        const uint at = slot * p.n + channel;
        const float factor = outer[p.slotted ? slot : slot / 8];
        const float sf = (p.split && (at & 1u)) ? up_factors[tile.bank] : factors[tile.bank];
        if (!ie_bounded(factor) || !ie_bounded(sf)) {
            out[at] = ie_retry;
            continue;
        }
        const float y = (result[i] * sf) * factor;
        // u=2^-24, A=sum |x*w| before scaling. Alongside the running
        // partials, charge two scale rounds and 2 (W2) or 3 (split W13)
        // final-value terms. Replacing the ordered total by the estimate
        // costs only second order. In u^2*A units, <=42 reference rounds
        // per leaf cost <2000, <=292 radius rounds on <190*u*A cost
        // <56000, and final-value substitution and scaling cost <2000.
        // The extra u*A/16 above covers 1048576. All nonzero terms are
        // normal for bounded factors (minimum scaled radius >= 2^-92).
        const float bound = fma(abs(result[i]), p.split ? 0x1.4p-22f : 0x1p-22f, radius[i]);
        const float delta = (bound * sf) * factor;
        // Only accept a strict interior interval. Include both ties in
        // repair, as well as zeros so cancellation preserves its sign.
        const uint center = (ie_mag(y) + 0x8000u) & 0xffff0000u;
        const bool retry = !center || abs(y) - delta <= as_type<float>(center - 0x8000u)
                                   || abs(y) + delta >= as_type<float>(center + 0x8000u);
        out[at] = retry ? ie_retry : ie_round(y, status);
    }
}

// Independent columns share an activation load, not an accumulator. Each
// has the same 2048-element split, left-to-right FMAs and final fold.
template<uint First, uint Count, uint Columns>
inline void ie_repair_chunk(device const half2 *input, device const uchar *thread *bank,
        float factor, thread const float *sf, uint lane, thread bool &bad, thread float *result) {
    float2 sum[Columns] = {};
    // Fully unroll W2. Keep W13's longer two-column chains in smaller groups.
#pragma clang loop unroll_count(Count == 18 ? 18 : 8)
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

inline void ie_repair_hit(constant InkExpert &p, device atomic_uint *status,
        device const float *outer, device const uchar *weights, device const float *factors,
        device const uchar *up, device const float *up_factors, device ushort *out,
        device const half2 *prepared, uint slot, uint phys, uint col, uint lane) {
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


// A one- or two-hit tile would issue both 16-row tensor contractions
// before checking for repairs. Use the ordered fold directly instead.
// Each SIMD owns eight columns, split into two aligned panel reads.
template<uint Hits>
inline void ie_short_tile(constant InkExpert &p, device atomic_uint *status,
        device const float *outer, device const uchar *weights, device const uchar *up,
        device ushort *out, device const InkPanelHits &tile, device const half2 *prepared,
        float gate, float upper, uint col, uint lane, uint group, uint groups) {
    uint row[Hits];
    for (uint h = 0; h < Hits; ++h)
        row[h] = p.slotted ? tile.dst[h] : tile.dst[h] / 8;
    bool bad = false;
    for (uint start = group * 8; start < 32; start += groups * 8) {
        device const uchar4 *bank[2];
        for (uint j = 0; j < 2; ++j)
            bank[j] = (device const uchar4 *)ie_column<true>(
                p, weights, up, tile.bank, col + start + 4 * j, p.k / 64 * 36);
        float result[Hits * 8] = {};
        for (uint base = 0; base < p.k / 64; base += 32) {
            float2 dot[Hits * 8] = {};
            const uint end = min(base + 32, p.k / 64);
            for (uint b = base; b < end; ++b) {
                float2 x[Hits];
                for (uint h = 0; h < Hits; ++h)
                    x[h] = float2(prepared[row[h] * (p.k / 2) + b * 32 + lane]) * outer[row[h]];
                for (uint j = 0; j < 2; ++j) {
                    device const uchar4 *block = bank[j] + b * 36;
                    const uchar4 bytes = block[4 + lane], scales = block[lane / 8];
                    for (uint c = 0; c < 4; ++c) {
                        const float2 w = ie_panel_pair(bytes[c], scales[c], (c & 1u) ? upper : gate, bad);
                        for (uint h = 0; h < Hits; ++h) {
                            const uint i = h * 8 + j * 4 + c;
                            dot[i] = fma(x[h], w, dot[i]);
                        }
                    }
                }
            }
            for (uint i = 0; i < Hits * 8; ++i) result[i] += ie_pair_sum(dot[i]);
        }
        if (!lane) for (uint h = 0; h < Hits; ++h) for (uint j = 0; j < 8; ++j)
            out[tile.dst[h] * p.n + col + start + j] = ie_round(result[h * 8 + j], status);
    }
    if (simd_any(bad) && !lane) ie_error(status);
}

kernel void inkling_expert_tensor_dot(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const float *outer [[buffer(4)]], device const uchar *weights [[buffer(5)]],
        device const float *factors [[buffer(6)]], device const uchar *up [[buffer(7)]],
        device const float *up_factors [[buffer(8)]], device ushort *out [[buffer(10)]],
        device const InkPanelMap &map [[buffer(11)]], device const half4 *prepared [[buffer(12)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    if (g.y >= map.size) return;
    device const InkPanelHits &tile = map.tiles[g.y];
    const uint col = g.x * 32;
    if (tile.count <= 2) {
        const float gate = factors[tile.bank];
        const float upper = p.split ? up_factors[tile.bank] : gate;
        bool bounded = ie_bounded(gate) && ie_bounded(upper);
        for (uint i = 0; i < tile.count; ++i)
            bounded &= ie_bounded(outer[p.slotted ? tile.dst[i] : tile.dst[i] / 8]);
        if (bounded) {
            device const half2 *input = (device const half2 *)prepared;
            if (tile.count == 1)
                ie_short_tile<1>(p, status, outer, weights, up, out, tile, input,
                                 gate, upper, col, lane, group, groups);
            else
                ie_short_tile<2>(p, status, outer, weights, up, out, tile, input,
                                 gate, upper, col, lane, group, groups);
            return;
        }
    }
    // One group owns this entire 16-hit by 32-column tile. The first SIMD
    // writes either a certified value or a retry sentinel for every live cell,
    // even when the cooperative layout is incompatible. Publish those stores
    // before dividing the disjoint rows among the resident SIMD groups.
    if (group == 0) {
        if (tile.count <= 8)
            ie_certify<true>(p, status, outer, weights, factors, up, up_factors, out,
                             tile, prepared, col, lane);
        else
            ie_certify<false>(p, status, outer, weights, factors, up, up_factors, out,
                              tile, prepared, col, lane);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint hit = group; hit < tile.count; hit += groups) {
        ie_repair_hit(p, status, outer, weights, factors, up, up_factors, out,
                      (device const half2 *)prepared, tile.dst[hit], tile.bank, col, lane);
    }
}
