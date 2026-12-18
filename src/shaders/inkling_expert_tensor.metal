// Metal 4 only. Portable gather and ordered retry live in inkling_expert.metal.
#ifndef MLX_INKLING_EXPERT_H
#include "inkling_expert.h"
#endif

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

kernel void inkling_expert_tensor_dot(
        constant InkExpert &p [[buffer(0)]], device atomic_uint *status [[buffer(1)]],
        device const float *outer [[buffer(4)]], device const uchar *weights [[buffer(5)]],
        device const float *factors [[buffer(6)]], device const uchar *up [[buffer(7)]],
        device const float *up_factors [[buffer(8)]], device ushort *out [[buffer(10)]],
        device const InkPanelMap &map [[buffer(11)]], device const half4 *prepared [[buffer(12)]],
        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (g.y >= map.size) return;
    device const InkPanelHits &tile = map.tiles[g.y];
    const uint col = g.x * 32;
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
    for (uint start = 0; start < p.k / 64; start += 6) {
        float batch[16] = {};
        for (uint pos = start; pos < min(start + 6, p.k / 64); ++pos) {
            float stripe[16] = {};
            // Ordered path per term: two input products, remaining FMAs
            // in its 2048 chunk, seven folds and possible split add.
            const uint remain = min((pos / 32 + 1) * 32, p.k / 64) - pos;
            const uint reference = 2 + remain + 7 + (p.k > 2048);
#pragma unroll
            for (uint h = 0; h < 4; ++h) {
                // The first exact K16 sum adds to zero. The four terms
                // therefore traverse 3, 3, 2, 1 rounded stripe additions.
                const uint depth = 4 - max(1u, h);
                const float scale = float(reference + depth + 1) * 0x1p-24f;
                for (uint j = 0; j < 2; ++j) {
                    const half4 v = prepared[base[j] + pos * 16 + h * 4];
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
                for (uint j = 0; j < 16; ++j) stripe[j] += acc[j];
                for (uint j = 0; j < 8; ++j) a[j] = abs(half(a[j]));
                for (uint j = 0; j < 16; ++j) {
                    b[j] = abs(half(b[j]));
                    acc[j] = 0.f;
                }
                op.run(a, b, acc);
                for (uint j = 0; j < 16; ++j) radius[j] = fma(float(acc[j]), scale, radius[j]);
            }
            // Later additions telescope: charge u times each rounded
            // partial, not the uncancelled magnitude of all its inputs.
            for (uint j = 0; j < 16; ++j) {
                batch[j] += stripe[j];
                radius[j] = fma(abs(batch[j]), 0x1p-24f, radius[j]);
            }
        }
        for (uint j = 0; j < 16; ++j) {
            result[j] += batch[j];
            radius[j] = fma(abs(result[j]), 0x1p-24f, radius[j]);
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
        // Two outer products. For A = sum |x*w| before scaling, the
        // extra u*A above covers all second-order terms: <=42 reference
        // rounds, <=3 stripe rounds and <=189 rounds on a positive bound
        // below 60*u*A cost <13000*u^2*A. Bounded factors keep even the
        // smallest nonzero radius normal (at least 2^-92 after scaling).
        const float bound = fma(abs(result[i]), 0x1p-23f, radius[i]);
        const float delta = (bound * sf) * factor;
        // Only accept a strict interior interval. Include both ties in
        // repair, as well as zeros so cancellation preserves its sign.
        const uint center = (ie_mag(y) + 0x8000u) & 0xffff0000u;
        const bool retry = !center || abs(y) - delta <= as_type<float>(center - 0x8000u)
                                   || abs(y) + delta >= as_type<float>(center + 0x8000u);
        out[at] = retry ? ie_retry : ie_round(y, status);
    }
}
