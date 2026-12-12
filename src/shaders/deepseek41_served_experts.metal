#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma clang fp contract(off)

struct ServedExpert {
    uint rows, slots, n, k;
};

// MXFP4: one power of two per 32 values. Channels 0..15 are the low
// nibbles; 16..31 are the high nibbles of those same bytes.
constant float e2m1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6};
inline bfloat4 unpack4(device const uchar *block, uint pack, uint shift) {
    uint e = block[0];
    float scale = as_type<float>(e == 0 ? 0x00400000u : e << 23);
    uint4 q =
        (uint4(*reinterpret_cast<device const packed_uchar4 *>(block + 1 + pack * 4)) >> shift) & 15u;
    return bfloat4(scale * float4(e2m1[q.x], e2m1[q.y], e2m1[q.z], e2m1[q.w]));
}

template <bool Gate>
kernel void
served_experts(constant ServedExpert &p [[buffer(0)]], device const packed_float4 *input [[buffer(1)]],
               device const uchar *weight [[buffer(2)]], device const uint *tiles [[buffer(3)]],
               device const uint *ids [[buffer(4)]], device float *output [[buffer(5)]],
               device const uchar *up [[buffer(6)]], device const float *scores [[buffer(7)]],
               uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint count = tiles[0];
    if (count & 0x80000000u) {
        if (tile.x == 0)
            for (uint pos = 0; pos < p.rows; pos++) output[pos * p.n + tile.y * 32 + lane] = NAN;
        return;
    }
    if (tile.x >= count) return;
    const device uint *desc_words = tiles + 1 + 3 * tile.x;
    const uint expert = desc_words[0], base = desc_words[1], rows = desc_words[2];
    const uint col = tile.y * 32;
    constexpr auto desc = matmul2d_descriptor(32, 32, 16, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                     remove_addrspace_t<decltype(b)>, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    auto pair = acc;
    // M5 lane layout: four row stripes eight apart; four adjacent K
    // values from the low and then high half of each 32-value block.
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pack = (lane & 1) | ((lane >> 2) & 2);
    const uint stride = p.k / 4;
    uint in_base[4];
    for (uint j = 0; j < 4; j++)
        in_base[j] = (ids[base + min(r + j * 8, rows - 1)] / p.slots) * stride + pack;
    const ulong offset = ulong(expert * p.n + col + r) * (p.k / 32 * 17);
    const device uchar *w = weight + offset;
    for (uint pos = 0; pos < stride; pos += 4) {
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            const bfloat4 x = bfloat4(float4(input[in_base[j] + pos]));
            const bfloat4 y = unpack4(w + (j * p.k / 4 + pos / 8) * 17, pack, pos & 4);
            for (uint t = 0; t < 4; t++) {
                a[j * 4 + t] = x[t];
                b[j * 4 + t] = y[t];
            }
        }
        op.run(a, b, acc);
        if constexpr (Gate) {
#pragma unroll
            for (uint j = 0; j < 4; j++) {
                const bfloat4 y = unpack4(up + offset + (j * p.k / 4 + pos / 8) * 17, pack, pos & 4);
                for (uint t = 0; t < 4; t++) b[j * 4 + t] = y[t];
            }
            op.run(a, b, pair);
        }
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); i++) {
        const auto pos = acc.get_multidimensional_index(i);
        if (pos[1] >= rows) continue;
        const uint id = ids[base + pos[1]];
        float value = acc[i];
        if constexpr (Gate) {
            const float ga = float(bfloat(value)), u = float(bfloat(pair[i]));
            const float g = min(ga, 10.0f);
            const float tail = precise::divide(1.0f, 1.0f + precise::exp(abs(g)));
            const float sigmoid = g < 0.0f ? tail : 1.0f - tail;
            value = isfinite(ga) && isfinite(u)
                        ? float(bfloat(g * sigmoid * clamp(u, -10.0f, 10.0f) * scores[id]))
                        : NAN;
        }
        output[id * p.n + col + pos[0]] = value;
    }
}

template [[host_name(
    "deepseek41_served_dense_gate_up")]] kernel decltype(served_experts<true>) served_experts<true>;
template [[host_name(
    "deepseek41_served_dense_down")]] kernel decltype(served_experts<false>) served_experts<false>;
