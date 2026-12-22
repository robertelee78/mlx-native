#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma clang fp contract(off)
#ifndef MLX_DEEPSEEK41_EXPAND_ONE
#include "deepseek41_expand_one.h"
#endif

struct ServedExpert {
    uint rows, slots, n, k;
};

// MXFP4: one power of two per 32 values. Channels 0..15 are the low
// nibbles; 16..31 are the high nibbles of those same bytes.
// E2M1 magnitude bits occupy the low half exponent and the high mantissa
// bit. Widen before undoing the exponent shift, including magnitude one.
// Both zero nibbles must produce +0.
inline float4 expert_codes(ushort4 bits) {
    const half4 encoded = as_type<half4>((bits & ushort4(7)) << 9);
    const float4 magnitude = float4(encoded) * 16384.0f;
    return select(magnitude, -magnitude, bits > ushort4(8));
}

inline bfloat4 scaled_codes(ushort4 codes, uint e) {
    const float scale = as_type<float>(e == 0 ? 0x00400000u : e << 23);
    return bfloat4(scale * expert_codes(codes));
}

inline bfloat4 unpack4(device const uchar *block, uint pack, uint shift) {
    uint e = block[0];
    uint4 q =
        (uint4(*reinterpret_cast<device const packed_uchar4 *>(block + 1 + pack * 4)) >> shift) & 15u;
    return scaled_codes(ushort4(q), e);
}

inline float served_activation(float gate, float up, float score) {
    const float ga = float(bfloat(gate)), u = float(bfloat(up));
    const float g = min(ga, 10.0f);
    const float tail = precise::divide(1.0f, 1.0f + precise::exp(abs(g)));
    const float sigmoid = g < 0.0f ? tail : 1.0f - tail;
    return isfinite(ga) && isfinite(u)
               ? float(bfloat(g * sigmoid * clamp(u, -10.0f, 10.0f) * score))
               : NAN;
}

template<typename F, typename X>
inline void served_expert_input(thread F &tile_values, device const X *input,
                                device const uint *ids, uint base, uint rows,
                                uint first, uint slots, uint stride, uint step) {
    #pragma unroll
    for (ushort i = 0; i < tile_values.get_capacity(); ++i) {
        if (!tile_values.is_valid_element(i)) continue;
        const auto pos = tile_values.get_multidimensional_index(i);
        const uint row = ids[base + min(first + uint(pos[1]), rows - 1)] / slots;
        const bfloat4 value = bfloat4(input[ulong(row) * stride + step + uint(pos[0]) / 4]);
        tile_values[i] = value[uint(pos[0]) & 3];
    }
}

template<typename F>
inline void served_expert_weight(thread F &tile_values, device const uchar *bank,
                                 uint expert, uint col, uint n, uint k, uint step) {
    #pragma unroll
    for (ushort i = 0; i < tile_values.get_capacity(); ++i) {
        if (!tile_values.is_valid_element(i)) continue;
        const auto pos = tile_values.get_multidimensional_index(i);
        const ulong row = ulong(expert) * n + col + uint(pos[1]);
        const auto block = bank + (row * (k / 32) + step / 8) * 17;
        const bfloat4 value = unpack4(block, uint(pos[0]) / 4, step & 4);
        tile_values[i] = value[uint(pos[0]) & 3];
    }
}

template <bool Gate, typename X = packed_float4, typename Y = float>
kernel void
served_experts(constant ServedExpert &p [[buffer(0)]], device const X *input [[buffer(1)]],
               device const uchar *weight [[buffer(2)]], device const uint *tiles [[buffer(3)]],
               device const uint *ids [[buffer(4)]], device Y *output [[buffer(5)]],
               device const uchar *up [[buffer(6)]], device const float *scores [[buffer(7)]],
               uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint count = tiles[0];
    if (count & 0x80000000u) {
        if (tile.x == 0)
            for (uint pos = 0; pos < p.rows; pos++) output[pos * p.n + tile.y * 32 + lane] = Y(NAN);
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
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    auto pair = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                     remove_addrspace_t<decltype(b)>, float>();
    for (ushort i = 0; i < pair.get_capacity(); ++i)
        if (pair.is_valid_element(i)) pair[i] = 0.0f;
    const uint stride = p.k / 4;
    for (uint pos = 0; pos < stride; pos += 4) {
        served_expert_input(a, input, ids, base, rows, 0, p.slots, stride, pos);
        served_expert_weight(b, weight, expert, col, p.n, p.k, pos);
        op.run(a, b, acc);
        if constexpr (Gate) {
            served_expert_weight(b, up, expert, col, p.n, p.k, pos);
            op.run(a, b, pair);
        }
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); i++) {
        if (!acc.is_valid_element(i)) continue;
        const auto pos = acc.get_multidimensional_index(i);
        if (pos[1] >= rows) continue;
        const uint id = ids[base + pos[1]];
        float value = acc[i];
        if constexpr (Gate) {
            value = served_activation(value, pair[i], scores[id]);
        }
        output[id * p.n + col + pos[0]] = Y(value);
    }
}

template [[host_name(
    "deepseek41_served_dense_gate_up")]] kernel decltype(served_experts<true>) served_experts<true>;
template [[host_name(
    "deepseek41_served_dense_down")]] kernel decltype(served_experts<false>) served_experts<false>;
template [[host_name("deepseek41_served_dense_direct_compact_gate_up")]]
kernel decltype(served_experts<true, packed_bfloat4, bfloat>)
    served_experts<true, packed_bfloat4, bfloat>;
template [[host_name("deepseek41_served_dense_direct_compact_down")]]
kernel decltype(served_experts<false, packed_bfloat4>) served_experts<false, packed_bfloat4>;
template [[host_name("deepseek41_served_dense_direct_compact_down_bf16")]]
kernel decltype(served_experts<false, packed_bfloat4, bfloat>)
    served_experts<false, packed_bfloat4, bfloat>;

// K128 by 64 columns: gate/up or the left/right halves of down. Each
// of the eight SIMD groups loads eight columns (one GGUF block per lane).
// Ordered K16 products keep their original accumulation and rounding.
constant uint served_pitch = 34; // bfloat4s
inline void stage_block(threadgroup bfloat4 *dst, const device uchar *block) {
    const uint e = block[0];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const ushort4 q = ushort4(*reinterpret_cast<const device packed_uchar4 *>(block + 1 + i * 4));
        dst[i] = scaled_codes(q & ushort4(15), e);
        dst[i + 4] = scaled_codes(q >> 4, e);
    }
}

template <bool Gate, typename X = packed_float4, typename Y = float>
kernel void served_tiled_experts(
        constant ServedExpert &p [[buffer(0)]], device const X *input [[buffer(1)]],
        device const uchar *weight [[buffer(2)]], device const uint *tiles [[buffer(3)]],
        device const uint *ids [[buffer(4)]], device Y *output [[buffer(5)]],
        device const uchar *up [[buffer(6)]], device const float *scores [[buffer(7)]],
        uint3 tile [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint count = tiles[0];
    tile.x += tile.z * grid.x;
    constexpr uint cols = Gate ? 32 : 64;
    const uint col = tile.y * cols;
    if (count & 0x80000000u) {
        if (tile.x == 0 && tid < cols)
            for (uint pos = 0; pos < p.rows; ++pos) output[pos * p.n + col + tid] = Y(NAN);
        return;
    }
    if (tile.x >= count) return;
    const device uint *words = tiles + 1 + 3 * tile.x;
    const uint expert = words[0], base = words[1], rows = words[2];
    const uint first = sg * 16;
    const bool live = first < rows;
    const uint stride = p.k / 4;

    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                     remove_addrspace_t<decltype(b)>, float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    auto other = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                      remove_addrspace_t<decltype(b)>, float>();
    for (ushort i = 0; i < other.get_capacity(); ++i)
        if (other.is_valid_element(i)) other[i] = 0.0f;
    auto next_a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto next_b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    const device uchar *bank = Gate && tid >= 128 ? up : weight;
    const uint channel = col + (tid / 4) % cols;
    const ulong offset = ulong(expert * p.n + channel) * (p.k / 32 * 17) + (tid & 3) * 17;
    threadgroup bfloat4 stage[64 * served_pitch];
    for (uint pos = 0; pos < stride; pos += 32) {
        // Wait for every reader before overwriting the previous K128.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_block(stage + (tid / 4) * served_pitch + (tid & 3) * 8,
                    bank + offset + (pos / 8) * 17);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Inactive row stripes still load weights and reach every barrier.
        if (!live) continue;
#pragma unroll
        for (uint step = 0; step < 32; step += 8) {
            // Pair adjacent packs without assuming either operand's layout.
            served_expert_input(a, input, ids, base, rows, first, p.slots, stride, pos + step);
            served_expert_input(next_a, input, ids, base, rows, first, p.slots, stride, pos + step + 4);
#pragma unroll
            for (uint h = 0; h < 2; ++h) {
#pragma unroll
                for (ushort i = 0; i < b.get_capacity(); ++i) {
                    if (!b.is_valid_element(i)) continue;
                    const auto ix = b.get_multidimensional_index(i);
                    const uint at = (h * 32 + uint(ix[1])) * served_pitch + step + uint(ix[0]) / 4;
                    const bfloat4 lo = stage[at], hi = stage[at + 4];
                    b[i] = lo[uint(ix[0]) & 3];
                    next_b[i] = hi[uint(ix[0]) & 3];
                }
                if (h == 0) {
                    op.run(a, b, acc);
                    op.run(next_a, next_b, acc);
                } else {
                    op.run(a, b, other);
                    op.run(next_a, next_b, other);
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto pos = acc.get_multidimensional_index(i);
        const uint row = first + pos[1];
        if (row >= rows) continue;
        const uint id = ids[base + row], dst = id * p.n + col + pos[0];
        if constexpr (Gate) {
            output[dst] = Y(served_activation(acc[i], other[i], scores[id]));
        } else {
            output[dst] = Y(acc[i]);
            output[dst + 32] = Y(other[i]);
        }
    }
}

template [[host_name("deepseek41_served_dense_tiled_gate_up")]]
kernel decltype(served_tiled_experts<true>) served_tiled_experts<true>;
template [[host_name("deepseek41_served_dense_tiled_down")]]
kernel decltype(served_tiled_experts<false>) served_tiled_experts<false>;
template [[host_name("deepseek41_served_dense_compact_gate_up")]]
kernel decltype(served_tiled_experts<true, packed_bfloat4, bfloat>)
    served_tiled_experts<true, packed_bfloat4, bfloat>;
template [[host_name("deepseek41_served_dense_compact_down")]]
kernel decltype(served_tiled_experts<false, packed_bfloat4>)
    served_tiled_experts<false, packed_bfloat4>;
template [[host_name("deepseek41_served_dense_compact_down_bf16")]]
kernel decltype(served_tiled_experts<false, packed_bfloat4, bfloat>)
    served_tiled_experts<false, packed_bfloat4, bfloat>;

namespace flash_decode_experts {
// The 17-byte stride requires byte-aligned device loads. Stage the four
// words once so the low and high nibbles share the same register values.
struct RoutedBlock {
    uint4 codes;
    uint exponent;
};

inline RoutedBlock load_routed_block(device const uchar *block) {
    RoutedBlock value;
    value.exponent = block[0];
    const auto words = reinterpret_cast<device const packed_uchar4 *>(block + 1);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) value.codes[j] = as_type<uint>(uchar4(words[j]));
    return value;
}

inline float block_scale(uint e) {
    return as_type<float>(e ? e << 23 : 0x00400000u);
}

inline float4 block_quartet(RoutedBlock block, uint j) {
    const uchar4 codes = as_type<uchar4>(block.codes[j % 4]);
    return expert_codes((ushort4(codes) >> (j < 4 ? 0 : 4)) & ushort4(15));
}

// Two consecutive quartets share one aligned load. Widen the BF16 bits
// directly and preserve the serial F32 FMA order.
inline float4 input_quartet(device const bfloat *x, uint j) {
    const uint4 pair = reinterpret_cast<device const uint4 *>(x)[j / 2];
    return as_type<float4>(uint4(as_type<ushort4>(j % 2 ? pair.zw : pair.xy)) << 16);
}

// The scale belongs to the entire 32-term dot, not its individual terms.
template<typename X>
inline float packed_dot(RoutedBlock block, device const X *x, float sum) {
    const float scale = block_scale(block.exponent);
    float group = 0;
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const float4 w = block_quartet(block, j);
        float4 v;
        if constexpr (sizeof(X) == 2) {
            v = input_quartet(x, j);
        } else {
            v = reinterpret_cast<device const packed_float4 *>(x)[j];
        }
#pragma unroll
        for (uint i = 0; i < 4; ++i) group = fma(v[i], w[i], group);
    }
    return fma(scale, group, sum);
}

// Feed both independent accumulators from one input quartet. Each column
// retains its original 32-term fold and its own power-of-two scale.
inline void packed_pair(RoutedBlock left, RoutedBlock right, device const bfloat *x,
                        thread float& lo, thread float& hi) {
    float a = 0, b = 0;
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const float4 wl = block_quartet(left, j);
        const float4 wr = block_quartet(right, j);
        const float4 v = input_quartet(x, j);
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            a = fma(v[i], wl[i], a);
            b = fma(v[i], wr[i], b);
        }
    }
    lo = fma(block_scale(left.exponent), a, lo);
    hi = fma(block_scale(right.exponent), b, hi);
}

// Shared weights are stored as exact power-of-two scaled F32. Each group
// spans four eight-wide pairs of alternating low/high quartets.
template<typename W>
inline float shared_dot(device const W *w, device const float *x, float sum) {
    float group = 0;
#pragma unroll
    for (uint i = 0; i < 32; i++) {
        const uint j = (i & ~7u) + ((i & 7) >> 1) + 4 * (i & 1);
        group = fma(x[j], float(w[j]), group);
    }
    return sum + group;
}

// Pack uses exact signed E4M3 bytes, then one E8M0 per 32 values. Turn
// the code into a half with a biased exponent, widen and undo that bias
// before each FMA. Applying the scale after summation can overflow.
inline float4 shared_unpack(uint bits, float factor) {
    const ushort4 raw = ushort4(as_type<uchar4>(bits));
    const half4 v = as_type<half4>(((raw & ushort4(127)) << 7) | ((raw & ushort4(128)) << 8));
    return float4(v) * factor;
}
inline float shared_scale(uchar e) {
    return as_type<float>((uint(e) + 8u) << 23);
}
template<uint Rows, typename X>
inline void shared_dots(device const uchar *w, device const X *x, uint stride,
                        thread float *sums, uchar scale) {
    const float factor = shared_scale(scale);
    const uint4 c0 = *reinterpret_cast<device const uint4 *>(w);
    const uint4 c1 = *reinterpret_cast<device const uint4 *>(w + 16);
    float group[Rows] = {};
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint4 c = i >= 2 ? c1 : c0;
        const float4 lo = shared_unpack(c[2 * (i % 2)], factor);
        const float4 hi = shared_unpack(c[2 * (i % 2) + 1], factor);
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            device const X *v = x + r * stride + i * 8;
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                group[r] = fma(float(v[j]), lo[j], group[r]);
                group[r] = fma(float(v[j + 4]), hi[j], group[r]);
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < Rows; ++r) sums[r] += group[r];
}

inline float activate(float gate, float up, float score) {
    const float a = float(bfloat(gate)), b = float(bfloat(up));
    if (!isfinite(a) || !isfinite(b)) return NAN;
    const float g = min(a, 10.0f);
    const float z = precise::divide(1.0f, 1.0f + precise::exp(abs(g)));
    return float(bfloat(g * (g < 0.0f ? z : 1.0f - z) * clamp(b, -10.0f, 10.0f) * score));
}
} // namespace flash_decode_experts
using namespace flash_decode_experts;

template<typename W, typename Pack, typename X>
inline void ds41_shared_gate(device const X *x, device const W *sg, device const W *su,
        device X *output, uint h, uint d, uint rows, uint col, uint lane) {
    float g[6] = {}, u[6] = {};
    for (uint i = lane; i < h / 32; i += 32) {
        float a[6] = {}, b[6] = {};
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            uint k = i * 32 + j;
            float4 g0, g1, u0, u1;
            if constexpr (sizeof(W) == 1) {
                const uint z = h * d + col * (h / 32) + i;
                const uint2 wg = *reinterpret_cast<device const uint2 *>(sg + col * h + k);
                const uint2 wu = *reinterpret_cast<device const uint2 *>(su + col * h + k);
                g0 = shared_unpack(wg.x, shared_scale(sg[z]));
                g1 = shared_unpack(wg.y, shared_scale(sg[z]));
                u0 = shared_unpack(wu.x, shared_scale(su[z]));
                u1 = shared_unpack(wu.y, shared_scale(su[z]));
            } else {
                auto wg = reinterpret_cast<device const Pack *>(sg + col * h + k);
                auto wu = reinterpret_cast<device const Pack *>(su + col * h + k);
                g0 = float4(wg[0]); g1 = float4(wg[1]);
                u0 = float4(wu[0]); u1 = float4(wu[1]);
            }
#pragma unroll
            for (uint r = 0; r < 6; ++r) if (r < rows) {
                float4 x0, x1;
                if constexpr (sizeof(X) == 2) {
                    auto v = reinterpret_cast<device const packed_bfloat4 *>(x + r * h + k);
                    x0 = float4(v[0]);
                    x1 = float4(v[1]);
                } else {
                    auto v = reinterpret_cast<device const packed_float4 *>(x + r * h + k);
                    x0 = v[0];
                    x1 = v[1];
                }
#pragma unroll
                for (uint n = 0; n < 4; ++n) {
                    a[r] = fma(x0[n], g0[n], a[r]);
                    a[r] = fma(x1[n], g1[n], a[r]);
                    b[r] = fma(x0[n], u0[n], b[r]);
                    b[r] = fma(x1[n], u1[n], b[r]);
                }
            }
        }
        for (uint r = 0; r < rows; ++r) { g[r] += a[r]; u[r] += b[r]; }
    }
    for (uint r = 0; r < rows; ++r) {
        float a = simd_sum(g[r]), b = simd_sum(u[r]);
        if (lane == 0) output[(r * 7 + 6) * d + col] = X(activate(a, b, 1.0f));
    }
}

// No read of route IDs, scores or status: selection can still be in flight.
kernel void deepseek41_served_dense_decode_shared_one(
    device const bfloat *x [[buffer(0)]], device const uchar *sg [[buffer(1)]],
    device const uchar *su [[buffer(2)]], device bfloat *output [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], uint col [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    ds41_shared_gate<uchar, uint2>(x, sg, su, output, dims.x, dims.y, 1, col, lane);
}

// Each column has six routed slots per token and one shared slot for all rows.
// A flat grid visits those slots together, without changing output order.
template<typename W, typename Pack, typename X = float, uint FixedRows = 0>
kernel void ds41_decode_gate_up(
    device const X *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *scores [[buffer(2)]], device const uchar *gate [[buffer(3)]],
    device const uchar *up [[buffer(4)]], device const W *sg [[buffer(5)]],
    device const W *su [[buffer(6)]], device X *output [[buffer(7)]],
    constant uint4 &dims [[buffer(8)]], uint2 tile [[threadgroup_position_in_grid]],
    uint2 groups [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = dims.x, d = dims.y, experts = dims.z;
    // The shared slot accumulates every row. A fixed width removes inactive
    // accumulators and loop guards without changing the order of its FMAs.
    const uint rows = FixedRows ? FixedRows : dims.w;
    if (groups.y == 1) {
        const uint slots = 6 * rows + 1;
        tile = uint2(tile.x / slots, tile.x % slots);
    }
    const uint col = tile.x;
    if (tile.y == 6 * rows) {
        ds41_shared_gate<W, Pack>(x, sg, su, output, h, d, rows, col, lane);
        return;
    }
    const uint token = tile.y / 6;
    x += token * h;
    const uint id = ids[tile.y];
    const float weight = id < experts ? scores[tile.y] : NAN;
    const ulong row = ulong(min(id, experts - 1) * d + col) * (h / 32);
    float g = 0, u = 0;
    for (uint i = lane; i < h / 32; i += 32) {
        const auto g_block = load_routed_block(gate + (row + i) * 17);
        const auto u_block = load_routed_block(up + (row + i) * 17);
        if constexpr (FixedRows >= 2) {
            packed_pair(g_block, u_block, x + 32 * i, g, u);
        } else {
            g = packed_dot(g_block, x + 32 * i, g);
            u = packed_dot(u_block, x + 32 * i, u);
        }
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0) output[(tile.y + token) * d + col] = X(activate(g, u, weight));
}

template [[host_name("deepseek41_served_dense_decode_gate_up")]]
kernel decltype(ds41_decode_gate_up<float, packed_float4>) ds41_decode_gate_up<float, packed_float4>;
template [[host_name("deepseek41_served_dense_decode_gate_up_bf16")]]
kernel decltype(ds41_decode_gate_up<bfloat, packed_bfloat4>) ds41_decode_gate_up<bfloat, packed_bfloat4>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2>) ds41_decode_gate_up<uchar, uint2>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat>) ds41_decode_gate_up<uchar, uint2, bfloat>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact_one")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat, 1>) ds41_decode_gate_up<uchar, uint2, bfloat, 1>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact_two")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat, 2>) ds41_decode_gate_up<uchar, uint2, bfloat, 2>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact_three")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat, 3>) ds41_decode_gate_up<uchar, uint2, bfloat, 3>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact_four")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat, 4>) ds41_decode_gate_up<uchar, uint2, bfloat, 4>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact_five")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat, 5>) ds41_decode_gate_up<uchar, uint2, bfloat, 5>;
template [[host_name("deepseek41_served_dense_decode_gate_up_mx_compact_six")]]
kernel decltype(ds41_decode_gate_up<uchar, uint2, bfloat, 6>) ds41_decode_gate_up<uchar, uint2, bfloat, 6>;

inline float ds41_down_fold(float partial) {
    for (ushort stride = 16; stride >= 4; stride >>= 1) partial += simd_shuffle_xor(partial, stride);
    return partial;
}

// Six routed SIMDs per token; each shared SIMD covers four columns across
// the entire stripe. Eight-column tiles reuse routed inputs in pairs.
template<typename W, typename X, bool Expand, uint Rows, uint Cols>
inline void ds41_down(device const X *x, device const uint *ids,
    device const uchar *down, device const W *shared,
    device float *output, device atomic_uint *invalid,
    uint4 dims, uint2 tile, uint lane, uint simd,
    threadgroup float (*sums)[Cols], DS41ExpandOne hc) {
    const uint h = dims.x, d = dims.y, experts = dims.z;
    const uint first = tile.y * Rows, base = tile.x * Cols;
    if (simd < 6 * Rows) {
        const uint r = simd / 6, slot = simd % 6, token = first + r;
        const uint id = ids[token * 6 + slot];
        const ulong row = ulong(min(id, experts - 1) * h + base + lane % 4) * (d / 32);
        x += (token * 7 + slot) * d;
        float lo = 0, hi = 0;
        for (uint i = lane / 4; i < d / 32; i += 8) {
            const auto left = load_routed_block(down + (row + i) * 17);
            if constexpr (Cols == 8) {
                const auto right = load_routed_block(down + (row + i + 4 * (d / 32)) * 17);
                packed_pair(left, right, x + 32 * i, lo, hi);
            } else {
                lo = packed_dot(left, x + 32 * i, lo);
            }
        }
        lo = ds41_down_fold(id >= experts ? NAN : lo);
        if (lane < 4) sums[r * 7 + slot][lane] = lo;
        if constexpr (Cols == 8) {
            hi = ds41_down_fold(id >= experts ? NAN : hi);
            if (lane < 4) sums[r * 7 + slot][lane + 4] = hi;
        }
    } else {
        const uint offset = 4 * (simd - 6 * Rows) + lane % 4;
        const uint col = base + offset;
        x += (first * 7 + 6) * d;
        float partial[Rows] = {};
        for (uint i = lane / 4; i < (d / 32); i += 8) {
            const uint start = col * d + 32 * i;
            if constexpr (sizeof(W) == 1) {
                const uint scale = h * d + start / 32;
                shared_dots<Rows>(shared + start, x + 32 * i, 7 * d, partial, shared[scale]);
            } else {
                partial[0] = shared_dot(shared + start, x + 32 * i, partial[0]);
            }
        }
#pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            float value = ds41_down_fold(partial[r]);
            if (lane < 4) sums[r * 7 + 6][offset] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd < Rows && lane < Cols) {
        const uint token = first + simd, col = base + lane;
        float total = 0;
        for (uint j = 0; j < 7; ++j) total += sums[simd * 7 + j][lane];
        const float y = float(bfloat(total));
        if (!isfinite(y)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        const float update = isfinite(y) ? y : 0;
        output[token * h + col] = update;
        if constexpr (Expand) hc.store(col, h, update);
    }
}

template<typename W, typename X = float, uint Rows = 1, uint Cols = 4, bool Interleave = false>
kernel void ds41_decode_down(
    device const X *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uchar *down [[buffer(2)]], device const W *shared [[buffer(3)]],
    device float *output [[buffer(4)]], device atomic_uint *invalid [[buffer(5)]],
    constant uint4 &dims [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint slot [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[7 * Rows][Cols];
    if constexpr (Interleave) tile = uint2(tile.x >> 1, tile.x & 1);
    ds41_down<W, X, false, Rows, Cols>(x, ids, down, shared, output, invalid, dims, tile, lane, slot, sums, {});
}

kernel void deepseek41_served_dense_decode_down_mx_compact_expand(
    device const bfloat *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uchar *down [[buffer(2)]], device const uchar *shared [[buffer(3)]],
    device float *output [[buffer(4)]], device atomic_uint *invalid [[buffer(5)]],
    constant uint4 &dims [[buffer(6)]], device const float *residual [[buffer(7)]],
    device const float *post [[buffer(8)]], device const float *comb [[buffer(9)]],
    device float *stream [[buffer(10)]], uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint slot [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[7][4];
    ds41_down<uchar, bfloat, true, 1, 4>(x, ids, down, shared, output, invalid, dims, tile, lane,
                                        slot, sums, {residual, post, comb, stream});
}

template [[host_name("deepseek41_served_dense_decode_down")]]
kernel decltype(ds41_decode_down<float>) ds41_decode_down<float>;
template [[host_name("deepseek41_served_dense_decode_down_bf16")]]
kernel decltype(ds41_decode_down<bfloat>) ds41_decode_down<bfloat>;
template [[host_name("deepseek41_served_dense_decode_down_mx")]]
kernel decltype(ds41_decode_down<uchar>) ds41_decode_down<uchar>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact")]]
kernel decltype(ds41_decode_down<uchar, bfloat>) ds41_decode_down<uchar, bfloat>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_two")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 1, 4, true>) ds41_decode_down<uchar, bfloat, 1, 4, true>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_three")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 3>) ds41_decode_down<uchar, bfloat, 3>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_four")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 2, 8, true>) ds41_decode_down<uchar, bfloat, 2, 8, true>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_five")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 5, 8>) ds41_decode_down<uchar, bfloat, 5, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_six")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 3, 8, true>) ds41_decode_down<uchar, bfloat, 3, 8, true>;

// Unsorted Flash verification and DSpark gather. Each lane accumulates a
// quartet at a time, applies the block exponent once per lane fragment,
// then advances by a SIMD width. Reassociating these sums changes BF16 ties.
#pragma clang fp reassociate(off)
namespace flash_gather {
template <uint Step>
inline float dot_terms(device const uchar *block, device const float *x, uint offset) {
    float sum = 0;
#pragma unroll
    for (uint j = 0; j < Step; j += 4) {
        // The 17-byte stride only guarantees byte alignment. A quartet
        // never straddles the low/high nibble boundary.
        const uint t = offset + j;
        const uchar4 bytes = *reinterpret_cast<device const packed_uchar4 *>(block + 1 + t % 16);
        const ushort4 codes = (ushort4(bytes) >> (t < 16 ? 0 : 4)) & ushort4(15);
        const float4 input = *reinterpret_cast<device const packed_float4 *>(x + j);
        const float4 product = input * expert_codes(codes);
        sum += product.x + product.y + product.z + product.w;
    }
    uint e = block[0];
    return sum * as_type<float>(e ? e << 23 : 0x00400000u);
}
} // namespace flash_gather

template <bool Gate>
kernel void served_gather(constant uint4 &dims [[buffer(0)]], device const float *x [[buffer(1)]],
                         device const uchar *weight [[buffer(2)]], device const uint *ids [[buffer(3)]],
                         device float *output [[buffer(4)]], device const uchar *up [[buffer(5)]],
                         device const float *scores [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint step = Gate ? 16 : 8;
    const uint slots = dims.x, n = dims.y, k = dims.z, experts = dims.w;
    const uint col = tile.x * 4, row = tile.y, id = ids[row];
    output += row * n + col;
    if (id >= experts) {
        if (lane < 4) output[lane] = NAN;
        return;
    }
    x += (row / slots) * k;
    const uint stride = k / 32 * 17;
    const ulong base = ulong(id * n + col) * stride;
    float4 a = 0, b = 0;
    for (uint pos = lane * step; pos < k; pos += 32 * step) {
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            const ulong offset = base + j * stride + pos / 32 * 17;
            a[j] += flash_gather::dot_terms<step>(weight + offset, x + pos, pos % 32);
            if constexpr (Gate)
                b[j] += flash_gather::dot_terms<step>(up + offset, x + pos, pos % 32);
        }
    }
    a = simd_sum(a);
    if constexpr (Gate) b = simd_sum(b);
    if (lane < 4) {
        if constexpr (Gate) output[lane] = activate(a[lane], b[lane], scores[row]);
        else output[lane] = a[lane];
    }
}
template [[host_name("deepseek41_served_dense_gather_gate_up")]] kernel decltype(served_gather<true>)
    served_gather<true>;
template [[host_name("deepseek41_served_dense_gather_down")]] kernel decltype(served_gather<false>)
    served_gather<false>;
