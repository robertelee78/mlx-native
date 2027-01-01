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
            const bfloat4 x = bfloat4(input[in_base[j] + pos]);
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

// 64 columns by Blocks * 32 values of K: gate/up or the left/right halves of
// down. Each thread loads one GGUF block. Ordered K16 products keep their
// original accumulation and rounding whatever the tile holds.
//
// The memory that delivers the weights sets the pace, not the products. Two
// aligned loads fetch the 17 bytes that would take five. The bank starts on a
// word and its size is a multiple of four, so no load passes its end.
struct StoredBlock {
    uint4 codes;
    uint exponent;
};
inline StoredBlock fetch_block(const device uchar *bank, ulong at) {
    const device uint *words = reinterpret_cast<const device uint *>(bank + (at & ~ulong(3)));
    const uint shift = uint(at & 3) * 8;
    const uint4 low = uint4(*reinterpret_cast<const device packed_uint4 *>(words));
    const uint4 high = uint4(low.yzw, words[4]);
    return {shift == 24 ? high : (low >> (shift + 8)) | (high << (24 - shift)),
            (low.x >> shift) & 255u};
}
inline void stage_block(threadgroup bfloat4 *dst, thread const StoredBlock &block) {
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const ushort4 q = ushort4(as_type<uchar4>(block.codes[i]));
        dst[i] = scaled_codes(q & ushort4(15), block.exponent);
        dst[i + 4] = scaled_codes(q >> 4, block.exponent);
    }
}

template <bool Gate, typename X = packed_float4, typename Y = float, uint Blocks = 4>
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
    constexpr uint pitch = Blocks * 8 + 2; // bfloat4s
    const uint first = sg * 16;
    const bool live = first < rows;
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pack = (lane & 1) | ((lane >> 2) & 2);
    const uint stride = p.k / 4;
    uint in_base[2];
    if (live) {
        for (uint j = 0; j < 2; ++j)
            in_base[j] = (ids[base + min(first + r + j * 8, rows - 1)] / p.slots) * stride + pack;
    }

    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                     remove_addrspace_t<decltype(b)>, float>();
    // Keep both halves in scalar registers across K. Only the current
    // 16x32 fragment (16 values per lane) lives in a cooperative tensor.
    float sums[2][16] = {};
    const device uchar *bank = Gate && tid >= 32 * Blocks ? up : weight;
    const uint channel = col + (tid / Blocks) % cols;
    const ulong offset = ulong(expert * p.n + channel) * (p.k / 32 * 17) + (tid % Blocks) * 17;
    threadgroup bfloat4 stage[64 * pitch];
    for (uint pos = 0; pos < stride; pos += Blocks * 8) {
        const StoredBlock block = fetch_block(bank, offset + (pos / 8) * 17);
        // Wait for every reader before overwriting the previous blocks.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_block(stage + (tid / Blocks) * pitch + (tid % Blocks) * 8, block);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Inactive row stripes still load weights and reach every barrier.
        if (!live) continue;
#pragma unroll
        for (uint step = 0; step < Blocks * 8; step += 8) {
            // Stage two K16 fragments, then consume each half in K order.
            bfloat lhs[2][8], rhs[2][16];
#pragma unroll
            for (uint j = 0; j < 2; ++j) {
#pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    const bfloat4 x = bfloat4(input[in_base[j] + pos + step + k * 4]);
                    for (uint t = 0; t < 4; ++t) lhs[k][j * 4 + t] = x[t];
                }
            }
#pragma unroll
            for (uint h = 0; h < 2; ++h) {
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint row = h * 32 + r + j * 8;
#pragma unroll
                    for (uint k = 0; k < 2; ++k) {
                        const bfloat4 y = stage[row * pitch + step + pack + k * 4];
                        for (uint t = 0; t < 4; ++t) rhs[k][j * 4 + t] = y[t];
                    }
                }
#pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    for (uint i = 0; i < 8; ++i) a[i] = lhs[k][i];
                    for (uint i = 0; i < 16; ++i) {
                        b[i] = rhs[k][i];
                        acc[i] = sums[h][i];
                    }
                    op.run(a, b, acc);
                    for (uint i = 0; i < 16; ++i) sums[h][i] = acc[i];
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        const uint row = first + pos[1];
        if (row >= rows) continue;
        const uint id = ids[base + row], dst = id * p.n + col + pos[0];
        if constexpr (Gate) {
            output[dst] = Y(served_activation(sums[0][i], sums[1][i], scores[id]));
        } else {
            output[dst] = Y(sums[0][i]);
            output[dst + 32] = Y(sums[1][i]);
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
template [[host_name("deepseek41_served_dense_small_gate_up")]]
kernel decltype(served_tiled_experts<true, packed_bfloat4, bfloat, 2>)
    served_tiled_experts<true, packed_bfloat4, bfloat, 2>;
template [[host_name("deepseek41_served_dense_small_down")]]
kernel decltype(served_tiled_experts<false, packed_bfloat4, float, 2>)
    served_tiled_experts<false, packed_bfloat4, float, 2>;
template [[host_name("deepseek41_served_dense_small_down_bf16")]]
kernel decltype(served_tiled_experts<false, packed_bfloat4, bfloat, 2>)
    served_tiled_experts<false, packed_bfloat4, bfloat, 2>;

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

// Two codes at a time as halves: the magnitude moves to bits 9..11, the sign
// to bit 15. Both are 2^14 too small, which `block_scale` callers undo once
// per block. That product is exact, like the scale itself.
inline float4 block_quartet(RoutedBlock block, uint j) {
    const uint c = block.codes[j % 4];
    uint even, odd;
    if (j < 4) {
        even = ((c & 0x00070007u) << 9) | ((c & 0x00080008u) << 12);
        odd = ((c & 0x07000700u) << 1) | ((c & 0x08000800u) << 4);
    } else {
        even = ((c & 0x00700070u) << 5) | ((c & 0x00800080u) << 8);
        odd = ((c & 0x70007000u) >> 3) | (c & 0x80008000u);
    }
    const half2 e = as_type<half2>(even), o = as_type<half2>(odd);
    return float4(e.x, o.x, e.y, o.y);
}

// Two consecutive quartets share one aligned load.
inline float4 input_quartet(device const bfloat *x, uint j) {
    return float4(reinterpret_cast<device const bfloat4 *>(x)[j]);
}

// The scale belongs to the entire 32-term dot, not its individual terms.
template<typename X>
inline float packed_dot(RoutedBlock block, device const X *x, float sum) {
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
    return fma(block_scale(block.exponent), group * 16384.0f, sum);
}

// The slots of all rows that chose one expert. Its first slot computes them
// all, from one read of the weights; the others leave the work to it. Up to
// twelve rows, see `joint_expert`.
struct SameExpert {
    uint slots[12];
    uint count;
};

inline SameExpert same_expert(device const uint *ids, uint slot, uint rows) {
    SameExpert same;
    same.count = 0;
    const uint id = ids[slot], row = slot / 6 * 6;
    // Only a rejected route repeats an expert in one row. Such a slot works
    // for itself, so that no result stays unwritten.
    for (uint i = row; i < slot; ++i)
        if (ids[i] == id) { same.slots[same.count++] = slot; return same; }
    for (uint i = 0; i < row; ++i) if (ids[i] == id) return same;
    same.slots[same.count++] = slot;
    for (uint r = slot / 6 + 1; r < rows; ++r)
        for (uint i = 6 * r; i < 6 * r + 6; ++i)
            if (ids[i] == id) { same.slots[same.count++] = i; break; }
    return same;
}

// Feed two independent accumulators per row from its input quartet. Each
// column keeps its original 32-term fold and its own power-of-two scale.
template<uint N>
inline void packed_pairs(RoutedBlock left, RoutedBlock right, thread device const bfloat *const *x,
                         uint offset, thread float *lo, thread float *hi) {
    float a[N] = {}, b[N] = {};
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const float4 wl = block_quartet(left, j);
        const float4 wr = block_quartet(right, j);
#pragma unroll
        for (uint r = 0; r < N; ++r) {
            const float4 v = input_quartet(x[r] + offset, j);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                a[r] = fma(v[i], wl[i], a[r]);
                b[r] = fma(v[i], wr[i], b[r]);
            }
        }
    }
    const float ls = block_scale(left.exponent), rs = block_scale(right.exponent);
#pragma unroll
    for (uint r = 0; r < N; ++r) {
        lo[r] = fma(ls, a[r] * 16384.0f, lo[r]);
        hi[r] = fma(rs, b[r] * 16384.0f, hi[r]);
    }
}

// Two weight rows, `blocks` blocks from `first` on in steps of `step`.
template<uint N>
inline void routed_rows(device const uchar *left, device const uchar *right,
                        thread device const bfloat *const *x, uint first, uint step, uint blocks,
                        thread float *lo, thread float *hi) {
    for (uint i = first; i < blocks; i += step)
        packed_pairs<N>(load_routed_block(left + i * 17), load_routed_block(right + i * 17), x,
                        32 * i, lo, hi);
}

inline void routed_chunk(uint count, device const uchar *left, device const uchar *right,
                        thread device const bfloat *const *x, uint first, uint step, uint blocks,
                        thread float *lo, thread float *hi) {
    switch (count) {
        case 1: routed_rows<1>(left, right, x, first, step, blocks, lo, hi); break;
        case 2: routed_rows<2>(left, right, x, first, step, blocks, lo, hi); break;
        case 3: routed_rows<3>(left, right, x, first, step, blocks, lo, hi); break;
        case 4: routed_rows<4>(left, right, x, first, step, blocks, lo, hi); break;
        case 5: routed_rows<5>(left, right, x, first, step, blocks, lo, hi); break;
        default: routed_rows<6>(left, right, x, first, step, blocks, lo, hi); break;
    }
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

// Pack uses exact signed E4M3 bytes, then one E8M0 per 32 values. Two codes
// at a time become halves with a biased exponent. The scale undoes that bias
// and is applied once per 32 products: it is a power of two, so the sum has
// the same bits, and no input is near the largest float.
inline float4 shared_unpack(uint bits) {
    const half2 even = as_type<half2>(((bits & 0x007f007fu) << 7) | ((bits & 0x00800080u) << 8));
    const half2 odd = as_type<half2>(((bits >> 1) & 0x3f803f80u) | (bits & 0x80008000u));
    return float4(even.x, odd.x, even.y, odd.y);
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
        const float4 lo = shared_unpack(c[2 * (i % 2)]);
        const float4 hi = shared_unpack(c[2 * (i % 2) + 1]);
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
    for (uint r = 0; r < Rows; ++r) sums[r] = fma(group[r], factor, sums[r]);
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
                const uint2 wg = *reinterpret_cast<device const uint2 *>(sg + col * h + k);
                const uint2 wu = *reinterpret_cast<device const uint2 *>(su + col * h + k);
                g0 = shared_unpack(wg.x);
                g1 = shared_unpack(wg.y);
                u0 = shared_unpack(wu.x);
                u1 = shared_unpack(wu.y);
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
        float gs = 1.0f, us = 1.0f;
        if constexpr (sizeof(W) == 1) {
            const uint z = h * d + col * (h / 32) + i;
            gs = shared_scale(sg[z]);
            us = shared_scale(su[z]);
        }
        for (uint r = 0; r < rows; ++r) {
            g[r] = fma(a[r], gs, g[r]);
            u[r] = fma(b[r], us, u[r]);
        }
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

// The gate and up products of one expert, for every row that chose it.
template<typename X>
inline void ds41_same_gate(device const X *x, device const uint *ids, device const float *scores,
        device const uchar *gate, device const uchar *up, device X *output, uint4 dims, uint rows,
        uint first, uint col, uint lane) {
    const uint h = dims.x, d = dims.y, experts = dims.z;
    const SameExpert same = same_expert(ids, first, rows);
    if (same.count == 0) return;
    const uint id = ids[first];
    const ulong row = ulong(min(id, experts - 1) * d + col) * (h / 32) * 17;
    device const bfloat *inputs[6];
    for (uint r = 0; r < same.count; ++r) inputs[r] = x + same.slots[r] / 6 * h;
    float g[6] = {}, u[6] = {};
    routed_chunk(same.count, gate + row, up + row, inputs, lane, 32, h / 32, g, u);
    for (uint r = 0; r < same.count; ++r) {
        const uint slot = same.slots[r];
        const float a = simd_sum(g[r]), b = simd_sum(u[r]);
        const float weight = id < experts ? scores[slot] : NAN;
        if (lane == 0) output[(slot + slot / 6) * d + col] = X(activate(a, b, weight));
    }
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
    if constexpr (FixedRows >= 2) {
        ds41_same_gate<X>(x, ids, scores, gate, up, output, dims, rows, tile.y, col, lane);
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
        g = packed_dot(g_block, x + 32 * i, g);
        u = packed_dot(u_block, x + 32 * i, u);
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

// Eight columns of one expert's down products, for every row that chose it.
inline void ds41_same_down(device const bfloat *x, device const uint *ids, device const uchar *down,
        uint h, uint d, uint experts, uint rows, uint first, uint base, uint lane,
        threadgroup float (*sums)[8]) {
    const SameExpert same = same_expert(ids, first, rows);
    if (same.count == 0) return;
    const uint id = ids[first];
    const ulong row = ulong(min(id, experts - 1) * h + base + lane % 4) * (d / 32) * 17;
    device const bfloat *inputs[6];
    for (uint r = 0; r < same.count; ++r) inputs[r] = x + (same.slots[r] + same.slots[r] / 6) * d;
    float lo[6] = {}, hi[6] = {};
    routed_chunk(same.count, down + row, down + row + 4 * (d / 32) * 17, inputs, lane / 4, 8,
                         d / 32, lo, hi);
    for (uint r = 0; r < same.count; ++r) {
        const uint sum = same.slots[r] + same.slots[r] / 6;
        const float a = ds41_down_fold(id >= experts ? NAN : lo[r]);
        const float b = ds41_down_fold(id >= experts ? NAN : hi[r]);
        if (lane < 4) { sums[sum][lane] = a; sums[sum][lane + 4] = b; }
    }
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
    // Thirty SIMDs at most compute experts: the last row of six is done by
    // those of the first, and more often than not another row has its experts.
    constexpr uint Workers = Rows == 6 ? 30 : 6 * Rows;
    if constexpr (Cols == 8) {
        for (uint at = simd; simd < Workers && at < 6 * Rows; at += Workers) {
            ds41_same_down(x, ids, down, h, d, experts, Rows, at, base, lane, sums);
        }
    }
    if (Cols == 4 && simd < Workers) {
        const uint r = simd / 6, slot = simd % 6, token = first + r;
        const uint id = ids[token * 6 + slot];
        const ulong row = ulong(min(id, experts - 1) * h + base + lane % 4) * (d / 32);
        x += (token * 7 + slot) * d;
        float lo = 0;
        for (uint i = lane / 4; i < d / 32; i += 8)
            lo = packed_dot(load_routed_block(down + (row + i) * 17), x + 32 * i, lo);
        lo = ds41_down_fold(id >= experts ? NAN : lo);
        if (lane < 4) sums[r * 7 + slot][lane] = lo;
    } else if (simd >= Workers) {
        const uint offset = 4 * (simd - Workers) + lane % 4;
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
        if constexpr (Expand) hc.store(token, col, h, update);
    }
}

template<typename W, typename X = float, uint Rows = 1, uint Cols = 4>
kernel void ds41_decode_down(
    device const X *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uchar *down [[buffer(2)]], device const W *shared [[buffer(3)]],
    device float *output [[buffer(4)]], device atomic_uint *invalid [[buffer(5)]],
    constant uint4 &dims [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint slot [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[7 * Rows][Cols];
    ds41_down<W, X, false, Rows, Cols>(x, ids, down, shared, output, invalid, dims, tile, lane, slot, sums, {});
}

// The same sums as ds41_decode_down, then each row's four streams.
template<uint Rows, uint Cols>
kernel void ds41_decode_down_expand(
    device const bfloat *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uchar *down [[buffer(2)]], device const uchar *shared [[buffer(3)]],
    device float *output [[buffer(4)]], device atomic_uint *invalid [[buffer(5)]],
    constant uint4 &dims [[buffer(6)]], device const float *residual [[buffer(7)]],
    device const float *post [[buffer(8)]], device const float *comb [[buffer(9)]],
    device float *stream [[buffer(10)]], uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint slot [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[7 * Rows][Cols];
    ds41_down<uchar, bfloat, true, Rows, Cols>(x, ids, down, shared, output, invalid, dims, tile,
                                              lane, slot, sums, {residual, post, comb, stream});
}
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_expand")]]
kernel decltype(ds41_decode_down_expand<1, 4>) ds41_decode_down_expand<1, 4>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_two_expand")]]
kernel decltype(ds41_decode_down_expand<2, 8>) ds41_decode_down_expand<2, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_three_expand")]]
kernel decltype(ds41_decode_down_expand<3, 8>) ds41_decode_down_expand<3, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_four_expand")]]
kernel decltype(ds41_decode_down_expand<4, 8>) ds41_decode_down_expand<4, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_five_expand")]]
kernel decltype(ds41_decode_down_expand<5, 8>) ds41_decode_down_expand<5, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_six_expand")]]
kernel decltype(ds41_decode_down_expand<6, 8>) ds41_decode_down_expand<6, 8>;

template [[host_name("deepseek41_served_dense_decode_down")]]
kernel decltype(ds41_decode_down<float>) ds41_decode_down<float>;
template [[host_name("deepseek41_served_dense_decode_down_bf16")]]
kernel decltype(ds41_decode_down<bfloat>) ds41_decode_down<bfloat>;
template [[host_name("deepseek41_served_dense_decode_down_mx")]]
kernel decltype(ds41_decode_down<uchar>) ds41_decode_down<uchar>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact")]]
kernel decltype(ds41_decode_down<uchar, bfloat>) ds41_decode_down<uchar, bfloat>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_two")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 2, 8>) ds41_decode_down<uchar, bfloat, 2, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_three")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 3, 8>) ds41_decode_down<uchar, bfloat, 3, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_four")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 4, 8>) ds41_decode_down<uchar, bfloat, 4, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_five")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 5, 8>) ds41_decode_down<uchar, bfloat, 5, 8>;
template [[host_name("deepseek41_served_dense_decode_down_mx_compact_six")]]
kernel decltype(ds41_decode_down<uchar, bfloat, 6, 8>) ds41_decode_down<uchar, bfloat, 6, 8>;

// Seven to twelve rows of several agents. Every SIMD works on one expert and
// waits for no other: the gate and up rows of one column, or eight rows of
// down. A last small pass adds each row's seven products.
constant constexpr uint JointH = 5120, JointD = 2304;

// As `same_expert`, but the lanes compare the ids together.
inline SameExpert joint_expert(device const uint *ids, uint slot, uint rows, uint lane) {
    const uint id = ids[slot], row = slot / 6, all = 6 * rows;
    uint3 hits;
#pragma unroll
    for (uint j = 0; j < 3; ++j) {
        const uint at = lane + 32 * j;
        hits[j] = uint(at < all && ids[min(at, all - 1)] == id) << lane;
    }
    hits = simd_or(hits);
    SameExpert same;
    same.count = 0;
    bool taken = false;
    uint last = rows;
    for (uint j = 0; j < 3; ++j) {
        for (uint left = hits[j]; left != 0; left &= left - 1) {
            const uint at = 32 * j + ctz(left);
            if (at / 6 < row) {
                taken = true;
            } else if (at < slot) {
                // Repeated in its own row: it works for itself.
                same.slots[0] = slot;
                same.count = 1;
                return same;
            } else if (at / 6 != last) {
                last = at / 6;
                same.slots[same.count++] = at;
            }
        }
    }
    if (taken) same.count = 0;
    return same;
}

template<uint N>
inline void joint_gate_rows(device const uchar *gate, device const uchar *up,
                            thread device const bfloat *const *x, thread const uint *slots,
                            device const float *scores, device bfloat *output, uint col, bool valid,
                            uint lane) {
    float g[N] = {}, u[N] = {};
#pragma unroll
    for (uint i = 0; i < JointH / 1024; ++i) {
        const uint block = lane + 32 * i;
        packed_pairs<N>(load_routed_block(gate + block * 17), load_routed_block(up + block * 17), x,
                        32 * block, g, u);
    }
#pragma unroll
    for (uint r = 0; r < N; ++r) {
        const uint slot = slots[r];
        const float a = simd_sum(g[r]), b = simd_sum(u[r]);
        const float weight = valid ? scores[slot] : NAN;
        if (lane == 0) output[(slot + slot / 6) * JointD + col] = bfloat(activate(a, b, weight));
    }
}

kernel void deepseek41_served_dense_joint_gate_up(
    device const bfloat *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const float *scores [[buffer(2)]], device const uchar *gate [[buffer(3)]],
    device const uchar *up [[buffer(4)]], device const uchar *sg [[buffer(5)]],
    device const uchar *su [[buffer(6)]], device bfloat *output [[buffer(7)]],
    constant uint4 &dims [[buffer(8)]], uint tile [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint experts = dims.z, rows = dims.w;
    // The shared expert takes six rows per slot.
    const uint slots = 6 * rows + 2;
    const uint slot = tile % slots, col = tile / slots * simds + simd;
    if (slot >= 6 * rows) {
        const uint first = (slot - 6 * rows) * 6;
        ds41_shared_gate<uchar, uint2>(x + first * JointH, sg, su, output + first * 7 * JointD, JointH,
                                       JointD, min(6u, rows - first), col, lane);
        return;
    }
    const SameExpert same = joint_expert(ids, slot, rows, lane);
    if (same.count == 0) return;
    const uint id = ids[slot];
    const bool valid = id < experts;
    const ulong row = ulong(min(id, experts - 1) * JointD + col) * (JointH / 32 * 17);
    device const bfloat *inputs[12];
    for (uint r = 0; r < same.count; ++r) inputs[r] = x + same.slots[r] / 6 * JointH;
    // Reading the weights again for the next four rows is a cache hit.
    for (uint at = 0; at < same.count; at += 4) {
        thread device const bfloat *const *in = inputs + at;
        thread const uint *to = same.slots + at;
        switch (same.count - at) {
            case 1: joint_gate_rows<1>(gate + row, up + row, in, to, scores, output, col, valid, lane); break;
            case 2: joint_gate_rows<2>(gate + row, up + row, in, to, scores, output, col, valid, lane); break;
            case 3: joint_gate_rows<3>(gate + row, up + row, in, to, scores, output, col, valid, lane); break;
            default: joint_gate_rows<4>(gate + row, up + row, in, to, scores, output, col, valid, lane); break;
        }
    }
}

template<uint N>
inline void joint_down_rows(device const uchar *low, device const uchar *high,
                            thread device const bfloat *const *x, thread const uint *slots,
                            device float *sums, bool valid, uint lane) {
    float lo[N] = {}, hi[N] = {};
#pragma unroll
    for (uint i = 0; i < JointD / 256; ++i) {
        const uint block = lane / 4 + 8 * i;
        packed_pairs<N>(load_routed_block(low + block * 17), load_routed_block(high + block * 17), x,
                        32 * block, lo, hi);
    }
#pragma unroll
    for (uint r = 0; r < N; ++r) {
        const float a = ds41_down_fold(valid ? lo[r] : NAN);
        const float b = ds41_down_fold(valid ? hi[r] : NAN);
        device float *to = sums + (slots[r] + slots[r] / 6) * JointH + lane;
        if (lane < 4) { to[0] = a; to[4] = b; }
    }
}

kernel void deepseek41_served_dense_joint_down(
    device const bfloat *x [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uchar *down [[buffer(2)]], device const uchar *shared [[buffer(3)]],
    device float *sums [[buffer(4)]], constant uint4 &dims [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint experts = dims.z, rows = dims.w;
    // The shared expert takes three rows per slot.
    const uint slots = 6 * rows + 4;
    const uint slot = tile % slots, base = (tile / slots * simds + simd) * 8;
    if (slot >= 6 * rows) {
        const uint first = (slot - 6 * rows) * 3;
        if (first >= rows) return;
        const uint count = min(3u, rows - first);
        for (uint col = base + lane % 4; col < base + 8; col += 4) {
            float partial[3] = {};
            for (uint i = lane / 4; i < JointD / 32; i += 8) {
                const uint start = col * JointD + 32 * i;
                const uchar scale = shared[JointH * JointD + start / 32];
                device const bfloat *v = x + (first * 7 + 6) * JointD + 32 * i;
                switch (count) {
                    case 1: shared_dots<1>(shared + start, v, 7 * JointD, partial, scale); break;
                    case 2: shared_dots<2>(shared + start, v, 7 * JointD, partial, scale); break;
                    default: shared_dots<3>(shared + start, v, 7 * JointD, partial, scale); break;
                }
            }
            for (uint r = 0; r < count; ++r) {
                const float value = ds41_down_fold(partial[r]);
                if (lane < 4) sums[((first + r) * 7 + 6) * JointH + col] = value;
            }
        }
        return;
    }
    const SameExpert same = joint_expert(ids, slot, rows, lane);
    if (same.count == 0) return;
    const uint id = ids[slot];
    const bool valid = id < experts;
    device const uchar *low =
        down + ulong(min(id, experts - 1) * JointH + base + lane % 4) * (JointD / 32 * 17);
    device const uchar *high = low + 4 * (JointD / 32 * 17);
    device const bfloat *inputs[12];
    for (uint r = 0; r < same.count; ++r) inputs[r] = x + (same.slots[r] + same.slots[r] / 6) * JointD;
    sums += base;
    for (uint at = 0; at < same.count; at += 4) {
        thread device const bfloat *const *in = inputs + at;
        thread const uint *to = same.slots + at;
        switch (same.count - at) {
            case 1: joint_down_rows<1>(low, high, in, to, sums, valid, lane); break;
            case 2: joint_down_rows<2>(low, high, in, to, sums, valid, lane); break;
            case 3: joint_down_rows<3>(low, high, in, to, sums, valid, lane); break;
            default: joint_down_rows<4>(low, high, in, to, sums, valid, lane); break;
        }
    }
}

kernel void deepseek41_served_dense_joint_sum(
    device const float *sums [[buffer(0)]], device float *output [[buffer(1)]],
    device atomic_uint *invalid [[buffer(2)]], uint at [[thread_position_in_grid]]) {
    const uint row = at / JointH, col = at % JointH;
    float total = 0;
    for (uint j = 0; j < 7; ++j) total += sums[(row * 7 + j) * JointH + col];
    const float y = float(bfloat(total));
    if (!isfinite(y)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    output[at] = isfinite(y) ? y : 0;
}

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
