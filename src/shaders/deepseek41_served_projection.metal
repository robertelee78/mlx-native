#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

namespace ds41_oa {
struct Params {
    uint rows, rank, width, heads;
};

// Offsets for both operands are in packs of four consecutive channels.
constant uint head = 512 / 4;
constant uint row = 64 * head;

// One lane owns sixteen channels. Each scale applies to eight four-byte packs.
inline float4 unpack(uint code, uchar scale) {
    const ushort4 raw = ushort4(as_type<uchar4>(code));
    const half4 v = as_type<half4>(((raw & ushort4(127)) << 7) | ((raw & ushort4(128)) << 8));
    return float4(v) * as_type<float>((uint(scale) + 8u) << 23);
}

template<uint R, typename W>
inline void vector_head(device const packed_float4 *x, device const W *w,
                        device const uchar *scales, uint stride, uint lane, threadgroup float *part) {
    // Reuse each weight across all accepted and speculative rows. Stream
    // the much smaller input in pairs instead of keeping six rows live.
    for (uint c = 0; c < 8; ++c) {
        float4 weights[4];
        for (uint i = 0; i < 4; ++i) {
            const uint index = c * stride + 4 * lane + i;
            if constexpr (sizeof(W) == 4) weights[i] = unpack(w[index], scales[index / 8]);
            else weights[i] = float4(bfloat4(w[index]));
        }
        #pragma unroll 2
        for (uint r = 0; r < R; ++r) {
            auto src = x + r * row + 4 * lane;
            float v = dot(float4(src[0]), weights[0]);
            for (uint i = 1; i < 4; ++i) v += dot(float4(src[i]), weights[i]);
            float sum = simd_sum(v);
            if (lane == (r * 8 + c) % 32) part[r * 8 + c] = sum;
        }
    }
}

// Reuse the lane's F32 heads across all eight columns. Limit the live
// tile to two rows at width five (2+2+1), three at width six (3+3).
// Re-decode the packed weights per tile; keep each dot and fold intact.
template<uint R, uint Stripe>
inline void verify_head(device const packed_float4 *x, device const uint *w,
                        device const uchar *scales, uint stride, uint lane, threadgroup float *part) {
    #pragma unroll
    for (uint base = 0; base < R; base += Stripe) {
        float4 inputs[Stripe][4];
        #pragma unroll
        for (uint d = 0; d < Stripe; ++d) {
            if (base + d >= R) continue;
            auto src = x + (base + d) * row + 4 * lane;
            for (uint i = 0; i < 4; ++i) inputs[d][i] = float4(src[i]);
        }
        #pragma unroll 2
        for (uint c = 0; c < 8; ++c) {
            float4 weights[4];
            for (uint i = 0; i < 4; ++i) {
                const uint index = c * stride + 4 * lane + i;
                weights[i] = unpack(w[index], scales[index / 8]);
            }
            #pragma unroll
            for (uint d = 0; d < Stripe; ++d) {
                if (base + d >= R) continue;
                float v = dot(inputs[d][0], weights[0]);
                for (uint i = 1; i < 4; ++i) v += dot(inputs[d][i], weights[i]);
                float sum = simd_sum(v);
                const uint at = (base + d) * 8 + c;
                if (lane == at % 32) part[at] = sum;
            }
        }
    }
}

// A threadgroup keeps every partial for its output tile on chip. With the
// trained eight heads per group there is one SIMD group per head, one barrier
// and one output per active thread. Larger groups reuse the tile in head order.
constant uint N = 8;
template<bool Verify = false, typename W>
inline void project(constant Params &p, device const packed_float4 *input,
                    device const W *weight, device float *out,
                    uint2 tile, uint lane, uint sg, threadgroup float *parts) {
    uint first = tile.y * p.rank + tile.x * N;
    uint stride = p.heads * head;
    uint parallel = min(8u, p.heads);
    uint count = p.rows * N;
    uint tid = sg * 32 + lane;
    // Only groups of 16+ heads take multiple passes, with at most one
    // output per thread (256 threads, at most 6 * 8 results).
    float carry = 0.0f;
    for (uint start = 0; start < p.heads; start += parallel) {
        if (start != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint offset = (start + sg) * head;
        auto x = input + tile.y * stride + offset;
        auto w = weight + first * stride + offset;
        device const uchar *scales = nullptr;
        if constexpr (sizeof(W) == 4) {
            scales = reinterpret_cast<device const uchar *>(weight + p.width * stride)
                   + (first * stride + offset) / 8;
        }
        auto part = parts + sg * count;
        if constexpr (Verify) {
            if (p.rows == 6) verify_head<6, 3>(x, w, scales, stride, lane, part);
            else verify_head<5, 2>(x, w, scales, stride, lane, part);
        } else switch (p.rows) {
            case 1: vector_head<1>(x, w, scales, stride, lane, part); break;
            case 2: vector_head<2>(x, w, scales, stride, lane, part); break;
            case 3: vector_head<3>(x, w, scales, stride, lane, part); break;
            case 4: vector_head<4>(x, w, scales, stride, lane, part); break;
            case 5: vector_head<5>(x, w, scales, stride, lane, part); break;
            case 6: vector_head<6>(x, w, scales, stride, lane, part); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = tid; index < count; index += parallel * 32) {
            float sum = carry;
            for (uint h = 0; h < parallel; ++h) sum += parts[h * count + index];
            if (start + parallel == p.heads)
                out[(index / N) * p.width + first + index % N] = float(bfloat(sum));
            else
                carry = sum;
        }
    }
}
} // namespace ds41_oa

kernel void deepseek41_served_projection_vector(
    constant ds41_oa::Params &p [[buffer(0)]],
    device const packed_float4 *x [[buffer(1)]],
    device const packed_bfloat4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8 * 6 * 8];
    ds41_oa::project(p, x, w, out, tile, lane, sg, parts);
}

kernel void deepseek41_served_projection_mx_vector(
    constant ds41_oa::Params &p [[buffer(0)]],
    device const packed_float4 *x [[buffer(1)]],
    device const uint *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8 * 6 * 8];
    ds41_oa::project(p, x, w, out, tile, lane, sg, parts);
}

kernel void deepseek41_served_projection_mx_verify(
    constant ds41_oa::Params &p [[buffer(0)]],
    device const packed_float4 *x [[buffer(1)]],
    device const uint *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8 * 6 * 8];
    ds41_oa::project<true>(p, x, w, out, tile, lane, sg, parts);
}
