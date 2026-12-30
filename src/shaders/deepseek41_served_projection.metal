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

// The same codes without their scale, two at a time as halves. A sum of
// products may be scaled once at its end: that is a power of two.
inline float4 codes4(uint code) {
    const half2 even = as_type<half2>(((code & 0x007f007fu) << 7) | ((code & 0x00800080u) << 8));
    const half2 odd = as_type<half2>(((code >> 1) & 0x3f803f80u) | (code & 0x80008000u));
    return float4(even.x, odd.x, even.y, odd.y);
}
inline float scale4(uint exponent) { return as_type<float>((exponent + 8u) << 23); }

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

// The exact packed bank has 8 groups of 1024 columns and 8 heads per
// group. Each lane fetches 16 channels at a time from the aligned bank;
// input views still need only scalar alignment. One stripe covers up to
// three rows. With two rows there is room to read four columns ahead.
template<uint R, typename Out>
inline void verify(device const packed_float4 *input, device const uint4 *bank,
                   device Out *out, uint2 tile, uint lane, uint sg, threadgroup float *parts) {
    constexpr uint stripe = R == 4 ? 2 : 3;
    constexpr uint step = R == 6 ? 8 : (R == 2 ? 4 : 2);
    constexpr uint stride = 4096 / 16;
    constexpr uint count = R * 8;
    const uint first = tile.y * 1024 + tile.x * 8;
    const uint offset = first * stride + sg * 32 + lane;
    auto scales = reinterpret_cast<device const uchar *>(bank + 8192 * stride);
    auto src = input + (tile.y * 8 + sg) * head + lane * 4;
    #pragma unroll
    for (uint start = 0; start < 8; start += step) {
        uint4 codes[step];
        uint exponents[step];
        #pragma unroll
        for (uint c = 0; c < step; ++c) {
            const uint index = offset + (start + c) * stride;
            codes[c] = bank[index];
            exponents[c] = scales[index / 2];
        }
        #pragma unroll
        for (uint base = 0; base < R; base += stripe) {
            float4 inputs[stripe][4];
            #pragma unroll
            for (uint d = 0; d < stripe; ++d) {
                if (base + d >= R) continue;
                for (uint i = 0; i < 4; ++i) inputs[d][i] = float4(src[(base + d) * row + i]);
            }
            #pragma unroll 2
            for (uint c = 0; c < step; ++c) {
                float4 weights[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) weights[i] = codes4(codes[c][i]);
                #pragma unroll
                for (uint d = 0; d < stripe; ++d) {
                    if (base + d >= R) continue;
                    float v = dot(inputs[d][0], weights[0]);
                    for (uint i = 1; i < 4; ++i) v += dot(inputs[d][i], weights[i]);
                    // Both halves of a lane's sixteen values share one scale.
                    const float sum = simd_sum(v * scale4(exponents[c]));
                    const uint at = (base + d) * 8 + start + c;
                    if (lane == at % 32) parts[sg * count + at] = sum;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32 + lane;
    if (tid < count) {
        float sum = 0.0f;
        for (uint h = 0; h < 8; ++h) sum += parts[h * count + tid];
        out[(tid / 8) * 8192 + first + tid % 8] = Out(bfloat(sum));
    }
}

// A threadgroup keeps every partial for its output tile on chip. With the
// trained eight heads per group there is one SIMD group per head, one barrier
// and one output per active thread. Larger groups reuse the tile in head order.
constant uint N = 8;
template<typename W>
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
        switch (p.rows) {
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

template<typename Out>
kernel void ds41_projection_verify(
    constant ds41_oa::Params &p [[buffer(0)]],
    device const packed_float4 *x [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device Out *out [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8 * 6 * 8];
    switch (p.rows) {
        case 2: ds41_oa::verify<2>(x, w, out, tile, lane, sg, parts); break;
        case 3: ds41_oa::verify<3>(x, w, out, tile, lane, sg, parts); break;
        case 4: ds41_oa::verify<4>(x, w, out, tile, lane, sg, parts); break;
        case 5: ds41_oa::verify<5>(x, w, out, tile, lane, sg, parts); break;
        case 6: ds41_oa::verify<6>(x, w, out, tile, lane, sg, parts); break;
    }
}

// Up to twelve rows: two neighbouring groups divide the rows of a tile, so
// that the memory delivers its weights once.
kernel void deepseek41_served_projection_mx_mid_joint(
    constant ds41_oa::Params &p [[buffer(0)]],
    device const packed_float4 *x [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8 * 6 * 8];
    const uint first = tile.x % 2 * 6;
    tile.x /= 2;
    x += first * ds41_oa::row;
    out += first * 8192;
    switch (min(6u, p.rows - first)) {
        case 1: ds41_oa::verify<1>(x, w, out, tile, lane, sg, parts); break;
        case 2: ds41_oa::verify<2>(x, w, out, tile, lane, sg, parts); break;
        case 3: ds41_oa::verify<3>(x, w, out, tile, lane, sg, parts); break;
        case 4: ds41_oa::verify<4>(x, w, out, tile, lane, sg, parts); break;
        case 5: ds41_oa::verify<5>(x, w, out, tile, lane, sg, parts); break;
        default: ds41_oa::verify<6>(x, w, out, tile, lane, sg, parts); break;
    }
}

template [[host_name("deepseek41_served_projection_mx_verify")]]
kernel decltype(ds41_projection_verify<float>) ds41_projection_verify<float>;
template [[host_name("deepseek41_served_projection_mx_mid")]]
kernel decltype(ds41_projection_verify<bfloat>) ds41_projection_verify<bfloat>;
