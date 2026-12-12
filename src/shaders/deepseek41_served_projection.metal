#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

namespace ds41_oa {
struct Params {
    uint rows, rank, width, heads;
};

// Offsets for both operands are in packs of four consecutive channels.
constant uint head = 512 / 4;
constant uint row = 64 * head;

// One SIMD lane owns sixteen consecutive channels. E8M0 scales in the
// resident weight are already folded into each group of 32 channels.
template<uint R>
inline void vector_head(device const packed_float4 *x, device const packed_bfloat4 *w,
                        uint stride, uint lane, threadgroup float *part) {
    float4 values[R][4];
    for (uint r = 0; r < R; ++r)
        for (uint i = 0; i < 4; ++i)
            values[r][i] = x[r * row + 4 * lane + i];
    for (uint c = 0; c < 8; ++c) {
        float4 weights[4];
        for (uint i = 0; i < 4; ++i)
            weights[i] = float4(bfloat4(w[c * stride + 4 * lane + i]));
        for (uint r = 0; r < R; ++r) {
            float v = dot(values[r][0], weights[0]);
            for (uint i = 1; i < 4; ++i) v += dot(values[r][i], weights[i]);
            float sum = simd_sum(v);
            if (lane == r * 8 + c) part[r * 8 + c] = sum;
        }
    }
}

// For each 64-channel block the four K=16 products visit alternating
// packs: {0,4,8,12}, then {1,5,9,13}, etc. A linear K walk changes ties.
inline void matrix_head(device const packed_float4 *x, device const packed_bfloat4 *w,
                        uint stride, uint rows, uint lane, threadgroup float *part) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    for (uint e = 0; e < 16; ++e) acc[e] = 0.0f;
    for (uint e = 0; e < 8; ++e) a[e] = bfloat(0);

    // Native M5 fragment ownership. Only the first eight rows can be live.
    uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    uint col = 4 * ((lane & 1) | ((lane >> 2) & 2));
    for (uint base = 0; base < head; base += 16) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            uint pack = base + col + i;
            if (r < rows) {
                bfloat4 v = bfloat4(float4(x[r * row + pack]));
                for (uint e = 0; e < 4; ++e) a[e] = v[e];
            }
            for (uint j = 0; j < 4; ++j) {
                bfloat4 v = w[(r + j * 8) * stride + pack];
                for (uint e = 0; e < 4; ++e) b[j * 4 + e] = v[e];
            }
            op.run(a, b, acc);
        }
    }
    if (r < rows) {
        for (uint e = 0; e < 4; ++e) {
            part[r * 32 + col + e] = acc[e];
            part[r * 32 + col + 16 + e] = acc[8 + e];
        }
    }
}

// A threadgroup keeps every partial for its output tile on chip. With the
// trained eight heads per group there is one SIMD group per head, one barrier
// and one output per active thread. Larger groups reuse the tile in head order.
template<uint N>
inline void project(constant Params &p, device const packed_float4 *input,
                    device const packed_bfloat4 *weight, device float *out,
                    uint2 tile, uint lane, uint sg, threadgroup float *parts) {
    uint first = tile.y * p.rank + tile.x * N;
    uint stride = p.heads * head;
    uint parallel = min(8u, p.heads);
    uint count = p.rows * N;
    uint tid = sg * 32 + lane;
    // Only groups of 16+ heads take multiple passes, with at most one
    // output per thread (256 threads, at most 6 * 32 results).
    float carry = 0.0f;
    for (uint start = 0; start < p.heads; start += parallel) {
        if (start != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint offset = (start + sg) * head;
        auto x = input + tile.y * stride + offset;
        auto w = weight + first * stride + offset;
        auto part = parts + sg * count;
        if constexpr (N == 8) {
            switch (p.rows) {
                case 1: vector_head<1>(x, w, stride, lane, part); break;
                case 2: vector_head<2>(x, w, stride, lane, part); break;
                default: vector_head<3>(x, w, stride, lane, part); break;
            }
        } else {
            matrix_head(x, w, stride, p.rows, lane, part);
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
    threadgroup float parts[8 * 3 * 8];
    ds41_oa::project<8>(p, x, w, out, tile, lane, sg, parts);
}

kernel void deepseek41_served_projection_matrix(
    constant ds41_oa::Params &p [[buffer(0)]],
    device const packed_float4 *x [[buffer(1)]],
    device const packed_bfloat4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8 * 6 * 32];
    ds41_oa::project<32>(p, x, w, out, tile, lane, sg, parts);
}
