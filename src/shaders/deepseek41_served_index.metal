#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

namespace served_index {
struct Params {
    uint batch, queries, keys, start, ratio, heads, dim, top_k;
    int offset;
};

// A nonfinite dot must invalidate its key even under ReLU or a zero weight:
// zero for the bits of finite negative values only.
inline float positive(float v) {
    return as_type<uint>(v) - 0x80000001u < 0x7f7fffffu ? 0.0f : v;
}

inline uint visible(constant Params &p, uint row) {
    return (p.start + row + 1) / p.ratio;
}

// The four lanes of an M5 matrix row read adjacent pairs of BF16 packs in
// each 32-channel stripe. Each pair contributes to two successive MMAs.
inline uint decode_pack(uint step, uint pair) {
    return (step / 2) * 8 + pair * 2 + step % 2;
}
} // namespace served_index

// Short batches: place the 32 heads on the column axis so every matrix
// element does useful work even when only one query is present.
inline void served_index_decode(
        constant served_index::Params &p,
        device const packed_bfloat4 *queries, device const packed_bfloat4 *keys,
        device const float *weights, device float *scores, device const int *mask,
        uint2 group, uint2 grid, uint sg, uint lane) {
    const uint row = group.x;
    const uint limit = served_index::visible(p, row);
    const uint stride = grid.y * 64;
    uint base = group.y * 64 + sg * 16;
    const uint width = 2048 * 8;
    device float *out = scores + ulong(row) * width;
    if (base < width) {
        constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<spec, execution_simdgroup> mm;
        auto left = mm.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto right = mm.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto dots = mm.get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>,
            remove_addrspace_t<decltype(right)>, float>();
        const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
        const uint pair = (lane & 1) | ((lane >> 2) & 2);
        bfloat4 q[8][4];
        float w[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            w[i] = weights[row * 32 + pair * 4 + (i / 4) * 16 + i % 4];
            const uint pack = served_index::decode_pack(i, pair);
            for (uint j = 0; j < 4; ++j)
                q[i][j] = queries[(row * 32 + r + 8 * j) * 32 + pack];
        }

        for (; base < width; base += stride) {
            // Each half-tile follows one eight-key candidate. Check the ID
            // before multiplication, even for masks rejected by selection.
            uint block[2];
            for (uint j = 0; j < 2; ++j) {
                const uint id = uint(mask[row * 2048 + base / 8 + j]);
                block[j] = id < (limit + 7) / 8 ? id * 8 : limit;
            }
            #pragma unroll
            for (uint i = 0; i < 16; ++i) dots[i] = 0.0f;
            #pragma unroll
            for (uint step = 0; step < 8; ++step) {
                const uint pack = served_index::decode_pack(step, pair);
                for (uint j = 0; j < 2; ++j) {
                    const uint pos = block[j] + r;
                    const uint key = pos < limit ? pos : 0;
                    const bfloat4 v = keys[ulong(key) * 32 + pack];
                    for (uint i = 0; i < 4; ++i) left[j * 4 + i] = v[i];
                }
                for (uint j = 0; j < 4; ++j)
                    for (uint i = 0; i < 4; ++i) right[j * 4 + i] = q[step][j][i];
                mm.run(left, right, dots);
            }
            // Each lane owns two keys and two groups of four heads. Add the
            // eight terms locally before combining the four head partitions.
            float2 sum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const uint j = (i / 4) * 8 + i % 4;
                sum += w[i] * float2(served_index::positive(dots[j]),
                                    served_index::positive(dots[j + 4]));
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            if (pair == 0) {
                for (uint i = 0; i < 2; ++i) {
                    const uint key = base + r + i * 8;
                    if (key < width)
                        out[key] = block[i] + r < limit && isfinite(sum[i]) ? sum[i] : -INFINITY;
                }
            }
        }
    }
}

// Decode over all keys. Every SIMD group of a threadgroup takes another row
// over the same 16 keys, so that a key comes from memory once for all rows.
// The query operands stay in their tensors. The scores are those of
// `served_index_decode`: the same products, added in the same order.
kernel void deepseek41_served_index_decode(
        constant served_index::Params &p [[buffer(0)]],
        device const packed_bfloat4 *queries [[buffer(1)]],
        device const packed_bfloat4 *keys [[buffer(2)]],
        device const float *weights [[buffer(3)]],
        device float *scores [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        uint groups [[threadgroups_per_grid]],
        uint row [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.queries) return;
    const uint limit = served_index::visible(p, row);
    const uint stride = groups * 16;
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pair = (lane & 1) | ((lane >> 2) & 2);
    device float *out = scores + ulong(row) * p.keys;
    uint base = group * 16;
    if (base < limit) {
        constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<spec, execution_simdgroup> mm;
        auto left = mm.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        device const packed_bfloat4 *query = queries + (row * 32 + r) * 32 + pair * 2;
        float w[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i)
            w[i] = weights[row * 32 + pair * 4 + (i / 4) * 16 + i % 4];
        // The size of a cooperative tensor is not a constant expression, so
        // there can be no array of them.
#define SERVED_INDEX_STEPS(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define SERVED_INDEX_QUERY(S) \
        auto q##S = mm.get_right_input_cooperative_tensor<bfloat, bfloat, float>(); \
        for (uint j = 0; j < 4; ++j) { \
            const bfloat4 v = query[j * 256 + served_index::decode_pack(S, 0)]; \
            for (uint i = 0; i < 4; ++i) q##S[j * 4 + i] = v[i]; \
        }
        SERVED_INDEX_STEPS(SERVED_INDEX_QUERY)
        for (; base < limit; base += stride) {
            // A lane past the last visible key reads that key; its score is
            // not stored.
            device const packed_bfloat4 *a =
                keys + ulong(min(base + r, limit - 1)) * 32 + pair * 2;
            device const packed_bfloat4 *b =
                keys + ulong(min(base + r + 8, limit - 1)) * 32 + pair * 2;
            auto dots = mm.get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>,
                remove_addrspace_t<decltype(q0)>, float>();
            #pragma unroll
            for (uint i = 0; i < 16; ++i) dots[i] = 0.0f;
#define SERVED_INDEX_RUN(S) { \
            const bfloat4 x = a[served_index::decode_pack(S, 0)]; \
            const bfloat4 y = b[served_index::decode_pack(S, 0)]; \
            for (uint i = 0; i < 4; ++i) { left[i] = x[i]; left[4 + i] = y[i]; } \
            mm.run(left, q##S, dots); \
        }
            SERVED_INDEX_STEPS(SERVED_INDEX_RUN)
            float2 sum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const uint j = (i / 4) * 8 + i % 4;
                sum += w[i] * float2(served_index::positive(dots[j]),
                                    served_index::positive(dots[j + 4]));
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            if (pair == 0) {
                for (uint i = 0; i < 2; ++i) {
                    const uint key = base + r + i * 8;
                    if (key < p.keys)
                        out[key] = key < limit && isfinite(sum[i]) ? sum[i] : -INFINITY;
                }
            }
        }
#undef SERVED_INDEX_RUN
#undef SERVED_INDEX_QUERY
#undef SERVED_INDEX_STEPS
    }
    // No tensor or weight loads for the wholly future portion of a stream.
    for (; base < p.keys; base += stride)
        if (lane < 16 && base + lane < p.keys) out[base + lane] = -INFINITY;
}

kernel void deepseek41_served_index_gather(
        constant served_index::Params &p [[buffer(0)]],
        device const packed_bfloat4 *queries [[buffer(1)]],
        device const packed_bfloat4 *keys [[buffer(2)]],
        device const float *weights [[buffer(3)]],
        device float *scores [[buffer(4)]],
        device const int *mask [[buffer(5)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    served_index_decode(p, queries, keys, weights, scores, mask, group, grid, sg, lane);
}

// Prefill: share 32 keys across one or two 16-query SIMD groups. Keep the
// score tile in registers across all heads, without any head reduction tree.
kernel void deepseek41_served_index_prefill(
        constant served_index::Params &p [[buffer(0)]],
        device bfloat *queries [[buffer(1)]],
        device const packed_bfloat4 *keys [[buffer(2)]],
        device const float *weights [[buffer(3)]],
        device float *scores [[buffer(4)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 grid_size [[threads_per_threadgroup]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint threads = grid_size.x;
    const uint first = group.x * (threads / 2);
    const uint rows = min(p.queries - first, threads / 2);
    const uint begin = group.y * 32;
    const uint end = served_index::visible(p, first + rows - 1);
    threadgroup bfloat4 cache[32 * 32];
    if (begin < end) {
        for (uint i = tid; i < 32 * 32; i += threads)
            cache[i] = begin + i / 32 < end ? bfloat4(keys[ulong(begin) * 32 + i]) : bfloat4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row = first + sg * 16;
    if (row >= p.queries) return;
    const uint active = min(16u, p.queries - row);
    if (begin >= served_index::visible(p, row + active - 1)) {
        if (begin + lane < p.keys)
            for (uint i = 0; i < active; ++i)
                scores[ulong(row + i) * p.keys + begin + lane] = -INFINITY;
        return;
    }

    constexpr auto spec = matmul2d_descriptor(16, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec, execution_simdgroup> mm;
    using Shape = dextents<int, 2>;
    tensor<threadgroup bfloat, Shape, tensor_inline> tile(
        reinterpret_cast<threadgroup bfloat *>(cache), Shape(128, 32));
    auto k0 = tile.slice<64, 32>(0, 0);
    auto k1 = tile.slice<64, 32>(64, 0);
    float sum[16] = {};
    for (uint h = 0; h < 32; ++h) {
        tensor<device bfloat, Shape, tensor_inline> head(
            queries + (ulong(row) * 32 + h) * 128, Shape(128, int(active)),
            array<int, 2>{1, 32 * 128});
        auto q0 = head.slice<64, 16>(0, 0);
        auto q1 = head.slice<64, 16>(64, 0);
        auto dots = mm.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        #pragma unroll
        for (uint i = 0; i < 16; ++i) dots[i] = 0.0f;
        mm.run(q0, k0, dots);
        mm.run(q1, k1, dots);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            const uint y = min(uint(dots.get_multidimensional_index(i)[1]), active - 1);
            sum[i] += weights[ulong(row + y) * 32 + h] * served_index::positive(dots[i]);
        }
        if (h == 31) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                const auto pos = dots.get_multidimensional_index(i);
                const uint key = begin + pos[0], query = row + pos[1];
                if (query < p.queries && key < p.keys) {
                    const bool valid = key < served_index::visible(p, query) && isfinite(sum[i]);
                    scores[ulong(query) * p.keys + key] = valid ? sum[i] : -INFINITY;
                }
            }
        }
    }
}

// Prefill reuse: one query per threadgroup, 16 heads per SIMD group.
// Materialize just four retained blocks. Preserve the dense K64+K64
// dot and add completed head products in the same ascending order.
kernel void deepseek41_served_index_prefill_gather(
        constant served_index::Params &p [[buffer(0)]],
        device bfloat *queries [[buffer(1)]],
        device const packed_bfloat4 *keys [[buffer(2)]],
        device const float *weights [[buffer(3)]],
        device float *scores [[buffer(4)]],
        device const int *mask [[buffer(5)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.x;
    const uint limit = served_index::visible(p, row);
    const auto blocks = mask + row * 2048 + group.y * 4;
    threadgroup bfloat4 cache[32 * 32];
    threadgroup float dots_by_head[32][32];
    for (uint i = tid; i < 32 * 32; i += 64) {
        const uint id = uint(blocks[i / 256]);
        const uint key = id < (limit + 7) / 8 ? id * 8 + (i / 32) % 8 : limit;
        cache[i] = key < limit ? bfloat4(keys[ulong(key) * 32 + i % 32]) : bfloat4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto spec = matmul2d_descriptor(16, 32, 64, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec, execution_simdgroup> mm;
    using Shape = dextents<int, 2>;
    tensor<threadgroup bfloat, Shape, tensor_inline> tile(
        reinterpret_cast<threadgroup bfloat *>(cache), Shape(128, 32));
    tensor<device bfloat, Shape, tensor_inline> head(
        queries + (row * 32 + sg * 16) * 128, Shape(128, 16));
    auto k0 = tile.slice<64, 32>(0, 0);
    auto k1 = tile.slice<64, 32>(64, 0);
    auto q0 = head.slice<64, 16>(0, 0);
    auto q1 = head.slice<64, 16>(64, 0);
    auto dots = mm.get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    #pragma unroll
    for (uint i = 0; i < 16; ++i) dots[i] = 0.0f;
    mm.run(q0, k0, dots);
    mm.run(q1, k1, dots);
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        const auto pos = dots.get_multidimensional_index(i);
        dots_by_head[sg * 16 + pos[1]][pos[0]] = served_index::positive(dots[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float sum = 0.0f;
        for (uint h = 0; h < 32; ++h) sum += weights[row * 32 + h] * dots_by_head[h][lane];
        const uint id = uint(blocks[lane / 8]);
        const bool valid = id < (limit + 7) / 8 && id * 8 + lane % 8 < limit && isfinite(sum);
        scores[row * 16384 + group.y * 32 + lane] = valid ? sum : -INFINITY;
    }
}
