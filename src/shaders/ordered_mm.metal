#include <metal_stdlib>
using namespace metal;

// Both compilation paths disable fast math. In particular, each product must
// round to F32 before it enters its chain, and the final trees are ordered.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct OrderedMmParams {
    uint batches, m, n, packs; // packs = K / 4; packed loads need only scalar alignment
};

// One 32 x 32 output tile per group. Each thread updates a 2 x 4 rectangle
// of float4 sums. Staging both operands amortizes each device load across
// 32 outputs; the extra pack per staged row breaks the power-of-two stride.
kernel void ordered_mm_four(
        constant OrderedMmParams &p        [[buffer(0)]],
        device const packed_float4 *left   [[buffer(1)]],
        device const packed_float4 *right  [[buffer(2)]],
        device float *dst                  [[buffer(3)]],
        uint3 tile                         [[threadgroup_position_in_grid]],
        uint tid                           [[thread_index_in_threadgroup]]) {
    const uint row = 32 * tile.y, col = 32 * tile.x;
    if (tile.z >= p.batches || row >= p.m || col >= p.n) return;
    left += (ulong(tile.z) * p.m + row) * p.packs;
    right += (ulong(tile.z) * p.n + col) * p.packs;
    dst += (ulong(tile.z) * p.m + row) * p.n + col;
    const uint rows = p.m - row, cols = p.n - col;
    const uint y = tid / 8, x = tid % 8;
    threadgroup float4 a[32][9];
    threadgroup float4 b[32][9];
    float4 sums[2][4] = {};
    for (uint k = 0; k < p.packs; k += 8) {
        const uint count = min(8u, p.packs - k);
        // All readers must finish before reusing either tile. Edge threads
        // participate in both barriers and only load valid rows and packs.
        if (k != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (x < count) {
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const uint r = y + 16 * i;
                a[r][x] = float4(left[ulong(min(r, rows - 1)) * p.packs + k + x]);
                b[r][x] = float4(right[ulong(min(r, cols - 1)) * p.packs + k + x]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll 2
        for (uint t = 0; t < count; ++t) {
            const float4 lo = a[y][t], hi = a[y + 16][t];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float4 w = b[x + 8 * j][t];
                sums[0][j] += lo * w;
                sums[1][j] += hi * w;
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint r = y + 16 * i, c = x + 8 * j;
            const float4 v = sums[i][j];
            if (r < rows && c < cols) dst[ulong(r) * p.n + c] = ((v.x + v.y) + v.z) + v.w;
        }
    }
}

// Each exchange halves both the number of partials per output and the
// number of outputs owned by a lane. Send the unwanted output to the lane
// that keeps it. The lower K half is always the left operand of the add.
template<ushort Bit>
inline float4 ordered_mm_fold(float4 lo, float4 hi, ushort lane) {
    const bool upper = (lane & Bit) != 0;
    const float4 peer = simd_shuffle_xor(upper ? lo : hi, Bit);
    return (upper ? peer : lo) + (upper ? hi : peer);
}

inline float ordered_mm_pairs(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

// Four SIMD groups cover 8 x 16 outputs. Each eight-lane subgroup handles
// a 2 x 4 rectangle. Across those lanes a complete K block occupies eight
// consecutive float4 packs, so no threadgroup scratch or barriers are needed.
kernel void ordered_mm_thirty_two(
        constant OrderedMmParams &p        [[buffer(0)]],
        device const packed_float4 *left   [[buffer(1)]],
        device const packed_float4 *right  [[buffer(2)]],
        device float *dst                  [[buffer(3)]],
        uint3 tile                         [[threadgroup_position_in_grid]],
        ushort sg                          [[simdgroup_index_in_threadgroup]],
        ushort lane                        [[thread_index_in_simdgroup]]) {
    const uint row = 8 * tile.y + 2 * sg;
    const uint col = 16 * tile.x + 4 * (lane / 8);
    if (tile.z >= p.batches || row >= p.m || 16 * tile.x >= p.n) return;
    left += ulong(tile.z) * p.m * p.packs;
    right += ulong(tile.z) * p.n * p.packs;
    const uint full = p.packs & ~7u;
    float main_sum = 0.0f;
    if (full != 0) {
        // Clamp load rows on edge tiles to keep all shuffle sources active.
        const auto a0 = left + ulong(row) * p.packs;
        const auto a1 = left + ulong(min(row + 1, p.m - 1)) * p.packs;
        float4 sums[8] = {};
        for (uint k = lane % 8; k < full; k += 8) {
            const float4 lo = float4(a0[k]), hi = float4(a1[k]);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float4 w = float4(right[ulong(min(col + j, p.n - 1)) * p.packs + k]);
                sums[j] += lo * w;
                sums[j + 4] += hi * w;
            }
        }
        // Distances 4, 2, 1 packs are 16, 8, 4 channels respectively.
        #pragma unroll
        for (uint j = 0; j < 4; ++j) sums[j] = ordered_mm_fold<4>(sums[j], sums[j + 4], lane);
        #pragma unroll
        for (uint j = 0; j < 2; ++j) sums[j] = ordered_mm_fold<2>(sums[j], sums[j + 2], lane);
        main_sum = ordered_mm_pairs(ordered_mm_fold<1>(sums[0], sums[1], lane));
    }

    // The low three lane bits now select the output, not the K pack.
    const uint r = row + (lane % 8) / 4, c = col + lane % 4;
    if (r >= p.m || c >= p.n) return;
    float4 tail = 0.0f;
    for (uint k = full; k < p.packs; ++k) {
        tail += float4(left[ulong(r) * p.packs + k]) * float4(right[ulong(c) * p.packs + k]);
    }
    dst[(ulong(tile.z) * p.m + r) * p.n + c] = main_sum + ordered_mm_pairs(tail);
}
