#include <metal_stdlib>
using namespace metal;

// Compile with precise FP32 math. Keep one accumulator per vocabulary row
// across both halves of the rank; a pair of independent dots rounds differently.
inline float4 ds41_markov_dot(float4 lo, float4 hi, device const packed_bfloat4 *weight,
                              uint first, uint n, uint lane) {
    float4 sums = 0.0f;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        if (first + r >= n) break;
        const uint pack = (first + r) * 64 + lane;
        const float4 a = float4(bfloat4(weight[pack]));
        const float4 b = float4(bfloat4(weight[pack + 32]));
        #pragma unroll
        for (uint j = 0; j < 4; ++j) sums[r] = fma(lo[j], a[j], sums[r]);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) sums[r] = fma(hi[j], b[j], sums[r]);
    }
    // Lanes 16 apart combine first; a generic SIMD sum need not agree.
    #pragma unroll
    for (ushort delta = 16; delta > 0; delta >>= 1) {
        sums += simd_shuffle_down(sums, delta);
    }
    return sums;
}

kernel void deepseek41_served_markov(
        constant uint &n                    [[buffer(0)]],
        device const packed_float4 *input   [[buffer(1)]],
        device const packed_bfloat4 *weight [[buffer(2)]],
        device float *logits                [[buffer(3)]],
        uint group                          [[threadgroup_position_in_grid]],
        uint groups                         [[threadgroups_per_grid]],
        uint simd                           [[simdgroup_index_in_threadgroup]],
        uint lane                           [[thread_index_in_simdgroup]]) {
    uint first = group * 32 + simd * 4;
    if (first >= n) return;
    const float4 lo = float4(input[lane]);
    const float4 hi = float4(input[lane + 32]);
    for (; first < n; first += groups * 32) {
        const float4 sums = ds41_markov_dot(lo, hi, weight, first, n, lane);
        if (lane == 0) {
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                if (first + r < n) logits[first + r] += float(bfloat(sums[r]));
            }
        }
    }
}

// Order finite floats by increasing unsigned key, with one key for both
// zeros. Any nonfinite gets priority so a rejected prediction cannot hide.
inline uint ds41_markov_key(float x) {
    if (!isfinite(x)) return ~0u;
    const uint bits = x == 0.0f ? 0u : as_type<uint>(x);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

inline uint2 ds41_markov_best(uint2 a, uint2 b) {
    return a.x > b.x || (a.x == b.x && a.y < b.y) ? a : b;
}

inline uint2 ds41_markov_simd(uint2 v) {
    const uint key = simd_max(v.x);
    return uint2(key, simd_min(v.x == key ? v.y : ~0u));
}

// Prediction-only path: retain the confidence suffix and one candidate per
// group, not another copy of the entire conditioned vocabulary.
kernel void deepseek41_served_markov_candidates(
        device const packed_bfloat4 *table [[buffer(0)]],
        device const packed_bfloat4 *weight [[buffer(1)]],
        device const float *logits [[buffer(2)]],
        device const uint *prev [[buffer(3)]],
        device packed_float4 *features [[buffer(4)]],
        device packed_uint2 *parts [[buffer(5)]],
        uint group [[threadgroup_position_in_grid]],
        uint groups [[threadgroups_per_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint n = 129280;
    const uint token = *prev;
    const float4 lo = token < n ? float4(bfloat4(table[token * 64 + lane])) : float4(0);
    const float4 hi = token < n ? float4(bfloat4(table[token * 64 + lane + 32])) : float4(0);
    if (group == 0 && simd == 0) {
        features[lane] = packed_float4(lo);
        features[lane + 32] = packed_float4(hi);
    }
    uint2 best = uint2(0, ~0u);
    for (uint first = group * 32 + simd * 4; first < n; first += groups * 32) {
        const float4 sums = ds41_markov_dot(lo, hi, weight, first, n, lane);
        if (lane == 0) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint id = first + j;
                const float x = logits[id] + float(bfloat(sums[j]));
                best = ds41_markov_best(best, uint2(ds41_markov_key(x), id));
            }
        }
    }
    threadgroup uint2 winners[8];
    if (lane == 0) winners[simd] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        best = ds41_markov_simd(lane < 8 ? winners[lane] : uint2(0, ~0u));
        if (lane == 0) parts[group] = packed_uint2(best);
    }
}

kernel void deepseek41_served_markov_pick(
        device const packed_uint2 *parts [[buffer(0)]],
        device uint *next [[buffer(1)]],
        constant uint &count [[buffer(2)]],
        uint tid [[thread_index_in_threadgroup]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 winners[8];
    uint2 best = uint2(0, ~0u);
    for (uint i = tid; i < count; i += 256) {
        best = ds41_markov_best(best, uint2(parts[i]));
    }
    best = ds41_markov_simd(best);
    if (lane == 0) winners[simd] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        best = ds41_markov_simd(lane < 8 ? winners[lane] : uint2(0, ~0u));
        if (lane == 0) *next = best.x == ~0u ? ~0u : best.y;
    }
}
