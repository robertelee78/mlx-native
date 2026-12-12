#include <metal_stdlib>
using namespace metal;

// Compile with precise FP32 math. Keep one accumulator per vocabulary row
// across both halves of the rank; a pair of independent dots rounds differently.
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
        if (lane == 0) {
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                if (first + r < n) logits[first + r] += float(bfloat(sums[r]));
            }
        }
    }
}
