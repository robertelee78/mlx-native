#include <metal_stdlib>
using namespace metal;

struct ServedNormParams { uint width, consecutive; float epsilon; };

kernel void deepseek41_served_norm_f32(
        constant ServedNormParams &p [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device const float *weight [[buffer(2)]],
        device float *output [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    const uint base = row * p.width;
    float ss = 0;
    for (uint first = tid * p.consecutive; first < p.width; first += threads * p.consecutive) {
        for (uint j = 0; j < p.consecutive; ++j) {
            const float v = input[base + first + j];
            ss = fma(v, v, ss);
        }
    }
    const float partial = simd_sum(ss);
    if (lane == 0) sums[simd] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint groups = threads / 32;
    float total = 0;
    if (p.consecutive == 4) {
        total = simd_sum(lane < groups ? sums[lane] : 0.0f);
    } else {
        for (uint i = 0; i < groups; ++i) total += sums[i];
    }
    const float inv = precise::rsqrt(total / float(p.width) + p.epsilon);
    for (uint j = tid; j < p.width; j += threads) {
        const bfloat unit = bfloat(input[base + j] * inv);
        output[base + j] = float(bfloat(float(unit) * float(bfloat(weight[j]))));
    }
}

// Match served_hc_collapse<bfloat> followed by strided RMSNorm. The five
// values per thread stay in registers but still round before the sum of squares.
kernel void deepseek41_served_norm_collapse(
        constant float &epsilon [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device const float *weight [[buffer(3)]],
        device float *output [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    float values[5], ss = 0;
    for (uint k = 0; k < 5; ++k) {
        const uint col = tid + 1024 * k;
        float v = 0;
        for (uint j = 0; j < 4; ++j) {
            const uint i = row * 4 + j;
            v = fma(float(x[i * 5120 + col]), pre[i], v);
        }
        values[k] = float(bfloat(v));
        ss = fma(values[k], values[k], ss);
    }
    const float partial = simd_sum(ss);
    if (lane == 0) sums[simd] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < 32; ++i) total += sums[i];
    const float inv = precise::rsqrt(total / 5120.0f + epsilon);
    for (uint k = 0; k < 5; ++k) {
        const uint col = tid + 1024 * k;
        const bfloat unit = bfloat(values[k] * inv);
        output[row * 5120 + col] = float(bfloat(float(unit) * float(bfloat(weight[col]))));
    }
}
