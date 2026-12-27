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
// `wide` and `narrow` hold the same rounded values as F32 and as BF16. Each
// kernel below binds the ones it writes.
template <bool to_wide, bool to_narrow>
inline void collapse_norm(
        float epsilon, device const bfloat *x, device const float *pre,
        device const float *weight, device float *wide, device bfloat *narrow,
        threadgroup float *sums, uint row, uint tid, ushort lane, ushort simd) {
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
        const bfloat y = bfloat(float(unit) * float(bfloat(weight[col])));
        if (to_wide) wide[row * 5120 + col] = float(y);
        if (to_narrow) narrow[row * 5120 + col] = y;
    }
}

kernel void deepseek41_served_norm_collapse(
        constant float &epsilon [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device const float *weight [[buffer(3)]],
        device float *wide [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    collapse_norm<true, false>(epsilon, x, pre, weight, wide, nullptr, sums, row, tid, lane, simd);
}

kernel void deepseek41_served_norm_collapse_bf16(
        constant float &epsilon [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device const float *weight [[buffer(3)]],
        device bfloat *narrow [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    collapse_norm<false, true>(epsilon, x, pre, weight, nullptr, narrow, sums, row, tid, lane, simd);
}

kernel void deepseek41_served_norm_collapse_both(
        constant float &epsilon [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device const float *weight [[buffer(3)]],
        device float *wide [[buffer(4)]],
        device bfloat *narrow [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    collapse_norm<true, true>(epsilon, x, pre, weight, wide, narrow, sums, row, tid, lane, simd);
}
