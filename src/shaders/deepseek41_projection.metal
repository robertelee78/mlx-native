// V4.1 full-forward projections. Compile with precise math: both the FMA
// chains and the final sequence of additions are part of the result.
#include <metal_stdlib>
using namespace metal;

struct DeepSeek41ProjectionDims {
    uint rows, n, k;
};

inline float ds41_projection_weight(float value) { return value; }
inline float ds41_projection_weight(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// One SIMD group owns one output. Each thread carries two of the 64
// independent reference lanes, separated by exactly half a block.
template<typename Weight>
inline void ds41_project(constant DeepSeek41ProjectionDims &p,
                         device const float *x, device const Weight *weight,
                         device float *output, uint2 group, uint lane) {
    if (group.x >= p.n || group.y >= p.rows) return;
    x += ulong(group.y) * p.k;
    weight += ulong(group.x) * p.k;
    float lo = 0.0f, hi = 0.0f;
    for (ulong i = lane; i < p.k; i += 64) {
        lo = fma(x[i], ds41_projection_weight(weight[i]), lo);
        // The synthetic Markov rank and confidence tail are half a tile.
        if (i + 32 < p.k) hi = fma(x[i + 32], ds41_projection_weight(weight[i + 32]), hi);
    }

    // XOR keeps every source lane valid. At each level only the lower
    // half contributes to lanes 0..3 of the final reduction.
    float sum = lo + hi;
    sum += simd_shuffle_xor(sum, 16);
    sum += simd_shuffle_xor(sum, 8);
    sum += simd_shuffle_xor(sum, 4);
    const float a1 = simd_shuffle(sum, 1);
    const float a2 = simd_shuffle(sum, 2);
    const float a3 = simd_shuffle(sum, 3);
    if (lane == 0) {
        output[ulong(group.y) * p.n + group.x] = ((sum + a1) + a2) + a3;
    }
}

kernel void deepseek41_projection_f32(
        constant DeepSeek41ProjectionDims &p [[buffer(0)]],
        device const float *x                [[buffer(1)]],
        device const float *weight           [[buffer(2)]],
        device float *output                 [[buffer(3)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    ds41_project(p, x, weight, output, group, lane);
}

kernel void deepseek41_projection_bf16(
        constant DeepSeek41ProjectionDims &p [[buffer(0)]],
        device const float *x                [[buffer(1)]],
        device const ushort *weight          [[buffer(2)]],
        device float *output                 [[buffer(3)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    ds41_project(p, x, weight, output, group, lane);
}

struct ExpertProjectionDims { uint per_input, experts, n, k; };
constant float expert_e2m1[16] = {
    0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6
};

kernel void deepseek41_projection_expert_block32(
        constant ExpertProjectionDims &p [[buffer(0)]],
        device const float *x            [[buffer(1)]],
        device const uchar *weight       [[buffer(2)]],
        device const uint *ids           [[buffer(3)]],
        device float *output             [[buffer(4)]],
        uint2 group                      [[threadgroup_position_in_grid]],
        uint lane                        [[thread_index_in_simdgroup]]) {
    const uint expert = ids[group.y];
    const ulong dst = ulong(group.y) * p.n + group.x;
    if (expert >= p.experts) {
        if (!lane) output[dst] = NAN;
        return;
    }
    x += ulong(group.y / p.per_input) * p.k;
    const uint blocks = p.k / 32;
    weight += (ulong(expert) * p.n + group.x) * blocks * 17;
    float sum = 0;
    for (uint first = 0; first < blocks; first += 32) {
        const uint block = first + lane;
        float dot = 0;
        if (block < blocks) {
            device const uchar *b = weight + 17 * block;
            // One E8M0 scale, then low nibbles 0..15 and high 16..31.
            const uint e = b[0];
            const float scale = as_type<float>(e == 0 ? 0x00400000u : e << 23);
            for (uint i = 0; i < 32; ++i) {
                const uint code = (b[1 + (i & 15)] >> ((i / 16) * 4)) & 15;
                dot = fma(x[32 * block + i], expert_e2m1[code], dot);
            }
            dot *= scale;
        }
        // Different blocks have different scales. The generic expert MV's
        // striped partial sums do not preserve the diagnostic K order.
        for (uint j = 0; j < min(32u, blocks - first); ++j)
            sum += simd_shuffle(dot, ushort(j));
    }
    if (!lane) output[dst] = sum;
}

// Each lane owns one complete 32-wide block. Never fold lanes across
// blocks with simd_sum: cancellation at a block boundary changes BF16.
// The token-serial CPU reference switches at 128 output columns. Its
// wider matvec halves a block at strides 16, 8 and 4, then folds serially.
template<typename Weight>
kernel void ds41_projection_block32(
        constant DeepSeek41ProjectionDims &p [[buffer(0)]],
        device const float *x                [[buffer(1)]],
        device const Weight *weight          [[buffer(2)]],
        device float *output                 [[buffer(3)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    x += ulong(group.y) * p.k;
    weight += ulong(group.x) * p.k;
    float sum = 0.0f;
    for (uint block = 0; block < p.k / 32; block += 32) {
        float dot = 0.0f;
        if (block + lane < p.k / 32) {
            const uint offset = (block + lane) * 32;
            float4 partial = 0.0f;
            float4 products[8];
            for (uint j = 0; j < 32; j += 4) {
                const uint i = offset + j;
                const float4 a(x[i], x[i+1], x[i+2], x[i+3]);
                const float4 b(ds41_projection_weight(weight[i]), ds41_projection_weight(weight[i+1]),
                               ds41_projection_weight(weight[i+2]), ds41_projection_weight(weight[i+3]));
                if (p.n >= 128) products[j / 4] = a * b;
                else partial = fma(a, b, partial);
            }
            if (p.n >= 128) {
                for (uint stride = 4; stride; stride >>= 1)
                    for (uint j = 0; j < stride; ++j) products[j] += products[j + stride];
                const float4 v = products[0];
                dot = v.x + v.y + v.z + v.w;
            } else {
                dot = (partial.x + partial.y) + (partial.z + partial.w);
            }
        }
        for (uint j = 0; j < min(32u, p.k / 32 - block); ++j)
            sum += simd_shuffle(dot, ushort(j));
    }
    if (lane == 0) output[ulong(group.y) * p.n + group.x] = sum;
}

template [[host_name("deepseek41_projection_block32")]]
kernel decltype(ds41_projection_block32<float>) ds41_projection_block32<float>;
template [[host_name("deepseek41_projection_block32_bf16")]]
kernel decltype(ds41_projection_block32<ushort>) ds41_projection_block32<ushort>;

// The draft is a matrix even for a single committed token. Its control
// projections have a different reduction contract from target GEMV.
kernel void deepseek41_projection_control(
        constant DeepSeek41ProjectionDims &p [[buffer(0)]],
        device const float *x                [[buffer(1)]],
        device const float *weight           [[buffer(2)]],
        device float *output                 [[buffer(3)]],
        uint2 tid                            [[thread_position_in_grid]]) {
    if (tid.x >= p.n || tid.y >= p.rows) return;
    x += ulong(tid.y) * p.k;
    weight += ulong(tid.x) * p.k;
    float sum = 0.0f;
    for (uint i = 0; i < p.k; ++i) sum = fma(x[i], weight[i], sum);
    output[ulong(tid.y) * p.n + tid.x] = sum;
}

kernel void deepseek41_projection_decoded_bf16(
        constant DeepSeek41ProjectionDims &p [[buffer(0)]],
        device const float *x                [[buffer(1)]],
        device const ushort *weight          [[buffer(2)]],
        device float *output                 [[buffer(3)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    x += ulong(group.y) * p.k;
    weight += ulong(group.x) * p.k;
    float sum = 0.0f;
    for (uint block = 0; block < p.k / 32; block += 32) {
        const uint count = min(32u, p.k / 32 - block);
        float dot = 0.0f;
        if (lane < count) {
            const uint offset = (block + lane) * 32;
            for (uint j = 0; j < 32; ++j) {
                const uint i = offset + j;
                dot = fma(x[i], ds41_projection_weight(weight[i]), dot);
            }
        }
        for (uint j = 0; j < count; ++j) sum += simd_shuffle(dot, ushort(j));
    }
    if (lane == 0) output[ulong(group.y) * p.n + group.x] = sum;
}

// The grouped BF16 contraction feeds another quantizer. Keep its FP32
// accumulation order through the last pair, even for the single-row target.
kernel void deepseek41_projection_grouped_bf16(
        constant DeepSeek41ProjectionDims &p [[buffer(0)]],
        device const float *x                [[buffer(1)]],
        device const ushort *weight          [[buffer(2)]],
        device float *output                 [[buffer(3)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    x += ulong(group.y) * p.k;
    weight += ulong(group.x) * p.k;
    float sum = 0.0f;
    for (ulong i = lane; i < p.k; i += 32)
        sum = fma(x[i], ds41_projection_weight(weight[i]), sum);
    sum += simd_shuffle_xor(sum, 16);
    sum += simd_shuffle_xor(sum, 8);
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    if (lane == 0) output[ulong(group.y) * p.n + group.x] = sum;
}
