// One threadgroup owns one (token, hyper-connection lane). The shared
// projected value follows all four keys; neither RMS is weight-adjusted.
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct DeepSeek41EngramGateParams {
    uint rows;
    uint width;
    uint stripes;
    uint masked;
    float norm_eps;
    float dot_scale;
};

// One scalar per diagnostic gate. Even precise::exp can be one ULP off;
// cancellation in the residual add makes that visible after BF16 rounding.
// Reduce to [-log(2)/2, log(2)/2] with split log(2) before the polynomial.
inline float ds41_engram_gate_exp(float x) {
    if (abs(x) >= 80.0f) return exp(x);
    const float n = rint(x * 1.4426950408889634f);
    const float r0 = fma(-n, 0.693145751953125f, x);
    const float ln2_tail = 1.4286068203094172e-6f;
    const float r = fma(-n, ln2_tail, r0);
    const float dr = fma(-n, ln2_tail, r0 - r);
    // Degree-eight Taylor series on the reduced interval.
    float p = fma(r, 1.0f / 40320.0f, 1.0f / 5040.0f);
    p = fma(r, p, 1.0f / 720.0f);
    p = fma(r, p, 1.0f / 120.0f);
    p = fma(r, p, 1.0f / 24.0f);
    p = fma(r, p, 1.0f / 6.0f);
    p = fma(r, p, 0.5f);
    // Keep the low part of 1+r until adding the higher terms.
    const float hi = 1.0f + r;
    const float lo = r - (hi - 1.0f);
    return ldexp(hi + fma(r, r * p, fma(hi, dr, lo)), int(n));
}

kernel void deepseek41_engram_gate_bf16(
        constant DeepSeek41EngramGateParams &p [[buffer(0)]],
        device const bfloat *stream            [[buffer(1)]],
        device const bfloat *projected_kv      [[buffer(2)]],
        device const float *gate_weight        [[buffer(3)]],
        device const uchar *token_mask         [[buffer(4)]],
        device bfloat *output                  [[buffer(5)]],
        uint2 group                            [[threadgroup_position_in_grid]],
        uint tid                               [[thread_index_in_threadgroup]]) {
    const uint row = group.x;
    const uint lane = group.y;
    if (row >= p.rows || lane >= 4 || p.stripes == 0 || p.stripes > 10) return;
    const ulong h0 = (ulong(row) * 4 + lane) * p.width;
    const uint threads = p.stripes * 32;
    if (p.masked && token_mask[row] == 0) {
        for (uint d = tid; d < p.width; d += threads) {
            output[h0 + d] = stream[h0 + d];
        }
        return;
    }

    const ulong kv0 = ulong(row) * 5 * p.width;
    const uint w0 = lane * p.width;
    // Each 512-wide stripe reduces 16 consecutive groups of 32 columns.
    // Keep a fixed addition order independent of the grid and token count.
    threadgroup float3 partial[10 * 32];
    const uint begin = (tid / 32) * 512;
    const uint end = min(begin + 512, p.width);
    float3 sums = 0.0f;
    for (uint d = begin + tid % 32; d < end; d += 32) {
        const float h = float(stream[h0 + d]);
        const float k = float(projected_kv[kv0 + w0 + d]);
        sums += float3(h * h, k * k, (h * gate_weight[w0 + d]) * k);
    }
    partial[tid] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fold stripes before the four eight-wide accumulators. Each writer
    // reuses only its own column; the final reader waits for all eight.
    if (tid < 8) {
        float3 column = 0.0f;
        for (uint i = tid; i < 32; i += 8) {
            float3 stripe_sum = partial[i];
            for (uint j = i + 32; j < threads; j += 32) stripe_sum += partial[j];
            column += stripe_sum;
        }
        partial[tid] = column;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float gate;
    if (tid == 0) {
        float3 total = partial[0];
        for (uint i = 1; i < 8; ++i) total += partial[i];
        const float h_rstd = 1.0f / sqrt(total.x / float(p.width) + p.norm_eps);
        const float k_rstd = 1.0f / sqrt(total.y / float(p.width) + p.norm_eps);
        const float dot = (total.z * (h_rstd * k_rstd)) * p.dot_scale;
        const float root = copysign(sqrt(max(abs(dot), 1.0e-6f)), dot);
        gate = 1.0f / (1.0f + ds41_engram_gate_exp(-root));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong value0 = kv0 + 4 * p.width;
    for (uint d = tid; d < p.width; d += threads) {
        const float update = gate * float(projected_kv[value0 + d]);
        output[h0 + d] = bfloat(float(stream[h0 + d]) + update);
    }
}

// The served row reduction consumes four adjacent values per thread before
// the SIMD and threadgroup folds. Changing either order affects BF16 ties.
kernel void deepseek41_engram_served(
    constant DeepSeek41EngramGateParams &p [[buffer(0)]], device const bfloat *stream [[buffer(1)]],
    device const bfloat *projected_kv [[buffer(2)]], device const float *gate_weight [[buffer(3)]],
    device const uchar *token_mask [[buffer(4)]], device bfloat *output [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.x;
    const uint lane = group.y;
    if (row >= p.rows || lane >= 4 || p.stripes == 0 || p.stripes > 10) return;
    const ulong h0 = (ulong(row) * 4 + lane) * p.width;
    const uint threads = p.width == 5120 ? 1024 : 128;
    if (p.masked && token_mask[row] == 0) {
        for (uint d = tid; d < p.width; d += threads) output[h0 + d] = stream[h0 + d];
        return;
    }
    const ulong kv0 = ulong(row) * 5 * p.width;
    const uint w0 = lane * p.width;
    float3 v = 0.0f;
    for (uint i = 4 * tid; i < p.width; i += threads * 4) {
        for (uint j = i; j < i + 4; ++j) {
            const float x = float(stream[h0 + j]);
            const float k = float(projected_kv[kv0 + w0 + j]);
            v += float3(x * x, k * k, (x * gate_weight[w0 + j]) * k);
        }
    }
    threadgroup float3 parts[32];
    threadgroup float gate;
    v = simd_sum(v);
    if ((tid & 31) == 0) parts[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const float3 total = simd_sum(tid < threads / 32 ? parts[tid] : float3(0.0f));
        if (tid == 0) {
            const float2 scale = precise::rsqrt(total.xy * (1.f / float(p.width)) + p.norm_eps);
            const float dot = (total.z * (scale.x * scale.y)) * p.dot_scale;
            const float root = precise::sqrt(max(abs(dot), 1.0e-6f));
            const float tail = precise::divide(1.f, 1.f + precise::exp(root));
            gate = dot < 0.f ? tail : 1.f - tail;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong value0 = kv0 + 4 * p.width;
    for (uint d = tid; d < p.width; d += threads) {
        const float update = gate * float(projected_kv[value0 + d]);
        output[h0 + d] = bfloat(float(stream[h0 + d]) + update);
    }
}
