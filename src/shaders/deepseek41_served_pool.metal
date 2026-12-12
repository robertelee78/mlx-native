// Served V4.1: round the pooled input AND the unweighted RMS result to BF16.
// No overlap, APE, RoPE or fake quantization. Completed pairs are independent.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct DeepSeek41CompressorParams {
    uint batch, seq_len, start_pos, ratio, head_dim, cache_len;
    float epsilon;
    uint write_cache;
};
kernel void
deepseek41_served_pool(constant DeepSeek41CompressorParams &p [[buffer(0)]],
                       device const float *kv [[buffer(1)]], device const float *score [[buffer(2)]],
                       device const float *norm [[buffer(3)]], device float *kv_state [[buffer(4)]],
                       device float *score_state [[buffer(5)]], device bfloat *output [[buffer(6)]],
                       device bfloat *cache [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    const uint count = (p.start_pos + p.seq_len) / 2 - p.start_pos / 2;
    const uint slots = max(1u, count);
    const uint batch = group / slots;
    const uint block = group % slots;
    const ulong input_base = ulong(batch) * p.seq_len * p.head_dim;
    const ulong state_base = ulong(batch) * 2 * p.head_dim;
    const ulong out_base = (ulong(batch) * slots + block) * p.head_dim;
    // Four adjacent features per thread, then the four SIMD partials.
    threadgroup float sums[4];
    threadgroup uint faults[4];
    threadgroup float inv;
    threadgroup bool bad;
    const uint group_id = tid / 32, lane = tid % 32;
    if (count != 0) {
        const long left = long(2 * block) - long(p.start_pos % 2);
        float values[4];
        float energy = 0;
        bool reject = false;
        for (uint i = 0; i < 4; i++) {
            const uint j = 4 * tid + i;
            const ulong b = input_base + ulong(left + 1) * 512 + j;
            const float a_val = left < 0 ? kv_state[state_base + j] : kv[b - 512];
            const float a_logit = left < 0 ? score_state[state_base + j] : score[b - 512];
            const float b_val = kv[b], b_logit = score[b];
            const float peak = max(a_logit, b_logit);
            const float a = precise::exp(a_logit - peak), z = precise::exp(b_logit - peak);
            values[i] = float(bfloat(a_val * (a / (a + z)) + b_val * (z / (a + z))));
            reject |= !isfinite(a_logit) || !isfinite(b_logit) || !isfinite(values[i]);
            energy = fma(values[i], values[i], energy);
        }
        const float total = simd_sum(energy);
        const bool invalid = simd_any(reject);
        if (lane == 0) {
            sums[group_id] = total;
            faults[group_id] = uint(invalid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group_id == 0) {
            const float sum = simd_sum(lane < 4 ? sums[lane] : 0.f);
            const bool failed = simd_any(lane < 4 ? faults[lane] != 0 : false);
            if (lane == 0) {
                inv = precise::rsqrt(sum / 512.f + p.epsilon);
                bad = failed || !isfinite(inv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bfloat weighted[4];
        reject = bad;
        for (uint i = 0; i < 4; i++) {
            const float x = float(bfloat(values[i] * inv));
            weighted[i] = bfloat(x * norm[4 * tid + i]);
            reject |= !isfinite(float(weighted[i]));
        }
        const bool overflow = simd_any(reject);
        if (lane == 0) faults[group_id] = uint(overflow);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool zero = simd_any(lane < 4 ? faults[lane] != 0 : false);
        const ulong dst = (ulong(batch) * p.cache_len + p.start_pos / 2 + block) * 512;
        for (uint i = 0; i < 4; i++) {
            const uint j = 4 * tid + i;
            const bfloat value = zero ? bfloat(0) : weighted[i];
            output[out_base + j] = value;
            if (p.write_cache != 0) cache[dst + j] = value;
        }
    } else {
        for (uint j = tid; j < 512; j += 128) output[out_base + j] = bfloat(0);
    }
    // Only group zero publishes the latest token in each parity slot. It has
    // consumed any previous partial pair above before overwriting that state.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (block == 0) {
        const uint last = p.seq_len - 1;
        for (uint slot = 0; slot < 2; ++slot) {
            const uint distance = ((p.start_pos + last) % 2 == slot) ? 0 : 1;
            for (uint feature = tid; feature < p.head_dim; feature += 128) {
                const ulong dst = state_base + ulong(slot) * p.head_dim + feature;
                if (distance <= last) {
                    const ulong src = input_base + ulong(last - distance) * p.head_dim + feature;
                    kv_state[dst] = kv[src];
                    score_state[dst] = score[src];
                } else if (p.start_pos == 0) {
                    kv_state[dst] = 0.0f;
                    score_state[dst] = -INFINITY;
                }
            }
        }
    }
}
