// V4.1 ratio-two FP32 learned pooling -> BF16 -> RMSNorm -> BF16.
// No overlap, APE, RoPE or fake quantization. Completed pairs are independent.
#include <metal_stdlib>
using namespace metal;
struct DeepSeek41CompressorParams {
    uint batch, seq_len, start_pos, ratio, head_dim, cache_len;
    float epsilon;
    uint write_cache;
};
kernel void deepseek41_compressor_bf16(
        constant DeepSeek41CompressorParams &p [[buffer(0)]],
        device const float *kv [[buffer(1)]],
        device const float *score [[buffer(2)]],
        device const float *norm [[buffer(3)]],
        device float *kv_state [[buffer(4)]],
        device float *score_state [[buffer(5)]],
        device bfloat *output [[buffer(6)]],
        device bfloat *cache [[buffer(7)]],
        uint group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint count = (p.start_pos + p.seq_len) / 2 - p.start_pos / 2;
    const uint slots = max(1u, count);
    const uint batch = group / slots;
    const uint block = group % slots;
    const ulong input_base = ulong(batch) * p.seq_len * p.head_dim;
    const ulong state_base = ulong(batch) * 2 * p.head_dim;
    const ulong out_base = (ulong(batch) * slots + block) * p.head_dim;
    threadgroup float squares[256];
    threadgroup uint invalid[256];
    threadgroup float scale;
    threadgroup uint row_bad;

    if (count != 0) {
        // A transaction starting at an odd position uses the prior even token
        // only in its first pair. No other group reads recurrent state.
        const long first = long(block) * 2 - long(p.start_pos % 2);
        float pooled[2] = {0.0f, 0.0f};
        uint bad = 0;
        for (uint part = 0; part < 2; ++part) {
            const uint feature = tid + part * 256;
            if (feature >= p.head_dim) continue;
            const ulong a = first < 0 ? state_base + feature
                : input_base + ulong(first) * p.head_dim + feature;
            const ulong b = input_base + ulong(first + 1) * p.head_dim + feature;
            const float va = first < 0 ? kv_state[a] : kv[a];
            const float sa = first < 0 ? score_state[a] : score[a];
            const float vb = kv[b], sb = score[b];
            const float maximum = max(sa, sb);
            const float wa = exp(sa - maximum), wb = exp(sb - maximum);
            const float value = va * (wa / (wa + wb)) + vb * (wb / (wa + wb));
            pooled[part] = float(bfloat(value));
            bad |= !isfinite(va) || !isfinite(vb) || !isfinite(sa) ||
                !isfinite(sb) || !isfinite(pooled[part]) || !isfinite(norm[feature]);
        }
        squares[tid] = pooled[0] * pooled[0] + pooled[1] * pooled[1];
        invalid[tid] = bad;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 128; step > 0; step >>= 1) {
            if (tid < step) {
                squares[tid] += squares[tid + step];
                invalid[tid] |= invalid[tid + step];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            scale = rsqrt(squares[0] / float(p.head_dim) + p.epsilon);
            row_bad = invalid[0] || !isfinite(scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bfloat normalized[2] = {bfloat(0.0f), bfloat(0.0f)};
        bad = 0;
        for (uint part = 0; part < 2; ++part) {
            const uint feature = tid + part * 256;
            if (feature < p.head_dim) {
                normalized[part] = bfloat(pooled[part] * scale * norm[feature]);
                bad |= !isfinite(float(normalized[part]));
            }
        }
        invalid[tid] = bad;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 128; step > 0; step >>= 1) {
            if (tid < step) invalid[tid] |= invalid[tid + step];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) row_bad |= invalid[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong cache_base = (ulong(batch) * p.cache_len + p.start_pos / 2 + block) * p.head_dim;
        for (uint part = 0; part < 2; ++part) {
            const uint feature = tid + part * 256;
            if (feature < p.head_dim) {
                const bfloat result = row_bad ? bfloat(0.0f) : normalized[part];
                output[out_base + feature] = result;
                if (p.write_cache != 0) cache[cache_base + feature] = result;
            }
        }
    } else {
        for (uint feature = tid; feature < p.head_dim; feature += 256) {
            output[out_base + feature] = bfloat(0.0f);
        }
    }
    // Only group zero publishes the latest token in each parity slot. It has
    // consumed any previous partial pair above before overwriting that state.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (block == 0) {
        const uint last = p.seq_len - 1;
        for (uint slot = 0; slot < 2; ++slot) {
            const uint distance = ((p.start_pos + last) % 2 == slot) ? 0 : 1;
            for (uint feature = tid; feature < p.head_dim; feature += 256) {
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
