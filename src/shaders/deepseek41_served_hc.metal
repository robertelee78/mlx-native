#include <metal_stdlib>
using namespace metal;

// A four-row tile shares six coefficient vectors. The lane stride and
// final ordered sum of SIMD partials do not depend on the tail width.
struct ServedHcTile { uint rows, width; float epsilon; };
kernel void deepseek41_served_hc_dot(
        constant ServedHcTile &p [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const float *w [[buffer(2)]],
        device float *mix [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = tile.x * 6;
    const uint first = tile.y * 4;
    threadgroup float partial[4][7][32];
    float acc[4][7] = {};
    for (uint i = tid; i < p.width; i += 1024) {
        float weights[6];
        for (uint j = 0; j < 6; ++j) weights[j] = w[(col + j) * p.width + i];
        for (uint r = 0; r < 4; ++r) {
            const float v = first + r < p.rows ? x[(first + r) * p.width + i] : 0.0f;
            for (uint j = 0; j < 6; ++j) acc[r][j] = fma(v, weights[j], acc[r][j]);
            acc[r][6] = fma(v, v, acc[r][6]);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        for (uint j = 0; j < 7; ++j) {
            const float part = simd_sum(acc[r][j]);
            if (!lane) partial[r][j][sg] = part;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tid / 6;
    if (r >= 4 || first + r >= p.rows) return;
    const uint j = tid % 6;
    float dot = 0, ss = 0;
    for (uint k = 0; k < 32; ++k) {
        dot += partial[r][j][k];
        ss += partial[r][6][k];
    }
    mix[ulong(first + r) * 24 + col + j] = dot * precise::rsqrt(ss / float(p.width) + p.epsilon);
}

inline float served_hc_sum(float v, ushort base, ushort step) {
    float total = 0;
    for (ushort j = 0; j < 4; ++j) total += simd_shuffle(v, ushort(base + step * j));
    return total;
}

kernel void deepseek41_served_hc_split(
        device const float *mix [[buffer(0)]],
        device const float *scale [[buffer(1)]],
        device const float *bias [[buffer(2)]],
        device float *pre [[buffer(3)]],
        device float *post [[buffer(4)]],
        device float *comb [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr float eps = 1.0e-6f;
    const ushort id = lane < 16 ? lane + 8 : lane & 7;
    // Match the served sigmoid and Sinkhorn exponentials. Keep the FMA
    // above the split and the ordered sums independent of that choice.
    const float z = fma(mix[ulong(row) * 24 + id], scale[min(2u, uint(id / 4))], bias[id]);
    if (lane >= 16 && lane < 24) {
        const float prob = 1.0f / (1.0f + metal::fast::exp(-z));
        const ulong index = ulong(row) * 4 + (id & 3);
        if (id < 4) pre[index] = prob + eps;
        else post[index] = 2.0f * prob;
    }
    const ushort horizontal = lane & 12, vertical = lane & 3;
    float mx = simd_shuffle(z, horizontal);
    for (ushort j = 1; j < 4; ++j) mx = max(mx, simd_shuffle(z, ushort(horizontal + j)));
    float v = metal::fast::exp(z - mx);
    v = v / served_hc_sum(v, horizontal, 1) + eps;
    for (ushort i = 0; i < 20; ++i) {
        if (i) v /= served_hc_sum(v, horizontal, 1) + eps;
        v /= served_hc_sum(v, vertical, 4) + eps;
    }
    if (lane < 16) comb[ulong(row) * 16 + lane] = v;
}

kernel void deepseek41_served_hc_collapse(
        constant uint &width [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= width) return;
    const ulong first = ulong(pos.y) * 4;
    float v = 0;
    for (uint j = 0; j < 4; ++j) v = fma(x[(first+j) * width + pos.x], pre[first+j], v);
    out[ulong(pos.y) * width + pos.x] = float(bfloat(v));
}

kernel void deepseek41_served_hc_expand(
        constant uint &width [[buffer(0)]],
        device const float *update [[buffer(1)]],
        device const float *residual [[buffer(2)]],
        device const float *post [[buffer(3)]],
        device const float *comb [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= width) return;
    const ulong first = ulong(pos.y) * 4;
    float4 acc = 0;
    for (uint j = 0; j < 4; ++j) {
        const float v = residual[(first+j) * width + pos.x];
        for (uint k = 0; k < 4; ++k) acc[k] = fma(comb[4 * (first+j) + k], v, acc[k]);
    }
    const float y = update[ulong(pos.y) * width + pos.x];
    for (uint k = 0; k < 4; ++k) {
        out[(first+k) * width + pos.x] = float(bfloat(fma(y, post[first+k], acc[k])));
    }
}
