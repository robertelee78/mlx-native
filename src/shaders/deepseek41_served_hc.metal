#include <metal_stdlib>
using namespace metal;

// A four-row tile shares six coefficient vectors. The lane stride and
// final ordered sum of SIMD partials do not depend on the tail width.
struct ServedHcTile { uint rows, width; float epsilon; };
template <typename T>
kernel void served_hc_dot(
        constant ServedHcTile &p [[buffer(0)]],
        device const T *x [[buffer(1)]],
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
            const float v = first + r < p.rows ? float(x[(first + r) * p.width + i]) : 0.0f;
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
template [[host_name("deepseek41_served_hc_dot")]] kernel decltype(served_hc_dot<float>) served_hc_dot<float>;
template [[host_name("deepseek41_served_hc_dot_bf16")]] kernel decltype(served_hc_dot<bfloat>) served_hc_dot<bfloat>;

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

template <typename T>
kernel void served_hc_collapse(
        constant uint &width [[buffer(0)]],
        device const T *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= width) return;
    const ulong first = ulong(pos.y) * 4;
    float v = 0;
    for (uint j = 0; j < 4; ++j) v = fma(float(x[(first+j) * width + pos.x]), pre[first+j], v);
    out[ulong(pos.y) * width + pos.x] = float(bfloat(v));
}
template [[host_name("deepseek41_served_hc_collapse")]] kernel decltype(served_hc_collapse<float>) served_hc_collapse<float>;
template [[host_name("deepseek41_served_hc_collapse_bf16")]] kernel decltype(served_hc_collapse<bfloat>) served_hc_collapse<bfloat>;

template <typename T>
kernel void served_hc_expand(
        constant uint &width [[buffer(0)]],
        device const float *update [[buffer(1)]],
        device const T *residual [[buffer(2)]],
        device const float *post [[buffer(3)]],
        device const float *comb [[buffer(4)]],
        device T *out [[buffer(5)]],
        uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= width) return;
    const ulong first = ulong(pos.y) * 4;
    float4 acc = 0;
    for (uint j = 0; j < 4; ++j) {
        const float v = float(residual[(first+j) * width + pos.x]);
        for (uint k = 0; k < 4; ++k) acc[k] = fma(comb[4 * (first+j) + k], v, acc[k]);
    }
    const float y = update[ulong(pos.y) * width + pos.x];
    for (uint k = 0; k < 4; ++k) {
        out[(first+k) * width + pos.x] = T(bfloat(fma(y, post[first+k], acc[k])));
    }
}
template [[host_name("deepseek41_served_hc_expand")]] kernel decltype(served_hc_expand<float>) served_hc_expand<float>;
template [[host_name("deepseek41_served_hc_expand_bf16")]] kernel decltype(served_hc_expand<bfloat>) served_hc_expand<bfloat>;

// Short target rows: a SIMD partial covers all four streams across 256
// attention channels or 128 FFN channels. Reduce the 20 or 40 partials
// with a second SIMD fold, not the prefill path's serial reduction.
inline void served_decode_dot(constant ServedHcTile &p, device const float *x,
                              device const float *w, device float *mix,
                              uint2 tile, uint tid, uint sg, uint lane,
                              threadgroup float2 *sums) {
    const uint width = p.width; // adjacent channels per stream and thread
    const uint groups = 5120 / (32 * width);
    for (uint t = tid; t < groups * 32; t += 640) {
        float dot = 0, energy = 0;
        for (uint stream = 0; stream < 4; ++stream) {
            const uint first = stream * 5120 + t * width;
            for (uint j = 0; j < width; ++j) {
                const float u = x[tile.y * 20480 + first + j];
                dot = fma(u, w[tile.x * 20480 + first + j], dot);
                energy = fma(u, u, energy);
            }
        }
        const float2 pair = simd_sum(float2(dot, energy));
        if (lane == 0) sums[t / 32] = pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 pair = lane < groups ? sums[lane] : float2(0);
        if (lane + 32 < groups) pair += sums[lane + 32];
        pair = simd_sum(pair);
        if (lane == 0) mix[tile.y * 24 + tile.x] = pair.x * precise::rsqrt(pair.y / 20480.f + p.epsilon);
    }
}

kernel void deepseek41_served_hc_decode_dot(
        constant ServedHcTile &p [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const float *w [[buffer(2)]],
        device float *mix [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 sums[40];
    served_decode_dot(p, x, w, mix, tile, tid, sg, lane, sums);
}

// Specialize the stream stride without changing the two SIMD folds. For
// paired controls both columns consume the same stream and RMS energy.
template<uint Width, uint Columns>
inline void served_decode_fixed(constant ServedHcTile &p, device const float *x,
                                device const float *w, device float *mix,
                                uint2 tile, uint tid, uint sg, uint lane,
                                threadgroup float *sums) {
    constexpr uint groups = 5120 / (32 * Width);
    const uint col = tile.x * Columns;
    for (uint t = tid; t < groups * 32; t += 640) {
        float dot[Columns] = {};
        float energy = 0;
        #pragma clang loop unroll(full)
        for (uint stream = 0; stream < 4; ++stream) {
            const uint first = stream * 5120 + t * Width;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < Width; ++j) {
                const float u = x[tile.y * 20480 + first + j];
                energy = fma(u, u, energy);
                for (uint c = 0; c < Columns; ++c)
                    dot[c] = fma(u, w[(col + c) * 20480 + first + j], dot[c]);
            }
        }
        const float sq = simd_sum(energy);
        if (lane == 0) sums[Columns * groups + t / 32] = sq;
        for (uint c = 0; c < Columns; ++c) {
            const float partial = simd_sum(dot[c]);
            if (lane == 0) sums[c * groups + t / 32] = partial;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < Columns) {
        float dot = lane < groups ? sums[sg * groups + lane] : 0.f;
        float sq = lane < groups ? sums[Columns * groups + lane] : 0.f;
        if (lane + 32 < groups) {
            dot += sums[sg * groups + lane + 32];
            sq += sums[Columns * groups + lane + 32];
        }
        dot = simd_sum(dot);
        const float inv = precise::rsqrt(simd_sum(sq) / 20480.f + p.epsilon);
        if (lane == 0) mix[tile.y * 24 + col + sg] = dot * inv;
    }
}

// The last group needs only the previous pre-mix, not any projection
// from this launch. Preserve both BF16 boundaries and the RMS fold.
template<bool FeedRouter, uint Columns = 0>
kernel void served_hc_decode_input(
        constant ServedHcTile &p [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const float *w [[buffer(2)]],
        device float *mix [[buffer(3)]],
        device const float *previous [[buffer(4)]],
        device const float *weight [[buffer(5)]],
        device float *out [[buffer(6)]],
        device bfloat *rounded [[buffer(7)]],
        device atomic_uint *counter [[buffer(8)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 sums[40];
    threadgroup float partials[40 * (Columns + 1)];
    if constexpr (Columns == 0) {
        if (tile.x < 24) {
            served_decode_dot(p, x, w, mix, tile, tid, sg, lane, sums);
            return;
        }
    } else if (tile.x < 24 / Columns) {
        if (p.width == 8)
            served_decode_fixed<8, Columns>(p, x, w, mix, tile, tid, sg, lane, partials);
        else
            served_decode_fixed<4, Columns>(p, x, w, mix, tile, tid, sg, lane, partials);
        return;
    }
    // The singleton's sole collapse group resets the counter. The router
    // dispatch is separated by a buffer barrier; it never resets itself.
    if constexpr (FeedRouter) {
        if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
    // Attention uses 640 lanes of eight values. FFN strides 256 lanes
    // over the same chunks, so some lanes accumulate three chunks.
    const uint threads = p.width == 8 ? 640 : 256;
    const uint first = tile.y * 4;
    float values[24];
    float ss = 0;
    if (tid < threads) {
        for (uint chunk = tid; chunk < 640; chunk += threads) {
            for (uint j = 0; j < 8; ++j) {
                const uint col = chunk * 8 + j;
                float v = 0;
                for (uint r = 0; r < 4; ++r)
                    v = fma(x[(first + r) * 5120 + col], previous[first + r], v);
                v = float(bfloat(v));
                values[(chunk / threads) * 8 + j] = v;
                ss = fma(v, v, ss);
            }
        }
    }
    const float partial = simd_sum(ss);
    if (lane == 0) sums[sg].x = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= threads) return;
    float total = 0;
    for (uint i = 0; i < threads / 32; ++i) total += sums[i].x;
    const float inv = precise::rsqrt(total / 5120.f + p.epsilon);
    for (uint chunk = tid; chunk < 640; chunk += threads) {
        for (uint j = 0; j < 8; ++j) {
            const uint col = chunk * 8 + j;
            const bfloat unit = bfloat(values[(chunk / threads) * 8 + j] * inv);
            const bfloat norm = bfloat(float(unit) * float(bfloat(weight[col])));
            out[tile.y * 5120 + col] = float(norm);
            if constexpr (FeedRouter) rounded[col] = norm;
        }
    }
}
template [[host_name("deepseek41_served_hc_decode_input")]]
kernel decltype(served_hc_decode_input<false>) served_hc_decode_input<false>;
template [[host_name("deepseek41_served_hc_decode_fixed")]]
kernel decltype(served_hc_decode_input<false, 1>) served_hc_decode_input<false, 1>;
template [[host_name("deepseek41_served_hc_decode_pair")]]
kernel decltype(served_hc_decode_input<false, 2>) served_hc_decode_input<false, 2>;
template [[host_name("deepseek41_served_hc_decode_router")]]
kernel decltype(served_hc_decode_input<true>) served_hc_decode_input<true>;

// One quad per FFN matrix. Keep serial row sums, tree column sums.
kernel void deepseek41_served_hc_decode_split(
        device const float *mix [[buffer(0)]],
        device const float *scale [[buffer(1)]],
        device const float *bias [[buffer(2)]],
        device float *pre [[buffer(3)]],
        device float *post [[buffer(4)]],
        device float *comb [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (lane >= 4) return;
    constexpr float eps = 1.0e-6f;
    const ulong start = ulong(row) * 24;
    const ulong offset = ulong(row) * 4 + lane;
    const float a = fma(mix[start + lane], scale[0], bias[lane]);
    const float b = fma(mix[start + 4 + lane], scale[1], bias[4 + lane]);
    pre[offset] = 1.f / (1.f + fast::exp(-a)) + eps;
    post[offset] = 2.f / (1.f + fast::exp(-b));
    float4 v;
    for (ushort i = 0; i < 4; ++i) {
        const ushort at = 8 + 4 * lane + i;
        v[i] = fma(mix[start + at], scale[2], bias[at]);
    }
    const float peak = max(max(v.x, v.y), max(v.z, v.w));
    v = fast::exp(v - peak);
    v = v / (v.x + v.y + v.z + v.w) + eps;
    for (ushort i = 0; i < 20; ++i) {
        if (i) v /= v.x + v.y + v.z + v.w + eps;
        v /= quad_sum(v) + eps;
    }
    for (ushort i = 0; i < 4; ++i) comb[4 * offset + i] = v[i];
}
