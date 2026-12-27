#include <metal_stdlib>
using namespace metal;

// served_hc_expand with a rank-one GLP projection in the same step: of the
// update before expansion (Streams = false), or of the four expanded streams.
// Same bits as served_hc_expand and glp_coeff/glp_apply one after another: the
// order of every sum and each rounding are theirs. One group of 256 per row.
struct ServedHcSteer { uint width, relu; };
constant uint HC_STEER_BLOCKS = 20; // of 256 columns, up to width 5120

// R holds the residual, O the output. An expanded update is rounded to BF16
// before it is stored, so a BF16 output loses nothing; a steered one is not.
template<bool Streams, typename R, typename O>
kernel void served_hc_steer(
        constant ServedHcSteer &p [[buffer(0)]],
        device const float *update [[buffer(1)]],
        device const R *residual [[buffer(2)]],
        device const float *post [[buffer(3)]],
        device const float *comb [[buffer(4)]],
        device O *out [[buffer(5)]],
        device const float *direction [[buffer(6)]],
        device const float *probe [[buffer(7)]],
        device const float *bias [[buffer(8)]],
        device const float *strength [[buffer(9)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    device const float *y = update + ulong(row) * p.width;
    device const R *x = residual + ulong(row) * 4 * p.width;
    device O *o = out + ulong(row) * 4 * p.width;
    device const float *w = post + ulong(row) * 4;
    const float4 weight = float4(w[0], w[1], w[2], w[3]);
    float4 mix[4];
    for (uint j = 0; j < 4; ++j) {
        device const float *c = comb + ulong(row) * 16 + j * 4;
        mix[j] = float4(c[0], c[1], c[2], c[3]);
    }
    // Ask for everything before the first sum: one wait for memory, not many.
    float u[HC_STEER_BLOCKS], d[HC_STEER_BLOCKS];
    float4 v[HC_STEER_BLOCKS];
#pragma unroll
    for (uint b = 0; b < HC_STEER_BLOCKS; ++b) {
        const uint col = b * 256 + tid;
        const bool used = col < p.width;
        u[b] = used ? y[col] : 0.0f;
        d[b] = used ? probe[col] : 0.0f;
        for (uint j = 0; j < 4; ++j) v[b][j] = used ? float(x[j * p.width + col]) : 0.0f;
    }
    float dot = 0.0f;
#pragma unroll
    for (uint b = 0; b < HC_STEER_BLOCKS; ++b) {
        float4 acc = 0;
        for (uint j = 0; j < 4; ++j) acc = fma(mix[j], float4(v[b][j]), acc);
        float mean = u[b];
        if (Streams) {
            acc = float4(bfloat4(fma(float4(u[b]), weight, acc)));
            mean = 0.0f;
            for (uint k = 0; k < 4; ++k) mean += acc[k];
            mean /= 4.0f;
        }
        v[b] = acc;
        if (b * 256 + tid < p.width) dot = fma(mean, d[b], dot);
    }
    threadgroup float partial[8];
    dot = simd_sum(dot);
    if (lane == 0) partial[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += partial[i];
        float z = total - bias[0];
        if (p.relu) z = max(z, 0.0f);
        partial[0] = strength[0] * z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float coeff = partial[0];
    const bool steers = strength[0] != 0.0f;
#pragma unroll
    for (uint b = 0; b < HC_STEER_BLOCKS; ++b) {
        const uint col = b * 256 + tid;
        if (col >= p.width) break;
        const float delta = fma(coeff, direction[col], 0.0f);
        const float4 z = Streams ? (steers ? v[b] - delta : v[b])
                                 : float4(bfloat4(fma(float4(steers ? u[b] - delta : u[b]), weight, v[b])));
        for (uint k = 0; k < 4; ++k) o[k * p.width + col] = O(z[k]);
    }
}
template [[host_name("deepseek41_served_hc_steer_update")]] kernel decltype(served_hc_steer<false, float, float>) served_hc_steer<false, float, float>;
template [[host_name("deepseek41_served_hc_steer_update_bf16")]] kernel decltype(served_hc_steer<false, float, bfloat>) served_hc_steer<false, float, bfloat>;
template [[host_name("deepseek41_served_hc_steer_streams")]] kernel decltype(served_hc_steer<true, float, float>) served_hc_steer<true, float, float>;
template [[host_name("deepseek41_served_hc_steer_streams_bf16")]] kernel decltype(served_hc_steer<true, bfloat, float>) served_hc_steer<true, bfloat, float>;
