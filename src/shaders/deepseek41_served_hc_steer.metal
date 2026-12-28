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

// A steered prompt without F32 streams. `x` holds what the expansion rounded;
// a row's coefficient stands beside it, and each reader subtracts
// coeff * direction itself, as glp_apply would have before it stored F32.
// `span` is the step of the direction from stream to stream: 0 when one
// direction serves all four, the width when it spans them.
struct ServedHcHeld { uint rows, width, span, relu; float epsilon; };
static inline float hc_held(device const bfloat *x, ulong at, float coeff, float direction) {
    return float(x[at]) - fma(coeff, direction, 0.0f);
}

// served_hc_dot, width 5120
kernel void deepseek41_served_hc_held_dot(
        constant ServedHcHeld &p [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device const float *w [[buffer(2)]],
        device float *mix [[buffer(3)]],
        device const float *coeff [[buffer(4)]],
        device const float *direction [[buffer(5)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = tile.x * 6;
    const uint first = tile.y * 4;
    const uint width = 4 * p.width;
    float c[4];
    for (uint r = 0; r < 4; ++r) c[r] = first + r < p.rows ? coeff[first + r] : 0.0f;
    threadgroup float partial[4][7][32];
    float acc[4][7] = {};
    for (uint stream = 0; stream < 4; ++stream) {
        // Ask for a stream's values before the first sum: one wait, not five.
        float weights[5][6], d[5];
        float4 v[5];
#pragma unroll
        for (uint k = 0; k < 5; ++k) {
            const uint at = tid + 1024 * k, i = stream * 5120 + at;
            for (uint j = 0; j < 6; ++j) weights[k][j] = w[(col + j) * width + i];
            d[k] = direction[stream * p.span + at];
            for (uint r = 0; r < 4; ++r)
                v[k][r] = first + r < p.rows ? float(x[ulong(first + r) * width + i]) : 0.0f;
        }
#pragma unroll
        for (uint k = 0; k < 5; ++k) {
            for (uint r = 0; r < 4; ++r) {
                const float u = v[k][r] - fma(c[r], d[k], 0.0f);
                for (uint j = 0; j < 6; ++j) acc[r][j] = fma(u, weights[k][j], acc[r][j]);
                acc[r][6] = fma(u, u, acc[r][6]);
            }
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
    mix[ulong(first + r) * 24 + col + j] = dot * precise::rsqrt(ss / float(width) + p.epsilon);
}

// deepseek41_served_norm_collapse and its two other outputs, width 5120. The
// caller binds one buffer twice when only one form is written.
// Four rows share one read of the direction, which can be larger than a row.
template<bool Wide, bool Narrow>
kernel void served_hc_held_norm(
        constant ServedHcHeld &p [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device const float *weight [[buffer(3)]],
        device float *wide [[buffer(4)]],
        device bfloat *narrow [[buffer(5)]],
        device const float *coeff [[buffer(6)]],
        device const float *direction [[buffer(7)]],
        uint tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sums[32];
    const uint first = tile * 4, rows = min(4u, p.rows - first);
    float c[4];
    float4 w[4];
    for (uint r = 0; r < rows; ++r) {
        device const float *from = pre + (first + r) * 4;
        c[r] = coeff[first + r];
        w[r] = float4(from[0], from[1], from[2], from[3]);
    }
    float4 values[5], ss = 0;
    for (uint k = 0; k < 5; ++k) {
        const uint col = tid + 1024 * k;
        float d[4];
        for (uint j = 0; j < 4; ++j) d[j] = j && !p.span ? d[0] : direction[j * p.span + col];
        values[k] = 0;
        for (uint r = 0; r < rows; ++r) {
            float v = 0;
            for (uint j = 0; j < 4; ++j)
                v = fma(hc_held(x, ulong((first + r) * 4 + j) * 5120 + col, c[r], d[j]), w[r][j], v);
            values[k][r] = float(bfloat(v));
        }
        ss = fma(values[k], values[k], ss);
    }
    const float4 partial = simd_sum(ss);
    if (lane == 0) sums[simd] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = 0;
    for (uint i = 0; i < 32; ++i) total += sums[i];
    const float4 inv = precise::rsqrt(total / 5120.0f + p.epsilon);
    for (uint k = 0; k < 5; ++k) {
        const uint col = tid + 1024 * k;
        const float scale = float(bfloat(weight[col]));
        for (uint r = 0; r < rows; ++r) {
            const bfloat unit = bfloat(values[k][r] * inv[r]);
            const bfloat y = bfloat(float(unit) * scale);
            if (Wide) wide[ulong(first + r) * 5120 + col] = float(y);
            if (Narrow) narrow[ulong(first + r) * 5120 + col] = y;
        }
    }
}
template [[host_name("deepseek41_served_hc_held_norm")]] kernel decltype(served_hc_held_norm<true, false>) served_hc_held_norm<true, false>;
template [[host_name("deepseek41_served_hc_held_norm_bf16")]] kernel decltype(served_hc_held_norm<false, true>) served_hc_held_norm<false, true>;
template [[host_name("deepseek41_served_hc_held_norm_both")]] kernel decltype(served_hc_held_norm<true, true>) served_hc_held_norm<true, true>;

// The steered values themselves: in place in BF16, or as F32 elsewhere.
template<typename O>
kernel void served_hc_held_settle(
        constant ServedHcHeld &p [[buffer(0)]],
        device const bfloat *x [[buffer(1)]],
        device O *out [[buffer(2)]],
        device const float *coeff [[buffer(3)]],
        device const float *direction [[buffer(4)]],
        uint2 pos [[thread_position_in_grid]]) {
    for (uint j = 0; j < 4; ++j) {
        const ulong at = (ulong(pos.y) * 4 + j) * p.width + pos.x;
        out[at] = O(hc_held(x, at, coeff[pos.y], direction[j * p.span + pos.x]));
    }
}
template [[host_name("deepseek41_served_hc_held_settle")]] kernel decltype(served_hc_held_settle<float>) served_hc_held_settle<float>;
template [[host_name("deepseek41_served_hc_held_settle_bf16")]] kernel decltype(served_hc_held_settle<bfloat>) served_hc_held_settle<bfloat>;

// served_hc_expand from BF16 streams to BF16 streams, one thread per column of
// four rows. Update steers the update first, with coefficients that are ready.
template<bool Update, bool Held>
kernel void served_hc_held_expand(
        constant ServedHcHeld &p [[buffer(0)]],
        device const float *update [[buffer(1)]],
        device const bfloat *residual [[buffer(2)]],
        device const float *post [[buffer(3)]],
        device const float *comb [[buffer(4)]],
        device bfloat *out [[buffer(5)]],
        device const float *direction [[buffer(6)]],
        device const float *coeff [[buffer(10)]],
        device const float *held [[buffer(11)]],
        device const float *old [[buffer(12)]],
        uint2 pos [[thread_position_in_grid]]) {
    const uint first = pos.y * 4, rows = min(4u, p.rows - first), col = pos.x;
    float d[4];
    for (uint j = 0; j < 4; ++j) d[j] = !Held ? 0.0f : j && !p.span ? d[0] : old[j * p.span + col];
    const float change = Update ? direction[col] : 0.0f;
    float4 v[4];
    float u[4];
    for (uint r = 0; r < rows; ++r) {
        const ulong row = first + r;
        for (uint j = 0; j < 4; ++j) {
            const ulong at = (row * 4 + j) * p.width + col;
            v[r][j] = Held ? hc_held(residual, at, held[row], d[j]) : float(residual[at]);
        }
        u[r] = update[row * p.width + col];
        if (Update) u[r] -= fma(coeff[row], change, 0.0f);
    }
    for (uint r = 0; r < rows; ++r) {
        const ulong row = first + r;
        float4 acc = 0;
        for (uint j = 0; j < 4; ++j) {
            device const float *c = comb + row * 16 + j * 4;
            acc = fma(float4(c[0], c[1], c[2], c[3]), float4(v[r][j]), acc);
        }
        device const float *w = post + row * 4;
        const bfloat4 z = bfloat4(fma(float4(u[r]), float4(w[0], w[1], w[2], w[3]), acc));
        for (uint k = 0; k < 4; ++k) out[(row * 4 + k) * p.width + col] = z[k];
    }
}
template [[host_name("deepseek41_served_hc_held_expand")]] kernel decltype(served_hc_held_expand<false, true>) served_hc_held_expand<false, true>;
template [[host_name("deepseek41_served_hc_held_expand_update")]] kernel decltype(served_hc_held_expand<true, true>) served_hc_held_expand<true, true>;
template [[host_name("deepseek41_served_hc_held_expand_update_first")]] kernel decltype(served_hc_held_expand<true, false>) served_hc_held_expand<true, false>;

// The coefficients of four rows: from the update alone (Update), from what it
// adds to each stream (Lifted), from the mean of the expanded streams (Streams)
// or from all four as one row (Row). The sums follow glp_coeff and its lifted
// form: one group of 256 threads, each with its own ordered part.
constant uint HC_UPDATE = 0, HC_STREAMS = 1, HC_LIFTED = 2, HC_ROW = 3;
template<uint Steer>
kernel void served_hc_held_coeff(
        constant ServedHcHeld &p [[buffer(0)]],
        device const float *update [[buffer(1)]],
        device const float *post [[buffer(3)]],
        device const bfloat *streams [[buffer(5)]],
        device const float *probe [[buffer(7)]],
        device const float *bias [[buffer(8)]],
        device const float *strength [[buffer(9)]],
        device float *coeff [[buffer(10)]],
        uint tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint first = tile * 4, rows = min(4u, p.rows - first);
    const uint width = Steer == HC_ROW ? 4 * p.width : p.width;
    float4 dots[4] = {}; // of a row; only Lifted uses all four values
    constexpr uint N = 4;
    for (uint start = tid; start < width; start += N * 256) {
        float4 d[N];
        float4 v[N]; // of the four rows
        float s[N][4][4];
#pragma unroll
        for (uint k = 0; k < N; ++k) {
            const uint col = start + k * 256;
            const bool used = col < width;
            d[k] = used ? probe[col] : 0.0f;
            if (Steer == HC_LIFTED && used)
                d[k] = float4(probe[col], probe[p.width + col], probe[2 * p.width + col], probe[3 * p.width + col]);
            v[k] = 0.0f;
            for (uint r = 0; r < 4; ++r) {
                const bool there = used && r < rows;
                const ulong row = first + r;
                if (Steer == HC_ROW) v[k][r] = there ? float(streams[row * width + col]) : 0.0f;
                else if (Steer != HC_STREAMS) v[k][r] = there ? update[row * width + col] : 0.0f;
                else for (uint j = 0; j < 4; ++j) s[k][r][j] = there ? float(streams[(row * 4 + j) * width + col]) : 0.0f;
            }
        }
#pragma unroll
        for (uint k = 0; k < N; ++k) {
            if (start + k * 256 >= width) break;
            for (uint r = 0; r < 4; ++r) {
                if (Steer == HC_STREAMS) {
                    float mean = 0.0f;
                    for (uint j = 0; j < 4; ++j) mean += s[k][r][j];
                    v[k][r] = mean / 4.0f;
                }
                if (Steer == HC_LIFTED) dots[r] = fma(float4(v[k][r]), d[k], dots[r]);
            }
            if (Steer != HC_LIFTED) dots[0] = fma(v[k], float4(d[k].x), dots[0]); // one value per row
        }
    }
    threadgroup float4 partial[8][4];
    const uint sums = Steer == HC_LIFTED ? 4 : 1;
    for (uint r = 0; r < sums; ++r) {
        const float4 part = simd_sum(dots[r]);
        if (lane == 0) partial[sg][r] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= rows) return;
    device const float *w = post + (first + tid) * 4;
    float z = 0.0f;
    if (Steer == HC_LIFTED) {
        float4 total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += partial[i][tid];
        for (uint s = 0; s < 4; ++s) z = fma(w[s], total[s], z);
    } else {
        for (uint i = 0; i < 8; ++i) z += partial[i][0][tid];
    }
    z -= bias[0];
    if (p.relu) z = max(z, 0.0f);
    coeff[first + tid] = strength[0] == 0.0f ? 0.0f : strength[0] * z;
}
template [[host_name("deepseek41_served_hc_held_coeff_update")]] kernel decltype(served_hc_held_coeff<HC_UPDATE>) served_hc_held_coeff<HC_UPDATE>;
template [[host_name("deepseek41_served_hc_held_coeff_streams")]] kernel decltype(served_hc_held_coeff<HC_STREAMS>) served_hc_held_coeff<HC_STREAMS>;
template [[host_name("deepseek41_served_hc_held_coeff_lifted")]] kernel decltype(served_hc_held_coeff<HC_LIFTED>) served_hc_held_coeff<HC_LIFTED>;
template [[host_name("deepseek41_served_hc_held_coeff_row")]] kernel decltype(served_hc_held_coeff<HC_ROW>) served_hc_held_coeff<HC_ROW>;
