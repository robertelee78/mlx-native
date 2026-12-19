#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct InkBatch {
    uint start[4], valid[4], stride, rows, capacity, global_mode;
    uint splits, stage, count, streams;
};

inline float ink_b(float x) { return float(bfloat(x)); }
inline bool ink_active(constant InkBatch &p, uint row) {
    return row < p.rows && row % p.stride < p.valid[row / p.stride];
}
inline float ink_clip(float squares, float limit) {
    return min(1.0f, limit / (precise::sqrt(squares) + 1e-6f));
}

// A single SIMD group handles both query widths, with separate reductions.
kernel void inkling_state_queries(
        constant InkBatch &p [[buffer(0)]],
        device const float *q [[buffer(1)]], device const float *rel [[buffer(2)]],
        device const bfloat *qs [[buffer(3)]], device const bfloat *rs [[buffer(4)]],
        device bfloat *query [[buffer(5)]], device bfloat *relative [[buffer(6)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.x >= 24 || g.y >= p.rows) return;
    const bool active = ink_active(p, g.y);
    const uint head = g.y * 24 + g.x;
    const uint pos = p.start[g.y / p.stride] + g.y % p.stride;
    const float tau = p.global_mode && pos >= 8192 ?
        1.0f + 0.1f * precise::log(float(pos + 1) / 8192.0f) : 1.0f;
    float x[4];
    float squares = 0;
    for (uint i = 0; i < 4; ++i) {
        const uint j = tid + i * 32;
        x[i] = active ? ink_b(q[head * 128 + j]) * float(qs[g.x * 128 + j]) : 0;
        squares += x[i] * x[i];
    }
    const float scale = ink_clip(simd_sum(squares), 22.62741699797f);
    for (uint i = 0; i < 4; ++i)
        query[head * 128 + tid + i * 32] = bfloat(ink_b(x[i] * scale) * tau);
    const uint j = head * 16 + tid;
    const float y = active && tid < 16 ? ink_b(rel[j]) * float(rs[g.x * 16 + tid]) : 0;
    const float gain = ink_clip(simd_sum(y * y), 8.0f);
    if (tid < 16) relative[j] = bfloat(ink_b(y * gain) * tau);
}

// Static taps run oldest to newest. Dynamic tap zero is current. Neither
// reads a masked row, a future sample or an uninitialized history slot.
inline float ink_conv(constant InkBatch &p, uint row, uint c, uint width,
                      device const float *raw, device const bfloat *history,
                      device const bfloat *taps, device const float *coeff, bool dynamic) {
    const uint lane = row / p.stride, t = row % p.stride, pos = p.start[lane] + t;
    const uint n = min(4u, pos + 1);
    float sum = 0;
    for (uint j = 0; j < n; ++j) {
        const uint lag = dynamic ? j : n - j - 1;
        const float sample = lag <= t ? ink_b(raw[(row - lag) * width + c]) :
            float(history[(lane * 4 + ((pos - lag) & 3)) * width + c]);
        float tap = float(taps[(dynamic ? lag : 3 - lag) * width + c]);
        if (dynamic) tap += ink_b(coeff[(row * 8 + c / 128) * 4 + lag]);
        sum += tap * sample;
    }
    return ink_b((sum + ink_b(raw[row * width + c])) / (dynamic ? 3.0f : 2.2360679775f));
}

kernel void inkling_state_kv(
        constant InkBatch &p [[buffer(0)]],
        device const float *key [[buffer(1)]], device const float *value [[buffer(2)]],
        device const bfloat *kh [[buffer(3)]], device const bfloat *vh [[buffer(4)]],
        device const bfloat *kt [[buffer(5)]], device const bfloat *vt [[buffer(6)]],
        device const float *dk [[buffer(7)]], device const float *dv [[buffer(8)]],
        device bfloat *keys [[buffer(9)]], device bfloat *values [[buffer(10)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.x >= 16 || g.y >= p.rows) return;
    const bool is_k = g.x < 8;
    const uint base = (g.x % 8) * 128 + tid;
    const bool active = ink_active(p, g.y);
    float x[4];
    float squares = 0;
    for (uint i = 0; i < 4; ++i) {
        x[i] = active ? ink_conv(p, g.y, base + 32 * i, 1024, is_k ? key : value,
                is_k ? kh : vh, is_k ? kt : vt, is_k ? dk : dv, p.global_mode != 0) : 0;
        squares += x[i] * x[i];
    }
    squares = simd_sum(squares);
    const float gain = is_k ? ink_clip(squares, 22.62741699797f) :
        precise::rsqrt(squares / 128.0f + 1e-6f);
    device bfloat *dst = is_k ? keys : values;
    for (uint i = 0; i < 4; ++i) dst[g.y * 1024 + base + 32 * i] = bfloat(x[i] * gain);
}

// Broadcast the ordered second reduction to every thread. With private
// scratch per reduction there is no reuse to guard with an exit barrier.
template<bool maximum, uint Groups = 8, bool Reuse = true>
inline float ink_reduce(float x, threadgroup float *temp, uint tid) {
    const uint lane = tid % 32;
    x = maximum ? simd_max(x) : simd_sum(x);
    if (lane == 0) temp[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = lane < Groups ? temp[lane] : (maximum ? -INFINITY : 0.0f);
    const float result = maximum ? simd_max(v) : simd_sum(v);
    if (Reuse) threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
inline device const bfloat *ink_kv(constant InkBatch &p, uint l, uint pos, uint h,
                                   device const bfloat *prior, device const bfloat *incoming) {
    if (pos >= p.start[l])
        return incoming + ((l * p.stride + pos - p.start[l]) * 8 + h / 3) * 128;
    const ulong slot = ulong(l) * p.capacity + (p.global_mode ? pos : (pos & 1023));
    return prior + (slot * 8 + h / 3) * 128;
}
inline float ink_gate(float pv, float gate) {
    const float sigmoid = 1.0f / (1.0f + precise::exp(-ink_b(gate)));
    return ink_b(ink_b(pv) * sigmoid);
}

// Both shapes have at most one score per thread. Use separate reduction
// scratch so the eight ordered PV stripes never overwrite a live score.
// A fresh prompt has no history and enough head-rows to halve the group.
template<bool Fresh>
kernel void ink_attention_short(
        constant InkBatch &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
        device const bfloat *rel [[buffer(2)]], device const bfloat *table [[buffer(3)]],
        device const float *sink [[buffer(4)]], device const float *gate [[buffer(5)]],
        device const bfloat *prior_k [[buffer(6)]], device const bfloat *prior_v [[buffer(7)]],
        device const bfloat *k [[buffer(8)]], device const bfloat *v [[buffer(9)]],
        device float *scratch [[buffer(10)]], device float *out [[buffer(11)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint groups = Fresh ? 4 : 8;
    const uint n = (Fresh ? g.y : p.start[0]) + 1;
    const uint h = g.y * 24 + g.x, at = h * 128 + tid, sg = tid >> 5, lane = tid & 31;
    threadgroup float peaks[8];
    threadgroup float sums[8];
    threadgroup float partial[1024];
    threadgroup float tile[groups * 32];
    float query[4];
    for (uint c = 0; c < 4; ++c) query[c] = float(q[h * 128 + lane + c * 32]);
    const float relative = lane < 16 ? float(rel[h * 16 + lane]) : 0;
#pragma clang loop unroll_count(4)
    for (uint i = sg; i < n; i += groups) {
        const uint age = n - 1 - i;
        device const bfloat *key = Fresh ? k + i * 1024 : (age ? prior_k + i * 1024 : k);
        key += (g.x / 3) * 128;
        float dot_qk = 0;
        for (uint c = 0; c < 4; ++c) dot_qk += query[c] * float(key[lane + c * 32]);
        const float scaled = ink_b(ink_b(simd_sum(dot_qk)) * 0.08838834764831845f);
        const float term = lane < 16 ? relative * float(table[lane * 1024 + age]) : 0;
        const float bias = ink_b(simd_sum(term));
        if (!lane) tile[i] = ink_b(scaled + bias);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = !tid ? ink_b(sink[h]) : -INFINITY;
    const float score = tid < n ? tile[tid] : -INFINITY;
    float m = max(-INFINITY, s);
    if (tid < n) m = max(m, score);
    m = ink_reduce<true, groups, false>(m, peaks, tid);
    float z = !tid ? precise::exp(s - m) : 0;
    const float term = tid < n ? precise::exp(score - m) : 0;
    if (tid < n) z += term;
    const float denom = 0.f * precise::exp(-INFINITY - m) + ink_reduce<false, groups, false>(z, sums, tid);
    if (tid < n) tile[tid] = ink_b(term / denom);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stripe = sg; stripe < 8; stripe += groups) {
        float acc[4] = {};
#pragma clang loop unroll_count(4)
        for (uint i = stripe; i < n; i += 8) {
            device const bfloat *value = Fresh ? v + i * 1024 : (i + 1 == n ? v : prior_v + i * 1024);
            value += (g.x / 3) * 128;
            const float weight = tile[i];
            for (uint c = 0; c < 4; ++c) acc[c] += weight * float(value[lane + c * 32]);
        }
        for (uint c = 0; c < 4; ++c) partial[stripe * 128 + lane + c * 32] = acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float pv = 0;
        for (uint i = 0; i < 8; ++i) pv += partial[i * 128 + tid];
        out[at] = ink_gate(pv, gate[at]);
    }
}

typedef decltype(ink_attention_short<false>) InkShortAttention;
template [[host_name("inkling_state_attention_short")]] kernel InkShortAttention ink_attention_short<false>;
template [[host_name("inkling_state_attention_fresh")]] kernel InkShortAttention ink_attention_short<true>;

// Each split owns disjoint 1024-key tiles. One tile needs no device scratch.
// Multi-tile evaluation produces max/sum, replays dots for normalized-BF16
// PV, then reduces the F32 partials. No scores, masks or repeated GQA KV in
// device memory. The sink contributes to exactly one denominator, never PV.
kernel void inkling_state_attention(
        constant InkBatch &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
        device const bfloat *rel [[buffer(2)]], device const bfloat *table [[buffer(3)]],
        device const float *sink [[buffer(4)]], device const float *gate [[buffer(5)]],
        device const bfloat *prior_k [[buffer(6)]], device const bfloat *prior_v [[buffer(7)]],
        device const bfloat *k [[buffer(8)]], device const bfloat *v [[buffer(9)]],
        device float *scratch [[buffer(10)]], device float *out [[buffer(11)]],
        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.x >= 24 || g.y >= p.rows || g.z >= max(p.splits, 1u)) return;
    const uint head = g.y * 24 + g.x, at = head * 128 + tid;
    const uint part = head * p.splits * 130;
    if (!ink_active(p, g.y)) {
        if (tid < 128 && g.z == 0 && (p.splits == 0 || p.stage == 2)) out[at] = 0;
        return;
    }
    if (p.stage == 2) {
        if (tid < 128) {
            float acc = 0;
            for (uint j = 0; j < p.splits; ++j) acc += scratch[part + 130 * j + 2 + tid];
            out[at] = ink_gate(acc, gate[at]);
        }
        return;
    }
    const uint l = g.y / p.stride;
    const uint end = p.start[l] + g.y % p.stride + 1;
    const uint begin = (p.global_mode || end <= 1024) ? 0 : end - 1024;
    const uint sg = tid / 32, lane = tid & 31;
    const uint base = part + 130 * g.z;
    threadgroup float tmp[8];
    threadgroup float tile[1024];
    float peak = -INFINITY, denom = 0;
    if (p.stage == 1) {
        const float m = tid < p.splits ? scratch[part + 130 * tid] : -INFINITY;
        peak = ink_reduce<true>(m, tmp, tid);
        const float z = tid < p.splits ? scratch[part + 130 * tid + 1] * precise::exp(m - peak) : 0;
        denom = ink_reduce<false>(z, tmp, tid);
    }
    float query[4], acc[4] = {0, 0, 0, 0};
    for (uint c = 0; c < 4; ++c) query[c] = float(q[head * 128 + lane + c * 32]);
    const float relative = lane < 16 ? float(rel[head * 16 + lane]) : 0;
    for (uint first = begin + g.z * 1024; first < end; first += max(p.splits, 1u) * 1024) {
        const uint n = min(1024u, end - first);
        for (uint i = sg; i < n; i += 8) {
            const uint pos = first + i, age = end - 1 - pos;
            device const bfloat *key = ink_kv(p, l, pos, g.x, prior_k, k);
            float dot_qk = 0;
            for (uint c = 0; c < 4; ++c) dot_qk += query[c] * float(key[lane + c * 32]);
            const float scaled = ink_b(ink_b(simd_sum(dot_qk)) * 0.08838834764831845f);
            float bias = 0;
            if (age < 1024) {
                const float term = lane < 16 ? relative * float(table[lane * 1024 + age]) : 0;
                bias = ink_b(simd_sum(term));
            }
            if (lane == 0) tile[i] = ink_b(scaled + bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.stage == 0) {
            const bool has_sink = first == begin && tid == 0;
            const float s = has_sink ? ink_b(sink[head]) : -INFINITY;
            float m = max(peak, s);
            for (uint i = tid; i < n; i += 256) m = max(m, tile[i]);
            m = ink_reduce<true>(m, tmp, tid);
            float z = has_sink ? precise::exp(s - m) : 0;
            for (uint i = tid; i < n; i += 256) {
                const float term = precise::exp(tile[i] - m);
                z += term;
                if (!p.splits) tile[i] = term;
            }
            denom = denom * precise::exp(peak - m) + ink_reduce<false>(z, tmp, tid);
            peak = m;
        }
        if (p.stage == 1 || !p.splits) {
            for (uint i = tid; i < n; i += 256) {
                const float term = p.splits ? precise::exp(tile[i] - peak) : tile[i];
                tile[i] = ink_b(term / denom);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = sg; i < n; i += 8) {
                device const bfloat *value = ink_kv(p, l, first + i, g.x, prior_v, v);
                const float weight = tile[i];
                for (uint c = 0; c < 4; ++c) acc[c] += weight * float(value[lane + c * 32]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.splits && p.stage == 0) {
        if (tid == 0) { scratch[base] = peak; scratch[base + 1] = denom; }
        return;
    }
    for (uint c = 0; c < 4; ++c) tile[sg * 128 + lane + c * 32] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float pv = 0;
        for (uint i = 0; i < 8; ++i) pv += tile[i * 128 + tid];
        if (p.splits) scratch[base + 2 + tid] = pv;
        else out[at] = ink_gate(pv, gate[at]);
    }
}

kernel void inkling_state_writer(
        constant InkBatch &p [[buffer(0)]], device const float *raw [[buffer(1)]],
        device const bfloat *taps [[buffer(2)]], device const bfloat *history [[buffer(3)]],
        device const float *live [[buffer(4)]], device float *save [[buffer(5)]],
        device float *result [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= 2304 || g.y >= p.rows) return;
    const uint i = g.y * 2304 + g.x;
    const bool active = ink_active(p, g.y);
    const float x = active ? live[i] : 0;
    const float writer = active ? ink_conv(p, g.y, g.x, 2304, raw, history, taps, raw, false) : 0;
    if (p.stage == 1) { save[i] = x; result[i] = writer; }
    else result[i] = p.stage == 2 ? ink_b(x + writer) : x + writer;
}

kernel void inkling_state_commit(
        constant InkBatch &p [[buffer(0)]], device const bfloat *k [[buffer(1)]],
        device const bfloat *v [[buffer(2)]], device const float *rk [[buffer(3)]],
        device const float *rv [[buffer(4)]], device const float *ra [[buffer(5)]],
        device const float *rf [[buffer(6)]], device bfloat *keys [[buffer(7)]],
        device bfloat *values [[buffer(8)]], device bfloat *kh [[buffer(9)]],
        device bfloat *vh [[buffer(10)]], device bfloat *ah [[buffer(11)]],
        device bfloat *fh [[buffer(12)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= 2304 || !ink_active(p, g.y)) return;
    const uint l = g.y / p.stride, t = g.y % p.stride, pos = p.start[l] + t;
    const uint remaining = p.valid[l] - t;
    // Only the last owner of each ring slot writes, even for oversized chunks.
    if (remaining <= p.capacity && g.x < 1024) {
        const ulong slot = ulong(l) * p.capacity + (p.global_mode ? pos : (pos & 1023));
        keys[slot * 1024 + g.x] = k[g.y * 1024 + g.x];
        values[slot * 1024 + g.x] = v[g.y * 1024 + g.x];
    }
    if (remaining <= 4) {
        const uint hist = l * 4 + (pos & 3);
        if (g.x < 1024) {
            kh[hist * 1024 + g.x] = bfloat(rk[g.y * 1024 + g.x]);
            vh[hist * 1024 + g.x] = bfloat(rv[g.y * 1024 + g.x]);
        }
        ah[hist * 2304 + g.x] = bfloat(ra[g.y * 2304 + g.x]);
        fh[hist * 2304 + g.x] = bfloat(rf[g.y * 2304 + g.x]);
    }
}

kernel void inkling_state_depth(
        constant InkBatch &p [[buffer(0)]], device const float *bank [[buffer(1)]],
        device const float *live [[buffer(2)]], device const float *queries [[buffer(3)]],
        device float *out [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows || p.count > 4) return;
    const bool active = ink_active(p, g.y);
    threadgroup float tmp[8];
    float scores[5], scales[5];
    float peak = -INFINITY;
    for (uint j = 0; j <= p.count; ++j) {
        device const float *src = (j == p.count ? live : bank + j * p.rows * 2304) + g.y * 2304;
        float squares = 0;
        for (uint i = tid; i < 2304; i += 256) {
            const float x = active ? src[i] : 0;
            squares += x * x;
        }
        scales[j] = precise::rsqrt(ink_reduce<false>(squares, tmp, tid) / 2304.0f + 1e-6f);
        float score = 0;
        if (active) for (uint i = tid; i < 2304; i += 256)
            score += queries[g.x * 2304 + i] * (src[i] * scales[j]);
        scores[j] = ink_reduce<false>(score, tmp, tid) * (1.0f / 48.0f);
        peak = max(peak, scores[j]);
    }
    float z = 0;
    for (uint j = 0; j <= p.count; ++j) { scores[j] = precise::exp(scores[j] - peak); z += scores[j]; }
    for (uint i = tid; i < 2304; i += 256) {
        float mix = 0;
        if (active) for (uint j = 0; j <= p.count; ++j) {
            device const float *src = j == p.count ? live : bank + j * p.rows * 2304;
            mix += (scores[j] / z) * (src[g.y * 2304 + i] * scales[j]);
        }
        out[(g.x * p.rows + g.y) * 2304 + i] = mix;
    }
}

// Stage 1 packs independently RMS-normalized F32 streams. Stage 2 fuses
// tanh gates, message injection and learned RMS, rounding only the result.
kernel void inkling_state_norm(
        constant InkBatch &p [[buffer(0)]], device const float *state [[buffer(1)]],
        device const bfloat *gamma [[buffer(2)]], device const float *message [[buffer(3)]],
        device const float *pair [[buffer(4)]], device float *out [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= p.rows) return;
    const bool active = ink_active(p, g.y), pack = p.stage == 1;
    const uint stream = pack ? g.x / 2 : g.x;
    const uint a = p.count == 1 ? 0 : stream;
    const uint row = stream * p.rows + g.y, input = a * p.rows + g.y;
    const uint dest = pack ? row * 4608 + (g.x & 1) * 2304 : row * 2304;
    threadgroup float tmp[8];
    float values[9], squares = 0;
    for (uint j = 0; j < 9; ++j) {
        const uint i = j * 256 + tid;
        float x = 0;
        if (active) {
            if (pack && (g.x & 1)) x = message[row * 2304 + i];
            else x = state[input * 2304 + i];
            if (p.stage == 2) {
                const float forget = precise::tanh(pair[row * 4608 + i]);
                const float gain = precise::tanh(pair[row * 4608 + 2304 + i]);
                x = (1.0f - forget) * x + gain * message[row * 2304 + i];
            }
        }
        values[j] = x;
        squares += x * x;
    }
    const float scale = precise::rsqrt(ink_reduce<false>(squares, tmp, tid) / 2304.0f + 1e-6f);
    for (uint j = 0; j < 9; ++j) {
        const uint i = j * 256 + tid;
        const float value = values[j] * scale;
        out[dest + i] = pack ? value : ink_b(value * float(gamma[a * 2304 + i]));
    }
}

struct InkProjection { uint rows, n, k; };

// Each lane carries four terms in a half SIMD or two terms in a full
// SIMD. The latter doubles column reuse at the same accumulator count.
inline float2 ink_proj_input(float2 x) { return x; }
inline float2 ink_proj_input(ushort2 x) { return as_type<float2>(uint2(x) << 16); }
inline float4 ink_proj_input(float4 x) { return x; }
inline float4 ink_proj_input(ushort4 x) { return as_type<float4>(uint4(x) << 16); }

inline float ink_gate_lift(float v);
inline ushort ink_gate_round(float y, float scale, ushort gamma);

// Metal flushes subnormal F32 inputs even when their product is normal.
// Transfer an exact power of two from the other operand, retaining the
// single FMA rounding. If the other operand itself underflows on scaling,
// the product was below half the smallest F32 subnormal to begin with.
inline float4 ink_project_mac(float4 x, float4 w, float4 acc) {
    const bool4 tiny_x = ((as_type<uint4>(x) & 0x7fffffffu) - 1u) < 0x7fffffu;
    const bool4 tiny_w = ((as_type<uint4>(w) & 0x7fffffffu) - 1u) < 0x7fffffu;
    if (any(tiny_x) || any(tiny_w)) {
        for (uint i = 0; i < 4; ++i) {
            if (tiny_x[i]) {
                x[i] = ink_gate_lift(x[i]);
                w[i] *= 0x1p-32f;
            } else if (tiny_w[i]) {
                w[i] = ink_gate_lift(w[i]);
                x[i] *= 0x1p-32f;
            }
        }
    }
    return fma(x, w, acc);
}

inline float2 ink_project_mac(float2 x, float2 w, float2 acc) {
    return ink_project_mac(float4(x, 0, 0), float4(w, 0, 0), float4(acc, 0, 0)).xy;
}

// Fold K distances 32, 16, 8 and 4, then left-fold the four remaining
// terms. All lanes, including masked tails, must participate in shuffles.
inline float ink_project_fold(float4 t) {
    t += simd_shuffle_xor(t, 8);
    t += simd_shuffle_xor(t, 4);
    t += simd_shuffle_xor(t, 2);
    t += simd_shuffle_xor(t, 1);
    return ((t.x + t.y) + t.z) + t.w;
}
inline float ink_project_fold(float2 t) {
    t += simd_shuffle_xor(t, 16);
    t += simd_shuffle_xor(t, 8);
    t += simd_shuffle_xor(t, 4);
    t += simd_shuffle_xor(t, 2);
    const float2 other = simd_shuffle(t, 1);
    return ((t.x + t.y) + other.x) + other.y;
}

template<uint R, uint C, int V, typename Input>
inline void ink_project(constant InkProjection &p, device const Input *x,
                        device const vec<ushort, V> *w, device float *out, uint2 pos, uint lane) {
    using Float = vec<float, V>;
    using UInt = vec<uint, V>;
    constexpr uint lanes = 64 / V;
    const uint col = pos.x / lanes * C, first = pos.y * R, sub = lane % lanes;
    const uint stride = p.k / V;
    Float acc[R * C] = {};
    // Multi-row tiles amortize a floating minimum. FTZ can only widen
    // this screen: recheck all zeros by their bits before a replay.
    UInt low = ~UInt(0u);
    Float magnitude = 1.0f;
    for (uint i = sub; i < stride; i += lanes) {
        Float weight[C];
        for (uint c = 0; c < C; ++c) {
            const uint channel = min(col + c, p.n - 1);
            // Only the BF16 4x6 tile converts both operands natively.
            // On FTZ the minimum still triggers a reread of the raw bits.
            const auto bits = w[channel * stride + i];
            if constexpr (is_same_v<Input, ushort2>)
                weight[c] = float2(as_type<bfloat2>(bits));
            else
                weight[c] = as_type<Float>(UInt(bits) << 16);
            if (R == 1) low = min(low, (as_type<UInt>(weight[c]) - 1u) & 0x7fffffffu);
            else magnitude = min(magnitude, abs(weight[c]));
        }
        for (uint j = 0; j < R; ++j) {
            const uint row = R == 1 ? first : min(first + j, p.rows - 1);
            const Input input = x[row * stride + i];
            Float v;
            if constexpr (is_same_v<Input, ushort2>)
                v = float2(as_type<bfloat2>(input));
            else
                v = ink_proj_input(input);
            if (R == 1) low = min(low, (as_type<UInt>(v) - 1u) & 0x7fffffffu);
            else magnitude = min(magnitude, abs(v));
            for (uint c = 0; c < C; ++c)
                acc[j*C+c] = fma(v, weight[c], acc[j*C+c]);
        }
    }
    if (R > 1 && any(magnitude < 0x1p-126f)) {
        for (uint i = sub; i < stride; i += lanes) {
            for (uint c = 0; c < C; ++c) {
                const uint channel = min(col + c, p.n - 1);
                const UInt words = UInt(w[channel * stride + i]) << 16;
                low = min(low, (words - 1u) & 0x7fffffffu);
            }
            for (uint j = 0; j < R; ++j) {
                const uint row = min(first + j, p.rows - 1);
                const Float v = ink_proj_input(x[row * stride + i]);
                low = min(low, (as_type<UInt>(v) - 1u) & 0x7fffffffu);
            }
        }
    }
    if (any(low < 0x7fffffu)) {
        for (uint j = 0; j < R; ++j) for (uint c = 0; c < C; ++c) {
            const uint row = R == 1 ? first : min(first + j, p.rows - 1);
            const uint channel = min(col + c, p.n - 1);
            Float sum = 0;
            for (uint i = sub; i < stride; i += lanes) {
                const Float weight = as_type<Float>(UInt(w[channel * stride + i]) << 16);
                sum = ink_project_mac(ink_proj_input(x[row * stride + i]), weight, sum);
            }
            acc[j*C+c] = sum;
        }
    }
    for (uint j = 0; j < R; ++j) for (uint c = 0; c < C; ++c) {
        const float result = ink_project_fold(acc[j*C+c]);
        if (!sub && col + c < p.n && first + j < p.rows)
            out[(first + j) * p.n + col + c] = result;
    }
}

#define INK_PROJECT(NAME, R, C, TYPE, V) \
kernel void NAME(constant InkProjection &p [[buffer(0)]], device const TYPE *x [[buffer(1)]], \
                 device const vec<ushort, V> *w [[buffer(2)]], device float *out [[buffer(3)]], \
                 uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    ink_project<R, C, V>(p, x, w, out, pos, lane); \
}
INK_PROJECT(inkling_state_project1, 1, 1, float4, 4)
INK_PROJECT(inkling_state_project1_bf, 1, 1, ushort4, 4)
INK_PROJECT(inkling_state_project4, 4, 1, float4, 4)
INK_PROJECT(inkling_state_project4_bf, 4, 1, ushort4, 4)
INK_PROJECT(inkling_state_project8, 8, 1, float4, 4)
INK_PROJECT(inkling_state_project8_bf, 8, 1, ushort4, 4)
INK_PROJECT(inkling_state_project4x3, 4, 3, float4, 4)
INK_PROJECT(inkling_state_project4x3_bf, 4, 3, ushort4, 4)

INK_PROJECT(inkling_state_project4x6, 4, 6, float2, 2)
INK_PROJECT(inkling_state_project4x6_bf, 4, 6, ushort2, 2)

// Nine chunks of 256. Each chunk has 16 ordered chains, one per thread.
// Carry across chunks first, then fold the four vectors, then their lanes.
inline float ink_ordered_scale(float partial, threadgroup float *s, uint t) {
    if (t < 144) s[t] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 16) {
        float sum = 0;
        for (uint i = 0; i < 9; ++i) sum += s[t + i * 16];
        s[t] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float z = 0;
        for (uint i = 0; i < 4; ++i) z += ((s[i] + s[i+4]) + s[i+8]) + s[i+12];
        s[0] = 1.0f / precise::sqrt(z / 2304.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s[0];
}

// Exact reconstruction of one host exp(-x) word from a 64-value run.
inline float ink_ordered_exp(float x, device const uint *table) {
    constexpr uint first = 101u << 23, last = 134u << 23;
    const uint mag = as_type<uint>(x) & 0x7fffffffu;
    if (mag < first) return 1.0f;
    if (mag >= last) return mag > 0x7f800000u ? x : 0.0f;
    const uint index = mag - first, offset = (index >> 6) * 4, j = index & 63;
    const uint base = table[offset], step = table[offset+1];
    if (base == 0xffffffffu) return as_type<float>(table[step + j]);
    const uint mask = (1u << (j & 31u)) - 1u;
    const uint extra = popcount(table[offset+2] & (j < 32 ? mask : 0xffffffffu))
                     + popcount(table[offset+3] & (j < 32 ? 0u : mask));
    return as_type<float>(base - step * j - extra);
}

struct InkOrdered { uint n, rows; };
inline device const float *ink_plane(constant InkOrdered &p, uint j, uint row,
                                     device const float *bank, device const float *residual) {
    return j + 1 == p.n ? residual + row * 2304 : bank + (j * p.rows + row) * 2304;
}

inline float ink_row_scale(device const float *v, threadgroup float *s, uint t) {
    const uint offset = (t / 16) * 256 + t % 16;
    float squares = 0;
    if (t < 144) for (uint i = 0; i < 16; ++i) {
        const float x = v[offset + 16 * i];
        squares += x * x;
    }
    return ink_ordered_scale(squares, s, t);
}

template<typename Stats>
inline void ink_ordered_dot(device const float *v, device const float *q, float scale,
                            threadgroup float *s, uint t, Stats dest) {
    // Every SIMD group must finish reading the scale before scratch reuse.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The one-query GEMV contracts 64 strided FMA chains, then folds
    // halves down to four lanes. Do not replace the final left fold.
    if (t < 64) {
        float dot = 0;
        // Each of the 64 lanes consumes exactly 2304 / 64 elements. Make
        // that trip count visible without deriving it from the lane index.
        #pragma unroll
        for (uint k = 0; k < 36; ++k) {
            const uint i = t + k * 64;
            dot = fma(q[i], v[i] * scale, dot);
        }
        s[t] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
        float z = s[t] + s[t+32];
        z += simd_shuffle_xor(z, 16);
        z += simd_shuffle_xor(z, 8);
        z += simd_shuffle_xor(z, 4);
        const float b = simd_shuffle(z, 1), c = simd_shuffle(z, 2), d = simd_shuffle(z, 3);
        if (t == 0) *dest = float2(scale, ((z + b) + c) + d);
    }
}

kernel void inkling_state_ordered_scores(
        constant InkOrdered &p [[buffer(0)]], device const float *bank [[buffer(1)]],
        device const float *residual [[buffer(2)]], device const float *q [[buffer(3)]],
        device float2 *stats [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *v = ink_plane(p, g.x, g.y, bank, residual);
    const uint t = sg * 32 + lane;
    threadgroup float s[144];
    const float scale = ink_row_scale(v, s, t);
    ink_ordered_dot(v, q, scale, s, t, stats + g.y * p.n + g.x);
}

template<typename Stats>
inline void ink_ordered_weights(uint n, Stats st, device const uint *table,
                                threadgroup float *a, uint t) {
    if (t < 32) {
        const float score = t < n ? st[t].y : -INFINITY;
        const float peak = simd_max(score);
        const float val = ink_ordered_exp(score * (1.0f / 48.0f) - peak * (1.0f / 48.0f), table);
        float sum = 0;
        for (uint j = 0; j < n; ++j) sum += simd_shuffle(val, ushort(j));
        if (t < n) a[t] = val * (1.0f / sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float ink_ordered_row(constant InkOrdered &p, device const float *bank,
                             device const float *residual, device const float2 *st,
                             device const uint *table, uint row, uint t,
                             threadgroup float *s, threadgroup float *a, thread float *y) {
    ink_ordered_weights(p.n, st, table, a, t);
    const uint offset = (t / 16) * 256 + t % 16;
    float squares = 0;
    if (t < 144) {
        for (uint j = 0; j < p.n; ++j) {
            device const float *v = ink_plane(p, j, row, bank, residual) + offset;
            const float scale = st[j].x;
            for (uint k = 0; k < 16; ++k) y[k] = fma(a[j], v[16*k] * scale, y[k]);
        }
        for (uint k = 0; k < 16; ++k) squares += y[k] * y[k];
    }
    return ink_ordered_scale(squares, s, t);
}

kernel void inkling_state_ordered_blend(
        constant InkOrdered &p [[buffer(0)]], device const float *bank [[buffer(1)]],
        device const float *residual [[buffer(2)]], device const bfloat *gamma [[buffer(3)]],
        device const float2 *stats [[buffer(4)]], device const uint *table [[buffer(5)]],
        device bfloat *dest [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg * 32 + lane, offset = (t / 16) * 256 + t % 16;
    threadgroup float s[144], a[5];
    float y[16] = {};
    const float scale = ink_ordered_row(p, bank, residual, stats + p.n * row, table, row, t, s, a, y);
    if (t < 144) for (uint k = 0; k < 16; ++k) {
        const uint i = offset + 16 * k;
        dest[row * 2304 + i] = bfloat((y[k] * scale) * float(gamma[i]));
    }
}

// Keep the raw state for the gate; the caller populated the message half.
kernel void inkling_state_gate_pair(
        constant InkOrdered &p [[buffer(0)]], device const float *bank [[buffer(1)]],
        device const float *residual [[buffer(2)]], device float *raw [[buffer(3)]],
        device const float2 *stats [[buffer(4)]], device const uint *table [[buffer(5)]],
        device float *pair [[buffer(6)]], uint t [[thread_index_in_threadgroup]]) {
    if (p.n < 2 || p.n > 5 || p.rows != 1) return;
    threadgroup float s[144], a[5];
    float y[16] = {};
    const float scale = ink_ordered_row(p, bank, residual, stats, table, 0, t, s, a, y);
    const uint offset = (t / 16) * 256 + t % 16;
    if (t < 144) for (uint k = 0; k < 16; ++k) {
        const uint i = offset + 16 * k;
        raw[i] = y[k];
        pair[i] = y[k] * scale;
    }
}

// Separate views keep successive depth writers on the device without
// gathering them into a temporary bank.
inline device const float *ink_chain_plane(uint i, device const float *a,
        device const float *b, device const float *c, device const float *d, device const float *e) {
    return i == 0 ? a : i == 1 ? b : i == 2 ? c : i == 3 ? d : e;
}

kernel void inkling_state_chain_scores(
        constant InkOrdered &p [[buffer(0)]], device const float *a [[buffer(1)]],
        device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
        device const float *d [[buffer(4)]], device const float *e [[buffer(5)]],
        device const float *query [[buffer(6)]], device float2 *stats [[buffer(7)]],
        uint3 g [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
        uint t [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (g.x >= p.n || g.y >= p.rows || p.n > 5 || p.rows > 4) return;
    device const float *v = ink_chain_plane(g.x, a, b, c, d, e) + 2304 * g.z;
    device const float *q = query + 2304 * g.y;
    device float2 *dest = stats + (g.y * grid.z + g.z) * p.n + g.x;
    threadgroup float s[144];
    const float scale = ink_row_scale(v, s, t);
    if (p.rows == 1) {
        ink_ordered_dot(v, q, scale, s, t, dest);
    } else if (t < 32) {
        // Multi-query scores are a left-to-right FMA chain, not a GEMV tree.
        float sum = 0;
        for (uint i = 0; i < 2304; i += 32) {
            const float x = v[i + lane] * scale, w = q[i + lane];
            for (ushort j = 0; j < 32; ++j)
                sum = fma(simd_shuffle(w, j), simd_shuffle(x, j), sum);
        }
        if (t == 0) *dest = float2(scale, sum);
    }
}

kernel void inkling_state_chain_mix(
        constant InkOrdered &p [[buffer(0)]], device const float *a [[buffer(1)]],
        device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
        device const float *d [[buffer(4)]], device const float *e [[buffer(5)]],
        device const float2 *stats [[buffer(6)]], device const uint *table [[buffer(7)]],
        device float *dest [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        uint t [[thread_index_in_threadgroup]]) {
    const uint row = g.x * grid.y + g.y;
    if (g.x >= p.rows || p.n < 2 || p.n > 5 || p.rows > 4) return;
    threadgroup float coeff[5];
    device const float2 *st = stats + p.n * row;
    ink_ordered_weights(p.n, st, table, coeff, t);
    if (t < 144) {
        const uint offset = (t / 16) * 256 + t % 16;
        float y[16] = {};
        for (uint j = 0; j < p.n; ++j) {
            device const float *v = ink_chain_plane(j, a, b, c, d, e) + g.y * 2304 + offset;
            const float scale = st[j].x;
            for (uint k = 0; k < 16; ++k) y[k] = fma(coeff[j], v[16*k] * scale, y[k]);
        }
        for (uint k = 0; k < 16; ++k) dest[row * 2304 + offset + 16*k] = y[k];
    }
}

// One query, one row. Five SIMD groups per source preserve both the
// ordered RMS partials and the 64-lane dot before mixing across sources.
kernel void inkling_state_chain_fold(
        constant InkOrdered &p [[buffer(0)]], device const float *a [[buffer(1)]],
        device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
        device const float *d [[buffer(4)]], device const float *e [[buffer(5)]],
        device const float *query [[buffer(6)]], device float2 *stats [[buffer(7)]],
        device const uint *table [[buffer(8)]], device float *dest [[buffer(9)]],
        uint t [[thread_index_in_threadgroup]], uint size [[threads_per_threadgroup]]) {
    if (p.n < 2 || p.n > 5 || p.rows != 1 || size != 160 * p.n) return;
    const uint j = t / 160, local_id = t % 160;
    threadgroup float scratch[5 * 144], coeff[5];
    threadgroup float2 moments[5];
    threadgroup float *s = scratch + j * 144;
    device const float *v = ink_chain_plane(j, a, b, c, d, e);
    const float scale = ink_row_scale(v, s, local_id);
    ink_ordered_dot(v, query, scale, s, local_id, moments + j);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < p.n) stats[t] = moments[t];
    ink_ordered_weights(p.n, moments, table, coeff, t);
    for (uint i = t; i < 2304; i += size) {
        float y = 0;
        for (uint k = 0; k < p.n; ++k) {
            const float x = ink_chain_plane(k, a, b, c, d, e)[i];
            y = fma(coeff[k], x * moments[k].x, y);
        }
        dest[i] = y;
    }
}

// Keep the 144 ordered square partials, but spread the final products
// over the whole group. The paired gate normalization uses the same grid.
kernel void inkling_state_chain_norm(
        constant uint &rows [[buffer(0)]], device const float *x [[buffer(1)]],
        device const ushort *gamma [[buffer(2)]], device ushort *dest [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    x += row * 2304;
    dest += row * 2304;
    threadgroup float s[144];
    const float scale = ink_row_scale(x, s, t);
    for (uint i = t; i < 2304; i += size) {
        dest[i] = ink_gate_round(x[i], scale, gamma[i]);
    }
}

// Exact host tanh for finite F32 probes. Keep nonfinite gate projections
// nonfinite so a bad intermediate cannot become a saturated finite output.
inline float ink_gate_tanh(float x, device const uint *table) {
    constexpr uint first = 114u << 23, last = 131u << 23;
    const uint bits = as_type<uint>(x);
    const uint mag = bits & 0x7fffffffu, sign = bits & 0x80000000u;
    if (mag < first || mag >= 0x7f800000u) return x;
    if (mag >= last) return as_type<float>(sign | 0x3f800000u);
    const uint j = mag - first, slot = (j >> 5) * 3u;
    const uint mask = (1u << (j & 31u)) - 1u;
    const uint delta = popcount(table[slot+1] & mask) + 2u * popcount(table[slot+2] & mask);
    return as_type<float>(sign | (table[slot] + delta));
}

inline uint ink_mag(float x) { return as_type<uint>(x) & 0x7fffffffu; }

// Metal may flush subnormal operands and results even in precise mode.
// Only the exceptional exponent range needs an exact significand product.
inline float ink_gate_mul(float x, float y) {
    const uint a = ink_mag(x), b = ink_mag(y), ea = a >> 23, eb = b >> 23;
    if ((ea && eb && ea + eb >= 128) || ea == 255 || eb == 255) return x * y;
    const uint sign = (as_type<uint>(x) ^ as_type<uint>(y)) & 0x80000000u;
    if (!a || !b) return as_type<float>(sign);
    const int power = int(max(ea, 1u) + max(eb, 1u)) - 300;
    const ulong product = ulong((a & 0x7fffffu) | (ea ? 0x800000u : 0u)) *
                                 ((b & 0x7fffffu) | (eb ? 0x800000u : 0u));
    const uint high = uint(product >> 32);
    const int lead = high ? 63 - int(clz(high)) : 31 - int(clz(uint(product)));
    const int shift = max(lead - 23, -149 - power);
    if (shift > 48) return as_type<float>(sign);
    uint m = uint(product >> shift);
    if (shift > 0) {
        const ulong mid = 1ul << (shift - 1);
        const ulong tail = product & ((mid << 1) - 1ul);
        m += uint(tail > mid || (tail == mid && (m & 1u)));
    }
    const uint exponent = uint(max(0, power + lead + 126));
    return as_type<float>(sign | ((exponent << 23) + m));
}

// When cancellation could produce a subnormal, or a subnormal addend
// could affect rounding, sum in units 2^32 larger. A subnormal result is
// already an integral number of binary32 minimum steps.
inline float ink_gate_lift(float v) {
    const uint bits = as_type<uint>(v);
    if (ink_mag(v) >= 0x800000u) return as_type<float>(bits + (32u << 23));
    const float scaled = float(ink_mag(v)) * 0x1p-117f;
    return as_type<float>(as_type<uint>(scaled) | (bits & 0x80000000u));
}

inline float ink_gate_add(float a, float b) {
    const uint magnitude = max(ink_mag(a), ink_mag(b));
    if (magnitude >= (27u << 23) || magnitude == 0) return a + b;
    const float lifted = ink_gate_lift(a) + ink_gate_lift(b);
    const uint bits = as_type<uint>(lifted), e = ink_mag(lifted) >> 23;
    if (e > 32) return as_type<float>(bits - (32u << 23));
    if (!e) return lifted;
    return as_type<float>((bits & 0x80000000u) | (((bits & 0x7fffffu) | 0x800000u) >> (33u - e)));
}

// A single SIMD owns one column. Lane i accumulates terms 2i and 2i+1
// of the ordered reduction. Specialize K so the loads can overlap the FMAs.
inline float2 ink_row_input(float2 x) { return x; }
inline float2 ink_row_input(ushort2 x) { return as_type<float2>(uint2(x) << 16); }

template<uint K, uint Rows = 1, bool Replay = true, typename Input>
inline void ink_project_row(device const Input *x, device const ushort2 *weights,
                            device float *out, uint n, uint tid, uint lane) {
    const uint col = tid / 32;
    if (col >= n) return;
    device const ushort2 *w = weights + col * (K / 2);
    float2 sum[Rows] = {};
    uint2 low = ~uint2(0u);
#pragma unroll
    for (uint j = 0; j < K / 64; ++j) {
        const uint i = lane + 32 * j;
        const float2 b = ink_row_input(w[i]);
        if (Replay) low = min(low, (as_type<uint2>(b) - 1u) & 0x7fffffffu);
        for (uint r = 0; r < Rows; ++r) {
            const float2 a = ink_row_input(x[r * (K / 2) + i]);
            if (Replay) low = min(low, (as_type<uint2>(a) - 1u) & 0x7fffffffu);
            sum[r] = fma(a, b, sum[r]);
        }
    }
    for (uint r = 0; r < Rows; ++r) {
        if (Replay && any(low < 0x7fffffu)) {
            sum[r] = 0;
            for (uint i = lane; i < K / 2; i += 32) {
                const float2 a = ink_row_input(x[r * (K / 2) + i]);
                sum[r] = ink_project_mac(a, ink_row_input(w[i]), sum[r]);
            }
        }
        const float result = ink_project_fold(sum[r]);
        if (!lane) out[r * n + col] = result;
    }
}

kernel void inkling_state_gate_down(
        constant uint &rows [[buffer(0)]], device const float2 *x [[buffer(1)]],
        device const ushort2 *w [[buffer(2)]], device float *out [[buffer(3)]],
        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (rows == 1) ink_project_row<4608>(x, w, out, 64, tid, lane);
}

kernel void inkling_state_row_input(
        constant InkProjection &p [[buffer(0)]], device const ushort2 *x [[buffer(1)]],
        device const ushort2 *w [[buffer(2)]], device float *out [[buffer(3)]],
        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ink_project_row<2304>(x, w, out, p.n, tid, lane);
}

kernel void inkling_state_row_output(
        constant InkProjection &p [[buffer(0)]], device const float2 *x [[buffer(1)]],
        device const ushort2 *w [[buffer(2)]], device float *out [[buffer(3)]],
        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ink_project_row<3072>(x, w, out, p.n, tid, lane);
}

// The vocabulary head previously used the generic F32 vector dot. Keep
// its native FMA handling of subnormals, not attention's lifted replay.
kernel void inkling_state_head(
        constant InkProjection &p [[buffer(0)]], device const float2 *x [[buffer(1)]],
        device const ushort2 *w [[buffer(2)]], device float *out [[buffer(3)]],
        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    switch (p.rows) {
        case 1: ink_project_row<2304, 1, false>(x, w, out, p.n, tid, lane); break;
        case 2: ink_project_row<2304, 2, false>(x, w, out, p.n, tid, lane); break;
        case 3: ink_project_row<2304, 3, false>(x, w, out, p.n, tid, lane); break;
        case 4: ink_project_row<2304, 4, false>(x, w, out, p.n, tid, lane); break;
    }
}

struct InkHead { uint rows, n, packed; };

// Both BF16 signs are in place. Adding the bias to these normal values
// cannot carry into the other half, even at the high endpoint.
inline uint ink_head_bits(uint word) {
    return (word & 0x87ff87ffu) + 0x36003600u;
}

inline float2 ink_head_pair(uint word) {
    const uint v = ink_head_bits(word);
    return as_type<float2>(uint2(v << 16, v & 0xffff0000u));
}

// Bits 11..14 of the three stripes contain the fourth pair.
inline uint ink_fourth_pair(uint a, uint b, uint c) {
    return ((a >> 11) & 0x000f000fu) | ((b >> 7) & 0x00f000f0u)
         | ((c >> 3) & 0x07000700u) | ((c << 1) & 0x80008000u);
}

template<uint Rows>
inline void ink_head_rows(constant InkHead &p, device const float2 *x,
                          device const uint *bank, device float *y,
                          device const uint *ids, uint tid, uint lane) {
    const uint row = tid / 32;
    if (row >= p.n) return;
    float2 sum[Rows] = {};
    if (row < p.packed) {
        device const uint *w = bank + 864 * row + lane;
#pragma unroll
        for (uint j = 0; j < 9; ++j) {
            const uint a = w[j * 96], b = w[j * 96 + 32], c = w[j * 96 + 64];
            const uint d = ink_fourth_pair(a, b, c);
            for (uint r = 0; r < Rows; ++r) {
                const uint i = lane + 128 * j + r * 1152;
                sum[r] = fma(x[i], ink_head_pair(a), sum[r]);
                sum[r] = fma(x[i + 32], ink_head_pair(b), sum[r]);
                sum[r] = fma(x[i + 64], ink_head_pair(c), sum[r]);
                sum[r] = fma(x[i + 96], ink_head_pair(d), sum[r]);
            }
        }
    } else {
        device const uint *w = bank + 864 * p.packed + 1152 * (row - p.packed) + lane;
#pragma unroll
        for (uint j = 0; j < 36; ++j) {
            const uint v = w[32 * j];
            const float2 pair = as_type<float2>(uint2(v << 16, v & 0xffff0000u));
            for (uint r = 0; r < Rows; ++r)
                sum[r] = fma(x[lane + 32 * j + r * 1152], pair, sum[r]);
        }
    }
    for (uint r = 0; r < Rows; ++r) {
        const float value = ink_project_fold(sum[r]);
        if (!lane) y[ids[row] + r * p.n] = value;
    }
}

kernel void inkling_state_packed_head(
        constant InkHead &p [[buffer(0)]], device const float2 *x [[buffer(1)]],
        device const uint *bank [[buffer(2)]], device float *y [[buffer(3)]],
        device const uint *ids [[buffer(4)]], uint tid [[thread_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    switch (p.rows) {
        case 1: ink_head_rows<1>(p, x, bank, y, ids, tid, lane); break;
        case 2: ink_head_rows<2>(p, x, bank, y, ids, tid, lane); break;
        case 3: ink_head_rows<3>(p, x, bank, y, ids, tid, lane); break;
        case 4: ink_head_rows<4>(p, x, bank, y, ids, tid, lane); break;
    }
}

// One SIMD per column for decode and for full-precision host inputs.
// Packed weights are always normal. Replay only lanes with tiny inputs.
template<uint Width, bool Replay, typename Input>
inline float2 ink_input_dot(device const Input *x, device const uint *w,
                            uint lane, thread uint2 &low) {
    float2 sum = 0;
#pragma unroll
    for (uint j = 0; j < Width / 256; ++j) {
        const uint a = w[j * 96], b = w[j * 96 + 32], c = w[j * 96 + 64];
        const uint words[4] = {a, b, c, ink_fourth_pair(a, b, c)};
#pragma unroll
        for (uint t = 0; t < 4; ++t) {
            const float2 v = ink_row_input(x[lane + j * 128 + t * 32]);
            const float2 u = ink_head_pair(words[t]);
            if (Replay) sum = ink_project_mac(v, u, sum);
            else {
                low = min(low, (as_type<uint2>(v) - 1u) & 0x7fffffffu);
                sum = fma(v, u, sum);
            }
        }
    }
    return sum;
}

template<uint Width, typename Input>
inline void ink_input_row(constant InkHead &p, device const Input *x,
                          device const uint *bank, device float *out,
                          device const uint *ids, uint2 pos, uint lane) {
    const uint col = pos.x / 32;
    x += pos.y * (Width / 2);
    out += pos.y * p.n + ids[col];
    if (col >= p.packed) {
        device const uint *w = bank + (Width * 3 / 8) * p.packed + (Width / 2) * (col - p.packed);
        ink_project_row<Width>(x, (device const ushort2 *)w, out, 1, lane, lane);
        return;
    }
    uint2 low = ~uint2(0u);
    device const uint *w = bank + (Width * 3 / 8) * col + lane;
    float2 sum = ink_input_dot<Width, false>(x, w, lane, low);
    if (any(low < 0x7fffffu)) sum = ink_input_dot<Width, true>(x, w, lane, low);
    const float value = ink_project_fold(sum);
    if (!lane) *out = value;
}

#define INK_INPUT(NAME, TYPE, WIDTH) \
kernel void NAME(constant InkHead &p [[buffer(0)]], device const TYPE *x [[buffer(1)]], \
                 device const uint *bank [[buffer(2)]], device float *out [[buffer(3)]], \
                 device const uint *ids [[buffer(4)]], uint2 pos [[thread_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    ink_input_row<WIDTH>(p, x, bank, out, ids, pos, lane); \
}
INK_INPUT(inkling_state_packed_input_bf, ushort2, 2304)
INK_INPUT(inkling_state_packed_input, float2, 2304)
INK_INPUT(inkling_state_packed_output, float2, 3072)

// Random access is needed only for the subnormal replay below.
template<uint Width>
inline float2 ink_input_pair(device const uint *bank, uint packed, uint col, uint i) {
    if (col >= packed) {
        const uint v = bank[packed * (Width * 3 / 8) + (col - packed) * (Width / 2) + i];
        return as_type<float2>(uint2(v << 16, v & 0xffff0000u));
    }
    device const uint *w = bank + (Width * 3 / 8) * col + (i / 128) * 96 + i % 32;
    const uint g = (i / 32) % 4;
    return ink_head_pair(g == 3 ? ink_fourth_pair(w[0], w[32], w[64]) : w[g * 32]);
}

inline float2 ink_tile_input(ushort2 x) { return float2(as_type<bfloat2>(x)); }
inline float2 ink_tile_input(float2 x) { return x; }

// Share four rows across C columns. Clamp the final read, not the store;
// every lane must participate in the ordered shuffle reduction.
template<uint Width, uint C, typename Input>
inline void ink_packed_tile(constant InkHead &p, device const Input *x,
                            device const uint *bank, device float *y,
                            device const uint *ids, uint2 pos, uint lane) {
    constexpr uint R = 4;
    const uint col = pos.x / 32 * C, first = pos.y * R;
    float2 acc[R * C] = {};
    float2 mag = 1.0f;
    if (col < p.packed) {
        for (uint g = 0; g < Width / 256; ++g) {
            uint words[3 * C];
            for (uint c = 0; c < C; ++c) for (uint z = 0; z < 3; ++z)
                words[3*c+z] = bank[(col + c) * (Width * 3 / 8) + g * 96 + z * 32 + lane];
#pragma unroll
            for (uint z = 0; z < 4; ++z) {
                float2 a[R];
                for (uint j = 0; j < R; ++j) {
                    const uint i = min(first + j, p.rows - 1) * (Width / 2) + g * 128 + z * 32 + lane;
                    a[j] = ink_tile_input(x[i]);
                    mag = min(mag, abs(a[j]));
                }
                for (uint c = 0; c < C; ++c) {
                    const uint v = z == 3 ? ink_fourth_pair(words[3*c], words[3*c+1], words[3*c+2])
                                          : words[3*c+z];
                    const float2 w = float2(as_type<bfloat2>(ink_head_bits(v)));
                    for (uint j = 0; j < R; ++j) acc[j*C+c] = fma(a[j], w, acc[j*C+c]);
                }
            }
        }
    } else {
        device const uint *base = bank + p.packed * (Width * 3 / 8) + (col - p.packed) * (Width / 2);
        device const ushort2 *w = (device const ushort2 *)base;
        for (uint i = lane; i < (Width / 2); i += 32) {
            float2 weight[C];
            for (uint c = 0; c < C; ++c) {
                weight[c] = float2(as_type<bfloat2>(w[c * (Width / 2) + i]));
                mag = min(mag, abs(weight[c]));
            }
            for (uint j = 0; j < R; ++j) {
                const float2 a = ink_tile_input(x[min(first + j, p.rows - 1) * (Width / 2) + i]);
                mag = min(mag, abs(a));
                for (uint c = 0; c < C; ++c) acc[j*C+c] = fma(a, weight[c], acc[j*C+c]);
            }
        }
    }
    // As in ink_project, distinguish real zeros from FTZ by raw bits.
    if (any(mag < 0x1p-126f)) {
        uint2 low = ~uint2(0u);
        for (uint i = lane; i < (Width / 2); i += 32) {
            if (col >= p.packed) for (uint c = 0; c < C; ++c) {
                const float2 w = ink_input_pair<Width>(bank, p.packed, col + c, i);
                low = min(low, (as_type<uint2>(w) - 1u) & 0x7fffffffu);
            }
            for (uint j = 0; j < R; ++j) {
                const float2 a = ink_proj_input(x[min(first + j, p.rows - 1) * (Width / 2) + i]);
                low = min(low, (as_type<uint2>(a) - 1u) & 0x7fffffffu);
            }
        }
        if (any(low < 0x7fffffu)) for (uint j = 0; j < R; ++j) for (uint c = 0; c < C; ++c) {
            float2 sum = 0;
            for (uint i = lane; i < (Width / 2); i += 32) {
                const float2 a = ink_proj_input(x[min(first + j, p.rows - 1) * (Width / 2) + i]);
                sum = ink_project_mac(a, ink_input_pair<Width>(bank, p.packed, col + c, i), sum);
            }
            acc[j*C+c] = sum;
        }
    }
    for (uint j = 0; j < R; ++j) for (uint c = 0; c < C; ++c) {
        const float v = ink_project_fold(acc[j*C+c]);
        if (!lane && first + j < p.rows) y[(first + j) * p.n + ids[col+c]] = v;
    }
}

#define INK_PACKED_TILE(NAME, TYPE, WIDTH, C) \
kernel void NAME(constant InkHead &p [[buffer(0)]], device const TYPE *x [[buffer(1)]], \
                 device const uint *bank [[buffer(2)]], device float *y [[buffer(3)]], \
                 device const uint *ids [[buffer(4)]], uint2 pos [[thread_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    ink_packed_tile<WIDTH, C>(p, x, bank, y, ids, pos, lane); \
}
INK_PACKED_TILE(inkling_state_packed_tile, ushort2, 2304, 4)
INK_PACKED_TILE(inkling_state_packed_output_short, float2, 3072, 1)
INK_PACKED_TILE(inkling_state_packed_output_tile, float2, 3072, 4)

kernel void inkling_state_gate_norm(
        constant uint &rows [[buffer(0)]], device const float *x [[buffer(1)]],
        device const float *msg [[buffer(2)]], device float *pair [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    if (g / 2 >= rows) return;
    threadgroup float s[144];
    device const float *src = ((g & 1) ? msg : x) + (g / 2) * 2304;
    const float scale = ink_row_scale(src, s, t);
    for (uint i = t; i < 2304; i += size)
        pair[g * 2304 + i] = ink_gate_mul(src[i], scale);
}

inline float ink_gate_blend(float x, float msg, float forget, float gain, device const uint *table) {
    const float a = ink_gate_tanh(forget, table), b = ink_gate_tanh(gain, table);
    return ink_gate_add(ink_gate_mul(1.0f - a, x), ink_gate_mul(b, msg));
}

inline ushort ink_gate_round(float y, float scale, ushort gamma) {
    const float g = as_type<float>(uint(gamma) << 16);
    const uint u = as_type<uint>(ink_gate_mul(ink_gate_mul(y, scale), g));
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Spread both tanh gathers across the whole group. The RMS tree still
// uses exactly 144 ordered partials, independent of the launch width.
kernel void inkling_state_gate_finish(
        constant uint &rows [[buffer(0)]], device const float *x [[buffer(1)]],
        device const float *msg [[buffer(2)]], device const float *forget [[buffer(3)]],
        device const float *gain [[buffer(4)]], device const uint *table [[buffer(5)]],
        device const ushort *gamma [[buffer(6)]], device ushort *dest [[buffer(7)]],
        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
        uint size [[threads_per_threadgroup]]) {
    if (row >= rows) return;
    x += row * 2304;
    msg += row * 2304;
    forget += row * 2304;
    gain += row * 2304;
    dest += row * 2304;
    threadgroup float s[144], y[2304];
    for (uint i = t; i < 2304; i += size)
        y[i] = ink_gate_blend(x[i], msg[i], forget[i], gain[i], table);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint offset = (t / 16) * 256 + t % 16;
    float squares = 0;
    if (t < 144) for (uint k = 0; k < 16; ++k) {
        const float z = y[offset + 16*k];
        squares += z * z;
    }
    const float scale = ink_ordered_scale(squares, s, t);
    for (uint i = t; i < 2304; i += size) dest[i] = ink_gate_round(y[i], scale, gamma[i]);
}

// The pair, rank-64 bottleneck and raw gates can be nonfinite even when
// a downstream consumer masks the error. Test bits, including signed NaNs.
kernel void inkling_state_gate_check(
        constant uint &rows [[buffer(0)]], device const uint *pair [[buffer(1)]],
        device const uint *mid [[buffer(2)]], device const uint *forget [[buffer(3)]],
        device const uint *gain [[buffer(4)]], device const ushort *result [[buffer(5)]],
        device atomic_uint *status [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint n = rows * 2304;
    if (i >= n) return;
    uint peak = max(pair[i] & 0x7fffffffu, pair[i+n] & 0x7fffffffu);
    peak = max(peak, max(forget[i] & 0x7fffffffu, gain[i] & 0x7fffffffu));
    if (i < rows * 64) peak = max(peak, mid[i] & 0x7fffffffu);
    if (peak >= 0x7f800000u || (result[i] & 0x7fffu) >= 0x7f80u)
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}

// One thread per token/channel. Only active query planes participate;
// inactive planes may contain stale NaNs from a different prompt visit.
kernel void inkling_state_prompt_check(
        constant uint2 &shape [[buffer(0)]], device const uint *residual [[buffer(1)]],
        device const uint *ffn [[buffer(2)]], device const uint *depth [[buffer(3)]],
        device const uint *messages [[buffer(4)]], device atomic_uint *status [[buffer(5)]],
        uint i [[thread_position_in_grid]]) {
    const uint n = shape.x;
    if (i >= n) return;
    uint peak = max(residual[i] & 0x7fffffffu, ffn[i] & 0x7fffffffu);
    for (uint j = 0; j < (shape.y & 3u); ++j)
        peak = max(peak, depth[i + n * j] & 0x7fffffffu);
    if (shape.y & 4u) {
        for (uint j = 0; j < 4; ++j)
            peak = max(peak, messages[i + n * j] & 0x7fffffffu);
    }
    if (peak >= 0x7f800000u) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
}

// Raw projections must be finite after BF16 rounding. The attention
// product stays F32; check the four normalized BF16 readers as stored.
kernel void inkling_state_attention_check(
        constant uint2 &shape [[buffer(0)]], device const uint *q [[buffer(1)]],
        device const uint *gate [[buffer(2)]], device const uint *rel [[buffer(3)]],
        device const uint *sink [[buffer(4)]], device const uint *k [[buffer(5)]],
        device const uint *v [[buffer(6)]], device const uint *dk [[buffer(7)]],
        device const uint *dv [[buffer(8)]], device const uint *output [[buffer(9)]],
        device const uint *gated [[buffer(10)]], device const ushort *query [[buffer(11)]],
        device const ushort *key [[buffer(12)]], device const ushort *value [[buffer(13)]],
        device const ushort *relative [[buffer(14)]], device atomic_uint *status [[buffer(15)]],
        uint i [[thread_position_in_grid]]) {
    const uint rows = shape.x;
    if (i >= rows * 3072) return;
    uint peak = max(q[i] & 0x7fffffffu, gate[i] & 0x7fffffffu);
    uint narrow = query[i] & 0x7fffu;
    if (i < rows * 2304) peak = max(peak, output[i] & 0x7fffffffu);
    if (i < rows * 1024) {
        peak = max(peak, max(k[i] & 0x7fffffffu, v[i] & 0x7fffffffu));
        narrow = max(narrow, max(key[i] & 0x7fffu, value[i] & 0x7fffu));
    }
    if (i < rows * 384) {
        peak = max(peak, rel[i] & 0x7fffffffu);
        narrow = max(narrow, relative[i] & 0x7fffu);
    }
    if (i < rows * 24) peak = max(peak, sink[i] & 0x7fffffffu);
    if (shape.y && i < rows * 32) peak = max(peak, max(dk[i] & 0x7fffffffu, dv[i] & 0x7fffffffu));
    if (peak >= 0x7f7f8000u || narrow >= 0x7f80u || (gated[i] & 0x7fffffffu) >= 0x7f800000u)
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}
