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

// Eight 32-wide SIMD groups. Broadcast the ordered second reduction to
// every thread; the exit barrier also protects reuse of the scratch array.
template<bool maximum>
inline float ink_reduce(float x, threadgroup float *temp, uint tid) {
    const uint lane = tid % 32;
    x = maximum ? simd_max(x) : simd_sum(x);
    if (lane == 0) temp[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = lane < 8 ? temp[lane] : (maximum ? -INFINITY : 0.0f);
    const float result = maximum ? simd_max(v) : simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

// A half SIMD owns a column for R tokens. The four consecutive values
// in each lane are independent strided accumulators. Folding across 8,
// 4, 2 and 1 lanes therefore folds K distances 32, 16, 8 and 4, before
// the prescribed left fold. Never let a masked lane skip a shuffle.
template<uint R>
inline void ink_project(constant InkProjection &p, device const float4 *x,
                        device const ushort4 *w, device float *out, uint2 pos, uint lane) {
    const uint col = pos.x / 16, first = pos.y * R, sub = lane & 15;
    const uint stride = p.k / 4;
    const uint channel = min(col, p.n - 1);
    float4 acc[R] = {};
    for (uint i = sub; i < stride; i += 16) {
        const float4 weight = as_type<float4>(uint4(w[channel * stride + i]) << 16);
        for (uint j = 0; j < R; ++j) {
            const uint row = R == 1 ? first : min(first + j, p.rows - 1);
            acc[j] = fma(x[row * stride + i], weight, acc[j]);
        }
    }
    for (uint j = 0; j < R; ++j) {
        float4 t = acc[j];
        t += simd_shuffle_xor(t, 8);
        t += simd_shuffle_xor(t, 4);
        t += simd_shuffle_xor(t, 2);
        t += simd_shuffle_xor(t, 1);
        if (!sub && col < p.n && first + j < p.rows)
            out[(first + j) * p.n + col] = ((t.x + t.y) + t.z) + t.w;
    }
}

#define INK_PROJECT(NAME, R) \
kernel void NAME(constant InkProjection &p [[buffer(0)]], device const float4 *x [[buffer(1)]], \
                 device const ushort4 *w [[buffer(2)]], device float *out [[buffer(3)]], \
                 uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    ink_project<R>(p, x, w, out, pos, lane); \
}
INK_PROJECT(inkling_state_project1, 1)
INK_PROJECT(inkling_state_project4, 4)
INK_PROJECT(inkling_state_project8, 8)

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

kernel void inkling_state_ordered_scores(
        constant InkOrdered &p [[buffer(0)]], device const float *bank [[buffer(1)]],
        device const float *residual [[buffer(2)]], device const float *q [[buffer(3)]],
        device float2 *stats [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *v = ink_plane(p, g.x, g.y, bank, residual);
    const uint t = sg * 32 + lane, offset = (t / 16) * 256 + t % 16;
    threadgroup float s[144];
    float squares = 0;
    if (t < 144) for (uint i = 0; i < 16; ++i) {
        const float x = v[offset + 16 * i];
        squares += x * x;
    }
    const float scale = ink_ordered_scale(squares, s, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The one-query GEMV contracts 64 strided FMA chains, then folds
    // halves down to four lanes. Do not replace the final left fold.
    if (t < 64) {
        float dot = 0;
        for (uint i = t; i < 2304; i += 64) dot = fma(q[i], v[i] * scale, dot);
        s[t] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float z = s[lane] + s[lane+32];
        z += simd_shuffle_xor(z, 16);
        z += simd_shuffle_xor(z, 8);
        z += simd_shuffle_xor(z, 4);
        const float b = simd_shuffle(z, 1), c = simd_shuffle(z, 2), d = simd_shuffle(z, 3);
        if (lane == 0) stats[g.y * p.n + g.x] = float2(scale, ((z + b) + c) + d);
    }
}

kernel void inkling_state_ordered_blend(
        constant InkOrdered &p [[buffer(0)]], device const float *bank [[buffer(1)]],
        device const float *residual [[buffer(2)]], device const bfloat *gamma [[buffer(3)]],
        device const float2 *stats [[buffer(4)]], device const uint *table [[buffer(5)]],
        device bfloat *dest [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const float2 *st = stats + p.n * row;
    threadgroup float s[144], a[5];
    if (sg == 0) {
        const float score = lane < p.n ? st[lane].y : -INFINITY;
        const float peak = simd_max(score);
        const float val = ink_ordered_exp(score * (1.0f / 48.0f) - peak * (1.0f / 48.0f), table);
        float sum = 0;
        for (uint j = 0; j < p.n; ++j) sum += simd_shuffle(val, ushort(j));
        if (lane < p.n) a[lane] = val * (1.0f / sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = sg * 32 + lane, offset = (t / 16) * 256 + t % 16;
    float squares = 0, y[16] = {};
    if (t < 144) {
        for (uint j = 0; j < p.n; ++j) {
            device const float *v = ink_plane(p, j, row, bank, residual) + offset;
            const float scale = st[j].x;
            for (uint k = 0; k < 16; ++k) y[k] = fma(a[j], v[16*k] * scale, y[k]);
        }
        for (uint k = 0; k < 16; ++k) squares += y[k] * y[k];
    }
    const float scale = ink_ordered_scale(squares, s, t);
    if (t < 144) for (uint k = 0; k < 16; ++k) {
        const uint i = offset + 16 * k;
        dest[row * 2304 + i] = bfloat((y[k] * scale) * float(gamma[i]));
    }
}
