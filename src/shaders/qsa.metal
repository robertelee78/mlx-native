#include <metal_stdlib>
using namespace metal;

// The first 32 words of the immutable table store inverse frequencies. Its
// optional final section maps padded token ranks to physical KV columns.
struct QsaRow {
    uint first, map, pool, count, raw, blocks, slots, kv_rows;
    uint absolute;
    uint thw[3];
};

inline device const QsaRow &qsa_row(device const uint *table, uint row) {
    return reinterpret_cast<device const QsaRow *>(table + 32)[row];
}

kernel void qsa_project(device const bfloat *x [[buffer(0)]],
                        device const bfloat *weight [[buffer(1)]],
                        device bfloat *qk [[buffer(2)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint channel = group.x * 8 + sg;
    const uint row = group.y;
    float a = 0, b = 0, c = 0, d = 0;
    for (uint i = lane; i < 2048; i += 128) {
        const uint u = row * 2048 + i, w = channel * 2048 + i;
        a += float(x[u]) * float(weight[w]);
        b += float(x[u+32]) * float(weight[w+32]);
        c += float(x[u+64]) * float(weight[w+64]);
        d += float(x[u+96]) * float(weight[w+96]);
    }
    const float dot = simd_sum((a + b) + (c + d));
    if (lane == 0) qk[row * 640 + channel] = bfloat(dot);
}

// One SIMD per 128-wide head. Rotate-half pairs coordinates j and j+32.
// Narrow after RMSNorm, after each rotary product, and after add/subtract.
inline void qsa_normalize(float4 x, device const bfloat *weight,
                          bfloat cs, bfloat sn, device bfloat *out, ushort lane) {
    const float inv = rsqrt(simd_sum(dot(x, x)) * (1.0f / 128.0f) + 1e-6f);
    const float4 w = float4(float(weight[lane]), float(weight[lane+32]),
                            float(weight[lane+64]), float(weight[lane+96]));
    const bfloat4 n = bfloat4((x * inv) * (1.0f + w));
    const bfloat ac = bfloat(float(n.x) * float(cs)), bs = bfloat(float(n.y) * float(sn));
    const bfloat bc = bfloat(float(n.y) * float(cs)), asn = bfloat(float(n.x) * float(sn));
    out[lane] = bfloat(float(ac) - float(bs));
    out[lane+32] = bfloat(float(bc) + float(asn));
    out[lane+64] = n.z;
    out[lane+96] = n.w;
}

kernel void qsa_prepare(device const uint *table [[buffer(0)]],
                        device const bfloat *qk [[buffer(1)]],
                        device const bfloat *weight [[buffer(2)]],
                        device bfloat *q [[buffer(3)]],
                        device bfloat *raw [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y;
    device const QsaRow &r = qsa_row(table, row);
    device bfloat *dst = q + (row * 4 + sg) * 128;
    if (!r.count) {
        for (uint i = lane; i < 128; i += 32) dst[i] = bfloat(0.0f);
        return;
    }
    // Interleaved sections 11/11/10: time, height, width, time, ...
    const float angle = float(r.thw[lane % 3]) * as_type<float>(table[lane]);
    const bfloat cs = bfloat(precise::cos(angle)), sn = bfloat(precise::sin(angle));
    device const bfloat *src = qk + row * 640;
    device const bfloat *x = src + sg * 128 + lane;
    qsa_normalize(float4(float(x[0]), float(x[32]), float(x[64]), float(x[96])), weight, cs, sn, dst, lane);
    device bfloat *record = raw + r.raw * 256;
    const uint i = sg * 32 + lane;
    record[i] = src[512 + i];
    record[128 + i] = sg < 2 ? cs : sn;
}

kernel void qsa_pool(device const uint *table [[buffer(0)]],
                     device const bfloat *raw [[buffer(1)]],
                     device const bfloat *weight [[buffer(2)]],
                     device bfloat *pools [[buffer(3)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    device const QsaRow &r = qsa_row(table, group.y);
    if (!r.count || (r.count & 3) != 0 || r.raw < 3) return;
    device const bfloat *first = raw + (r.raw - 3) * 256 + lane;
    float4 mean;
    for (uint j = 0; j < 4; ++j) {
        device const bfloat *p = first + j * 32;
        const float sum = float(p[0]) + float(p[256]) + float(p[512]) + float(p[768]);
        mean[j] = float(bfloat(sum * 0.25f));
    }
    qsa_normalize(mean, weight, first[128], first[192],
                  pools + ulong(r.pool + r.count / 4 - 1) * 128, lane);
}

kernel void qsa_scores(device const uint *table [[buffer(0)]],
                       device const bfloat *q [[buffer(1)]],
                       device const bfloat *pool [[buffer(2)]],
                       device float *scores [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    device const QsaRow &r = qsa_row(table, group.y);
    const uint block = 8 * group.x + sg;
    if (block >= r.blocks) return;
    const ulong dest = ulong(group.y) * r.blocks + block;
    if (block >= r.count / 4) {
        if (lane == 0) scores[dest] = -INFINITY;
        return;
    }
    device const bfloat *p = pool + ulong(r.pool + block) * 128 + lane;
    const float4 key = float4(float(p[0]), float(p[32]), float(p[64]), float(p[96]));
    float score = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        device const bfloat *x = q + (group.y * 4 + h) * 128 + lane;
        const float s = simd_sum(dot(key, float4(float(x[0]), float(x[32]), float(x[64]), float(x[96]))));
        score += s < 0.0f ? 0.0f : s;
    }
    if (lane == 0) scores[dest] = score / sqrt(128.0f);
}

inline uint qsa_key(float score) {
    return score == 0.0f ? 0u : as_type<uint>(score);
}

inline int qsa_column(device const uint *table, device const QsaRow &r, uint rank) {
    if (rank >= r.count) return -1;
    const uint column = r.map ? table[r.map + rank] : r.first + rank;
    return column < r.kv_rows ? int(column) : -2;
}

// Radix-select the cutoff in four passes over nonnegative F32 scores. Gather
// strict winners and the earliest tied ranks, then bitonic-sort just 512 keys.
// No context-sized sort or materialized dense attention mask.
kernel void qsa_select(device const uint *table [[buffer(0)]],
                       device const float *scores [[buffer(1)]],
                       device int *indices [[buffer(2)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    device const QsaRow &r = qsa_row(table, group.y);
    device const float *s = scores + ulong(group.y) * r.blocks;
    device int *out = indices + group.y * 2051;
    const uint n = r.count / 4;
    threadgroup ulong keys[512];
    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint bad;
    threadgroup uint2 starts[256];
    threadgroup uint cutoff, remaining;
    keys[tid] = keys[tid+256] = 0;
    if (!tid) {
        atomic_store_explicit(&bad, 0u, memory_order_relaxed);
        cutoff = 0;
        remaining = 512;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n > 512) {
        uint mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n; i += 256) {
                const uint key = qsa_key(s[i]);
                if ((key & mask) == cutoff) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 255], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!tid) {
                uint k = remaining;
                for (int bin = 255; bin >= 0; --bin) {
                    const uint size = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                    if (k <= size) {
                        cutoff |= uint(bin) << shift;
                        remaining = k;
                        break;
                    }
                    k -= size;
                }
            }
            mask |= 255u << shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint first = tid * n / 256, end = (tid+1) * n / 256;
    if (n > 512) {
        uint2 counts(0);
        for (uint i = first; i < end; ++i) {
            const uint key = qsa_key(s[i]);
            counts.x += uint(key > cutoff);
            counts.y += uint(key == cutoff);
        }
        starts[tid] = counts;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tid) {
            uint2 offset(0, 512 - remaining);
            for (uint i = 0; i < 256; ++i) {
                const uint2 count = starts[i];
                starts[i] = offset;
                offset += count;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint2 cursor = n > 512 ? starts[tid] : uint2(0);
    for (uint i = first; i < end; ++i) {
        const float value = s[i];
        if (!isfinite(value) || value < 0.0f) atomic_store_explicit(&bad, 1u, memory_order_relaxed);
        const uint key = qsa_key(value);
        uint slot = i;
        if (n > 512) {
            if (key < cutoff) continue;
            if (key > cutoff) slot = cursor.x++;
            else slot = cursor.y++;
        }
        if (slot < 512) keys[slot] = (ulong(key) << 32) | ulong(~i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint winners = min(n, 512u);
    for (uint width = 2; width / 2 < winners; width *= 2) {
        for (uint stride = width / 2; stride; stride >>= 1) {
            const uint a = (tid / stride) * 2 * stride + tid % stride;
            const uint b = a + stride;
            const ulong x = keys[a], y = keys[b];
            const bool swap = (a & width) == 0 ? x < y : x > y;
            keys[a] = swap ? y : x;
            keys[b] = swap ? x : y;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const bool invalid = atomic_load_explicit(&bad, memory_order_relaxed) != 0;
    for (uint i = tid; i < 512; i += 256) {
        const uint rank = (~uint(keys[i])) * 4;
        for (uint j = 0; j < 4; ++j) {
            out[i*4+j] = invalid ? -2 : (i < winners ? qsa_column(table, r, rank+j) : -1);
        }
    }
    if (tid < 3) out[2048+tid] = invalid ? -2 : qsa_column(table, r, n*4+tid);
}

inline uint qsa_slot(uint i, uint complete) {
    return i < complete ? i : 2048 + (i - complete);
}

kernel void qsa_logits(device const uint *table [[buffer(0)]],
                       device const bfloat *q [[buffer(1)]],
                       device const bfloat *k [[buffer(2)]],
                       device const int *indices [[buffer(3)]],
                       device float *logits [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y / 16, kv_head = (group.y % 16) / 8;
    device const QsaRow &r = qsa_row(table, row);
    const uint i = group.x * 8 + sg, complete = min(r.count / 4, 512u) * 4;
    if (i >= complete + r.count % 4) return;
    const int col = indices[row * 2051 + qsa_slot(i, complete)];
    const ulong dst = ulong(group.y) * r.slots + i;
    if (uint(col) >= r.kv_rows) {
        if (lane == 0) logits[dst] = NAN;
        return;
    }
    device const bfloat *key = k + (ulong(col) * 2 + kv_head) * 256;
    device const bfloat *query = q + ulong(group.y) * 256;
    float dot_product = 0.0f;
    for (uint d = lane; d < 256; d += 32) dot_product += float(key[d]) * float(query[d]);
    const float score = simd_sum(dot_product);
    // The eager BF16 dot product rounds before the power-of-two scale.
    if (lane == 0) logits[dst] = float(bfloat(score)) * (1.0f / 16.0f);
}

kernel void qsa_reduce(device const uint *table [[buffer(0)]],
                       device const bfloat *v [[buffer(1)]],
                       device const int *indices [[buffer(2)]],
                       device float *probabilities [[buffer(3)]],
                       device bfloat *out [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y / 16, kv_head = (group.y % 16) / 8;
    device const QsaRow &r = qsa_row(table, row);
    const uint complete = min(r.count / 4, 512u) * 4;
    const uint length = complete + r.count % 4;
    device float *p = probabilities + ulong(group.y) * r.slots;
    threadgroup float tile[2051];
    threadgroup int columns[2051];
    threadgroup float partial[8];
    float m = -INFINITY;
    for (uint i = tid; i < length; i += 256) {
        m = max(m, p[i]);
        columns[i] = indices[row * 2051 + qsa_slot(i, complete)];
    }
    m = simd_max(m);
    if (!lane) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = simd_max(lane < 8 ? partial[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = tid; i < length; i += 256) {
        tile[i] = precise::exp(p[i] - m);
        sum += tile[i];
    }
    sum = simd_sum(sum);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    for (uint i = tid; i < r.slots; i += 256) {
        const float prob = i < length ? float(bfloat(tile[i] / sum)) : 0.0f;
        p[i] = prob;
        tile[i] = prob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = 0;
    for (uint i = 0; i < length; ++i) {
        const uint col = uint(columns[i]);
        if (col >= r.kv_rows) { value = NAN; break; }
        value += tile[i] * float(v[(ulong(col) * 2 + kv_head) * 256 + tid]);
    }
    out[ulong(group.y) * 256 + tid] = bfloat(value);
}
