// V4.1 sparse attention. The matrix and flash paths share the gather, QK
// reduction, 64-slot online normalization and BF16 probability boundary.
#include <metal_stdlib>
using namespace metal;
#ifndef MLX_DEEPSEEK41_EXP
#include "deepseek41_exp.h"
#endif

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

// The CPU oracle forms the complex phases once per position, not per head.
kernel void deepseek41_attention_rotate_bf16(
        device const float *input [[buffer(0)]],
        device const float *phases [[buffer(1)]],
        device bfloat *output [[buffer(2)]],
        constant uint4 &p [[buffer(3)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint heads = p.x, dim = p.y, tail = p.z;
    const uint col = 2 * tid;
    if (col >= dim) return;
    const ulong index = (ulong(group.y) * heads + group.x) * dim + col;
    const float x = input[index], y = input[index + 1];
    if (col < dim - tail) {
        output[index] = bfloat(x);
        output[index + 1] = bfloat(y);
        return;
    }
    const ulong offset = ulong(group.y) * tail + col - (dim - tail);
    const float c = phases[offset];
    const float s = p.w ? -phases[offset + 1] : phases[offset + 1];
    output[index] = bfloat(fma(x, c, -y * s));
    output[index + 1] = bfloat(fma(x, s, y * c));
}

// BF16 projection already wrote the prefix. One thread owns each tail pair.
kernel void deepseek41_attention_rotate_tail(
        device bfloat *input [[buffer(0)]],
        device const float *phases [[buffer(1)]],
        constant uint4 &p [[buffer(2)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint heads = p.x, dim = p.y, tail = p.z;
    const uint col = 2 * tid;
    const ulong index = (ulong(group.y) * heads + group.x) * dim + (dim - tail) + col;
    const float x = input[index], y = input[index + 1];
    const ulong offset = ulong(group.y) * tail + col;
    const float c = phases[offset];
    const float s = phases[offset + 1];
    input[index] = bfloat(fma(x, c, -y * s));
    input[index + 1] = bfloat(fma(x, s, y * c));
}

struct DeepSeek41AttentionParams {
    uint start_pos, window_offset, compressed_offset, ratio;
    uint draft_visible, rows;
};

enum : uint { DS41_PAD, DS41_RING_OR_COMPRESSED, DS41_INCOMING, DS41_BAD };
struct DS41Slot {
    uint source, row;
};

inline float ds41_widen(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Explicit nearest-even conversion at both the PV and output boundaries.
inline ushort ds41_round(float value) {
    const uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline DS41Slot ds41_slot(constant DeepSeek41AttentionParams &p,
                          device const int *top, uint query, uint slot) {
    if (p.draft_visible) {
        if (slot < p.draft_visible) return {DS41_RING_OR_COMPRESSED, slot};
        if (slot - p.draft_visible < p.rows) return {DS41_INCOMING, slot - p.draft_visible};
        return {DS41_PAD, 0};
    }
    const uint t = p.start_pos + query;
    // Serial position zero uses just its incoming KV. Later steps list all
    // 128 slots oldest first, with leading holes while the ring is filling.
    const uint width = t == 0 ? 1u : 128u;
    if (slot < width) {
        const uint age = width - 1u - slot;
        if (age > t) return {DS41_PAD, 0};
        const uint pos = t - age;
        if (pos >= p.start_pos) return {DS41_INCOMING, pos - p.start_pos};
        return {DS41_RING_OR_COMPRESSED, p.window_offset + pos % 128u};
    }
    if (p.ratio == 0 || slot - width >= 512) return {DS41_PAD, 0};
    const int id = top[ulong(query) * 512 + slot - width];
    if (id == -1) return {DS41_PAD, 0};
    const uint visible = (t + 1u) / p.ratio;
    if (id < 0 || uint(id) >= visible || slot - width >= visible) return {DS41_BAD, 0};
    return {DS41_RING_OR_COMPRESSED, p.compressed_offset + uint(id)};
}

inline device const ushort *ds41_kv(DS41Slot slot, device const ushort *slab,
                                     device const ushort *window) {
    return (slot.source == DS41_INCOMING ? window : slab) + ulong(slot.row) * 512;
}

// The serial reference exposes a variable-width index tensor. Masked holes
// within it participate in the reduction; physical padding beyond it does not.
inline uint ds41_logical_slots(constant DeepSeek41AttentionParams &p, uint query) {
    if (p.draft_visible) return p.draft_visible + p.rows;
    const uint pos = p.start_pos + query;
    const uint picks = p.ratio ? min(512u, (pos + 1u) / p.ratio) : 0u;
    return (pos == 0 ? 1u : 128u) + picks;
}

// A one-column QK tile is a matrix-vector product on the pinned CPU:
// 64 strided chains, halving groups of four, then a serial lane fold.
inline float ds41_single_dot(device const ushort *q, device const ushort *key) {
    float4 parts[16];
    for (uint i = 0; i < 16; ++i) {
        float4 acc = 0.0f;
        for (uint d = 4 * i; d < 512; d += 64) {
            const float4 a = as_type<float4>(uint4(*reinterpret_cast<device const packed_ushort4 *>(q + d)) << 16);
            const float4 b = as_type<float4>(uint4(*reinterpret_cast<device const packed_ushort4 *>(key + d)) << 16);
            acc = fma(a, b, acc);
        }
        parts[i] = acc;
    }
    for (uint stride = 8; stride; stride >>= 1)
        for (uint j = 0; j < stride; ++j) parts[j] += parts[j + stride];
    const float4 v = parts[0];
    return v.x + v.y + v.z + v.w;
}

// Match the ordered K reduction of the diagnostic QK matrix product.
// A malformed slot is NaN, distinct from -inf padding.
inline float ds41_score(DS41Slot slot, device const ushort *q,
                         device const ushort *slab, device const ushort *window,
                         bool singleton) {
    if (slot.source == DS41_PAD) return -INFINITY;
    if (slot.source == DS41_BAD) return NAN;
    device const ushort *key = ds41_kv(slot, slab, window);
    float dot = 0.0f;
    if (singleton) {
        dot = ds41_single_dot(q, key);
    } else {
        for (uint d = 0; d < 512; ++d) {
            dot = fma(ds41_widen(q[d]), ds41_widen(key[d]), dot);
        }
    }
    return isfinite(dot) ? dot * 0.04419417382415922f : NAN; // 512^(-1/2)
}

kernel void deepseek41_attention_score_bf16(
        constant DeepSeek41AttentionParams &p [[buffer(0)]],
        device const ushort *slab             [[buffer(1)]],
        device const ushort *window           [[buffer(2)]],
        device const int *top                 [[buffer(3)]],
        device const ushort *q                [[buffer(4)]],
        device float *scores                  [[buffer(5)]],
        uint3 group                           [[threadgroup_position_in_grid]],
        uint tid                              [[thread_index_in_threadgroup]]) {
    const ulong head = ulong(group.y) * 64 + group.x;
    const uint col = group.z * 64 + tid;
    const DS41Slot slot = ds41_slot(p, top, group.y, col);
    const bool singleton = ds41_logical_slots(p, group.y) == group.z * 64 + 1;
    scores[head * 640 + col] = ds41_score(slot, q + head * 512, slab, window, singleton);
}

// CPU sums the scalar suffix before folding eight SIMD lanes. Complete
// 32-value blocks contribute to four separate chains; extra vectors join
// the first chain before the other three are folded in ascending order.
inline float ds41_tile_sum(float a, float b, uint lane, uint n) {
    const uint end = n & ~7u;
    float partial = a;
    if (end == 64) {
        partial += b;
    } else {
        for (uint i = 32; i < end; i += 8) partial += simd_shuffle(b, (lane + i) & 31);
    }
    for (uint i = 8; i < min(end, 32u); i += 8) {
        float v = simd_shuffle(a, (lane + i) & 31);
        if (end == 64) v += simd_shuffle(b, (lane + i) & 31);
        partial += v;
    }
    float total = 0.0f;
    for (uint i = end; i < n; ++i) total += simd_shuffle(i < 32 ? a : b, i & 31);
    if (end) for (ushort i = 0; i < 8; ++i) total += simd_shuffle(partial, i);
    return total;
}

struct DS41Tile {
    DS41Slot slots[64];
    float logit[64];
    float weight[64];
    float scale, denominator;
    uint active, failed[8];
};

// One 256-thread group owns one (query, head). A SIMD group normalizes two
// slots per lane and all threads retain two F32 output accumulators each.
template<bool FUSED>
inline void ds41_attend(
        constant DeepSeek41AttentionParams &p, device const ushort *slab,
        device const ushort *window, device const int *top,
        device const ushort *q, device const float *scores,
        device const float *sinks, device atomic_uint *invalid,
        device ushort *output, uint2 group, uint tid, uint sg, uint lane,
        threadgroup DS41Tile &tile) {
    const ulong head = ulong(group.y) * 64 + group.x;
    const uint width = p.start_pos + group.y == 0 ? 1u : 128u;
    const uint count = p.draft_visible ? p.draft_visible + p.rows
                                       : width + (p.ratio == 0 ? 0u : 512u);
    const uint logical = ds41_logical_slots(p, group.y);
    float maximum = -1e30f;
    float sum = 0.0f;
    float2 acc = 0.0f;
    bool bad = false;
    for (uint base = 0; base < count; base += 64) {
        const uint n = min(64u, logical - min(base, logical));
        if (tid < 64) {
            const DS41Slot slot = ds41_slot(p, top, group.y, base + tid);
            tile.slots[tid] = slot;
            tile.logit[tid] = FUSED ? ds41_score(slot, q + head * 512, slab, window, n == 1)
                                    : scores[head * 640 + base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float a = tile.logit[lane], b = tile.logit[lane + 32];
            bad |= isnan(a) || isnan(b);
            if (isnan(a)) a = -INFINITY;
            if (isnan(b)) b = -INFINITY;
            const float previous = maximum;
            maximum = max(previous, simd_max(max(a, b)));
            const float scale = ds41_exp(previous - maximum);
            const float wa = ds41_exp(a - maximum);
            const float wb = ds41_exp(b - maximum);
            const float tile_sum = ds41_tile_sum(wa, wb, lane, n);
            sum = sum * scale + tile_sum;
            tile.weight[lane] = ds41_widen(ds41_round(wa));
            tile.weight[lane + 32] = ds41_widen(ds41_round(wb));
            if (lane == 0) {
                tile.scale = scale;
                tile.active = uint(tile_sum != 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 product = 0.0f;
        if (tile.active) {
            for (uint i = 0; i < 64; ++i) {
                const float w = tile.weight[i];
                if (w == 0.0f) continue;
                device const ushort *value = ds41_kv(tile.slots[i], slab, window);
                product.x = fma(w, ds41_widen(value[tid]), product.x);
                product.y = fma(w, ds41_widen(value[tid + 256]), product.y);
            }
        }
        acc = acc * tile.scale + product;
        // No SIMD group may overwrite slot descriptors still consumed by PV.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        const float sink = sinks[group.x];
        bad |= !isfinite(sink);
        // The sink never changes any tile maximum or any rounded PV weight.
        if (!bad) tile.denominator = sum + ds41_exp(sink - maximum);
        else tile.denominator = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 result = precise::divide(acc, float2(tile.denominator));
    const ushort x = ds41_round(result.x), y = ds41_round(result.y);
    bad |= !all(isfinite(result)) || (x & 0x7f80u) == 0x7f80u || (y & 0x7f80u) == 0x7f80u;
    const bool failed = simd_any(bad);
    if (lane == 0) tile.failed[sg] = uint(failed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint reject = 0;
    for (uint i = 0; i < 8; ++i) reject |= tile.failed[i];
    if (tid == 0 && reject) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    output[head * 512 + tid] = reject ? 0 : x;
    output[head * 512 + tid + 256] = reject ? 0 : y;
}

kernel void deepseek41_attention_reduce_bf16(
        constant DeepSeek41AttentionParams &p [[buffer(0)]],
        device const ushort *slab             [[buffer(1)]],
        device const ushort *window           [[buffer(2)]],
        device const int *top                 [[buffer(3)]],
        device const float *scores            [[buffer(4)]],
        device const float *sinks             [[buffer(5)]],
        device atomic_uint *invalid           [[buffer(6)]],
        device ushort *output                 [[buffer(7)]],
        uint2 group                           [[threadgroup_position_in_grid]],
        uint tid                              [[thread_index_in_threadgroup]],
        uint sg                               [[simdgroup_index_in_threadgroup]],
        uint lane                             [[thread_index_in_simdgroup]]) {
    threadgroup DS41Tile tile;
    ds41_attend<false>(p, slab, window, top, nullptr, scores, sinks, invalid,
                       output, group, tid, sg, lane, tile);
}

kernel void deepseek41_attention_flash_bf16(
        constant DeepSeek41AttentionParams &p [[buffer(0)]],
        device const ushort *slab             [[buffer(1)]],
        device const ushort *window           [[buffer(2)]],
        device const int *top                 [[buffer(3)]],
        device const ushort *q                [[buffer(4)]],
        device const float *sinks             [[buffer(5)]],
        device atomic_uint *invalid           [[buffer(6)]],
        device ushort *output                 [[buffer(7)]],
        uint2 group                           [[threadgroup_position_in_grid]],
        uint tid                              [[thread_index_in_threadgroup]],
        uint sg                               [[simdgroup_index_in_threadgroup]],
        uint lane                             [[thread_index_in_simdgroup]]) {
    threadgroup DS41Tile tile;
    ds41_attend<true>(p, slab, window, top, q, nullptr, sinks, invalid,
                      output, group, tid, sg, lane, tile);
}
