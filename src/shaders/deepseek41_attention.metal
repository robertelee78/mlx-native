// V4.1 sparse attention. The matrix and flash paths share the gather, QK
// reduction, 64-slot online normalization and BF16 probability boundary.
#include <metal_stdlib>
using namespace metal;

struct DeepSeek41AttentionParams {
    uint start_pos, window_offset, compressed_offset, ratio;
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
    if (id < 0 || uint(id) >= (t + 1u) / p.ratio) return {DS41_BAD, 0};
    return {DS41_RING_OR_COMPRESSED, p.compressed_offset + uint(id)};
}

inline device const ushort *ds41_kv(DS41Slot slot, device const ushort *slab,
                                     device const ushort *window) {
    return (slot.source == DS41_INCOMING ? window : slab) + ulong(slot.row) * 512;
}

// One SIMD group scores one selected KV row. NaN marks a malformed slot,
// distinct from -inf padding. Neither of those slots may be read during PV.
inline float ds41_score(DS41Slot slot, device const ushort *q,
                         device const ushort *slab, device const ushort *window,
                         uint lane) {
    if (slot.source == DS41_PAD) return -INFINITY;
    if (slot.source == DS41_BAD) return NAN;
    device const ushort *key = ds41_kv(slot, slab, window);
    float dot = 0.0f;
    for (uint d = lane; d < 512; d += 32) {
        dot = fma(ds41_widen(q[d]), ds41_widen(key[d]), dot);
    }
    dot = simd_sum(dot);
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
        uint sg                               [[simdgroup_index_in_threadgroup]],
        uint lane                             [[thread_index_in_simdgroup]]) {
    const ulong head = ulong(group.y) * 64 + group.x;
    for (uint i = sg; i < 64; i += 8) {
        const uint col = group.z * 64 + i;
        const DS41Slot slot = ds41_slot(p, top, group.y, col);
        const float score = ds41_score(slot, q + head * 512, slab, window, lane);
        if (lane == 0) scores[head * 640 + col] = score;
    }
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
    const uint count = width + (p.ratio == 0 ? 0u : 512u);
    float maximum = -1e30f;
    float sum = 0.0f;
    float2 acc = 0.0f;
    bool bad = false;
    for (uint base = 0; base < count; base += 64) {
        if (FUSED) {
            for (uint i = sg; i < 64; i += 8) {
                const DS41Slot slot = ds41_slot(p, top, group.y, base + i);
                const float score = ds41_score(slot, q + head * 512, slab, window, lane);
                if (lane == 0) {
                    tile.slots[i] = slot;
                    tile.logit[i] = score;
                }
            }
        } else if (tid < 64) {
            tile.slots[tid] = ds41_slot(p, top, group.y, base + tid);
            tile.logit[tid] = scores[head * 640 + base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float a = tile.logit[lane], b = tile.logit[lane + 32];
            bad |= isnan(a) || isnan(b);
            if (isnan(a)) a = -INFINITY;
            if (isnan(b)) b = -INFINITY;
            const float previous = maximum;
            maximum = max(previous, simd_max(max(a, b)));
            const float scale = precise::exp(previous - maximum);
            const float wa = precise::exp(a - maximum);
            const float wb = precise::exp(b - maximum);
            const float tile_sum = simd_sum(wa + wb);
            sum = sum * scale + tile_sum;
            tile.weight[lane] = ds41_widen(ds41_round(wa));
            tile.weight[lane + 32] = ds41_widen(ds41_round(wb));
            if (lane == 0) {
                tile.scale = scale;
                tile.active = uint(tile_sum != 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc *= tile.scale;
        if (tile.active) {
            for (uint i = 0; i < 64; ++i) {
                const float w = tile.weight[i];
                if (w == 0.0f) continue;
                device const ushort *value = ds41_kv(tile.slots[i], slab, window);
                acc.x = fma(w, ds41_widen(value[tid]), acc.x);
                acc.y = fma(w, ds41_widen(value[tid + 256]), acc.y);
            }
        }
        // No SIMD group may overwrite slot descriptors still consumed by PV.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        const float sink = sinks[group.x];
        bad |= !isfinite(sink);
        // The sink never changes any tile maximum or any rounded PV weight.
        tile.denominator = sum + precise::exp(sink - maximum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 result = acc / tile.denominator;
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
