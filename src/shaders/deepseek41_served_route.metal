#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

// A SIMD group owns one (token, expert). In particular, the eight neighbors
// belong to a single sum, not eight independent accumulators or a vector dot.
template<typename W>
kernel void deepseek41_served_route_gate(
        constant uint2 &dims [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const W *weight [[buffer(2)]],
        device float *logits [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint hidden = dims.x, experts = dims.y;
    const uint expert = 8 * tile.x + group;
    if (expert >= experts) return;
    const uint input_base = tile.y * hidden, weight_base = expert * hidden;
    float partial = 0.0f;
    for (uint block = 0; block < hidden; block += 256) {
        const uint start = block + 8 * lane;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            partial += x[input_base + start + i] * float(weight[weight_base + start + i]);
        }
    }
    const float dot_product = simd_sum(partial);
    if (lane == 0) logits[tile.y * experts + expert] = dot_product;
}

template [[host_name("deepseek41_served_route_gate_f32")]]
kernel void deepseek41_served_route_gate<float>(
    constant uint2 &, device const float *, device const float *, device float *,
    uint2, uint, uint);
template [[host_name("deepseek41_served_route_gate_bf16")]]
kernel void deepseek41_served_route_gate<bfloat>(
    constant uint2 &, device const float *, device const bfloat *, device float *,
    uint2, uint, uint);

// Short Flash router. Each adjacent SIMD pair owns a single expert;
// combining the two K halves before the SIMD fold changes biased ties.
kernel void deepseek41_served_route_decode_gate(
        constant uint2 &dims [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const bfloat *weight [[buffer(2)]],
        device float *logits [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    const uint expert = 4 * tile.x + group / 2;
    const uint start = (group % 2) * 2560 + lane * 8;
    float dot = 0;
    if (expert < dims.y) for (uint block = 0; block < 2560; block += 256) {
        for (uint i = 0; i < 8; ++i) {
            const uint k = start + block + i;
            dot = fma(x[tile.y * 5120 + k], float(weight[expert * 5120 + k]), dot);
        }
    }
    const float sum = simd_sum(dot);
    if (lane == 0) partial[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && group % 2 == 0 && expert < dims.y) {
        logits[tile.y * dims.y + expert] = partial[group] + partial[group + 1];
    }
}

namespace ds41_served_route {
// For ordinary logits the rounding of 1 + tail BEFORE log is observable
// in top-k ties. Only the small-tail branch avoids this addition.
inline float score(float z) {
    // Served Metal uses fast elementary functions for route scores.
    const float tail = fast::exp(-abs(z));
    float correction;
    if (tail < 1.0e-4f) {
        const float coefficient = 0.5f - precise::divide(tail, 3.0f);
        correction = tail * (1.0f - tail * coefficient);
    } else {
        correction = fast::log(1.0f + tail);
    }
    return fast::sqrt(max(0.0f, z) + correction);
}

struct Winner {
    float value;
    uint id;
};

inline Winner best_of_simd(float value, uint id) {
    float highest = simd_max(value);
    return {highest, simd_min(value == highest ? id : UINT_MAX)};
}

template<uint Groups>
inline bool reject_row(bool bad, threadgroup uint *faults, device atomic_uint *invalid,
                       uint tid, uint group, uint lane) {
    const bool group_bad = simd_any(bad);
    if (lane == 0) faults[group] = uint(group_bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool reject = simd_any(lane < Groups && faults[lane] != 0);
    if (reject && tid == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    return reject;
}
} // namespace ds41_served_route

template<bool WithSafeIds>
inline void select_scored_route(
        uint2 dims, float z, device const float *bias, device int *indices,
        device float *weights, device atomic_uint *invalid, device uint *safe_ids,
        uint token, uint expert, uint group, uint lane, uint groups,
        threadgroup float *raw, threadgroup ds41_served_route::Winner *leaders,
        threadgroup uint *picks) {
    using namespace ds41_served_route;
    const uint experts = dims.x, k = dims.y;
    const ulong base = ulong(token) * k;
    float rank = -INFINITY;
    if (expert < experts) {
        const float s = score(z);
        raw[expert] = s;
        const float biased = s + bias[expert];
        // Force a bad producer to win the first round so even an unselected
        // nonfinite lane rejects this token. Padded lanes always lose.
        rank = isfinite(z) && isfinite(biased) ? biased : INFINITY;
    }
    for (uint slot = 0; slot < k; ++slot) {
        const Winner local = best_of_simd(rank, expert);
        if (lane == 0) leaders[group] = local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            Winner candidate = {-INFINITY, UINT_MAX};
            if (lane < groups) candidate = leaders[lane];
            const Winner next = best_of_simd(candidate.value, candidate.id);
            if (lane == 0) picks[slot] = isfinite(next.value) ? next.id : UINT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pick = picks[slot];
        if (pick == UINT_MAX) {
            if (expert < k) {
                indices[base + expert] = -1;
                if constexpr (WithSafeIds) safe_ids[base + expert] = 0;
                weights[base + expert] = 0.0f;
            }
            if (expert == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            return;
        }
        if (expert == pick) rank = -INFINITY;
    }
    if (expert == 0) {
        // The bias never enters the sum; accumulate in selection order,
        // not in expert order. Divide each score before applying the scale.
        float sum = 0.0f;
        for (uint slot = 0; slot < k; ++slot) sum += raw[picks[slot]];
        const float denominator = sum + 1.0e-20f;
        for (uint slot = 0; slot < k; ++slot) {
            const uint id = picks[slot];
            indices[base + slot] = int(id);
            if constexpr (WithSafeIds) safe_ids[base + slot] = id;
            weights[base + slot] = precise::divide(raw[id], denominator) * 1.5f;
        }
    }
}

template<bool WithSafeIds>
kernel void served_route_select(
        constant uint2 &dims [[buffer(0)]],
        device const float *logits [[buffer(1)]],
        device const float *bias [[buffer(2)]],
        device int *indices [[buffer(3)]],
        device float *weights [[buffer(4)]],
        device atomic_uint *invalid [[buffer(5)]],
        device uint *safe_ids [[buffer(6)]],
        uint token [[threadgroup_position_in_grid]],
        uint expert [[thread_index_in_threadgroup]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint groups [[simdgroups_per_threadgroup]]) {
    using namespace ds41_served_route;
    const float z = expert < dims.x ? logits[ulong(token) * dims.x + expert] : 0.f;
    threadgroup float raw[384];
    threadgroup Winner leaders[12];
    threadgroup uint picks[6];
    select_scored_route<WithSafeIds>(dims, z, bias, indices, weights, invalid, safe_ids,
                                     token, expert, group, lane, groups, raw, leaders, picks);
}
template [[host_name("deepseek41_served_route_select")]]
kernel decltype(served_route_select<false>) served_route_select<false>;
template [[host_name("deepseek41_served_route_select_safe")]]
kernel decltype(served_route_select<true>) served_route_select<true>;

// M5 Ultra, served Main, one row. Four experts per group in the same
// two-SIMD order as the decode gate. No group waits for a peer.
kernel void deepseek41_served_route_arrival(
        device const float *x [[buffer(1)]],
        device const bfloat *weight [[buffer(2)]],
        device atomic_uint *logits [[buffer(3)]],
        device const float *bias [[buffer(4)]],
        device int *indices [[buffer(5)]],
        device float *weights [[buffer(6)]],
        device atomic_uint *invalid [[buffer(7)]],
        device uint *safe_ids [[buffer(8)]],
        device atomic_uint *counter [[buffer(9)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint Pairs = 4;
    threadgroup float partial[12];
    threadgroup uint last[1];

    const uint row = Pairs * tile.x + group / 2;
    const uint start = (group % 2) * 2560 + lane * 8;
    float dot = 0;
    if (group < Pairs * 2) for (uint block = 0; block < 2560; block += 256) {
        for (uint i = 0; i < 8; ++i) {
            const uint k = start + block + i;
            dot = fma(x[tile.y * 5120 + k], float(weight[row * 5120 + k]), dot);
        }
    }
    const float sum = simd_sum(dot);
    if (lane == 0) partial[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One writer per group; every score precedes its own arrival.
    if (tid == 0) {
        for (uint r = 0; r < Pairs; ++r) {
            const float z = partial[2 * r] + partial[2 * r + 1];
            atomic_store_explicit(logits + Pairs * tile.x + r, as_type<uint>(z), memory_order_relaxed);
        }
        // Publish before arrival. Only the last arrival may acquire all 384 logits.
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last[0] = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed) == 384 / Pairs - 1;
        if (last[0]) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (!last[0]) return;
    using namespace ds41_served_route;
    threadgroup float raw[384];
    threadgroup Winner leaders[12];
    threadgroup uint picks[6];
    const float z = as_type<float>(atomic_load_explicit(logits + tid, memory_order_relaxed));
    select_scored_route<true>(uint2(384, 6), z, bias, indices, weights, invalid, safe_ids,
                              0, tid, group, lane, 12, raw, leaders, picks);
}

template<bool Raw>
kernel void deepseek41_served_route_swiglu_impl(
        constant uint2 &dims [[buffer(0)]],
        device const float *gate [[buffer(1)]],
        device const float *up [[buffer(2)]],
        device const float *weights [[buffer(3)]],
        device float *output [[buffer(4)]],
        device atomic_uint *invalid [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint width = dims.x;
    const ulong base = ulong(row) * width + tid;
    const float weight = dims.y != 0 ? weights[row] : 1.0f;
    // Hold one row in registers until the whole row is known to be valid.
    float values[9];
    bool bad = !isfinite(weight);
    #pragma clang loop unroll(full)
    for (uint part = 0; part < 9; ++part) {
        if (part * 256 < width) {
            const ulong index = base + part * 256;
            const float a = Raw ? float(bfloat(gate[index])) : gate[index];
            const float b = Raw ? float(bfloat(up[index])) : up[index];
            const float g = min(a, 10.0f);
            const float u = clamp(b, -10.0f, 10.0f);
            const float tail = precise::divide(1.0f, 1.0f + precise::exp(abs(g)));
            const float sigmoid = g < 0.0f ? tail : 1.0f - tail;
            values[part] = float(bfloat(((g * sigmoid) * u) * weight));
            bad |= !isfinite(a) || !isfinite(b) || !isfinite(values[part]);
        }
    }
    threadgroup uint faults[8];
    const bool reject = ds41_served_route::reject_row<8>(bad, faults, invalid, tid, group, lane);
    #pragma clang loop unroll(full)
    for (uint part = 0; part < 9; ++part) {
        if (part * 256 < width) output[base + part * 256] = reject ? 0.0f : values[part];
    }
}

template [[host_name("deepseek41_served_route_swiglu")]]
kernel void deepseek41_served_route_swiglu_impl<false>(
    constant uint2 &, device const float *, device const float *, device const float *,
    device float *, device atomic_uint *, uint, uint, uint, uint);
template [[host_name("deepseek41_served_route_swiglu_raw")]]
kernel void deepseek41_served_route_swiglu_impl<true>(
    constant uint2 &, device const float *, device const float *, device const float *,
    device float *, device atomic_uint *, uint, uint, uint, uint);

template<typename Routed>
kernel void deepseek41_served_route_reduce_impl(
        constant uint2 &dims [[buffer(0)]],
        device const Routed *routed [[buffer(1)]],
        device const float *shared [[buffer(2)]],
        device float *output [[buffer(3)]],
        device atomic_uint *invalid [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint group [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint width = dims.x, k = dims.y;
    const ulong base = ulong(row) * width;
    // One group owns all 5120 (or 1024) features so any fault can reject
    // the entire row without staging the result in device memory.
    float values[10];
    bool bad = false;
    #pragma clang loop unroll(full)
    for (uint part = 0; part < 10; ++part) {
        const uint col = part * 512 + tid;
        if (col < width) {
            float sum = 0.0f;
            for (uint slot = 0; slot < k; ++slot) {
                sum += float(bfloat(routed[base * k + slot * width + col]));
            }
            // Only additions follow the loads, so nonfinites propagate.
            values[part] = float(bfloat(sum + shared[base + col]));
            bad |= !isfinite(values[part]);
        }
    }
    threadgroup uint faults[16];
    const bool reject = ds41_served_route::reject_row<16>(bad, faults, invalid, tid, group, lane);
    #pragma clang loop unroll(full)
    for (uint part = 0; part < 10; ++part) {
        const uint col = part * 512 + tid;
        if (col < width) output[base + col] = reject ? 0.0f : values[part];
    }
}

template [[host_name("deepseek41_served_route_reduce")]]
kernel decltype(deepseek41_served_route_reduce_impl<float>) deepseek41_served_route_reduce_impl<float>;
template [[host_name("deepseek41_served_route_reduce_bf16")]]
kernel decltype(deepseek41_served_route_reduce_impl<bfloat>) deepseek41_served_route_reduce_impl<bfloat>;
