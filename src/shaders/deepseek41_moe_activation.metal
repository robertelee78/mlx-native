// DeepSeek-V4.1 clamp-10 SwiGLU and stable ascending-expert reduction.
#include <metal_stdlib>
using namespace metal;
#ifndef MLX_DEEPSEEK41_EXP
#include "deepseek41_exp.h"
#endif

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct DeepSeek41ActivationParams {
    uint count;
    uint use_weights;
};

constant uint DSV41_THREADS = 256;

template<uint E, uint K, uint I>
kernel void deepseek41_moe_swiglu_impl(
        constant DeepSeek41ActivationParams &p [[buffer(0)]],
        device const float *gate [[buffer(1)]],
        device const float *up [[buffer(2)]],
        device const float *selected_weights [[buffer(3)]],
        device float *output [[buffer(4)]],
        device atomic_uint *invalid_status [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.count) return;
    threadgroup uint bad[DSV41_THREADS];
    float activated[I / DSV41_THREADS];
    uint local_bad = 0;
    const float weight = p.use_weights != 0 ? selected_weights[row] : 1.0f;
    local_bad |= !isfinite(weight) ? 1u : 0u;
    const ulong base = ulong(row) * I;
    for (uint part = 0; part < I / DSV41_THREADS; ++part) {
        const uint feature = tid + part * DSV41_THREADS;
        const float raw_gate = gate[base + feature];
        const float raw_up = up[base + feature];
        const float clamped_gate = min(raw_gate, 10.0f);
        const float clamped_up = clamp(raw_up, -10.0f, 10.0f);
        // Two F32 ulps at a BF16 midpoint can change the following FP8 code.
        // Preserve SiLU, then the up product, then the expert weight.
        const float silu = precise::divide(clamped_gate, 1.0f + ds41_exp(-clamped_gate));
        activated[part] = silu * clamped_up * weight;
        local_bad |= (!isfinite(raw_gate) || !isfinite(raw_up)
            || !isfinite(activated[part])) ? 1u : 0u;
    }
    bad[tid] = local_bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = DSV41_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) bad[tid] |= bad[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool invalid = bad[0] != 0;
    if (invalid && tid == 0) atomic_fetch_or_explicit(invalid_status, 1u, memory_order_relaxed);
    for (uint part = 0; part < I / DSV41_THREADS; ++part) {
        output[base + tid + part * DSV41_THREADS] = invalid ? 0.0f : activated[part];
    }
}

template<uint E, uint K, uint H>
kernel void deepseek41_moe_weighted_reduce_impl(
        constant DeepSeek41ActivationParams &p [[buffer(0)]],
        device const int *indices [[buffer(1)]],
        device const float *weights [[buffer(2)]],
        device const float *routed [[buffer(3)]],
        device const float *shared [[buffer(4)]],
        device float *output [[buffer(5)]],
        device atomic_uint *invalid_status [[buffer(6)]],
        uint token [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (token >= p.count) return;
    threadgroup uint slot_order[K];
    threadgroup uint route_bad;
    threadgroup uint bad[DSV41_THREADS];
    const ulong route_base = ulong(token) * K;
    if (tid == 0) {
        route_bad = 0;
        for (uint slot = 0; slot < K; ++slot) {
            slot_order[slot] = slot;
            route_bad |= (indices[route_base + slot] < 0
                || indices[route_base + slot] >= int(E)
                || !isfinite(weights[route_base + slot])) ? 1u : 0u;
        }
        for (uint slot = 1; slot < K; ++slot) {
            const uint current = slot_order[slot];
            const int current_id = indices[route_base + current];
            uint position = slot;
            while (position > 0 && indices[route_base + slot_order[position - 1]] > current_id) {
                slot_order[position] = slot_order[position - 1];
                --position;
            }
            slot_order[position] = current;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float reduced[H / DSV41_THREADS];
    uint local_bad = route_bad;
    const ulong base = ulong(token) * H;
    for (uint part = 0; part < H / DSV41_THREADS; ++part) {
        const uint feature = tid + part * DSV41_THREADS;
        float acc = 0.0f;
        for (uint order = 0; order < K; ++order) {
            const uint slot = slot_order[order];
            const float value = routed[(route_base + slot) * H + feature];
            local_bad |= !isfinite(value) ? 1u : 0u;
            acc = fma(weights[route_base + slot], value, acc);
        }
        const float shared_value = shared[base + feature];
        local_bad |= !isfinite(shared_value) ? 1u : 0u;
        reduced[part] = acc + shared_value;
        local_bad |= !isfinite(reduced[part]) ? 1u : 0u;
    }
    bad[tid] = local_bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = DSV41_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) bad[tid] |= bad[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool invalid = bad[0] != 0;
    if (invalid && tid == 0) atomic_fetch_or_explicit(invalid_status, 1u, memory_order_relaxed);
    for (uint part = 0; part < H / DSV41_THREADS; ++part) {
        output[base + tid + part * DSV41_THREADS] = invalid ? 0.0f : reduced[part];
    }
}

// E and K distinguish the closed shapes even when activation widths coincide.
#define DSV41_ACTIVATION(NAME, E, K, H, I) \
    template [[host_name("deepseek41_moe_swiglu_" #NAME "_f32")]] \
    kernel void deepseek41_moe_swiglu_impl<E, K, I>( \
        constant DeepSeek41ActivationParams &, device const float *, device const float *, \
        device const float *, device float *, device atomic_uint *, uint, uint); \
    template [[host_name("deepseek41_moe_weighted_reduce_" #NAME "_f32")]] \
    kernel void deepseek41_moe_weighted_reduce_impl<E, K, H>( \
        constant DeepSeek41ActivationParams &, device const int *, device const float *, \
        device const float *, device const float *, device float *, device atomic_uint *, uint, uint);

DSV41_ACTIVATION(main, 384, 6, 5120, 2304)
DSV41_ACTIVATION(dspark, 128, 3, 5120, 2304)
DSV41_ACTIVATION(synthetic_main, 16, 6, 1024, 512)
DSV41_ACTIVATION(synthetic_dspark, 8, 3, 1024, 512)
