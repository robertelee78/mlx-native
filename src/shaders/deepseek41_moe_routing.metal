// DeepSeek-V4.1 closed-shape score routing. No 0731 instantiations.
#include <metal_stdlib>
using namespace metal;
#ifndef MLX_DEEPSEEK41_EXP
#include "deepseek41_exp.h"
#endif

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct DeepSeek41RoutingParams {
    uint n_tokens;
    uint emit_witness;
    uint experts;
};

// Positive log1p for the vector softplus path. Retain the low part of
// m/(2+m) and e*ln(2) until the final rounding. Range reduction and
// polynomial adapted from SLEEF xlog1pf, src/libm/sleefsimdsp.c,
// Copyright Naoki Shibata and contributors 2010 - 2025.
// Boost Software License 1.0 (see LICENSE-BOOST-sleef).
inline float dsv41_log1p_positive(float d) {
    const int e = ilogb((1.0f + d) * (1.0f / 0.75f));
    const float t = ldexp(1.0f, -e);
    const float m = fma(d, t, t - 1.0f);
    const float den = 2.0f + m;
    const float den_lo = (2.0f - den) + m;
    const float inv = precise::divide(1.0f, den);
    const float x = m * inv;
    const float x_lo = inv * fma(-x, den_lo, fma(-x, den, m));
    const float x2 = x * x;
    const float poly = fma(fma(0.3027294874f, x2, 0.3996108174f), x2, 0.6666694880f);
    const float hi = float(e) * 0.69314718246459960938f;
    const float lo = fma(float(e), 0.69314718246459960938f, -hi)
                   + float(e) * -1.904654323148236017e-9f;
    const float sum = hi + 2.0f * x;
    const float err = ((hi - sum) + 2.0f * x) + (lo + 2.0f * x_lo);
    const float tail = (x2 * x) * poly;
    const float result = sum + tail;
    return result + (((sum - result) + tail) + err);
}

inline float dsv41_sqrt_softplus(float value) {
    if (!isfinite(value)) return NAN;
    // The reference rounds exp, log1p and sqrt separately. The algebraic
    // max(x,0)+log1p(exp(-abs(x))) changes expert weights by several ulps.
    return precise::sqrt(value > 20.0f ? value : dsv41_log1p_positive(ds41_exp(value)));
}

template<uint K>
inline void dsv41_invalid_route(
        constant DeepSeek41RoutingParams &p,
        device int *indices, device float *weights,
        device atomic_uint *invalid_status,
        device float *witness_scores, device uint *witness_ids,
        device uint *witness_status, uint token) {
    const ulong base = ulong(token) * K;
    for (uint slot = 0; slot < K; ++slot) {
        indices[base + slot] = -1;
        weights[base + slot] = 0.0f;
    }
    atomic_fetch_or_explicit(invalid_status, 1u, memory_order_relaxed);
    if (p.emit_witness != 0) {
        const ulong boundary = ulong(token) * 2;
        witness_scores[boundary] = NAN;
        witness_scores[boundary + 1] = NAN;
        witness_ids[boundary] = 0xffffffffu;
        witness_ids[boundary + 1] = 0xffffffffu;
        witness_status[token] = 3u;
    }
}

template<uint E, uint K>
kernel void deepseek41_moe_score_route_impl(
        constant DeepSeek41RoutingParams &p [[buffer(0)]],
        device const float *logits [[buffer(1)]],
        device const float *bias [[buffer(2)]],
        device int *out_indices [[buffer(3)]],
        device float *out_weights [[buffer(4)]],
        device atomic_uint *invalid_status [[buffer(5)]],
        device float *witness_scores [[buffer(6)]],
        device uint *witness_ids [[buffer(7)]],
        device uint *witness_status [[buffer(8)]],
        uint token [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort group [[simdgroup_index_in_threadgroup]]) {
    if (token >= p.n_tokens) return;
    constexpr uint GROUPS = (E + 31) / 32;
    threadgroup float unbiased[E];
    threadgroup float selection[E];
    threadgroup uint group_bad[GROUPS];
    threadgroup float group_best[GROUPS];
    threadgroup uint group_best_id[GROUPS];
    threadgroup int chosen[K];
    threadgroup float gathered[K];
    threadgroup float kth_score;

    // Tiny shapes still launch a full SIMD group. Inactive lanes participate
    // in every collective, but never form an input or shared-array address.
    bool bad = false;
    if (tid < E) {
        const float logit = logits[ulong(token) * E + tid];
        const float learned_bias = bias[tid];
        const float score = dsv41_sqrt_softplus(logit);
        const float selected_score = score + learned_bias;
        unbiased[tid] = score;
        selection[tid] = selected_score;
        bad = !isfinite(logit) || !isfinite(learned_bias)
            || !isfinite(score) || !isfinite(selected_score);
    }
    const bool group_has_bad = simd_any(bad);
    if (lane == 0) group_bad[group] = group_has_bad ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint g = 0; g < GROUPS; ++g) total |= group_bad[g];
        group_bad[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group_bad[0] != 0) {
        if (tid == 0) dsv41_invalid_route<K>(p, out_indices, out_weights,
            invalid_status, witness_scores, witness_ids, witness_status, token);
        return;
    }

    // The witness is emitted by this very tournament, never by a score replay.
    for (uint slot = 0; slot < K; ++slot) {
        float best = tid < E ? selection[tid] : -INFINITY;
        uint best_id = tid < E ? tid : 0xffffffffu;
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            const float other = simd_shuffle_down(best, offset);
            const uint other_id = simd_shuffle_down(best_id, offset);
            if (lane + offset < 32 && (other > best
                || (other == best && other_id < best_id))) {
                best = other;
                best_id = other_id;
            }
        }
        if (lane == 0) {
            group_best[group] = best;
            group_best_id[group] = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            float winner = lane < GROUPS ? group_best[lane] : -INFINITY;
            uint winner_id = lane < GROUPS ? group_best_id[lane] : 0xffffffffu;
            for (ushort offset = 16; offset > 0; offset >>= 1) {
                const float other = simd_shuffle_down(winner, offset);
                const uint other_id = simd_shuffle_down(winner_id, offset);
                if (lane + offset < 32 && (other > winner
                    || (other == winner && other_id < winner_id))) {
                    winner = other;
                    winner_id = other_id;
                }
            }
            if (lane == 0) {
                if (slot == K - 1) kth_score = winner;
                chosen[slot] = int(winner_id);
                gathered[slot] = unbiased[winner_id];
                selection[winner_id] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (uint slot = 0; slot < K; ++slot) sum += gathered[slot];
        const float denominator = sum + 1.0e-20f;
        float normalized[K];
        bool invalid = !isfinite(denominator);
        for (uint slot = 0; slot < K; ++slot) {
            normalized[slot] = precise::divide(gathered[slot], denominator) * 1.5f;
            invalid |= !isfinite(normalized[slot]);
        }
        if (invalid) {
            dsv41_invalid_route<K>(p, out_indices, out_weights, invalid_status,
                witness_scores, witness_ids, witness_status, token);
            return;
        }
        const ulong base = ulong(token) * K;
        for (uint slot = 0; slot < K; ++slot) {
            out_indices[base + slot] = chosen[slot];
            out_weights[base + slot] = normalized[slot];
        }
        if (p.emit_witness != 0) {
            float next_score = -INFINITY;
            uint next_id = 0xffffffffu;
            // Observe the producer's remaining selection array after removing K.
            for (uint expert = 0; expert < E; ++expert) {
                const float candidate = selection[expert];
                if (candidate > next_score || (candidate == next_score && expert < next_id)) {
                    next_score = candidate;
                    next_id = expert;
                }
            }
            const ulong boundary = ulong(token) * 2;
            witness_scores[boundary] = kth_score;
            witness_scores[boundary + 1] = next_score;
            witness_ids[boundary] = uint(chosen[K - 1]);
            witness_ids[boundary + 1] = next_id;
            witness_status[token] = 1u;
        }
    }
}

// E only keeps the instantiations apart; the count comes from the caller.
template<uint E, uint K>
kernel void deepseek41_moe_sanitize_indices_impl(
        constant DeepSeek41RoutingParams &p [[buffer(0)]],
        device const int *indices [[buffer(1)]],
        device uint *safe_indices [[buffer(2)]],
        device atomic_uint *invalid_status [[buffer(3)]],
        uint token [[threadgroup_position_in_grid]],
        uint slot [[thread_index_in_threadgroup]]) {
    if (token >= p.n_tokens || slot >= K) return;
    const ulong offset = ulong(token) * K + slot;
    const int expert = indices[offset];
    const bool valid = expert >= 0 && expert < int(p.experts);
    safe_indices[offset] = valid ? uint(expert) : 0u;
    if (!valid) atomic_fetch_or_explicit(invalid_status, 1u, memory_order_relaxed);
}

#define DSV41_ROUTE(NAME, E, K) \
    template [[host_name("deepseek41_moe_score_route_" #NAME "_f32")]] \
    kernel void deepseek41_moe_score_route_impl<E, K>( \
        constant DeepSeek41RoutingParams &, device const float *, device const float *, \
        device int *, device float *, device atomic_uint *, device float *, \
        device uint *, device uint *, uint, uint, ushort, ushort); \
    template [[host_name("deepseek41_moe_sanitize_indices_" #NAME)]] \
    kernel void deepseek41_moe_sanitize_indices_impl<E, K>( \
        constant DeepSeek41RoutingParams &, device const int *, device uint *, \
        device atomic_uint *, uint, uint);

DSV41_ROUTE(main, 384, 6)
DSV41_ROUTE(dspark, 128, 3)
DSV41_ROUTE(synthetic_main, 16, 6)
DSV41_ROUTE(synthetic_dspark, 8, 3)
