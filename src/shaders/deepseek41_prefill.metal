// Four SIMD groups per 16 heads contract disjoint key columns in QK, then
// disjoint feature columns in PV. No device scratch.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Served softmax uses fast exponentials with ordered accumulation.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct Prefill41 {
    uint start, ring, compressed, ratio;
    uint rows, prefix, k, flags; // bit 0: grouped rotation; bit 1: BF16 output
};

// Every route has already rounded and validated the rotated head. Store
// it directly in the next projection's representation.
inline void pf41_store(device uchar *dst, uint flags, ulong at, float value) {
    if (flags & 2u) reinterpret_cast<device bfloat *>(dst)[at] = bfloat(value);
    else reinterpret_cast<device float *>(dst)[at] = value;
}

struct Prefill41Tile {
    uint2 slot[128]; // (0 absent, 1 slab, 2 incoming, 3 donor), row
    float score[16][128];
    half prob[16][128];
    float2 norm[16]; // flash accumulator rescale, reciprocal running mass
    atomic_uint failed;
};

template<typename Tile>
inline void pf41_fail(threadgroup Tile &t, uint mask) {
    atomic_fetch_or_explicit(&t.failed, mask, memory_order_relaxed);
}

template<typename Tile>
inline uint2 pf41_select(constant Prefill41 &p, const device int *top,
                         uint row, uint c, threadgroup Tile &t, uint donor_rows) {
    if (c < 128) {
        const uint age = 127 - c;
        if (age > p.prefix + row) return 0;
        if (age <= row) return uint2(2, row - age);
        return uint2(1, p.ring + ((p.start + row - age) & 127));
    }
    if (c - 128 >= p.k) {
        const uint donor = c - 128 - p.k;
        return donor < donor_rows ? uint2(3, donor) : uint2(0);
    }
    const int index = top[ulong(row) * 512 + c - 128];
    if (index == -1) return 0;
    if (index < 0 || !p.ratio || uint(index) >= (p.start + row + 1) / p.ratio) {
        pf41_fail(t, 0xffff);
        return 0;
    }
    return uint2(1, p.compressed + uint(index));
}

inline const device bfloat *pf41_key(uint2 slot, const device bfloat *slab,
                                    const device bfloat *window, const device bfloat *bank) {
    if (slot.x == 0) return nullptr;
    if (bank && slot.x == 3) return bank + ulong(slot.y) * 512;
    return (slot.x == 2 ? window : slab) + ulong(slot.y) * 512;
}

// Offset views need only scalar alignment; don't assume 8-byte vector alignment.
inline bfloat4 pf41_read(const device bfloat *row, uint col) {
    if (!row) return bfloat4(0);
    return as_type<bfloat4>(ushort4(*reinterpret_cast<const device packed_ushort4 *>(row + col)));
}

// A single window column or a single compressed pick contracts as a
// matrix-vector product: four adjoining elements per lane every 128 columns.
inline void pf41_vector_qk(const device bfloat *q, const device bfloat *slab,
                           const device bfloat *window, threadgroup Prefill41Tile &t,
                           uint col, uint sg, uint lane, const device bfloat *bank) {
    const device bfloat *key = pf41_key(t.slot[col], slab, window, bank);
    float4 dots = 0.f;
    if (key) {
        for (uint d = lane * 4; d < 512; d += 128) {
            const float4 k = float4(half4(float4(pf41_read(key, d))));
            for (ushort i = 0; i < 4; ++i) {
                const float4 query = float4(pf41_read(q + (sg * 4 + i) * 512, d));
                // The prescale is in the activation dtype, before the half
                // conversion. A raw BF16 query may exceed the half range.
                const bfloat4 scaled = bfloat4(query * 0.03125f);
                const float4 a = float4(half4(float4(scaled)));
                for (ushort j = 0; j < 4; ++j) dots[i] = fma(a[j], k[j], dots[i]);
            }
        }
        for (ushort step = 16; step; step >>= 1) dots += simd_shuffle_down(dots, step);
        // Column 127 is owned by lane 31, but the sum is in lane 0.
        dots = simd_broadcast(dots, 0);
    }
    for (ushort i = 0; i < 4; ++i) {
        const uint h = sg * 4 + i;
        for (uint k = lane; k < 128; k += 32) {
            float value = -INFINITY;
            if (key && k == col) {
                value = float(half(dots[i])) * 1.4142135623730951f;
                if (!isfinite(value)) {
                    pf41_fail(t, 1u << h);
                    value = -INFINITY;
                }
            }
            t.score[h][k] = value;
        }
    }
}

// Explicit software ownership for the retained softmax reduction tree.
// Tensor operands/destinations never use these lane formulas.
inline uint pf41_row(uint lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
inline uint pf41_col(uint lane) { return (lane & 8) | ((lane & 1) << 2); }

// Broadcast the two software-owned heads from their canonical owner. Do this
// uniformly, outside validity-masked tensor loops: physical owners may differ.
inline void pf41_head_values(thread float *values, float2 pair) {
    for (ushort r = 0; r < 8; ++r) {
        const ushort owner = ((r & 3) << 1) | ((r & 4) << 2);
        const float2 v = simd_shuffle(pair, owner);
        values[r] = v.x;
        values[r + 8] = v.y;
    }
}

template<typename T, bool Wide, bool Flash, bool Fragment, typename Tile>
inline void pf41_qk(constant Prefill41 &p, const device bfloat *q,
                    const device bfloat *slab, const device bfloat *window,
                    threadgroup Tile &t, const threadgroup uint2 *slot,
                    uint tile, uint sg, uint lane, thread float *local_scores,
                    const device bfloat *bank, uint donor_rows,
                    threadgroup float *handoff = nullptr) {
    constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec, execution_simdgroup> mm;
    auto a = mm.template get_left_input_cooperative_tensor<T, T, float>();
    auto b = mm.template get_right_input_cooperative_tensor<T, T, float>();
    auto dot = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    const uint base = 32 * sg;
    auto sums = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    for (ushort i = 0; i < sums.get_capacity(); ++i)
        if (sums.is_valid_element(i)) sums[i] = 0.f;

    // Wide's narrow single-matrix scores sum 64-channel stripes in two
    // or four partitions. Small split-K matrices instead sum two halves.
    uint parts = 1, stripe = 512;
    if (Wide && (tile == 0 || p.rows == 1)) {
        const uint width = tile == 0 ? p.prefix + p.rows : p.k + donor_rows;
        if (width <= 64 || p.rows == 1) {
            parts = p.rows < 32 ? 4 : 2;
            stripe = 64;
        } else if (max(p.rows * 64, width) < 256) {
            parts = 2;
            stripe = 256;
        }
    }
    if (simd_any(slot[base + lane].x != 0)) {
        for (uint part = 0; part < parts; ++part) {
            for (ushort i = 0; i < dot.get_capacity(); ++i)
                if (dot.is_valid_element(i)) dot[i] = 0.f;
            for (uint start = part * stripe; start < 512; start += parts * stripe) {
                #pragma clang loop unroll_count(4)
                for (uint d = start; d < start + stripe; d += 16) {
                    for (ushort i = 0; i < a.get_capacity(); ++i) {
                        if (!a.is_valid_element(i)) continue;
                        const auto ix = a.get_multidimensional_index(i);
                        bfloat4 v = pf41_read(q + uint(ix[1]) * 512, d + (uint(ix[0]) & ~3u));
                        if (Wide) v = bfloat4(float4(v) * 0.03125f);
                        a[i] = T(float(v[uint(ix[0]) & 3]));
                    }
                    for (ushort i = 0; i < b.get_capacity(); ++i) {
                        if (!b.is_valid_element(i)) continue;
                        const auto ix = b.get_multidimensional_index(i);
                        const auto key = pf41_key(slot[base + uint(ix[1])], slab, window, bank);
                        const bfloat4 v = pf41_read(key, d + (uint(ix[0]) & ~3u));
                        b[i] = T(float(v[uint(ix[0]) & 3]));
                    }
                    mm.run(a, b, dot);
                }
            }
            for (ushort i = 0; i < sums.get_capacity(); ++i)
                if (sums.is_valid_element(i)) sums[i] += dot[i];
        }
    }
    constexpr float scale = 0.04419417382415922f;
    for (ushort i = 0; i < dot.get_capacity(); ++i) {
        if (!dot.is_valid_element(i)) continue;
        const auto ix = dot.get_multidimensional_index(i);
        const uint k = base + ix[0], h = ix[1];
        float value = -INFINITY;
        if (slot[k].x) {
            value = Wide ? float(half(sums[i])) * (32.f * scale) : (Flash ? sums[i] : sums[i] * scale);
            if (!isfinite(value)) {
                pf41_fail(t, 1u << h);
                value = -INFINITY;
            }
        }
        if constexpr (Fragment) dot[i] = value;
        else t.score[h][k] = value;
    }
    if constexpr (Fragment) {
        // Reuse this quarter's 1KiB of probability storage. Two head halves
        // remap the complete dot tile without increasing threadgroup memory.
        handoff += sg * 256;
        const uint r = pf41_row(lane), c = pf41_col(lane);
        for (uint head_half = 0; head_half < 2; ++head_half) {
            for (ushort i = 0; i < dot.get_capacity(); ++i) {
                if (!dot.is_valid_element(i)) continue;
                const auto ix = dot.get_multidimensional_index(i);
                if (uint(ix[1]) / 8 == head_half)
                    handoff[(uint(ix[1]) & 7) * 32 + uint(ix[0])] = dot[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort e = 0; e < 16; ++e) {
                if (((e >> 2) & 1) != head_half) continue;
                const uint col = c + (e & 3) + (e >> 3) * 16;
                local_scores[e] = handoff[r * 32 + col];
            }
            if (head_half == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Each SIMD group owns four complete heads at the softmax boundary. In
// flash, a quartet reduces one 32-key quarter in the tensor fragment order:
// four consecutive columns, then another four 16 positions further on.
inline void pf41_online(threadgroup Prefill41Tile &t, uint sg, uint lane,
                        thread float4 &peak, thread float4 &mass) {
    // The flash path centers unscaled F32 dot products with one FMA.
    // Rounding before subtracting the maximum can flip half probabilities.
    constexpr float scale = 0.04419417382415922f;
    const uint first = (lane >> 2) * 32 + (lane & 3) * 4;
    for (ushort i = 0; i < 4; ++i) {
        const uint h = sg * 4 + i;
        float s[8];
        float local_max = peak[i];
        for (ushort j = 0; j < 8; ++j) {
            const uint k = first + (j & 3) + (j >> 2) * 16;
            s[j] = lane < 16 ? t.score[h][k] : -INFINITY;
            local_max = max(local_max, s[j] * scale);
        }
        const float next = simd_max(local_max);
        const float alpha = metal::fast::exp(peak[i] - next);
        float sum = 0;
        if (lane < 16) {
            for (ushort j = 0; j < 8; ++j) {
                const uint k = first + (j & 3) + (j >> 2) * 16;
                const float w = metal::fast::exp(fma(scale, s[j], -next));
                t.prob[h][k] = half(w);
                sum += w;
            }
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        const float tile_mass = ((simd_shuffle(sum, 0) + simd_shuffle(sum, 4))
                                + simd_shuffle(sum, 8)) + simd_shuffle(sum, 12);
        peak[i] = next;
        mass[i] = fma(mass[i], alpha, tile_mass);
        if (lane == 0) t.norm[h] = float2(alpha, 1.f / mass[i]);
    }
}

// Global softmax keeps one strided column per lane per 32 keys. For wide,
// masked keys aren't materialized, but the lane must match the original
// [prefix + rows | K] matrix rather than a compacted causal window.
inline uint pf41_column(constant Prefill41 &p, bool wide, uint row, uint tile, uint lane) {
    if (!wide) return lane;
    const uint origin = p.prefix + (tile ? p.rows : row + 1);
    return (lane - origin) & 31;
}

template<typename T, bool Flash, bool Wide, bool Bank = false>
kernel void pf41_attention(
        constant Prefill41 &p                [[buffer(0)]],
        const device bfloat *slab            [[buffer(1)]],
        const device bfloat *window          [[buffer(2)]],
        const device int *top                [[buffer(3)]],
        const device bfloat *q               [[buffer(4)]],
        const device float *sinks            [[buffer(5)]],
        const device float *phases           [[buffer(6)]],
        device atomic_uint *invalid          [[buffer(7)]],
        device uchar *output                 [[buffer(8)]],
        const device bfloat *bank            [[buffer(9)]],
        constant uint &bank_rows             [[buffer(10)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint tid                             [[thread_index_in_threadgroup]],
        uint sg                              [[simdgroup_index_in_threadgroup]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    threadgroup Prefill41Tile t;
    const uint row = group.y, head = group.x * 16;
    const ulong offset = (ulong(row) * 64 + head) * 512;
    const device bfloat *donor = Bank ? bank : nullptr;
    const uint extra = Bank ? bank_rows : 0;
    const uint tiles = 1 + (p.k + extra + 127) / 128;
    if (tid == 0) atomic_store_explicit(&t.failed, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 peak, mass = 1.f;
    for (ushort i = 0; i < 4; ++i) {
        const uint h = sg * 4 + i;
        const float sink = sinks[head + h];
        if (lane == 0 && !isfinite(sink)) pf41_fail(t, 1u << h);
        peak[i] = isfinite(sink) ? sink : 0.f;
    }
    const float4 sink = peak;
    auto prepare = [&](uint b, bool score) {
        t.slot[tid] = pf41_select(p, top, row, b * 128 + tid, t, extra);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (score) {
            if (Wide && (b ? p.k + extra : p.prefix + p.rows) == 1)
                pf41_vector_qk(q + offset, slab, window, t, b ? 0 : 127, sg, lane, donor);
            else
                pf41_qk<T, Wide, Flash, false>(p, q + offset, slab, window, t, t.slot,
                                               b, sg, lane, nullptr, donor, extra);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    };

    // Retain F32 logits until the global maximum is known. No half rounding
    // before normalization on either matrix path, even across 128-slot tiles.
    float4 logits[Bank ? 24 : 20];
    if (!Flash) {
        for (uint b = 0; b < tiles; ++b) {
            prepare(b, true);
            const uint col = pf41_column(p, Wide, row, b, lane);
            for (ushort j = 0; j < 4; ++j) {
                float4 x;
                for (ushort i = 0; i < 4; ++i) x[i] = t.score[sg * 4 + i][col + 32 * j];
                logits[4 * b + j] = x;
                peak = max(peak, x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort i = 0; i < 4; ++i) peak[i] = simd_max(peak[i]);
        float4 den = 0.f;
        for (uint j = 0; j < tiles * 4; ++j) {
            logits[j] = metal::fast::exp(logits[j] - peak);
            den += logits[j];
        }
        for (ushort i = 0; i < 4; ++i) den[i] = simd_sum(den[i]) + metal::fast::exp(sink[i] - peak[i]);
        mass = 1.f / den;
    }

    constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec, execution_simdgroup> mm;
    auto a = mm.template get_left_input_cooperative_tensor<half, T, float>();
    auto b = mm.template get_right_input_cooperative_tensor<half, T, float>();
    auto pv = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto acc1 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto acc2 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto acc3 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    thread remove_addrspace_t<decltype(pv)> *acc[4] = {&pv, &acc1, &acc2, &acc3};
    for (ushort i = 0; i < pv.get_capacity(); ++i) {
        if (!pv.is_valid_element(i)) continue;
        pv[i] = acc1[i] = acc2[i] = acc3[i] = 0.f;
    }
    auto local0 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto local1 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto local2 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto local3 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    thread remove_addrspace_t<decltype(pv)> *local_product[4] = {&local0, &local1, &local2, &local3};
    for (uint tile = 0; tile < tiles; ++tile) {
        prepare(tile, Flash);
        if (Flash) {
            pf41_online(t, sg, lane, peak, mass);
        } else {
            const uint col = pf41_column(p, Wide, row, tile, lane);
            for (ushort j = 0; j < 4; ++j) {
                const half4 w = half4(logits[4 * tile + j] * mass);
                for (ushort i = 0; i < 4; ++i) t.prob[sg * 4 + i][col + 32 * j] = w[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (Flash) {
            for (ushort block = 0; block < 4; ++block)
                for (ushort i = 0; i < pv.get_capacity(); ++i)
                    if (pv.is_valid_element(i))
                        (*acc[block])[i] *= t.norm[pv.get_multidimensional_index(i)[1]].x;
        }
        // Preserve the original wide window contraction's 16-key boundaries
        // even when its prefix contains fewer than 127 keys.
        const int shift = Wide && tile == 0 ? int((p.prefix + row + 1) & 15) : 0;
        for (int start = -shift; start < 128; start += 16) {
            const uint probe = uint(start + int(lane & 15));
            if (!simd_any(probe < 128 && t.slot[probe].x != 0)) continue;
            for (ushort i = 0; i < a.get_capacity(); ++i) {
                if (!a.is_valid_element(i)) continue;
                const auto ix = a.get_multidimensional_index(i);
                const uint k = uint(start + int(ix[0]));
                a[i] = k < 128 ? t.prob[uint(ix[1])][k] : half(0);
            }
            #pragma clang loop unroll(full)
            for (ushort block = 0; block < 4; ++block) {
                for (ushort i = 0; i < b.get_capacity(); ++i) {
                    if (!b.is_valid_element(i)) continue;
                    const auto ix = b.get_multidimensional_index(i);
                    const uint k = uint(start + int(ix[1]));
                    const auto key = k < 128 ? pf41_key(t.slot[k], slab, window, donor) : nullptr;
                    const uint d = sg * 128 + block * 32 + (uint(ix[0]) & ~3u);
                    const bfloat4 v = pf41_read(key, d);
                    b[i] = T(float(v[uint(ix[0]) & 3]));
                }
                mm.run(a, b, *acc[block]);
            }
        }
        if (Wide && tile == 0) {
            for (ushort block = 0; block < 4; ++block) {
                for (ushort i = 0; i < pv.get_capacity(); ++i) {
                    if (!pv.is_valid_element(i)) continue;
                    (*local_product[block])[i] = float(half((*acc[block])[i]));
                    (*acc[block])[i] = 0.f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The score buffer is now dead. Reuse one 16x32 coordinate tile per SIMD
    // so paired RoPE remains correct even when adjacent columns change owners.
    threadgroup float *handoff = reinterpret_cast<threadgroup float *>(t.score) + sg * 512;
    for (ushort block = 0; block < 4; ++block) {
        for (ushort i = 0; i < pv.get_capacity(); ++i) {
            if (!pv.is_valid_element(i)) continue;
            const auto ix = pv.get_multidimensional_index(i);
            const uint h = uint(ix[1]);
            float v = (*acc[block])[i];
            if (Flash) v *= t.norm[h].y;
            if (Wide) v = float(half(half((*local_product[block])[i]) + half(v)));
            if (!(p.flags & 1u)) v = float(bfloat(v));
            handoff[h * 32 + uint(ix[0])] = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < pv.get_capacity(); ++i) {
            if (!pv.is_valid_element(i)) continue;
            const auto ix = pv.get_multidimensional_index(i);
            const uint x = uint(ix[0]), h = uint(ix[1]);
            const uint d = sg * 128 + block * 32 + x;
            float v = handoff[h * 32 + x];
            if (d >= 448) {
                const float other = handoff[h * 32 + (x ^ 1)];
                const ulong pos = ulong(row) * 64 + (d & ~1u) - 448;
                const float cs = phases[pos], sn = phases[pos + 1];
                v = (d & 1) ? fma(other, -sn, v * cs) : fma(v, cs, other * sn);
            }
            v = float(bfloat(v));
            if (!isfinite(v)) pf41_fail(t, 1u << h);
            (*acc[block])[i] = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint failed = atomic_load_explicit(&t.failed, memory_order_relaxed);
    if (tid == 0 && failed) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    for (ushort block = 0; block < 4; ++block) {
        for (ushort i = 0; i < pv.get_capacity(); ++i) {
            if (!pv.is_valid_element(i)) continue;
            const auto ix = pv.get_multidimensional_index(i);
            const ulong at = offset + ix[1] * 512 + sg * 128 + block * 32 + ix[0];
            pf41_store(output, p.flags, at, (failed & (1u << ix[1])) ? 0.f : float((*acc[block])[i]));
        }
    }
}

typedef decltype(pf41_attention<bfloat, true, false>) Prefill41Fn;
template [[host_name("deepseek41_prefill_flash")]] kernel Prefill41Fn pf41_attention<bfloat, true, false>;
template [[host_name("deepseek41_prefill_gather")]] kernel Prefill41Fn pf41_attention<bfloat, false, false>;
template [[host_name("deepseek41_prefill_wide")]] kernel Prefill41Fn pf41_attention<half, false, true>;

// Full-K flash. Resolve all key tiles once per query group so the next
// QK can start while another SIMD group still consumes the previous PV.
template<uint Tiles>
struct Prefill41Selection {
    uint2 slot[Tiles * 128];
    atomic_uint failed;
};

struct Prefill41Pack {
    float2 maximum[4][8], sum[4][8];
    half4 prob[8][2][32]; // 16-key step, 8-head half, tensor lane
    atomic_uint failed;
};

// Scores have already been remapped to explicit software ownership: heads r
// and r+8, four columns then four 16 columns away. Preserve this reduction
// tree independently of the compiler's cooperative-tensor ownership.
inline float2 pf41_fragment_online(threadgroup Prefill41Pack &s, thread const float *score,
                                  uint quarter, uint lane, thread float2 &peak,
                                  thread float2 &mass) {
    constexpr float scale = 0.04419417382415922f;
    const uint r = pf41_row(lane);
    float2 local = peak;
    for (ushort e = 0; e < 16; ++e) {
        const ushort i = (e >> 2) & 1;
        local[i] = max(local[i], score[e] * scale);
    }
    local = max(local, simd_shuffle_xor(local, 1));
    local = max(local, simd_shuffle_xor(local, 8));
    if (!pf41_col(lane)) s.maximum[quarter][r] = local;
    // All reads of the previous tile's probabilities and sums precede
    // this barrier. Only maxima can be written before it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 next = max(max(s.maximum[0][r], s.maximum[1][r]),
                            max(s.maximum[2][r], s.maximum[3][r]));
    const float2 alpha = metal::fast::exp(peak - next);
    peak = next;
    float2 sum = 0.f;
    for (ushort j = 0; j < 4; ++j) {
        const ushort i = j & 1;
        half4 prob;
        for (ushort x = 0; x < 4; ++x) {
            const float w = metal::fast::exp(fma(scale, score[j * 4 + x], -next[i]));
            prob[x] = half(w);
            sum[i] += w;
        }
        s.prob[quarter * 2 + (j >> 1)][i][lane] = prob;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (!pf41_col(lane)) s.sum[quarter][r] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 tile_mass = ((s.sum[0][r] + s.sum[1][r]) + s.sum[2][r]) + s.sum[3][r];
    mass = fma(mass, alpha, tile_mass);
    return alpha;
}

template<uint Packs, bool Bank = false>
kernel void pf41_fragment(
        constant Prefill41 &p                [[buffer(0)]],
        const device bfloat *slab            [[buffer(1)]],
        const device bfloat *window          [[buffer(2)]],
        const device int *top                [[buffer(3)]],
        const device bfloat *q               [[buffer(4)]],
        const device float *sinks            [[buffer(5)]],
        const device float *phases           [[buffer(6)]],
        device atomic_uint *invalid          [[buffer(7)]],
        device uchar *output                 [[buffer(8)]],
        const device bfloat *bank            [[buffer(9)]],
        constant uint &bank_rows             [[buffer(10)]],
        uint2 group                          [[threadgroup_position_in_grid]],
        uint tid                             [[thread_index_in_threadgroup]],
        uint sg                              [[simdgroup_index_in_threadgroup]],
        uint lane                            [[thread_index_in_simdgroup]]) {
    constexpr uint tiles = Bank ? 6 : 5;
    const device bfloat *donor = Bank ? bank : nullptr;
    threadgroup Prefill41Selection<tiles> keys;
    threadgroup Prefill41Pack packs[Packs];
    threadgroup Prefill41Pack &s = packs[sg / 4];
    const uint quarter = sg & 3, row = group.y;
    const uint head = (group.x * Packs + sg / 4) * 16;
    const ulong offset = (ulong(row) * 64 + head) * 512;
    const uint r = pf41_row(lane), c = pf41_col(lane);
    if (!tid) atomic_store_explicit(&keys.failed, 0, memory_order_relaxed);
    if (!quarter && !lane) atomic_store_explicit(&s.failed, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < tiles * 128; k += 128 * Packs)
        keys.slot[k] = pf41_select(p, top, row, k, keys, Bank ? bank_rows : 0);
    float2 peak, mass = 1.f;
    for (ushort i = 0; i < 2; ++i) {
        const uint h = r + 8 * i;
        const float sink = sinks[head + h];
        if (!quarter && !c && !isfinite(sink)) pf41_fail(s, 1u << h);
        peak[i] = isfinite(sink) ? sink : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec, execution_simdgroup> mm;
    auto a = mm.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto b = mm.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto pv = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto acc1 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto acc2 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    auto acc3 = mm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    thread remove_addrspace_t<decltype(pv)> *acc[4] = {&pv, &acc1, &acc2, &acc3};
    for (ushort e = 0; e < pv.get_capacity(); ++e) {
        if (!pv.is_valid_element(e)) continue;
        pv[e] = acc1[e] = acc2[e] = acc3[e] = 0.f;
    }
    #pragma clang loop unroll(disable)
    for (uint tile = 0; tile < tiles; ++tile) {
        const threadgroup uint2 *slot = keys.slot + 128 * tile;
        // The previous tile's probability readers all finish before QK reuses
        // the same 4KiB for its coordinate-to-software handoff.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score[16];
        pf41_qk<bfloat, false, true, true>(p, q + offset, slab, window, s, slot,
            tile, quarter, lane, score, donor, Bank ? bank_rows : 0,
            reinterpret_cast<threadgroup float *>(s.prob));
        const float2 alpha = pf41_fragment_online(s, score, quarter, lane, peak, mass);
        float factors[16];
        pf41_head_values(factors, alpha);
        for (ushort block = 0; block < 4; ++block)
            for (ushort e = 0; e < pv.get_capacity(); ++e) {
                if (!pv.is_valid_element(e)) continue;
                (*acc[block])[e] *= factors[uint(pv.get_multidimensional_index(e)[1])];
            }

        #pragma clang loop unroll(disable)
        for (uint k = 0; k < 128; k += 16) {
            if (!simd_any(slot[k + (lane & 15)].x != 0)) continue;
            for (ushort e = 0; e < a.get_capacity(); ++e) {
                if (!a.is_valid_element(e)) continue;
                const auto ix = a.get_multidimensional_index(e);
                const uint x = uint(ix[0]), h = uint(ix[1]);
                const uint owner = ((h & 3) << 1) | ((h & 4) << 2) |
                                   ((x & 8)) | ((x & 4) >> 2);
                a[e] = s.prob[k >> 4][h >> 3][owner][x & 3];
            }
            #pragma clang loop unroll(full)
            for (ushort block = 0; block < 4; ++block) {
                for (ushort e = 0; e < b.get_capacity(); ++e) {
                    if (!b.is_valid_element(e)) continue;
                    const auto ix = b.get_multidimensional_index(e);
                    const auto key = pf41_key(slot[k + uint(ix[1])], slab, window, donor);
                    const uint d = quarter * 128 + block * 32 + (uint(ix[0]) & ~3u);
                    const bfloat4 v = pf41_read(key, d);
                    b[e] = bfloat(float(v[uint(ix[0]) & 3]));
                }
                mm.run(a, b, *acc[block]);
            }
        }
    }

    float inverse[16];
    pf41_head_values(inverse, 1.f / mass);
    // Only quarter three rotates channels 448..511. All probability readers
    // finish before it borrows 2KiB of the existing 4KiB probability buffer.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *handoff = reinterpret_cast<threadgroup float *>(s.prob);
    for (ushort block = 0; block < 4; ++block) {
        for (ushort e = 0; e < pv.get_capacity(); ++e) {
            if (!pv.is_valid_element(e)) continue;
            const auto ix = pv.get_multidimensional_index(e);
            const uint h = uint(ix[1]);
            const float v = (*acc[block])[e] * inverse[h];
            if (quarter == 3 && block >= 2) handoff[h * 32 + uint(ix[0])] = v;
            else {
                (*acc[block])[e] = float(bfloat(v));
                if (!isfinite((*acc[block])[e])) pf41_fail(s, 1u << h);
            }
        }
        if (quarter == 3 && block >= 2) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort e = 0; e < pv.get_capacity(); ++e) {
                if (!pv.is_valid_element(e)) continue;
                const auto ix = pv.get_multidimensional_index(e);
                const uint x = uint(ix[0]), h = uint(ix[1]);
                const uint d = quarter * 128 + block * 32 + x;
                const float v = handoff[h * 32 + x], other = handoff[h * 32 + (x ^ 1)];
                const ulong pos = ulong(row) * 64 + (d & ~1u) - 448;
                const float cs = phases[pos], sn = phases[pos + 1];
                const float rotated = (d & 1) ? fma(other, -sn, v * cs) : fma(v, cs, other * sn);
                (*acc[block])[e] = float(bfloat(rotated));
                if (!isfinite((*acc[block])[e])) pf41_fail(s, 1u << h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint failed = atomic_load_explicit(&keys.failed, memory_order_relaxed)
                      | atomic_load_explicit(&s.failed, memory_order_relaxed);
    if (!quarter && !lane && failed) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    for (ushort block = 0; block < 4; ++block) {
        for (ushort e = 0; e < pv.get_capacity(); ++e) {
            if (!pv.is_valid_element(e)) continue;
            const auto ix = pv.get_multidimensional_index(e);
            const ulong at = offset + ix[1] * 512 + quarter * 128 + block * 32 + ix[0];
            pf41_store(output, p.flags, at, (failed & (1u << ix[1])) ? 0.f : (*acc[block])[e]);
        }
    }
}

template [[host_name("deepseek41_prefill_flash16")]] kernel Prefill41Fn pf41_fragment<1>;
template [[host_name("deepseek41_prefill_flash64")]] kernel Prefill41Fn pf41_fragment<4>;

template [[host_name("deepseek41_prefill_bank_flash")]] kernel Prefill41Fn pf41_attention<bfloat, true, false, true>;
template [[host_name("deepseek41_prefill_bank_gather")]] kernel Prefill41Fn pf41_attention<bfloat, false, false, true>;
template [[host_name("deepseek41_prefill_bank_wide")]] kernel Prefill41Fn pf41_attention<half, false, true, true>;
template [[host_name("deepseek41_prefill_bank_flash16")]] kernel Prefill41Fn pf41_fragment<1, true>;
template [[host_name("deepseek41_prefill_bank_flash64")]] kernel Prefill41Fn pf41_fragment<4, true>;
