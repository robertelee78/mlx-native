#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

namespace ds41_decode {
constant float scale = 0.04419417382415922f;
struct Params {
    uint start, ring, compressed, ratio, k, splits, rows, fused;
};

// Explicit software ownership for the original reduction tree and paired
// output processing. Never use this partition to index a cooperative tensor:
// coordinate-based handoffs below separate it from implementation-defined lanes.
struct Lane {
    uint row, col;
    explicit Lane(uint id) thread : row(((id >> 1) & 3) + ((id >> 2) & 4)),
                                    col(4 * ((id & 1) + ((id >> 2) & 2))) {}
    uint r(uint e) const thread { return row + 2 * (e & 4); }
    uint c(uint e) const thread { return col + (e & 3) + 2 * (e & 8); }
};

// 0 = padding, 1 = malformed, 2..17 = incoming, >=18 = slab. Use a wide
// tag so even a slab ending at UINT_MAX cannot collide with the sentinels.
// Above every possible 32-bit slab offset, including the sentinel bias.
constant ulong donor_tag = 1ul << 40;
inline ulong select_key(constant Params &p, device const int *ids, uint row,
                        uint end, uint width, uint slot, uint donor_rows) {
    if (slot < width) {
        uint pos = end - width + slot;
        if (pos >= p.start) return 2ul + (pos - p.start);
        return 18ul + p.ring + pos % 128;
    }
    if (slot - width >= p.k) {
        const uint donor = slot - width - p.k;
        return donor < donor_rows ? donor_tag + donor : 0;
    }
    if (p.ratio == 0) return 0;
    int idx = ids[row * 512 + slot - width];
    if (idx == -1) return 0;
    if (idx < 0 || uint(idx) >= end / p.ratio) return 1;
    return 18ul + p.compressed + uint(idx);
}

inline device const bfloat *key(device const bfloat *cache, device const bfloat *block,
                                ulong tag, device const bfloat *bank = nullptr) {
    if (bank && tag >= donor_tag) return bank + (tag - donor_tag) * 512;
    if (tag >= 18) return cache + (tag - 18) * 512;
    if (tag >= 2) return block + (tag - 2) * 512;
    return nullptr;
}

// Draft uses native float GEMMs (TF32 operands, float accumulator), target
// uses BF16. A two-row draft has a split contraction at channel 256.
template<typename T, bool draft>
inline void scores(device const bfloat *q, device const bfloat *cache,
                   device const bfloat *block, threadgroup const ulong *tags,
                   uint parts, bool active, threadgroup float *destination,
                   uint pitch, uint columns, device const bfloat *bank = nullptr) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, draft,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    // Allocate independently: the release SDK cannot copy cooperative tensors.
    auto result = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    for (ushort e = 0; e < result.get_capacity(); ++e)
        if (result.is_valid_element(e)) result[e] = 0.0f;
    const uint step = 512 / parts;
    if (active) for (uint start = 0; start < 512; start += step) {
        for (ushort e = 0; e < acc.get_capacity(); ++e)
            if (acc.is_valid_element(e)) acc[e] = 0.0f;
        #pragma clang loop unroll_count(4)
        for (uint d = start; d < start + step; d += 16) {
            #pragma unroll
            for (ushort e = 0; e < a.get_capacity(); ++e) {
                if (!a.is_valid_element(e)) continue;
                const auto ix = a.get_multidimensional_index(e);
                const auto v = q + uint(ix[1]) * 512 + d + (uint(ix[0]) & ~3u);
                const bfloat4 x = *reinterpret_cast<device const packed_bfloat4 *>(v);
                a[e] = T(x[uint(ix[0]) & 3]);
            }
            #pragma unroll
            for (ushort e = 0; e < b.get_capacity(); ++e) {
                if (!b.is_valid_element(e)) continue;
                const auto ix = b.get_multidimensional_index(e);
                const auto v = key(cache, block, tags[uint(ix[1])], bank);
                const bfloat4 x = v ? bfloat4(*reinterpret_cast<device const packed_bfloat4 *>(
                    v + d + (uint(ix[0]) & ~3u))) : bfloat4(0);
                b[e] = T(x[uint(ix[0]) & 3]);
            }
            op.run(a, b, acc);
        }
        for (ushort e = 0; e < result.get_capacity(); ++e)
            if (result.is_valid_element(e)) result[e] += acc[e];
    }
    for (ushort e = 0; e < result.get_capacity(); ++e) {
        if (!result.is_valid_element(e)) continue;
        const auto ix = result.get_multidimensional_index(e);
        float value = result[e];
        if constexpr (draft) value = uint(ix[0]) < columns ? value * scale : 0.0f;
        destination[uint(ix[1]) * pitch + uint(ix[0])] = value;
    }
}

// The draft keeps head-major float probabilities and one 32-column tile.
// Fill caller-owned storage in place; do not return a cooperative object.
template<typename Op, typename A, typename B, typename D>
inline void draft_product(thread Op &op, thread A &a, thread B &b, thread D &acc,
                          threadgroup const float *weights, threadgroup const ulong *tags,
                          device const bfloat *cache, device const bfloat *block,
                          uint column, uint count) {
    for (ushort e = 0; e < acc.get_capacity(); ++e)
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    for (uint k = 0; k < count; k += 16) {
        for (ushort e = 0; e < a.get_capacity(); ++e) {
            if (!a.is_valid_element(e)) continue;
            const auto ix = a.get_multidimensional_index(e);
            a[e] = weights[uint(ix[1]) * 160 + k + uint(ix[0])];
        }
        for (ushort e = 0; e < b.get_capacity(); ++e) {
            if (!b.is_valid_element(e)) continue;
            const auto ix = b.get_multidimensional_index(e);
            const auto v = key(cache, block, tags[k + uint(ix[1])]);
            const bfloat4 x = v ? bfloat4(*reinterpret_cast<device const packed_bfloat4 *>(
                v + column + (uint(ix[0]) & ~3u))) : bfloat4(0);
            b[e] = float(x[uint(ix[0]) & 3]);
        }
        op.run(a, b, acc);
    }
}

inline float2 finish(float2 v, device const float *phase, uint col, bool before, bool after) {
    if (before) v = float2(bfloat2(v));
    if (col >= 448) {
        float c = phase[col - 448], s = -phase[col - 447];
        v = float2(fma(v.x, c, -v.y * s), fma(v.x, s, v.y * c));
    }
    return after ? float2(bfloat2(v)) : v;
}
// Keep each split's maximum and sum in registers across the two passes.
// Match the dynamic fold's reduction order, including empty splits.
template<uint N>
inline float2 merge_fixed(device const float *row, uint col, float sink, thread float &total) {
    float m = sink;
    float2 stats[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        stats[i] = *reinterpret_cast<device const packed_float2 *>(row + i * 514 + 512);
        m = max(m, stats[i].x);
    }
    total = fast::exp(sink - m);
    float2 v = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float w = stats[i].y > 0 ? fast::exp(stats[i].x - m) : 0.0f;
        total = fma(stats[i].y, w, total);
        float2 x = *reinterpret_cast<device const packed_float2 *>(row + i * 514 + col);
        v = fma(x, float2(w), v);
    }
    return v;
}

} // namespace ds41_decode

template<bool Bank>
kernel void ds41_split(
    constant ds41_decode::Params &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
    device const bfloat *cache [[buffer(2)]], device const bfloat *block [[buffer(3)]],
    device const int *ids [[buffer(4)]], device float *scratch [[buffer(5)]],
    device const bfloat *bank [[buffer(7)]], constant uint &bank_rows [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint id [[thread_index_in_simdgroup]]) {
    using namespace ds41_decode;
    device const bfloat *donor = Bank ? bank : nullptr;
    const uint extra = Bank ? bank_rows : 0;
    const uint head = group.y * 64 + group.x * 16;
    const uint end = p.start + group.y + 1;
    const uint width = min(end, 128u), total = width + p.k + extra;
    const uint chunk = (total + p.splits - 1) / p.splits;
    const uint first = group.z * chunk;
    const uint count = min(chunk, total - min(total, first));
    threadgroup ulong tags[128];
    threadgroup float maxima[4][16], sums[4][16];
    threadgroup half2 weights[16 * 128];
    tags[tid] = tid < count ? select_key(p, ids, group.y, end, width, first + tid, extra) : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Lane lane(id);
    const uint offset = 32 * sg;
    // Reuse the probability buffer before it contains probabilities.
    // Each SIMD owns a coordinate-addressed 16x32 F32 handoff (no new scratch).
    threadgroup float *handoff = reinterpret_cast<threadgroup float *>(weights) + sg * 512;
    scores<bfloat, false>(q + head * 512, cache, block, tags + offset,
                         1, offset < count, handoff, 32, 32, donor);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float score[16];
    for (uint e = 0; e < 16; ++e) score[e] = handoff[lane.r(e) * 32 + lane.c(e)];
    float maximum[2] = {-INFINITY, -INFINITY};
    for (uint e = 0; e < 16; ++e) {
        uint i = (e / 4) % 2;
        if (tags[offset + lane.c(e)] >= 2) maximum[i] = max(maximum[i], score[e]);
    }
    for (uint i = 0; i < 2; ++i) {
        float m = max(maximum[i], simd_shuffle_xor(maximum[i], 1));
        m = max(m, simd_shuffle_xor(m, 8));
        if (!lane.col) maxima[sg][lane.row + 8 * i] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum[2] = {};
    for (uint i = 0; i < 2; ++i) {
        uint h = lane.row + 8 * i;
        maximum[i] = scale * max(max(maxima[0][h], maxima[1][h]), max(maxima[2][h], maxima[3][h]));
    }
    for (uint e = 0; e < 16; ++e) {
        uint i = (e / 4) % 2, k = offset + lane.c(e);
        float w = tags[k] >= 2 ? fast::exp(fma(score[e], scale, -maximum[i])) : 0.0f;
        half hi = half(w);
        // Head/key coordinates, independent of both tensor operand layouts.
        weights[lane.r(e) * 128 + k] = half2(hi, half(w - float(hi)));
        sum[i] += tags[k] == 1 || (tags[k] >= 2 && !isfinite(score[e])) ? NAN : w;
    }
    for (uint i = 0; i < 2; ++i) {
        sum[i] += simd_shuffle_xor(sum[i], 1);
        sum[i] += simd_shuffle_xor(sum[i], 8);
        if (!lane.col) sums[sg][lane.row + 8 * i] = sum[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane.col) {
        for (uint i = 0; i < 2; ++i) {
            uint h = lane.row + 8 * i;
            uint base = ((head + h) * 8 + group.z) * 514;
            scratch[base + 512] = maximum[i];
            scratch[base + 513] = sums[0][h] + sums[1][h] + sums[2][h] + sums[3][h];
        }
    }
    // Share one key walk and probability load across two independent
    // columns of tiles. Keep the high then residual product order in each.
    constexpr auto pv = matmul2d_descriptor(16, 32, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv, execution_simdgroup> op;
    auto high = op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto low = op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<half, bfloat, float>();
    for (uint col = sg * 128; col < (sg + 1) * 128; col += 64) {
        // Keep initialization and stores separate per tile. Interleaving
        // both accumulators costs throughput on the M5 Ultra.
        auto left = op.get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(high)>, remove_addrspace_t<decltype(b)>, float>();
        for (ushort e = 0; e < left.get_capacity(); ++e)
            if (left.is_valid_element(e)) left[e] = 0.0f;
        auto right = op.get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(high)>, remove_addrspace_t<decltype(b)>, float>();
        for (ushort e = 0; e < right.get_capacity(); ++e)
            if (right.is_valid_element(e)) right[e] = 0.0f;
        for (uint k = 0; k < count; k += 16) {
            for (ushort e = 0; e < high.get_capacity(); ++e) {
                if (!high.is_valid_element(e)) continue;
                const auto ix = high.get_multidimensional_index(e);
                const half2 w = weights[uint(ix[1]) * 128 + k + uint(ix[0])];
                high[e] = w.x;
                low[e] = w.y;
            }
            for (ushort e = 0; e < b.get_capacity(); ++e) {
                if (!b.is_valid_element(e)) continue;
                const auto ix = b.get_multidimensional_index(e);
                const auto v = key(cache, block, tags[k + uint(ix[1])], donor);
                b[e] = v ? v[col + uint(ix[0])] : bfloat(0);
            }
            op.run(high, b, left);
            op.run(low, b, left);
            for (ushort e = 0; e < b.get_capacity(); ++e) {
                if (!b.is_valid_element(e)) continue;
                const auto ix = b.get_multidimensional_index(e);
                const auto v = key(cache, block, tags[k + uint(ix[1])], donor);
                b[e] = v ? v[col + 32 + uint(ix[0])] : bfloat(0);
            }
            op.run(high, b, right);
            op.run(low, b, right);
        }
        for (ushort e = 0; e < left.get_capacity(); ++e) {
            if (!left.is_valid_element(e)) continue;
            const auto ix = left.get_multidimensional_index(e);
            const uint base = ((head + uint(ix[1])) * 8 + group.z) * 514;
            scratch[base + col + uint(ix[0])] = left[e];
            scratch[base + col + 32 + uint(ix[0])] = right[e];
        }
    }
}

typedef decltype(ds41_split<false>) DS41SplitFn;
template [[host_name("deepseek41_decode_split")]] kernel DS41SplitFn ds41_split<false>;
template [[host_name("deepseek41_decode_bank_split")]] kernel DS41SplitFn ds41_split<true>;

kernel void deepseek41_decode_merge(
    constant ds41_decode::Params &p [[buffer(0)]], device const float *scratch [[buffer(1)]],
    device const float *sinks [[buffer(2)]], device const float *phases [[buffer(3)]],
    device atomic_uint *invalid [[buffer(4)]], device float *output [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint id [[thread_index_in_simdgroup]]) {
    using namespace ds41_decode;
    uint head = group.y * 64 + group.x, col = tid * 2;
    device const float *row = scratch + head * 8 * 514;
    float sink = sinks[group.x], total;
    float2 v;
    if (p.splits == 8) {
        v = merge_fixed<8>(row, col, sink, total);
    } else if (p.splits == 4) {
        v = merge_fixed<4>(row, col, sink, total);
    } else {
        float m = sink;
        for (uint i = 0; i < p.splits; ++i) m = max(m, row[i * 514 + 512]);
        // The scalar one-part fold has already accumulated the sink.
        total = p.splits == 1 ? 0.f : fast::exp(sink - m);
        v = 0.0f;
        for (uint i = 0; i < p.splits; ++i, row += 514) {
            float w = row[513] > 0 ? fast::exp(row[512] - m) : 0.0f;
            total = fma(row[513], w, total);
            v = fma(float2(row[col], row[col + 1]), float2(w), v);
        }
    }
    v = finish(v / total, phases + group.y * 64, col, !p.fused, !p.fused);
    threadgroup uint bad[8];
    bool fault = simd_any(!isfinite(sink) || !isfinite(total) || !all(isfinite(v)));
    if (!id) bad[sg] = fault;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_any(id < 8 && bad[id])) {
        if (!tid) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        v = 0.0f;
    }
    output[head * 512 + col] = v.x;
    output[head * 512 + col + 1] = v.y;
}

kernel void deepseek41_decode_dspark(
    constant uint2 &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
    device const bfloat *ring [[buffer(2)]], device const bfloat *block [[buffer(3)]],
    device const float *sinks [[buffer(4)]], device const float *phases [[buffer(5)]],
    device atomic_uint *invalid [[buffer(6)]], device float *output [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint id [[thread_index_in_simdgroup]]) {
    using namespace ds41_decode;
    threadgroup ulong tags[160];
    threadgroup float prob[16 * 160], denom[16];
    threadgroup atomic_uint failed;
    if (!tid) atomic_store_explicit(&failed, 0u, memory_order_relaxed);
    uint visible = min(p.x, 128u), count = visible + p.y;
    uint head = group.y * 64 + group.x * 16;
    if (tid < 160) {
        tags[tid] = tid < visible ? 18 + (p.x - visible + tid) % 128
                  : tid < count ? 2 + tid - visible : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Lane lane(id);
    if (sg < 5) {
        scores<float, true>(q + head * 512, ring, block, tags + sg * 32,
            p.y == 2 ? 2 : 1, sg * 32 < count, prob + sg * 32,
            160, count - min(count, sg * 32));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Two rows per SIMD group. Small reductions are sequential. Longer
    // rows sum groups of four keys per lane, then reduce the SIMD group.
    for (uint h = sg; h < 16; h += 8) {
        threadgroup float *w = prob + h * 160;
        float sink = sinks[group.x * 16 + h], m = sink;
        bool bad = !isfinite(sink);
        for (uint k = id; k < count; k += 32) {
            m = max(m, w[k]);
            bad |= !isfinite(w[k]);
        }
        m = simd_max(m);
        bad = simd_any(bad);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0;
        if (count <= 64) {
            for (uint k = id; k < count; k += 32) w[k] = precise::exp(w[k] - m);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (!id) for (uint k = 0; k < count; ++k) sum += w[k];
        } else {
            for (uint start = id * 4; start < count; start += 128) {
                for (uint k = start; k < min(start + 4, count); ++k) {
                    w[k] = precise::exp(w[k] - m);
                    sum += w[k];
                }
            }
            sum = simd_sum(sum);
        }
        if (!id) {
            denom[h] = sum + precise::exp(sink - m);
            if (bad) atomic_fetch_or_explicit(&failed, 1u << h, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto product_desc = matmul2d_descriptor(16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<product_desc, execution_simdgroup> product_op;
    auto product_a = product_op.get_left_input_cooperative_tensor<float, float, float>();
    auto product_b = product_op.get_right_input_cooperative_tensor<float, float, float>();
    auto left_product = product_op.get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(product_a)>, remove_addrspace_t<decltype(product_b)>, float>();
    auto right_product = product_op.get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(product_a)>, remove_addrspace_t<decltype(product_b)>, float>();
    draft_product(product_op, product_a, product_b, left_product,
                  prob, tags, ring, block, sg * 64, count);
    draft_product(product_op, product_a, product_b, right_product,
                  prob, tags, ring, block, sg * 64 + 32, count);
    // Every probability reader finishes before this buffer is reused.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tile[2][16];
    for (uint part = 0; part < 2; ++part) {
        const uint col = sg * 64 + 32 * part;
        thread auto &product = part ? right_product : left_product;
        // Eight SIMD groups fit eight 8x32 F32 handoffs into prob's 10KiB.
        // Two head halves preserve the original paired rounding and RoPE.
        for (uint head_half = 0; head_half < 2; ++head_half) {
            for (ushort e = 0; e < product.get_capacity(); ++e) {
                if (!product.is_valid_element(e)) continue;
                const auto ix = product.get_multidimensional_index(e);
                if (uint(ix[1]) / 8 == head_half)
                    prob[sg * 256 + (uint(ix[1]) & 7) * 32 + uint(ix[0])] = product[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = 0; e < 16; e += 2) {
                const uint h = lane.r(e), c = lane.c(e);
                if (h / 8 != head_half) continue;
                const uint at = sg * 256 + (h & 7) * 32 + c;
                float2 v = float2(prob[at], prob[at + 1]) / denom[h];
                v = finish(v, phases + group.y * 64, col + c, true, true);
                if (!all(isfinite(v))) atomic_fetch_or_explicit(&failed, 1u << h, memory_order_relaxed);
                tile[part][e] = v.x;
                tile[part][e + 1] = v.y;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = atomic_load_explicit(&failed, memory_order_relaxed);
    if (mask && !tid) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    for (uint part = 0; part < 2; ++part) {
        for (uint e = 0; e < 16; ++e) {
            uint h = lane.r(e);
            uint index = (head + h) * 512 + sg * 64 + 32 * part + lane.c(e);
            output[index] = (mask & (1u << h)) ? 0.0f : tile[part][e];
        }
    }
}

// A compiled verify region has more than six rows. Keep one running
// softmax per SIMD group. The one-part case includes the sink in the
// first fold; longer compressed prefixes use the ordinary merge pass.
template<bool Bank>
kernel void ds41_region(
    constant ds41_decode::Params &p [[buffer(0)]], device const bfloat *q [[buffer(1)]],
    device const bfloat *cache [[buffer(2)]], device const bfloat *block [[buffer(3)]],
    device const int *ids [[buffer(4)]], device float *scratch [[buffer(5)]],
    device const float *sinks [[buffer(6)]],
    device const bfloat *bank [[buffer(7)]], constant uint &bank_rows [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using namespace ds41_decode;
    device const bfloat *donor = Bank ? bank : nullptr;
    const uint extra = Bank ? bank_rows : 0;
    const uint head = group.y * 64 + group.x;
    const uint end = p.start + group.y + 1;
    const uint width = min(end, 128u);
    const uint step = (width + p.k + extra + p.splits - 1) / p.splits;
    const uint limit = min(width + p.k + extra, (group.z + 1) * step);
    float4 query[4], acc[4] = {};
    for (uint j = 0; j < 4; ++j)
        query[j] = float4(*(device const packed_bfloat4 *)(q + head * 512 + lane * 16 + 4 * j));
    float peak = -INFINITY, sum = 0;
    for (uint t = group.z * step + sg; t < limit; t += 8) {
        const ulong tag = select_key(p, ids, group.y, end, width, t, extra);
        if (tag < 2) {
            if (tag) sum = NAN; // Preserve malformed picks through the merge.
            continue;
        }
        device const bfloat *row = key(cache, block, tag, donor) + lane * 16;
        float4 x[4];
        float dot = 0;
        for (uint j = 0; j < 4; ++j) {
            x[j] = float4(*(device const packed_bfloat4 *)(row + 4 * j));
            for (uint e = 0; e < 4; ++e) dot = fma(query[j][e], x[j][e], dot);
        }
        const float score = simd_sum(dot) * scale;
        const float m = max(peak, score);
        const float corr = fast::exp(peak - m), w = fast::exp(score - m);
        sum = isfinite(score) ? fma(sum, corr, w) : NAN;
        for (uint j = 0; j < 4; ++j) acc[j] = fma(acc[j], float4(corr), x[j] * w);
        peak = m;
    }
    threadgroup float4 values[8 * 128];
    threadgroup float2 stats[8];
    for (uint j = 0; j < 4; ++j) values[tid * 4 + j] = acc[j];
    if (!lane) stats[sg] = float2(peak, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool single = p.splits == 1;
    const float sink = single ? sinks[group.x] : -INFINITY;
    float m = sink;
    for (uint i = 0; i < 8; ++i) m = max(m, stats[i].x);
    float total = single ? fast::exp(sink - m) : 0.f;
    float2 value = 0.f;
    for (uint i = 0; i < 8; ++i) {
        const float w = stats[i].y > 0 ? fast::exp(stats[i].x - m) : 0.f;
        total = fma(stats[i].y, w, total);
        const float4 v = values[i * 128 + tid / 2];
        value = fma((tid & 1) ? v.zw : v.xy, float2(w), value);
    }
    const uint col = tid * 2;
    const uint offset = (head * 8 + group.z) * 514;
    scratch[offset + col] = value.x;
    scratch[offset + col + 1] = value.y;
    if (!tid) {
        scratch[offset + 512] = m;
        scratch[offset + 513] = total;
    }
}

typedef decltype(ds41_region<false>) DS41RegionFn;
template [[host_name("deepseek41_decode_region")]] kernel DS41RegionFn ds41_region<false>;
template [[host_name("deepseek41_decode_bank_region")]] kernel DS41RegionFn ds41_region<true>;
