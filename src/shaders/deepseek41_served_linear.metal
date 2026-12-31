#include <metal_stdlib>
using namespace metal;
#ifndef MLX_DEEPSEEK41_ACTIVATION_QUANT
#include "deepseek41_activation_quant.h"
#endif
#ifndef MLX_DEEPSEEK41_EXPAND_ONE
#include "deepseek41_expand_one.h"
#endif

struct DS41ServedLinearDims {
    uint rows, columns;
};

inline float ds41_linear_round(float value) {
    const uint bits = as_type<uint>(value);
    const uint bias = 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>((bits + bias) & 0xffff0000u);
}

// Each fragment lies wholly inside one 32-value power-of-two scale block.
// With the scale already in w, keep the same fragment boundaries and fold
// order. Packed loads also admit views starting on a single float boundary.
inline float4 ds41_linear_unpack(packed_float4 w) { return float4(w); }
inline float4 ds41_linear_unpack(packed_ushort4 w) { return as_type<float4>(uint4(ushort4(w)) << 16); }

// Each 32-weight block has one scale; decode before FMA, never after
// the dot (the latter can overflow even when all products are finite).
inline float4 ds41_mx_unpack(uchar4 codes, uint scale) {
    const ushort4 raw = ushort4(codes);
    const half4 small = as_type<half4>(((raw & ushort4(127)) << 7) | ((raw & ushort4(128)) << 8));
    return float4(small) * as_type<float>((scale + 8u) << 23);
}

// The same four codes without their scale, two at a time as halves. A sum of
// their products, scaled once, has the bits of the sum of scaled products:
// both differ by a power of two, and no input exceeds 2^122.
inline float4 ds41_mx_codes(uint codes) {
    const half2 even = as_type<half2>(((codes & 0x007f007fu) << 7) | ((codes & 0x00800080u) << 8));
    const half2 odd = as_type<half2>(((codes >> 1) & 0x3f803f80u) | (codes & 0x80008000u));
    return float4(even.x, odd.x, even.y, odd.y);
}
inline float ds41_mx_scale(uint scale) { return as_type<float>((scale + 8u) << 23); }

// One SIMD per block. Use the decode path itself to reject any inexact
// element, including an unrepresentable subnormal or a lost sign of zero.
inline void ds41_pack_weight(uint bits, device uchar *packed, device atomic_uint *failed,
                             uint i, uint count, uint lane) {
    const uint v = bits & 0x7fffffffu;
    const uint peak = simd_max(v);
    const int s = peak == 0 ? 127 : int(peak >> 23) - 8 + int((peak & 0x7fffffu) > 0x600000u);
    const int e = int(v >> 23) - s;
    const uint frac = (v >> 20) & 7;
    const uint mag = !v ? 0 : e >= -6 ? (uint(e + 7) << 3) + frac
        : e >= -9 ? (8u + frac) >> uint(-6 - e) : 127u;
    const uchar code = uchar(mag | ((bits >> 24) & 128u));
    const uint restored = as_type<uint>(ds41_mx_unpack(uchar4(code), uint(clamp(s, 10, 246))).x);
    const bool bad = simd_any(s < 10 || s > 246 || mag >= 127 || restored != bits);
    if (lane == 0) {
        if (bad) atomic_store_explicit(failed, 1u, memory_order_relaxed);
        packed[count + i / 32] = uchar(s);
    }
    packed[i] = code;
}

kernel void deepseek41_served_linear_pack(
        device const uint *src [[buffer(0)]],
        device ushort *dense [[buffer(1)]],
        device uchar *packed [[buffer(2)]],
        device atomic_uint *failed [[buffer(3)]],
        uint i [[thread_position_in_grid]],
        uint count [[threads_per_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint bits = src[i];
    ds41_pack_weight(bits, packed, failed, i, count, lane);
    dense[i] = ushort(bits >> 16);
}

kernel void deepseek41_served_linear_pack_grouped(
        device const ushort *src [[buffer(0)]],
        device uchar *packed [[buffer(2)]],
        device atomic_uint *failed [[buffer(3)]],
        uint i [[thread_position_in_grid]],
        uint count [[threads_per_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_pack_weight(uint(src[i]) << 16, packed, failed, i, count, lane);
}

template<uint Packs, uint Width, uint Capacity, typename X>
inline void ds41_linear_accumulate(device const X *x,
                                   thread const float4 (&weights)[Packs],
                                   uint rows, thread float (&acc)[Capacity], float scale = 1.0f) {
    #pragma unroll
    for (uint r = 0; r < Capacity; ++r) {
        if (r < rows) {
            float dot = 0.0f;
            #pragma unroll
            for (uint p = 0; p < Packs; ++p) {
                const float4 a = ds41_linear_unpack(x[r * (Width / 4) + p]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) dot = fma(a[i], weights[p][i], dot);
            }
            acc[r] = fma(dot, scale, acc[r]);
        }
    }
}

template<uint Packs, uint Width, typename W, uint Capacity>
inline void ds41_linear_fragment(device const packed_float4 *x,
                                 device const W *w,
                                 uint rows, thread float (&acc)[Capacity]) {
    float4 weights[Packs];
    #pragma unroll
    for (uint p = 0; p < Packs; ++p) weights[p] = ds41_linear_unpack(w[p]);
    ds41_linear_accumulate<Packs, Width>(x, weights, rows, acc);
}

// Q-A and KV: twenty independent 256-element sums per column. The last
// fold is serial in ascending K, not a second SIMD reduction.
template<typename W, bool Narrow, uint FixedRows = 0>
inline void ds41_input_column(DS41ServedLinearDims dims,
                              device const packed_float4 *x, device const W *w,
                              device float *out, uint column, uint simd, uint lane,
                              threadgroup float (*partial)[20]) {
    constexpr uint Capacity = FixedRows ? FixedRows : 6;
    const uint rows = FixedRows ? FixedRows : dims.rows;
    const uint tid = simd * 32 + lane;
    float acc[Capacity] = {};
    if constexpr (sizeof(W) == 1) {
        const uint i = column * 5120 + tid * 8;
        const uint2 code = *reinterpret_cast<device const uint2 *>(w + i);
        const uint scale = w[dims.columns * 5120 + i / 32];
        const float4 weights[2] = {ds41_mx_codes(code.x), ds41_mx_codes(code.y)};
        ds41_linear_accumulate<2, 5120>(x + tid * 2, weights, rows, acc, ds41_mx_scale(scale));
    } else {
        ds41_linear_fragment<2, 5120>(x + tid * 2, w + column * 1280 + tid * 2, rows, acc);
    }
    #pragma unroll
    for (uint r = 0; r < Capacity; ++r) {
        if (r < rows) {
            const float sum = simd_sum(acc[r]);
            if (lane == 0) partial[r][simd] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows) {
        float sum = 0.0f;
        for (uint i = 0; i < 20; ++i) sum += partial[tid][i];
        out[tid * dims.columns + column] = Narrow ? ds41_linear_round(sum) : sum;
    }
}

template<typename W, bool Narrow, uint FixedRows = 0>
kernel void ds41_linear_input(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint column [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[FixedRows ? FixedRows : 6][20];
    ds41_input_column<W, Narrow, FixedRows>(dims, x, w, out, column, simd, lane, partial);
}

// Join the column grid, not the weights: each scale plane immediately
// follows that bank's codes. Preserve the original SIMD and serial folds.
template<uint Rows>
kernel void ds41_linear_pair(
        device const packed_float4 *x [[buffer(0)]],
        device const uchar *qa [[buffer(1)]], device const uchar *kv [[buffer(2)]],
        device float *raw [[buffer(3)]], uint col [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[Rows][20];
    const bool query = col < 1280;
    const DS41ServedLinearDims dims = {Rows, query ? 1280u : 512u};
    const uint offset = query ? 0 : 1280;
    // Two contiguous planes, not interleaved rows.
    ds41_input_column<uchar, true, Rows>(dims, x, query ? qa : kv, raw + offset * Rows,
                                         col - offset, simd, lane, partial);
}

template [[host_name("deepseek41_served_linear_pair_one")]]
kernel decltype(ds41_linear_pair<1>) ds41_linear_pair<1>;
template [[host_name("deepseek41_served_linear_pair_two")]]
kernel decltype(ds41_linear_pair<2>) ds41_linear_pair<2>;
template [[host_name("deepseek41_served_linear_pair_three")]]
kernel decltype(ds41_linear_pair<3>) ds41_linear_pair<3>;
template [[host_name("deepseek41_served_linear_pair_four")]]
kernel decltype(ds41_linear_pair<4>) ds41_linear_pair<4>;
template [[host_name("deepseek41_served_linear_pair_five")]]
kernel decltype(ds41_linear_pair<5>) ds41_linear_pair<5>;
template [[host_name("deepseek41_served_linear_pair_six")]]
kernel decltype(ds41_linear_pair<6>) ds41_linear_pair<6>;

template [[host_name("deepseek41_served_linear_input")]]
kernel void ds41_linear_input<packed_float4, true>(
    constant DS41ServedLinearDims &, device const packed_float4 *,
    device const packed_float4 *, device float *, uint, uint, uint);
template [[host_name("deepseek41_served_linear_control")]]
kernel void ds41_linear_input<packed_ushort4, true>(
    constant DS41ServedLinearDims &, device const packed_float4 *,
    device const packed_ushort4 *, device float *, uint, uint, uint);
template [[host_name("deepseek41_served_linear_input_mx")]]
kernel decltype(ds41_linear_input<uchar, true>) ds41_linear_input<uchar, true>;
template [[host_name("deepseek41_served_linear_pool")]]
kernel void ds41_linear_input<packed_ushort4, false>(
    constant DS41ServedLinearDims &, device const packed_float4 *,
    device const packed_ushort4 *, device float *, uint, uint, uint);

// Match the singleton QMV fold: eight consecutive FMAs per lane and
// 256 elements per step. Decode each scaled fragment once for all rows.
template<uint Rows>
inline void ds41_engram_column(DS41ServedLinearDims dims, device const packed_float4 *x,
                               device const uchar *w, device float *out, uint col, uint lane) {
    constexpr uint width = 6144;
    float sum[Rows] = {};
    for (uint k = lane * 8; k < width; k += 256) {
        const uint i = col * width + k;
        const uint2 pair = *reinterpret_cast<device const uint2 *>(w + i);
        const uint scale = w[dims.columns * width + i / 32];
        const float4 weights[2] = {ds41_mx_codes(pair.x), ds41_mx_codes(pair.y)};
        ds41_linear_accumulate<2, width>(x + k / 4, weights, Rows, sum, ds41_mx_scale(scale));
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float result = simd_sum(sum[r]);
        if (lane == 0) out[r * dims.columns + col] = float(bfloat(result));
    }
}

template<uint Rows>
kernel void ds41_linear_engram(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const uchar *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_engram_column<Rows>(dims, x, w, out, group * 2 + simd, lane);
}

template [[host_name("deepseek41_served_linear_engram_one")]]
kernel decltype(ds41_linear_engram<1>) ds41_linear_engram<1>;
template [[host_name("deepseek41_served_linear_engram_two")]]
kernel decltype(ds41_linear_engram<2>) ds41_linear_engram<2>;
template [[host_name("deepseek41_served_linear_engram_three")]]
kernel decltype(ds41_linear_engram<3>) ds41_linear_engram<3>;
template [[host_name("deepseek41_served_linear_engram_four")]]
kernel decltype(ds41_linear_engram<4>) ds41_linear_engram<4>;
template [[host_name("deepseek41_served_linear_engram_five")]]
kernel decltype(ds41_linear_engram<5>) ds41_linear_engram<5>;
template [[host_name("deepseek41_served_linear_engram_six")]]
kernel decltype(ds41_linear_engram<6>) ds41_linear_engram<6>;

// Outside the fused decode block, each lane accumulates eight dot4s
// before adding to the running sum. The tiny index projection gets a
// whole SIMD per head; standalone KV shares it between two columns.
kernel void deepseek41_served_linear_wide_control(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const packed_ushort4 *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 grid [[threadgroups_per_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint lanes = dims.columns == 32 ? 32 : 16;
    const uint column = group.x * (32 / lanes) + lane / lanes;
    const uint stripe = lane % lanes;
    const uint tile = (dims.rows + grid.y - 1) / grid.y;
    const uint first = group.y * tile;
    const uint count = min(tile, dims.rows - first);
    w += column * 1280;
    x += first * 1280;
    float sums[5] = {};
    for (uint base = stripe; base < 1280; base += 8 * lanes) {
        float4 weights[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j)
            weights[j] = ds41_linear_unpack(w[base + j * lanes]);
        #pragma unroll
        for (uint r = 0; r < 5; ++r) {
            if (r < count) {
                float chunk = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8; ++j)
                    chunk += dot(weights[j], float4(x[r * 1280 + base + j * lanes]));
                sums[r] += chunk;
            }
        }
    }
    for (uint r = 0; r < count; ++r) {
        float sum = sums[r];
        for (ushort delta = lanes / 2; delta; delta >>= 1)
            sum += simd_shuffle_xor(sum, delta);
        if (stripe == 0)
            out[(first + r) * dims.columns + column] = ds41_linear_round(sum);
    }
}

// Q-B uses a half SIMD per column; O-B uses the full SIMD. Accumulate the
// ordered 16-wide dots locally across K before combining lanes.
template<typename W, uint Width, uint Lanes, bool MX, uint FixedRows, bool Expand, typename X>
inline void ds41_striped(DS41ServedLinearDims dims,
        device const X *x, device const W *w, device float *out,
        uint group, uint simd, uint lane, DS41ExpandOne hc) {
    const uint tid = group * 128 + simd * 32 + lane;
    const uint column = tid / Lanes;
    const uint stripe = lane % Lanes;
    constexpr uint Capacity = FixedRows ? FixedRows : 6;
    const uint rows = FixedRows ? FixedRows : dims.rows;
    float acc[Capacity] = {};
    w += column * (Width / 4);
    for (uint p = stripe * 4; p < Width / 4; p += Lanes * 4) {
        if constexpr (MX) {
            const device uchar *scales = reinterpret_cast<device const uchar *>(
                w + (dims.columns - column) * (Width / 4));
            const uint scale = scales[column * (Width / 32) + p / 8];
            // The opaque packed allocation and each 16-code fragment are aligned.
            const uint4 codes = *reinterpret_cast<device const uint4 *>(w + p);
            float4 weights[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                weights[i] = ds41_mx_codes(codes[i]);
            ds41_linear_accumulate<4, Width>(x + p, weights, rows, acc, ds41_mx_scale(scale));
        } else {
            ds41_linear_fragment<4, Width>(x + p, w + p, rows, acc);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Capacity; ++r) {
        if (r < rows) {
            float sum = acc[r];
            if (Lanes == 16) {
                #pragma unroll
                for (ushort distance = 8; distance > 0; distance >>= 1)
                    sum += simd_shuffle_xor(sum, distance);
            } else {
                sum = simd_sum(sum);
            }
            if (stripe == 0) {
                const float update = ds41_linear_round(sum);
                out[r * dims.columns + column] = update;
                if constexpr (Expand) hc.store(r, column, dims.columns, update);
            }
        }
    }
}

template<typename W, uint Width, uint Lanes, bool MX = false, uint FixedRows = 0, typename X = packed_float4>
kernel void ds41_linear_striped(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const X *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    if constexpr (FixedRows == 6) {
        // Two physical SIMD groups per logical stripe, with disjoint rows.
        const uint row = (simd % 2) * 3;
        const uint stripe = (group * 4 + simd) / 2;
        ds41_striped<W, Width, Lanes, MX, 3, false>(
            dims, x + row * (Width / 4), w, out + row * dims.columns,
            stripe / 4, stripe % 4, lane, {});
    } else {
        ds41_striped<W, Width, Lanes, MX, FixedRows, false>(dims, x, w, out, group, simd, lane, {});
    }
}

// Packed O-A already rounded the handoff. For two rows on M5 Ultra,
// schedule two columns per group while retaining one SIMD per column.
kernel void deepseek41_served_linear_output_mid_two(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_ushort4 *x [[buffer(1)]],
        device const uint *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    // ds41_striped addresses columns in logical groups of four.
    const uint column = group * 2 + simd;
    ds41_striped<uint, 8192, 32, true, 2, false>(
        dims, x, w, out, column / 4, column % 4, lane, {});
}

// More than six rows: neighbouring SIMD groups compute some of the rows each,
// all from the same columns. They run at the same time, so that the memory
// delivers the weights once. A row never depends on how they are divided.
kernel void deepseek41_served_linear_input_mx_joint(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const uchar *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[6][20];
    const uint first = tile.x * 6;
    const DS41ServedLinearDims part = {min(6u, dims.rows - first), dims.columns};
    ds41_input_column<uchar, true>(part, x + first * 1280, w, out + first * dims.columns, tile.y,
                                   simd, lane, partial);
}

kernel void deepseek41_served_linear_engram_joint(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const uchar *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint first = tile.x * 3, col = tile.y * 2 + simd;
    x += first * 1536;
    out += first * dims.columns;
    switch (min(3u, dims.rows - first)) {
        case 1: ds41_engram_column<1>(dims, x, w, out, col, lane); break;
        case 2: ds41_engram_column<2>(dims, x, w, out, col, lane); break;
        default: ds41_engram_column<3>(dims, x, w, out, col, lane); break;
    }
}

// Two stripes per group, each with one SIMD for every four rows.
template<uint Width, uint Lanes, typename X>
kernel void ds41_striped_joint(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const X *x [[buffer(1)]],
        device const uint *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint parts = (dims.rows + 3) / 4;
    const uint first = simd % parts * 4, stripe = group * 2 + simd / parts;
    x += first * (Width / 4);
    out += first * dims.columns;
    switch (min(4u, dims.rows - first)) {
        case 1: ds41_striped<uint, Width, Lanes, true, 1, false>(dims, x, w, out, stripe / 4, stripe % 4, lane, {}); break;
        case 2: ds41_striped<uint, Width, Lanes, true, 2, false>(dims, x, w, out, stripe / 4, stripe % 4, lane, {}); break;
        case 3: ds41_striped<uint, Width, Lanes, true, 3, false>(dims, x, w, out, stripe / 4, stripe % 4, lane, {}); break;
        default: ds41_striped<uint, Width, Lanes, true, 4, false>(dims, x, w, out, stripe / 4, stripe % 4, lane, {}); break;
    }
}
template [[host_name("deepseek41_served_linear_query_mx_joint")]]
kernel decltype(ds41_striped_joint<1280, 16, packed_float4>) ds41_striped_joint<1280, 16, packed_float4>;
template [[host_name("deepseek41_served_linear_output_mid_joint")]]
kernel decltype(ds41_striped_joint<8192, 32, packed_ushort4>) ds41_striped_joint<8192, 32, packed_ushort4>;

kernel void deepseek41_served_linear_output_mx_one_expand(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const uint *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        device const float *residual [[buffer(4)]],
        device const float *post [[buffer(5)]],
        device const float *comb [[buffer(6)]],
        device float *stream [[buffer(7)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_striped<uint, 8192, 32, true, 1, true>(dims, x, w, out, group, simd, lane,
                                               {residual, post, comb, stream});
}

template [[host_name("deepseek41_served_linear_query")]]
kernel decltype(ds41_linear_striped<packed_float4, 1280, 16>)
    ds41_linear_striped<packed_float4, 1280, 16>;
template [[host_name("deepseek41_served_linear_query_bf16")]]
kernel decltype(ds41_linear_striped<packed_ushort4, 1280, 16>)
    ds41_linear_striped<packed_ushort4, 1280, 16>;
template [[host_name("deepseek41_served_linear_output")]]
kernel decltype(ds41_linear_striped<packed_float4, 8192, 32>)
    ds41_linear_striped<packed_float4, 8192, 32>;
template [[host_name("deepseek41_served_linear_output_bf16")]]
kernel decltype(ds41_linear_striped<packed_ushort4, 8192, 32>)
    ds41_linear_striped<packed_ushort4, 8192, 32>;
template [[host_name("deepseek41_served_linear_query_mx")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true>) ds41_linear_striped<uint, 1280, 16, true>;
template [[host_name("deepseek41_served_linear_output_mx")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true>) ds41_linear_striped<uint, 8192, 32, true>;

// Plain decode needs only one live accumulator. Keep the same ordered
// reductions as the dynamic multirow path, including the final BF16 store.
template [[host_name("deepseek41_served_linear_input_mx_one")]]
kernel decltype(ds41_linear_input<uchar, true, 1>) ds41_linear_input<uchar, true, 1>;
template [[host_name("deepseek41_served_linear_query_mx_one")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, 1>)
    ds41_linear_striped<uint, 1280, 16, true, 1>;
template [[host_name("deepseek41_served_linear_output_mx_one")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 1>)
    ds41_linear_striped<uint, 8192, 32, true, 1>;

template [[host_name("deepseek41_served_linear_input_mx_two")]]
kernel decltype(ds41_linear_input<uchar, true, 2>) ds41_linear_input<uchar, true, 2>;
template [[host_name("deepseek41_served_linear_input_mx_three")]]
kernel decltype(ds41_linear_input<uchar, true, 3>) ds41_linear_input<uchar, true, 3>;
template [[host_name("deepseek41_served_linear_input_mx_four")]]
kernel decltype(ds41_linear_input<uchar, true, 4>) ds41_linear_input<uchar, true, 4>;
template [[host_name("deepseek41_served_linear_input_mx_five")]]
kernel decltype(ds41_linear_input<uchar, true, 5>) ds41_linear_input<uchar, true, 5>;
template [[host_name("deepseek41_served_linear_input_mx_six")]]
kernel decltype(ds41_linear_input<uchar, true, 6>) ds41_linear_input<uchar, true, 6>;

template [[host_name("deepseek41_served_linear_query_mx_two")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, 2>) ds41_linear_striped<uint, 1280, 16, true, 2>;
template [[host_name("deepseek41_served_linear_query_mx_three")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, 3>) ds41_linear_striped<uint, 1280, 16, true, 3>;
template [[host_name("deepseek41_served_linear_query_mx_four")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, 4>) ds41_linear_striped<uint, 1280, 16, true, 4>;
template [[host_name("deepseek41_served_linear_query_mx_five")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, 5>) ds41_linear_striped<uint, 1280, 16, true, 5>;
template [[host_name("deepseek41_served_linear_query_mx_six")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, 6>) ds41_linear_striped<uint, 1280, 16, true, 6>;
template [[host_name("deepseek41_served_linear_output_mx_two")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 2>) ds41_linear_striped<uint, 8192, 32, true, 2>;
template [[host_name("deepseek41_served_linear_output_mx_three")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 3>) ds41_linear_striped<uint, 8192, 32, true, 3>;
template [[host_name("deepseek41_served_linear_output_mx_four")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 4>) ds41_linear_striped<uint, 8192, 32, true, 4>;
template [[host_name("deepseek41_served_linear_output_mx_five")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 5>) ds41_linear_striped<uint, 8192, 32, true, 5>;
template [[host_name("deepseek41_served_linear_output_mx_six")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 6>) ds41_linear_striped<uint, 8192, 32, true, 6>;
template [[host_name("deepseek41_served_linear_output_mid_four")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 4, packed_ushort4>)
    ds41_linear_striped<uint, 8192, 32, true, 4, packed_ushort4>;
template [[host_name("deepseek41_served_linear_output_mid_five")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 5, packed_ushort4>)
    ds41_linear_striped<uint, 8192, 32, true, 5, packed_ushort4>;
template [[host_name("deepseek41_served_linear_output_mid_six")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, 6, packed_ushort4>)
    ds41_linear_striped<uint, 8192, 32, true, 6, packed_ushort4>;

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

inline void ds41_store_query_pair(float acc, device const float *phases,
                                  device bfloat *query, uint col, uint lane) {
    const float x = ds41_linear_round(acc), y = simd_shuffle_xor(x, ushort(16));
    if (lane == 0) {
        const uint i = col % 512;
        if (i >= 448) {
            const float c = phases[i - 448], s = phases[i - 447];
            query[col] = bfloat(fma(x, c, -y * s));
            query[col + 1] = bfloat(fma(x, s, y * c));
        } else {
            query[col] = bfloat(x);
            query[col + 1] = bfloat(y);
        }
    }
}

// One half-SIMD per Q-B column. At even widths distribute the rows
// between two SIMD groups, without partitioning any reduction.
template<uint Rows>
kernel void ds41_verify_query(
        device const packed_float4 *latent [[buffer(0)]],
        device const float *phases [[buffer(1)]],
        device const uint4 *bank [[buffer(2)]],
        device bfloat *query [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint parts = Rows % 2 == 0 ? 2 : 1;
    constexpr uint count = Rows / parts;
    const uint col = ((group * 4 + simd) / parts) * 2 + lane / 16;
    const uint first = (simd % parts) * count;
    const device uchar *scales = reinterpret_cast<device const uchar *>(bank + 32768 * 80);
    float acc[count] = {};
    for (uint t = lane % 16; t < 80; t += 16) {
        const uint4 words = bank[col * 80 + t];
        const uint scale = scales[col * 40 + t / 2];
        float4 weights[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            weights[j] = ds41_mx_codes(words[j]);
        ds41_linear_accumulate<4, 1280>(latent + first * 320 + t * 4, weights, count, acc,
                                        ds41_mx_scale(scale));
    }
    #pragma unroll
    for (uint r = 0; r < count; ++r) {
        float sum = acc[r];
        for (ushort i = 8; i; i >>= 1) sum += simd_shuffle_xor(sum, i);
        const uint row = first + r;
        ds41_store_query_pair(sum, phases + row * 64, query + row * 32768, col, lane);
    }
}

template [[host_name("deepseek41_served_verify_query_two")]]
kernel decltype(ds41_verify_query<2>) ds41_verify_query<2>;
template [[host_name("deepseek41_served_verify_query_three")]]
kernel decltype(ds41_verify_query<3>) ds41_verify_query<3>;
template [[host_name("deepseek41_served_verify_query_four")]]
kernel decltype(ds41_verify_query<4>) ds41_verify_query<4>;
template [[host_name("deepseek41_served_verify_query_five")]]
kernel decltype(ds41_verify_query<5>) ds41_verify_query<5>;
template [[host_name("deepseek41_served_verify_query_six")]]
kernel decltype(ds41_verify_query<6>) ds41_verify_query<6>;

inline void ds41_project_rotated_query(
        threadgroup const float4 *cache, device const float *phases,
        device const uint4 *bank, device bfloat *query,
        uint group, uint groups, uint lane, uint tid) {
    constexpr uint threads = 256;
    // One half-SIMD per column, five ordered 256-value blocks. Pair
    // adjacent columns only after each projection has rounded to BF16.
    const uint stripe = lane % 16;
    const device uchar *scales = reinterpret_cast<device const uchar *>(bank + 32768 * 80);
    for (uint col = group * (threads / 16) + tid / 16; col < 32768;
         col += groups * (threads / 16)) {
        const device uint4 *codes = bank + col * 80;
        float acc = 0;
        #pragma unroll
        for (uint d = 0; d < 5; ++d) {
            const uint t = stripe + d * 16;
            const uint4 words = codes[t];
            const uint scale = scales[col * 40 + t / 2];
            float part = 0;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float4 a = cache[t * 4 + j];
                const float4 w = ds41_mx_codes(words[j]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) part = fma(a[i], w[i], part);
            }
            acc = fma(part, ds41_mx_scale(scale), acc);
        }
        for (ushort i = 8; i; i >>= 1) acc += simd_shuffle_xor(acc, i);
        ds41_store_query_pair(acc, phases, query, col, lane);
    }
}

// Group zero owns the complete KV window. Each other group reconstructs
// Q-A norm locally and streams a disjoint stripe of Q-B. No inter-group
// producer/consumer edge: only group one also publishes the indexer input.
template<bool project>
kernel void ds41_linear_heads_one(
        device const float *raw [[buffer(0)]],
        device const float *qa_norm [[buffer(1)]],
        device const float *kv_norm [[buffer(2)]],
        device const float *phases [[buffer(3)]],
        device const uint4 *bank [[buffer(4)]],
        device packed_float4 *latent [[buffer(5)]],
        device bfloat *query [[buffer(6)]],
        device ushort *window [[buffer(7)]],
        device atomic_uint *invalid [[buffer(8)]],
        constant DeepSeek41ActivationQuantParams &params [[buffer(9)]],
        constant float &eps [[buffer(10)]],
        uint2 loc [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint threads = 256;
    const uint tid = sg * 32 + lane;
    const uint group = loc.x, row = loc.y;
    phases += row * 64;
    threadgroup float sums[16];
    threadgroup float4 cache[320];
    if (group == 0) {
        // KV uses the strided norm: 16 ordered partials of 32 values.
        const device float *kv = raw + params.rows * 1280 + row * 512;
        window += row * 512;
        for (uint i = tid; i < 512; i += threads) {
            const float x = kv[i];
            const float sum = simd_sum(fma(x, x, 0.0f));
            if (lane == 0) sums[i / 32] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss = 0;
        for (uint i = 0; i < 16; ++i) ss += sums[i];
        const float inv = precise::rsqrt(ss / 512.f + eps);
        const uint i = tid * 2;
        float2 v;
        for (uint j = 0; j < 2; ++j) {
            const bfloat unit = bfloat(kv[i + j] * inv);
            v[j] = float(bfloat(float(unit) * float(bfloat(kv_norm[i + j]))));
        }
        if (i >= 448) {
            const float c = phases[i - 448], s = phases[i - 447];
            v = float2(fma(v.x, c, -v.y * s), fma(v.x, s, v.y * c));
        }
        window[i] = as_type<ushort>(bfloat(v.x));
        window[i + 1] = as_type<ushort>(bfloat(v.y));
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint k = tid; k < 512; k += threads) {
            aq_group<0, true>(params, window, window, nullptr, nullptr, invalid,
                              uint2(k / 32, 0), lane);
        }
        return;
    }
    // Q-A norm: five SIMD groups of eight consecutive values per lane.
    raw += row * 1280;
    latent += row * 320;
    if (tid < 160) {
        float ss = 0;
        for (uint i = 0; i < 8; ++i) {
            const float v = raw[tid * 8 + i];
            ss = fma(v, v, ss);
        }
        const float sum = simd_sum(ss);
        if (lane == 0) sums[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (uint i = 0; i < 5; ++i) ss += sums[i];
    const float inv = precise::rsqrt(ss / 1280.f + eps);
    for (uint i = tid; i < 320; i += threads) {
        float4 v;
        for (uint j = 0; j < 4; ++j) {
            const uint k = i * 4 + j;
            const bfloat unit = bfloat(raw[k] * inv);
            v[j] = float(bfloat(float(unit) * float(bfloat(qa_norm[k]))));
        }
        cache[i] = v;
        if (group == 1) latent[i] = packed_float4(v);
    }
    // A two-group launch can publish the window and latent alone.
    if (!project) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ds41_project_rotated_query(cache, phases, bank, query, group - 1, grid.x - 1, lane, tid);
}

template [[host_name("deepseek41_served_linear_heads_one")]]
kernel decltype(ds41_linear_heads_one<true>) ds41_linear_heads_one<true>;
template [[host_name("deepseek41_served_early_latent")]]
kernel decltype(ds41_linear_heads_one<false>) ds41_linear_heads_one<false>;

kernel void deepseek41_served_rotated_query(
        device const packed_float4 *latent [[buffer(0)]],
        device const float *phases [[buffer(1)]],
        device const uint4 *bank [[buffer(2)]],
        device bfloat *query [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint threads = 256;
    const uint tid = sg * 32 + lane;
    threadgroup float4 cache[320];
    for (uint i = tid; i < 320; i += threads) cache[i] = float4(latent[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ds41_project_rotated_query(cache, phases, bank, query, group, groups, lane, tid);
}
