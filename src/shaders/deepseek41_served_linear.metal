#include <metal_stdlib>
using namespace metal;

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

template<uint Packs, uint Width, uint Capacity>
inline void ds41_linear_accumulate(device const packed_float4 *x,
                                   thread const float4 (&weights)[Packs],
                                   uint rows, thread float (&acc)[Capacity]) {
    #pragma unroll
    for (uint r = 0; r < Capacity; ++r) {
        if (r < rows) {
            float dot = 0.0f;
            #pragma unroll
            for (uint p = 0; p < Packs; ++p) {
                const float4 a = float4(x[r * (Width / 4) + p]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) dot = fma(a[i], weights[p][i], dot);
            }
            acc[r] += dot;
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
template<typename W, bool Narrow, bool Single = false>
kernel void ds41_linear_input(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint column [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint Capacity = Single ? 1 : 6;
    const uint rows = Single ? 1 : dims.rows;
    threadgroup float partial[Capacity][20];
    const uint tid = simd * 32 + lane;
    float acc[Capacity] = {};
    if constexpr (sizeof(W) == 1) {
        const uint i = column * 5120 + tid * 8;
        const uint2 code = *reinterpret_cast<device const uint2 *>(w + i);
        const uint scale = w[dims.columns * 5120 + i / 32];
        const float4 weights[2] = {ds41_mx_unpack(as_type<uchar4>(code.x), scale),
                                   ds41_mx_unpack(as_type<uchar4>(code.y), scale)};
        ds41_linear_accumulate<2, 5120>(x + tid * 2, weights, rows, acc);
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
template<typename W, uint Width, uint Lanes, bool MX = false, bool Single = false>
kernel void ds41_linear_striped(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint tid = group * 128 + simd * 32 + lane;
    const uint column = tid / Lanes;
    const uint stripe = lane % Lanes;
    constexpr uint Capacity = Single ? 1 : 6;
    const uint rows = Single ? 1 : dims.rows;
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
                weights[i] = ds41_mx_unpack(as_type<uchar4>(codes[i]), scale);
            ds41_linear_accumulate<4, Width>(x + p, weights, rows, acc);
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
            if (stripe == 0) out[r * dims.columns + column] = ds41_linear_round(sum);
        }
    }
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
kernel decltype(ds41_linear_input<uchar, true, true>) ds41_linear_input<uchar, true, true>;
template [[host_name("deepseek41_served_linear_query_mx_one")]]
kernel decltype(ds41_linear_striped<uint, 1280, 16, true, true>)
    ds41_linear_striped<uint, 1280, 16, true, true>;
template [[host_name("deepseek41_served_linear_output_mx_one")]]
kernel decltype(ds41_linear_striped<uint, 8192, 32, true, true>)
    ds41_linear_striped<uint, 8192, 32, true, true>;
