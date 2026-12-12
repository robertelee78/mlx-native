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

template<uint Packs, uint Width, typename W>
inline void ds41_linear_fragment(device const packed_float4 *x,
                                 device const W *w,
                                 uint rows, thread float (&acc)[6]) {
    float4 weights[Packs];
    #pragma unroll
    for (uint p = 0; p < Packs; ++p) weights[p] = ds41_linear_unpack(w[p]);
    #pragma unroll
    for (uint r = 0; r < 6; ++r) {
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

// Q-A and KV: twenty independent 256-element sums per column. The last
// fold is serial in ascending K, not a second SIMD reduction.
template<typename W, bool Narrow>
kernel void ds41_linear_input(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint column [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[6][20];
    const uint tid = simd * 32 + lane;
    float acc[6] = {};
    ds41_linear_fragment<2, 5120>(x + tid * 2, w + column * 1280 + tid * 2, dims.rows, acc);
    #pragma unroll
    for (uint r = 0; r < 6; ++r) {
        if (r < dims.rows) {
            const float sum = simd_sum(acc[r]);
            if (lane == 0) partial[r][simd] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < dims.rows) {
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
template<uint Width, uint Lanes>
inline void ds41_linear_striped(constant DS41ServedLinearDims &dims,
                               device const packed_float4 *x,
                               device const packed_float4 *w,
                               device float *out, uint tid, uint lane) {
    const uint column = tid / Lanes;
    const uint stripe = lane % Lanes;
    float acc[6] = {};
    w += column * (Width / 4);
    for (uint p = stripe * 4; p < Width / 4; p += Lanes * 4) {
        ds41_linear_fragment<4, Width>(x + p, w + p, dims.rows, acc);
    }
    #pragma unroll
    for (uint r = 0; r < 6; ++r) {
        if (r < dims.rows) {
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

kernel void deepseek41_served_linear_query(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const packed_float4 *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_linear_striped<1280, 16>(dims, x, w, out, group * 128 + simd * 32 + lane, lane);
}

kernel void deepseek41_served_linear_output(
        constant DS41ServedLinearDims &dims [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const packed_float4 *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    ds41_linear_striped<8192, 32>(dims, x, w, out, group * 128 + simd * 32 + lane, lane);
}
