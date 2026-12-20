#include <metal_stdlib>
using namespace metal;

struct DS41ServedQmvDims {
    uint tile_rows, columns, packs, stride, rows; // Four K elements per packed load.
};

// Each weight already includes its 32-element group's power-of-two
// scale. Both reduction shapes keep their inner sums within one scale.
// Full SIMD per column: start a new eight-term dot on each 256-element
// step, then add it to the lane independently of verification width.
template<typename W, uint Rows = 0>
kernel void ds41_qmv_single(
        constant DS41ServedQmvDims &p [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint group [[threadgroup_position_in_grid]],
        uint simd [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint first = group * 8 + simd * 4;
    if (first >= p.columns) return;
    if (p.stride != p.packs) x += (first / 1024) * p.packs;
    // Stream four columns once for all verification or capture rows.
    const uint rows = Rows ? Rows : p.rows;
    float sums[6][4] = {};
    for (uint i = 2 * lane; i < p.packs; i += 64) {
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint pos = (first + c) * p.packs + i;
            const float4 a = float4(w[pos]);
            const float4 b = float4(w[pos + 1]);
            #pragma unroll
            for (uint r = 0; r < 6; ++r) if (r < rows) {
                const uint start = r * p.stride + i;
                const float4 lo = float4(x[start]);
                const float4 hi = float4(x[start + 1]);
                float partial = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) partial = fma(lo[j], a[j], partial);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) partial = fma(hi[j], b[j], partial);
                sums[r][c] += partial;
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < 6; ++r) if (r < rows) {
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const float result = simd_sum(sums[r][c]);
            if (lane == 0) out[r * p.columns + first + c] = float(bfloat(result));
        }
    }
}

// Multi-row: one half SIMD per column, one complete scale group per
// lane. Stream each weight group once across the tile's activation rows.
template<typename W>
kernel void ds41_qmv_wide(
        constant DS41ServedQmvDims &p [[buffer(0)]],
        device const packed_float4 *x [[buffer(1)]],
        device const W *w [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint2 tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint column = tile.x * 4 + tid / 16;
    if (column >= p.columns) return;
    const uint stripe = tid % 16;
    constexpr bool packed_mx = sizeof(W) == 1;
    if constexpr (!packed_mx) w += column * p.packs;
    const uint count = packed_mx ? 5u : min(p.tile_rows, p.rows - tile.y * p.tile_rows);
    x += tile.y * p.tile_rows * p.stride;
    if (p.stride != p.packs) x += (column / 1024) * p.packs;
    out += tile.y * p.tile_rows * p.columns + column;
    float sums[5] = {};
    for (uint i = 8 * stripe; i < p.packs; i += 128) {
        float4 weights[8];
        if constexpr (packed_mx) {
            // One aligned group of 32 E4M3 codes, scales after all columns.
            // Restore before dot4, never scale a partial sum.
            const uint base = column * p.packs + i;
            const device uint4 *src = reinterpret_cast<const device uint4 *>(w) + base / 4;
            const uint4 words[2] = {src[0], src[1]};
            const uint scale = w[p.columns * p.packs * 4 + base / 8];
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const ushort4 raw = ushort4(as_type<uchar4>(words[j / 4][j % 4]));
                const half4 small = as_type<half4>(((raw & ushort4(127)) << 7) |
                                                   ((raw & ushort4(128)) << 8));
                weights[j] = float4(small) * as_type<float>((scale + 8u) << 23);
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 8; ++j) weights[j] = float4(w[i + j]);
        }
        #pragma unroll
        for (uint r = 0; r < 5; ++r) {
            if (r < count) {
                float group_sum = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    group_sum += dot(weights[j], float4(x[r * p.stride + i + j]));
                }
                sums[r] += group_sum;
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < 5; ++r) {
        if (r < count) {
            float result = sums[r];
            #pragma unroll
            for (ushort step = 8; step != 0; step >>= 1)
                result += simd_shuffle_xor(result, step);
            if (stripe == 0) out[r * p.columns] = float(bfloat(result));
        }
    }
}

template [[host_name("deepseek41_served_qmv_single_bf16")]]
kernel decltype(ds41_qmv_single<packed_bfloat4>) ds41_qmv_single<packed_bfloat4>;
template [[host_name("deepseek41_served_qmv_kv_two")]]
kernel decltype(ds41_qmv_single<packed_bfloat4, 2>) ds41_qmv_single<packed_bfloat4, 2>;
template [[host_name("deepseek41_served_qmv_kv_three")]]
kernel decltype(ds41_qmv_single<packed_bfloat4, 3>) ds41_qmv_single<packed_bfloat4, 3>;
template [[host_name("deepseek41_served_qmv_kv_four")]]
kernel decltype(ds41_qmv_single<packed_bfloat4, 4>) ds41_qmv_single<packed_bfloat4, 4>;
template [[host_name("deepseek41_served_qmv_kv_five")]]
kernel decltype(ds41_qmv_single<packed_bfloat4, 5>) ds41_qmv_single<packed_bfloat4, 5>;
template [[host_name("deepseek41_served_qmv_kv_six")]]
kernel decltype(ds41_qmv_single<packed_bfloat4, 6>) ds41_qmv_single<packed_bfloat4, 6>;
template [[host_name("deepseek41_served_qmv_single_f32")]]
kernel decltype(ds41_qmv_single<packed_float4>) ds41_qmv_single<packed_float4>;
template [[host_name("deepseek41_served_qmv_draft_five")]]
kernel decltype(ds41_qmv_wide<uchar>) ds41_qmv_wide<uchar>;
template [[host_name("deepseek41_served_qmv_wide_bf16")]]
kernel decltype(ds41_qmv_wide<packed_bfloat4>) ds41_qmv_wide<packed_bfloat4>;
template [[host_name("deepseek41_served_qmv_wide_f32")]]
kernel decltype(ds41_qmv_wide<packed_float4>) ds41_qmv_wide<packed_float4>;
