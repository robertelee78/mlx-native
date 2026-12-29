#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct ServedDense { uint m, n, k, groups, span, narrow; };

// One SIMD group owns a complete tile. Read four adjacent channels per
// lane directly into the matrix fragments. No transposed head workspace.
template<typename W, bool Interleaved = false>
kernel void served_dense(constant ServedDense &p [[buffer(0)]],
                         device const packed_float4 *input [[buffer(1)]],
                         device const W *weight [[buffer(2)]],
                         device float *output [[buffer(3)]],
                         uint3 tile [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint simds [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(32, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                    remove_addrspace_t<decltype(b)>, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    // A 2x2 group keeps both operands local without a staging buffer or
    // barrier. Every SIMD still owns its original 32x32 accumulator.
    if (simds == 4) {
        tile.x = tile.x * 2 + (simd & 1);
        tile.y = tile.y * 2 + (simd >> 1);
    }
    uint first = tile.y * 32, col = tile.z * p.n + tile.x * 32;
    uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    uint pack = (lane & 1) | ((lane >> 2) & 2);
    ulong stride = p.k / 4;
    // Accumulate each K partition independently and fold in increasing
    // order before the BF16 store. No extra device workspace or pass.
    // Thin controls fold four independent sums of interleaved 64-element
    // stripes. The regular path folds contiguous partitions instead.
    const uint stop = Interleaved ? 4 : uint(stride);
    for (uint start = 0; start < stop; start += Interleaved ? 1 : p.span) {
        auto partial = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                            remove_addrspace_t<decltype(b)>, float>();
        for (uint i = 0; i < partial.get_capacity(); ++i) partial[i] = 0.0f;
        const uint first_k = Interleaved ? start * 16 : start;
        const uint end_k = Interleaved ? uint(stride) : min(start + p.span, uint(stride));
        for (uint k = first_k + pack; k < end_k; k += 4) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                // Tail lanes may read the final valid row; stores stay masked.
                uint row = min(first + r + 8 * j, p.m - 1);
                bfloat4 x = bfloat4(input[(ulong(row) * p.groups + tile.z) * stride + k]);
                bfloat4 w = bfloat4(weight[(col + r + 8 * j) * stride + k]);
                for (uint e = 0; e < 4; ++e) {
                    a[j * 4 + e] = x[e];
                    b[j * 4 + e] = w[e];
                }
            }
            op.run(a, b, partial);
            // Each step reads 16 values (four packs). After four steps,
            // skip the other three 64-value stripes in this partition.
            if (Interleaved && (k & 15) >= 12) k += 3 * 16;
        }
        for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] += partial[i];
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        uint row = first + pos[1];
        if (row < p.m) output[ulong(row) * p.groups * p.n + col + pos[0]] = p.narrow ? float(bfloat(acc[i])) : acc[i];
    }
}

template [[host_name("deepseek41_served_dense_float")]] kernel decltype(served_dense<packed_float4>) served_dense<packed_float4>;
template [[host_name("deepseek41_served_dense_bfloat")]] kernel decltype(served_dense<packed_bfloat4>) served_dense<packed_bfloat4>;
template [[host_name("deepseek41_served_dense_thin")]] kernel decltype(served_dense<packed_bfloat4, true>) served_dense<packed_bfloat4, true>;

// Compact inputs are wide, single-partition BF16 products. Pair consecutive
// K16 fragments in registers, but keep the original F32 accumulation order.
// Every SIMD reaches the K256 rendezvous, including the last partial row tile.
// Stripe 0 lists the row tiles first: neighbours then share the weights of their
// columns through the cache instead of fetching them again.
template <typename T, uint Interval = 64, uint Groups = 2, uint Stripe = 1>
kernel void served_dense_compact(
    constant ServedDense &p [[buffer(0)]], device const packed_bfloat4 *x [[buffer(1)]],
    device const packed_bfloat4 *w [[buffer(2)]], device T *y [[buffer(3)]],
    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(32, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                    remove_addrspace_t<decltype(b)>, float>();
    float sums[32] = {};
    const uint near = max(Stripe, 1u);
    const uint block = Stripe ? tile.y * near + tile.x % near : tile.x;
    // One uniform decision per group, before the first barrier.
    if constexpr (Stripe > 1) {
        if (block * 64 >= p.m) return;
    }
    const uint first = block * 64 + (sg / Groups) * 32;
    const uint col = tile.z * p.n + ((Stripe ? tile.x / near : tile.y) * Groups + sg % Groups) * 32;
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pack = (lane & 1) | ((lane >> 2) & 2);
    const uint stride = p.k / 4;
    const uint paired = stride & ~7u;
    x += (ulong(min(first + r, p.m - 1)) * p.groups + tile.z) * stride + pack;
    const uint last = p.m - 1 - min(first + r, p.m - 1);
    w += ulong(col + r) * stride + pack;
#pragma clang loop unroll(disable)
    for (uint base = 0; base < paired; base += Interval) {
        threadgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(disable)
        for (uint k = base; k < min(base + Interval, paired); k += 8) {
            bfloat left[2][16], right[2][16];
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
#pragma unroll
                for (uint t = 0; t < 2; ++t) {
                    const uint step = k + t * 4;
                    const bfloat4 vx = x[min(j * 8, last) * p.groups * stride + step];
                    const bfloat4 vw = w[j * 8 * stride + step];
                    for (uint i = 0; i < 4; ++i) {
                        left[t][j * 4 + i] = vx[i];
                        right[t][j * 4 + i] = vw[i];
                    }
                }
            }
#pragma unroll
            for (uint t = 0; t < 2; ++t) {
#pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    a[i] = left[t][i];
                    b[i] = right[t][i];
                }
                for (uint i = 0; i < 32; ++i) acc[i] = sums[i];
                op.run(a, b, acc);
                for (uint i = 0; i < 32; ++i) sums[i] = acc[i];
            }
        }
    }
    // A final K16 is legal. Keep the hot pair loop branch-free.
    if (paired != stride) {
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const bfloat4 vx = x[min(j * 8, last) * p.groups * stride + paired];
            const bfloat4 vw = w[j * 8 * stride + paired];
            for (uint i = 0; i < 4; ++i) {
                a[j * 4 + i] = vx[i];
                b[j * 4 + i] = vw[i];
            }
        }
        for (uint i = 0; i < 32; ++i) acc[i] = sums[i];
        op.run(a, b, acc);
        for (uint i = 0; i < 32; ++i) sums[i] = acc[i];
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        const uint row = first + pos[1];
        if (row < p.m) y[ulong(row) * p.groups * p.n + col + pos[0]] = T(bfloat(sums[i]));
    }
}

template [[host_name("deepseek41_served_dense_compact")]] kernel decltype(served_dense_compact<float>) served_dense_compact<float>;
template [[host_name("deepseek41_served_dense_compact_bf16")]] kernel decltype(served_dense_compact<bfloat>) served_dense_compact<bfloat>;
template [[host_name("deepseek41_served_dense_ultra_output_b")]]
kernel decltype(served_dense_compact<float, 128, 2, 1>) served_dense_compact<float, 128, 2, 1>;
template [[host_name("deepseek41_served_dense_ultra_shared")]]
kernel decltype(served_dense_compact<float, 128, 4, 1>) served_dense_compact<float, 128, 4, 1>;
template [[host_name("deepseek41_served_dense_ultra_query_a")]]
kernel decltype(served_dense_compact<float, 128, 4, 4>) served_dense_compact<float, 128, 4, 4>;
template [[host_name("deepseek41_served_dense_rows_first")]]
kernel decltype(served_dense_compact<float, 128, 4, 0>) served_dense_compact<float, 128, 4, 0>;
template [[host_name("deepseek41_served_dense_rows_first_bf16")]]
kernel decltype(served_dense_compact<bfloat, 128, 4, 0>) served_dense_compact<bfloat, 128, 4, 0>;

// The sections of K side by side: one SIMD group each, for the same 32x32
// tile. Their sums are added in the order of K, as the kernels above do it.
template <uint Sections, typename X>
kernel void served_dense_sections(
    constant ServedDense &p [[buffer(0)]], device const X *x [[buffer(1)]],
    device const packed_bfloat4 *w [[buffer(2)]], device float *y [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]], uint section [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(32, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                    remove_addrspace_t<decltype(b)>, float>();
    for (uint i = 0; i < 32; ++i) acc[i] = 0.0f;
    const uint first = tile.y * 32, col = tile.x * 32;
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pack = (lane & 1) | ((lane >> 2) & 2);
    const uint stride = p.k / 4;
    // Tail lanes may read the final valid row; stores stay masked.
    const uint row0 = min(first + r, p.m - 1), last = p.m - 1 - row0;
    x += ulong(row0) * stride + pack;
    w += ulong(col + r) * stride + pack;
    const uint end = min((section + 1) * p.span, stride);
    for (uint k = section * p.span; k < end; k += 4) {
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const bfloat4 vx = bfloat4(x[min(j * 8, last) * stride + k]);
            const bfloat4 vw = w[j * 8 * stride + k];
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                a[j * 4 + i] = vx[i];
                b[j * 4 + i] = vw[i];
            }
        }
        op.run(a, b, acc);
    }
    threadgroup float sums[Sections][1024];
    for (ushort i = 0; i < 32; ++i) sums[section][i * 32 + lane] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (section) return;
#pragma unroll
    for (ushort i = 0; i < 32; ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        const uint row = first + pos[1];
        float total = 0.0f;
        for (uint s = 0; s < Sections; ++s) total += sums[s][i * 32 + lane];
        if (row < p.m) y[ulong(row) * p.n + col + pos[0]] = p.narrow ? float(bfloat(total)) : total;
    }
}
template [[host_name("deepseek41_served_dense_sections2_float")]] kernel decltype(served_dense_sections<2, packed_float4>) served_dense_sections<2, packed_float4>;
template [[host_name("deepseek41_served_dense_sections2_bfloat")]] kernel decltype(served_dense_sections<2, packed_bfloat4>) served_dense_sections<2, packed_bfloat4>;
template [[host_name("deepseek41_served_dense_sections3_float")]] kernel decltype(served_dense_sections<3, packed_float4>) served_dense_sections<3, packed_float4>;
template [[host_name("deepseek41_served_dense_sections3_bfloat")]] kernel decltype(served_dense_sections<3, packed_bfloat4>) served_dense_sections<3, packed_bfloat4>;
template [[host_name("deepseek41_served_dense_sections4_float")]] kernel decltype(served_dense_sections<4, packed_float4>) served_dense_sections<4, packed_float4>;
template [[host_name("deepseek41_served_dense_sections4_bfloat")]] kernel decltype(served_dense_sections<4, packed_bfloat4>) served_dense_sections<4, packed_bfloat4>;

// Short quantized products distribute successive 128-channel stripes to
// eight SIMD groups. Each K16 fragment gathers four channels from each
// of the four scale groups, rather than sixteen consecutive channels.
template<typename W>
kernel void ds41_rows(constant ServedDense &p [[buffer(0)]],
    device const packed_float4 *input [[buffer(1)]],
    device const W *weight [[buffer(2)]],
    device float *output [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                    remove_addrspace_t<decltype(b)>, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint pack = (lane & 1) | ((lane >> 2) & 2);
    const ulong stride = p.k / 4;
    const uint col = tile * 32;
    for (uint start = sg * 32; start < stride; start += 8 * 32) {
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint at = start + k + pack * 8;
                bfloat4 w = bfloat4(float4(weight[(col + r + j * 8) * stride + at]));
                for (uint e = 0; e < 4; ++e) b[4*j+e] = w[e];
                if (j < 2) {
                    const uint row = min(p.m - 1, r + j * 8);
                    bfloat4 x = bfloat4(float4(input[row * stride + at]));
                    for (uint e = 0; e < 4; ++e) a[4*j+e] = x[e];
                }
            }
            op.run(a, b, acc);
        }
    }
    threadgroup float terms[7*512];
    if (sg) {
        for (ushort i = 0; i < 16; ++i) terms[(sg-1)*512+i*32+lane] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    #pragma unroll
    for (ushort i = 0; i < 16; ++i) {
        const auto pos = acc.get_multidimensional_index(i);
        float y = acc[i];
        #pragma unroll
        for (ushort j = 0; j < 7; ++j) y += terms[j*512+i*32+lane];
        if (pos[1] < p.m) output[pos[1] * p.n + col + pos[0]] = float(bfloat(y));
    }
}
template [[host_name("deepseek41_served_dense_rows_bf16")]] kernel decltype(ds41_rows<packed_bfloat4>) ds41_rows<packed_bfloat4>;
template [[host_name("deepseek41_served_dense_rows_f32")]] kernel decltype(ds41_rows<packed_float4>) ds41_rows<packed_float4>;
