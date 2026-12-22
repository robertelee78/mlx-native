#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct ServedDense { uint m, n, k, groups, span, narrow; };

// Fragment ownership is implementation-defined. Keep packed adjacent loads,
// but derive both the row and the selected component from the fragment itself.
template<typename F, typename X>
inline void served_dense_load(thread F &tile_values, device const X *src,
                              uint first, uint rows, ulong stride, uint step,
                              uint pack_stride = 1) {
    #pragma unroll
    for (ushort i = 0; i < tile_values.get_capacity(); ++i) {
        if (!tile_values.is_valid_element(i)) continue;
        const auto pos = tile_values.get_multidimensional_index(i);
        const uint row = min(first + uint(pos[1]), rows - 1);
        const bfloat4 values = bfloat4(src[ulong(row) * stride + step +
                                           uint(pos[0]) / 4 * pack_stride]);
        tile_values[i] = values[uint(pos[0]) & 3];
    }
}

// One SIMD group owns a complete tile. No transposed head workspace.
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
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    // A 2x2 group keeps both operands local without a staging buffer or
    // barrier. Every SIMD still owns its original 32x32 accumulator.
    if (simds == 4) {
        tile.x = tile.x * 2 + (simd & 1);
        tile.y = tile.y * 2 + (simd >> 1);
    }
    uint first = tile.y * 32, col = tile.z * p.n + tile.x * 32;
    ulong stride = p.k / 4;
    // Accumulate each K partition independently and fold in increasing
    // order before the BF16 store. No extra device workspace or pass.
    // Thin controls fold four independent sums of interleaved 64-element
    // stripes. The regular path folds contiguous partitions instead.
    const uint stop = Interleaved ? 4 : uint(stride);
    for (uint start = 0; start < stop; start += Interleaved ? 1 : p.span) {
        auto partial = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                            remove_addrspace_t<decltype(b)>, float>();
        for (uint i = 0; i < partial.get_capacity(); ++i)
            if (partial.is_valid_element(i)) partial[i] = 0.0f;
        const uint first_k = Interleaved ? start * 16 : start;
        const uint end_k = Interleaved ? uint(stride) : min(start + p.span, uint(stride));
        for (uint k = first_k; k < end_k; k += 4) {
            served_dense_load(a, input + tile.z * stride, first, p.m,
                              p.groups * stride, k);
            served_dense_load(b, weight, col, col + 32, stride, k);
            op.run(a, b, partial);
            // Each step reads 16 values (four packs). After four steps,
            // skip the other three 64-value stripes in this partition.
            if (Interleaved && (k & 15) >= 12) k += 3 * 16;
        }
        for (uint i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] += partial[i];
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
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
template <typename T, uint Interval = 64, uint Groups = 2, uint Stripe = 1, bool Split = false>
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
    for (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    auto total = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                      remove_addrspace_t<decltype(b)>, float>();
    for (ushort i = 0; i < total.get_capacity(); ++i)
        if (total.is_valid_element(i)) total[i] = 0.0f;
    auto next_a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto next_b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    const uint block = tile.y * Stripe + tile.x % Stripe;
    // One uniform decision per group, before the first barrier.
    if constexpr (Stripe > 1) {
        if (block * 64 >= p.m) return;
    }
    const uint first = block * 64 + (sg / Groups) * 32;
    const uint col = tile.z * p.n + (tile.x / Stripe * Groups + sg % Groups) * 32;
    const uint stride = p.k / 4;
    const uint paired = stride & ~7u;
    x += tile.z * stride;
    // Short suffixes can require two or four independent K sums. The host
    // guarantees whole K32 pairs per partition on that path. Never fold a
    // partial into the next matrix multiply, even for BF16 output.
    const uint span = Split ? p.span : stride;
    for (uint start = 0; start < paired; start += span) {
        const uint end = Split ? start + span : paired;
#pragma clang loop unroll(disable)
        for (uint base = start; base < end; base += Interval) {
            threadgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(disable)
            for (uint k = base; k < min(base + Interval, end); k += 8) {
                served_dense_load(a, x, first, p.m, p.groups * stride, k);
                served_dense_load(b, w, col, col + 32, stride, k);
                served_dense_load(next_a, x, first, p.m, p.groups * stride, k + 4);
                served_dense_load(next_b, w, col, col + 32, stride, k + 4);
                op.run(a, b, acc);
                op.run(next_a, next_b, acc);
            }
        }
        if constexpr (Split) {
#pragma unroll
            for (uint i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                total[i] += acc[i];
                acc[i] = 0.0f;
            }
        }
    }
    // A final K16 is legal. Keep the hot pair loop branch-free.
    if (paired != stride) {
        served_dense_load(a, x, first, p.m, p.groups * stride, paired);
        served_dense_load(b, w, col, col + 32, stride, paired);
        op.run(a, b, acc);
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto pos = acc.get_multidimensional_index(i);
        const uint row = first + pos[1];
        if (row < p.m) y[ulong(row) * p.groups * p.n + col + pos[0]] = T(bfloat(Split ? total[i] : acc[i]));
    }
}

template [[host_name("deepseek41_served_dense_compact")]] kernel decltype(served_dense_compact<float>) served_dense_compact<float>;
template [[host_name("deepseek41_served_dense_compact_split")]]
kernel decltype(served_dense_compact<float, 64, 2, 1, true>) served_dense_compact<float, 64, 2, 1, true>;
template [[host_name("deepseek41_served_dense_compact_bf16")]] kernel decltype(served_dense_compact<bfloat>) served_dense_compact<bfloat>;
template [[host_name("deepseek41_served_dense_ultra_output_b")]]
kernel decltype(served_dense_compact<float, 128, 2, 1>) served_dense_compact<float, 128, 2, 1>;
template [[host_name("deepseek41_served_dense_ultra_shared")]]
kernel decltype(served_dense_compact<float, 128, 4, 1>) served_dense_compact<float, 128, 4, 1>;
template [[host_name("deepseek41_served_dense_ultra_query_a")]]
kernel decltype(served_dense_compact<float, 128, 4, 4>) served_dense_compact<float, 128, 4, 4>;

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
    for (uint i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    const ulong stride = p.k / 4;
    const uint col = tile * 32;
    for (uint start = sg * 32; start < stride; start += 8 * 32) {
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            served_dense_load(a, input, 0, p.m, stride, start + k, 8);
            served_dense_load(b, weight, col, col + 32, stride, start + k, 8);
            op.run(a, b, acc);
        }
    }
    threadgroup float terms[7*512];
    if (sg) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto pos = acc.get_multidimensional_index(i);
            terms[(sg - 1) * 512 + pos[1] * 32 + pos[0]] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto pos = acc.get_multidimensional_index(i);
        float y = acc[i];
        #pragma unroll
        for (ushort j = 0; j < 7; ++j) y += terms[j * 512 + pos[1] * 32 + pos[0]];
        if (pos[1] < p.m) output[pos[1] * p.n + col + pos[0]] = float(bfloat(y));
    }
}
template [[host_name("deepseek41_served_dense_rows_bf16")]] kernel decltype(ds41_rows<packed_bfloat4>) ds41_rows<packed_bfloat4>;
template [[host_name("deepseek41_served_dense_rows_f32")]] kernel decltype(ds41_rows<packed_float4>) ds41_rows<packed_float4>;
