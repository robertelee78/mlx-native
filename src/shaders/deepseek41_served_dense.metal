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
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(32, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
                                                    remove_addrspace_t<decltype(b)>, float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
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
                bfloat4 x = bfloat4(float4(input[(ulong(row) * p.groups + tile.z) * stride + k]));
                bfloat4 w = bfloat4(float4(weight[(col + r + 8 * j) * stride + k]));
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
