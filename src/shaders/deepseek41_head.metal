// Compile with safe FP32 math. The group fit uses division (not reciprocal
// multiplication), and rounding the fit before encoding changes the bytes.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void deepseek41_head_quantize(
        constant uint2 &shape          [[buffer(0)]],
        device const bfloat *weights   [[buffer(1)]],
        device uchar *codes            [[buffer(2)]],
        device bfloat *scales          [[buffer(3)]],
        device bfloat *biases          [[buffer(4)]],
        device atomic_uint *invalid    [[buffer(5)]],
        uint2 block                    [[threadgroup_position_in_grid]],
        uint sg                        [[simdgroup_index_in_threadgroup]],
        uint lane                      [[thread_index_in_simdgroup]]) {
    const uint groups = shape.y / 64;
    const uint g = block.x * 4 + sg;
    if (block.y >= shape.x || g >= groups) return;
    const ulong index = ulong(block.y) * groups + g;
    const ulong i = index * 64 + lane * 2;
    const float2 pair(weights[i], weights[i + 1]);
    const float lo = simd_min(min(pair.x, pair.y));
    const float hi = simd_max(max(pair.x, pair.y));
    // Anchor the more distant endpoint. Equal magnitudes choose the high
    // endpoint, including equal *negative* constants. Round ties away from 0.
    const bool low = abs(lo) > abs(hi);
    const float edge = low ? lo : hi;
    const float step = max((hi - lo) / 255.0f, 1e-7f);
    const float initial = low ? step : -step;
    const float origin = round(edge / initial);
    const float scale = origin == 0 ? initial : edge / origin;
    const float bias = origin == 0 ? 0.0f : edge;
    const bool bad = simd_any(!all(isfinite(pair))) || !isfinite(origin) ||
                     !isfinite(scale) || scale == 0;
    if (lane == 0) {
        scales[index] = bfloat(bad ? 0.0f : scale);
        biases[index] = bfloat(bad ? 0.0f : bias);
        if (bad) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    }
    const uchar2 q = bad ? uchar2(0) : uchar2(clamp(round((pair - bias) / scale), 0.0f, 255.0f));
    codes[i] = q.x;
    codes[i + 1] = q.y;
}

struct Head41Dims {
    uint m, n, k, groups;
};

inline void head41_write(device float *dst, device atomic_uint *invalid, float value) {
    const float logit = float(bfloat(value));
    if (!isfinite(logit)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    *dst = isfinite(logit) ? logit : 0.0f;
}

// Factor each column's affine correction into the lane's eight products
// before the SIMD sum. Reuse the packed weights across verification rows.
template<uint Rows>
inline void head41_rows(
        constant Head41Dims &p,
        device const float *x,
        device const uchar *codes,
        device const bfloat *scales,
        device const bfloat *biases,
        device atomic_uint *invalid,
        device float *output,
        uint block,
        uint sg,
        uint lane) {
    const uint first = block * 8 + sg * 4;
    if (first >= p.n) return;
    float sums[Rows][4] = {};
    for (ulong k = lane * 8; k < p.k; k += 256) {
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const ulong base = ulong(min(first + c, p.n - 1)) * p.k + k;
            const float s = float(scales[base / 64]);
            const float b = float(biases[base / 64]);
            const auto q = reinterpret_cast<device const packed_uchar4 *>(codes + base);
            const float4 lo = float4(q[0]), hi = float4(q[1]);
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                const auto src = x + ulong(r) * p.k + k;
                float dot = 0, total = 0;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    const float a = float(bfloat(src[j]));
                    total += a;
                    dot = fma(a, j < 4 ? lo[j] : hi[j - 4], dot);
                }
                sums[r][c] += fma(s, dot, total * b);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const float value = simd_sum(sums[r][c]);
            if (lane == 0 && first + c < p.n)
                head41_write(output + ulong(r) * p.n + first + c, invalid, value);
        }
    }
}

// The host sends only 1–6 rows here. Select once per grid, not inside the
// reduction, so each width has fixed accumulators but shares a pipeline.
kernel void deepseek41_head_fast(
        constant Head41Dims &p         [[buffer(0)]],
        device const float *x          [[buffer(1)]],
        device const uchar *codes      [[buffer(2)]],
        device const bfloat *scales    [[buffer(3)]],
        device const bfloat *biases    [[buffer(4)]],
        device atomic_uint *invalid    [[buffer(5)]],
        device float *output           [[buffer(6)]],
        uint block                     [[threadgroup_position_in_grid]],
        uint sg                        [[simdgroup_index_in_threadgroup]],
        uint lane                      [[thread_index_in_simdgroup]]) {
    switch (p.m) {
        case 1: return head41_rows<1>(p, x, codes, scales, biases, invalid, output, block, sg, lane);
        case 2: return head41_rows<2>(p, x, codes, scales, biases, invalid, output, block, sg, lane);
        case 3: return head41_rows<3>(p, x, codes, scales, biases, invalid, output, block, sg, lane);
        case 4: return head41_rows<4>(p, x, codes, scales, biases, invalid, output, block, sg, lane);
        case 5: return head41_rows<5>(p, x, codes, scales, biases, invalid, output, block, sg, lane);
        case 6: return head41_rows<6>(p, x, codes, scales, biases, invalid, output, block, sg, lane);
    }
}

// Striped dots visit every eighth 128-input block. Within a block the
// four quarters each supply four consecutive inputs to one 16-wide MMA.
// Grouped dots instead traverse each contiguous K partition in order.
template <bool Striped>
inline ulong head41_k(ulong step, uint j) {
    if constexpr (Striped) {
        return (step / 8) * 128 + (step % 8) * 4 + (j / 4) * 32 + (j % 4);
    }
    return step * 16 + j;
}

template <bool Striped>
kernel void head41_tensor(
        constant Head41Dims &p         [[buffer(0)]],
        device const float *x          [[buffer(1)]],
        device const uchar *codes      [[buffer(2)]],
        device const bfloat *scales    [[buffer(3)]],
        device const bfloat *biases    [[buffer(4)]],
        device atomic_uint *invalid    [[buffer(5)]],
        device float *output           [[buffer(6)]],
        uint2 block                    [[threadgroup_position_in_grid]],
        uint sg                        [[simdgroup_index_in_threadgroup]]) {
    const uint col = block.x * 32, row = block.y * 16;
    if (col >= p.n || row >= p.m) return;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sum = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, float>();
    #pragma unroll
    for (ushort j = 0; j < sum.get_capacity(); ++j)
        if (sum.is_valid_element(j)) sum[j] = 0.0f;

    const uint span = Striped ? 8 : p.k / (16 * p.groups);
    const uint end = Striped ? ((p.k - 1) / 128 + 1) * 8 : span * (sg + 1);
    for (uint start = sg * span; start < end; start += span * p.groups) {
        for (uint f = 0; f < span; ++f) {
            const uint step = start + f;
            #pragma unroll
            for (ushort j = 0; j < a.get_capacity(); ++j) {
                if (!a.is_valid_element(j)) continue;
                const auto pos = a.get_multidimensional_index(j);
                const ulong k = head41_k<Striped>(step, pos[0]);
                const uint r = row + pos[1];
                a[j] = r < p.m && k < p.k ? bfloat(x[ulong(r) * p.k + k]) : bfloat(0);
            }
            #pragma unroll
            for (ushort j = 0; j < b.get_capacity(); ++j) {
                if (!b.is_valid_element(j)) continue;
                const auto pos = b.get_multidimensional_index(j);
                const ulong k = head41_k<Striped>(step, pos[0]);
                const uint c = col + pos[1];
                if (c < p.n && k < p.k) {
                    const ulong offset = ulong(c) * p.k + k;
                    b[j] = bfloat(fma(float(scales[offset / 64]), float(codes[offset]),
                                      float(biases[offset / 64])));
                } else {
                    b[j] = bfloat(0);
                }
            }
            op.run(a, b, sum);
        }
    }

    // Fold in ascending partition order in the first group, leaving no
    // intermediate Metal buffers and no BF16 rounding between partitions.
    threadgroup float partial[(Striped ? 7 : 3) * 512];
    if (p.groups > 1) {
        if (sg != 0) {
            #pragma unroll
            for (ushort j = 0; j < sum.get_capacity(); ++j) {
                if (!sum.is_valid_element(j)) continue;
                const auto pos = sum.get_multidimensional_index(j);
                partial[(sg - 1) * 512 + pos[1] * 32 + pos[0]] = sum[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    #pragma unroll
    for (ushort j = 0; j < sum.get_capacity(); ++j) {
        if (!sum.is_valid_element(j)) continue;
        const auto pos = sum.get_multidimensional_index(j);
        const uint r = row + pos[1], c = col + pos[0];
        if (r >= p.m || c >= p.n) continue;
        float value = sum[j];
        for (uint g = 1; g < p.groups; ++g) {
            value += partial[(g - 1) * 512 + pos[1] * 32 + pos[0]];
        }
        head41_write(output + ulong(r) * p.n + c, invalid, value);
    }
}

typedef decltype(head41_tensor<true>) Head41Tensor;
template [[host_name("deepseek41_head_striped")]] kernel Head41Tensor head41_tensor<true>;
template [[host_name("deepseek41_head_grouped")]] kernel Head41Tensor head41_tensor<false>;
