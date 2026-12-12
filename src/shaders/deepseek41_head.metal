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

// Four vocabulary columns share each eight-element input load. The affine
// correction belongs to this lane's eight products, before the SIMD sum.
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
    const uint first = block * 8 + sg * 4;
    if (first >= p.n) return;
    float sums[4] = {};
    for (ulong k = lane * 8; k < p.k; k += 256) {
        float a[8];
        float total = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            a[j] = float(bfloat(x[k + j]));
            total += a[j];
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const ulong base = ulong(min(first + c, p.n - 1)) * p.k + k;
            float dot = 0;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) dot = fma(a[j], float(codes[base + j]), dot);
            sums[c] += fma(float(scales[base / 64]), dot, total * float(biases[base / 64]));
        }
    }
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const float value = simd_sum(sums[c]);
        if (lane == 0 && first + c < p.n) head41_write(output + first + c, invalid, value);
    }
}

// A lane visits every eighth group. Reuse the eight F32 weights across
// rows, finishing each eight-product sum before adding it to the lane.
template <ushort Rows>
kernel void head41_wide(
        constant Head41Dims &p         [[buffer(0)]],
        device const float *x          [[buffer(1)]],
        device const uchar *codes      [[buffer(2)]],
        device const bfloat *scales    [[buffer(3)]],
        device const bfloat *biases    [[buffer(4)]],
        device atomic_uint *invalid    [[buffer(5)]],
        device float *output           [[buffer(6)]],
        uint block                     [[threadgroup_position_in_grid]],
        uint tid                       [[thread_index_in_threadgroup]]) {
    const uint col = block * 8 + tid / 8;
    const uint lane = tid % 8;
    const ulong base = ulong(min(col, p.n - 1)) * p.k;
    float sums[Rows] = {};
    for (ulong k = lane * 64; k < p.k; k += 512) {
        const float s = float(scales[(base + k) / 64]);
        const float b = float(biases[(base + k) / 64]);
        #pragma unroll
        for (uint t = 0; t < 64; t += 8) {
            float w[8];
            #pragma unroll
            for (uint j = 0; j < 8; ++j) w[j] = fma(s, float(codes[base + k + t + j]), b);
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                float dot = 0;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    const float a = float(bfloat(x[ulong(r) * p.k + k + t + j]));
                    dot = fma(a, w[j], dot);
                }
                sums[r] += dot;
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float v = sums[r];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (lane == 0 && col < p.n) head41_write(output + ulong(r) * p.n + col, invalid, v);
    }
}

typedef decltype(head41_wide<2>) Head41Wide;
template [[host_name("deepseek41_head_wide2")]] kernel Head41Wide head41_wide<2>;
template [[host_name("deepseek41_head_wide3")]] kernel Head41Wide head41_wide<3>;
template [[host_name("deepseek41_head_wide4")]] kernel Head41Wide head41_wide<4>;
template [[host_name("deepseek41_head_wide5")]] kernel Head41Wide head41_wide<5>;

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
    for (ushort j = 0; j < sum.get_capacity(); ++j) sum[j] = 0.0f;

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
