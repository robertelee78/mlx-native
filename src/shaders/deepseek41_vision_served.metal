#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

namespace served_vision {
// These folds belong to an explicit software partition after a coordinate
// handoff. They do not describe cooperative-tensor ownership.
inline float fold(float4 v) {
    float pair = (v.x + v.y) + (v.z + v.w);
    pair += simd_shuffle_xor(pair, ushort(1));
    return pair + simd_shuffle_xor(pair, ushort(8));
}
inline float peak(float4 v) {
    float pair = max(max(v.x, v.y), max(v.z, v.w));
    pair = max(pair, simd_shuffle_xor(pair, ushort(1)));
    return max(pair, simd_shuffle_xor(pair, ushort(8)));
}
inline void head_values(thread float *values, float2 pair) {
    for (ushort r = 0; r < 8; ++r) {
        const ushort owner = ((r & 3) << 1) | ((r & 4) << 2);
        const float2 v = simd_shuffle(pair, owner);
        values[r] = v.x;
        values[r + 8] = v.y;
    }
}
inline bfloat4 load4(device const float *x, uint token, uint count, uint col) {
    if (token >= count) return bfloat4(0);
    return bfloat4(float4(*reinterpret_cast<device const packed_float4 *>(x + 1024 * token + col)));
}
} // namespace served_vision

// Full bidirectional 16-head ViT. A SIMD group owns 16 queries and
// keeps its entire output live through successive 32-key softmax tiles.
kernel void deepseek41_vision_served_attention(
        constant uint &count [[buffer(0)]],
        device const float *q [[buffer(1)]],
        device const float *k [[buffer(2)]],
        device const float *v [[buffer(3)]],
        device float *out [[buffer(4)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    using namespace served_vision;
    constexpr auto qk = matmul2d_descriptor(16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv = matmul2d_descriptor(16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk, execution_simdgroup> score;
    matmul2d<pv, execution_simdgroup> blend;
    auto query = score.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto keys = score.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto s = score.get_destination_cooperative_tensor<remove_addrspace_t<decltype(query)>,
        remove_addrspace_t<decltype(keys)>, float>();
    auto prob = blend.get_left_input_cooperative_tensor<float, bfloat, float>();
    auto vals = blend.get_right_input_cooperative_tensor<float, bfloat, float>();
    auto outTile = blend.get_destination_cooperative_tensor<remove_addrspace_t<decltype(prob)>,
        remove_addrspace_t<decltype(vals)>, float>();
    auto o1 = blend.get_destination_cooperative_tensor<remove_addrspace_t<decltype(prob)>,
        remove_addrspace_t<decltype(vals)>, float>();
    for (ushort j = 0; j < outTile.get_capacity(); ++j) {
        if (!outTile.is_valid_element(j)) continue;
        outTile[j] = o1[j] = 0.f;
    }
    thread remove_addrspace_t<decltype(outTile)> *o[2] = {&outTile, &o1};
    // Software-owned rows/channels retain the original max/sum tree.
    const uint r = ((lane >> 1) & 3) + 4 * (lane >> 4);
    const uint c = 4 * (lane & 1) + (lane & 8);
    const uint first = tile.x * 64 + sg * 16, col = tile.y * 64;
    // Four SIMD groups, 8192 static threadgroup bytes in total.
    threadgroup float shared[4][512];
    threadgroup float *handoff = shared[sg];
    float2 maximum(-FLT_MAX), mass(0.f);
    for (uint base = 0; base < count; base += 32) {
        for (ushort j = 0; j < s.get_capacity(); ++j)
            if (s.is_valid_element(j)) s[j] = 0.f;
        for (uint d = 0; d < 64; d += 16) {
            for (ushort j = 0; j < query.get_capacity(); ++j) {
                if (!query.is_valid_element(j)) continue;
                const auto ix = query.get_multidimensional_index(j);
                const bfloat4 a = load4(q, first + uint(ix[1]), count,
                                         col + d + (uint(ix[0]) & ~3u));
                query[j] = a[uint(ix[0]) & 3];
            }
            for (ushort j = 0; j < keys.get_capacity(); ++j) {
                if (!keys.is_valid_element(j)) continue;
                const auto ix = keys.get_multidimensional_index(j);
                const bfloat4 b = load4(k, base + uint(ix[1]), count,
                                         col + d + (uint(ix[0]) & ~3u));
                keys[j] = b[uint(ix[0]) & 3];
            }
            score.run(query, keys, s);
        }
        for (ushort j = 0; j < s.get_capacity(); ++j) {
            if (!s.is_valid_element(j)) continue;
            const auto ix = s.get_multidimensional_index(j);
            handoff[uint(ix[1]) * 32 + uint(ix[0])] = s[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float2 alpha;
        for (uint i = 0; i < 2; ++i) {
            float4 p[2];
            float high = maximum[i];
            for (uint f = 0; f < 2; ++f) {
                for (uint j = 0; j < 4; ++j) {
                    p[f][j] = base + 16 * f + c + j < count
                        ? handoff[(r + 8 * i) * 32 + 16 * f + c + j] * (0.125f * M_LOG2E_F)
                        : -FLT_MAX;
                }
                high = max(high, peak(p[f]));
            }
            alpha[i] = fast::exp2(maximum[i] - high);
            maximum[i] = high;
            mass[i] *= alpha[i];
            for (uint f = 0; f < 2; ++f) {
                p[f] = fast::exp2(p[f] - high);
                mass[i] += fold(p[f]);
                for (uint j = 0; j < 4; ++j)
                    handoff[(r + 8 * i) * 32 + 16 * f + c + j] = p[f][j];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float factors[16];
        head_values(factors, alpha);
        for (uint h = 0; h < 2; ++h) {
            for (ushort j = 0; j < outTile.get_capacity(); ++j) {
                if (!outTile.is_valid_element(j)) continue;
                (*o[h])[j] *= factors[uint(outTile.get_multidimensional_index(j)[1])];
            }
            for (uint f = 0; f < 2; ++f) {
                for (ushort j = 0; j < prob.get_capacity(); ++j) {
                    if (!prob.is_valid_element(j)) continue;
                    const auto ix = prob.get_multidimensional_index(j);
                    prob[j] = handoff[uint(ix[1]) * 32 + 16 * f + uint(ix[0])];
                }
                for (ushort j = 0; j < vals.get_capacity(); ++j) {
                    if (!vals.is_valid_element(j)) continue;
                    const auto ix = vals.get_multidimensional_index(j);
                    const bfloat4 b = load4(v, base + 16 * f + uint(ix[1]), count,
                        col + 32 * h + (uint(ix[0]) & ~3u));
                    vals[j] = b[uint(ix[0]) & 3];
                }
                blend.run(prob, vals, *o[h]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float denominators[16];
    head_values(denominators, mass);
    for (uint h = 0; h < 2; ++h) {
        for (ushort j = 0; j < outTile.get_capacity(); ++j) {
            if (!outTile.is_valid_element(j)) continue;
            const auto ix = outTile.get_multidimensional_index(j);
            const uint token = first + uint(ix[1]);
            if (token >= count) continue;
            const float inv = 1.f / denominators[uint(ix[1])];
            out[token * 1024 + col + 32 * h + uint(ix[0])] = float(bfloat((*o[h])[j] * inv));
        }
    }
}

inline float weight_at(device const ushort *w, uint idx, uint storage) {
    if (storage == 0) return as_type<float>(uint(w[idx]) << 16);
    if (storage == 1) return float(as_type<half>(w[idx]));
    return reinterpret_cast<device const float *>(w)[idx];
}


// Projection consumes flattened 14x14 patches, ViT rows or aligner rows.
// Narrow the product before adding the learned bias, and again after it.
kernel void deepseek41_vision_served_linear(
        constant uint *p [[buffer(0)]], device const float *x [[buffer(1)]],
        device const ushort *w [[buffer(2)]], device const float *bias [[buffer(3)]],
        device float *out [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(16,32,16,false,true,true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto sum = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>,
        remove_addrspace_t<decltype(b)>,float>();
    const uint m=p[0], k=p[1], n=p[2], row=16*tile.y, col=32*tile.x;
    for (ushort j=0; j<sum.get_capacity(); ++j)
        if (sum.is_valid_element(j)) sum[j]=0.f;
    for (uint start=0; start<k; start+=16) {
        for (ushort j=0; j<a.get_capacity(); ++j) {
            if (!a.is_valid_element(j)) continue;
            const auto ix=a.get_multidimensional_index(j);
            const uint at=start+uint(ix[0]), token=row+uint(ix[1]);
            a[j] = token<m && at<k ? bfloat(x[token*k+at]) : bfloat(0);
        }
        for (ushort j=0; j<b.get_capacity(); ++j) {
            if (!b.is_valid_element(j)) continue;
            const auto ix=b.get_multidimensional_index(j);
            const uint at=start+uint(ix[0]), feature=col+uint(ix[1]);
            b[j] = at<k ? bfloat(weight_at(w,feature*k+at,p[3])) : bfloat(0);
        }
        op.run(a,b,sum);
    }
    for (ushort j=0; j<sum.get_capacity(); ++j) {
        if (!sum.is_valid_element(j)) continue;
        const auto pos=sum.get_multidimensional_index(j);
        const uint t=row+pos[1], feature=col+pos[0];
        if (t>=m) continue;
        const float raw=float(bfloat(sum[j]));
        out[t*n+feature]=p[4] ? float(bfloat(raw+float(bfloat(bias[feature])))) : raw;
    }
}
