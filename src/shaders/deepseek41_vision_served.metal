#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

namespace served_vision {
// A 16x16 cooperative fragment assigns two rows and four adjacent
// channels per row to each lane. The other owners of a row differ in
// bits zero and three of the SIMD lane.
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
    float o[2][16];
    const uint r = ((lane >> 1) & 3) + 4 * (lane >> 4);
    const uint c = 4 * (lane & 1) + (lane & 8);
    const uint row = tile.x * 64 + sg * 16 + r, col = tile.y * 64 + c;
    float2 maximum(-FLT_MAX), mass(0.f);
    for (uint j = 0; j < 16; ++j) o[0][j] = o[1][j] = 0;
    for (uint base = 0; base < count; base += 32) {
        for (uint j = 0; j < 16; ++j) s[j] = 0;
        for (uint d = 0; d < 64; d += 16) {
            for (uint i = 0; i < 2; ++i) {
                const bfloat4 a = load4(q, row + i*8, count, col + d);
                for (uint j = 0; j < 4; ++j) query[4*i+j] = a[j];
            }
            for (uint i = 0; i < 4; ++i) {
                const bfloat4 b = load4(k, base + r + i*8, count, col + d);
                for (uint j = 0; j < 4; ++j) keys[4*i+j] = b[j];
            }
            score.run(query, keys, s);
        }
        for (uint i = 0; i < 2; ++i) {
            float4 p[2];
            float high = maximum[i];
            for (uint f = 0; f < 2; ++f) {
                for (uint j = 0; j < 4; ++j) {
                    p[f][j] = base + 16*f + c + j < count
                        ? s[8*f+4*i+j] * (0.125f * M_LOG2E_F) : -FLT_MAX;
                }
                high = max(high, peak(p[f]));
            }
            const float a = fast::exp2(maximum[i] - high);
            maximum[i] = high;
            mass[i] *= a;
            for (uint f = 0; f < 2; ++f) {
                p[f] = fast::exp2(p[f] - high);
                mass[i] += fold(p[f]);
                for (uint j = 0; j < 4; ++j) {
                    const uint idx = 8*f+4*i+j;
                    s[idx] = p[f][j];
                    o[0][idx] *= a;
                    o[1][idx] *= a;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_none);
        for (uint h = 0; h < 2; ++h) {
            for (uint f = 0; f < 2; ++f) {
                for (uint j = 0; j < 8; ++j) prob[j] = s[8*f+j];
                for (uint i = 0; i < 4; ++i) {
                    const bfloat4 b = load4(v, base + 16*f + r + 8*(i%2), count,
                                           col + 32*h + 16*(i/2));
                    for (uint j = 0; j < 4; ++j) vals[4*i+j] = b[j];
                }
                for (uint j = 0; j < 16; ++j) outTile[j] = o[h][j];
                blend.run(prob, vals, outTile);
                for (uint j = 0; j < 16; ++j) o[h][j] = outTile[j];
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        const uint token = row + 8*i;
        if (token >= count) continue;
        const float inv = 1.f / mass[i];
        for (uint h = 0; h < 2; ++h) {
            for (uint f = 0; f < 2; ++f) {
                for (uint j = 0; j < 4; ++j) {
                    out[token * 1024 + col + 32*h + 16*f + j] = float(bfloat(o[h][8*f+4*i+j] * inv));
                }
            }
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
    const uint r=((lane>>1)&3) + 4*(lane>>4), c=4*(lane&1) + (lane&8);
    for (uint j=0; j<16; ++j) sum[j]=0.f;
    for (uint start=0; start<k; start+=16) {
        for (uint i=0; i<4; ++i) {
            const uint ii = r + 8*i;
            for (uint j=0; j<4; ++j) {
                const uint at=start+c+j;
                if (i<2) a[4*i+j] = row+ii<m && at<k ? bfloat(x[(row+ii)*k+at]) : bfloat(0);
                b[4*i+j] = at<k ? bfloat(weight_at(w,(col+ii)*k+at,p[3])) : bfloat(0);
            }
        }
        op.run(a,b,sum);
    }
    for (uint j=0; j<16; ++j) {
        const auto pos=sum.get_multidimensional_index(j);
        const uint t=row+pos[1], feature=col+pos[0];
        if (t>=m) continue;
        const float raw=float(bfloat(sum[j]));
        out[t*n+feature]=p[4] ? float(bfloat(raw+float(bfloat(bias[feature])))) : raw;
    }
}
