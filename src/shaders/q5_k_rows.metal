// Q5_K matrices times 1 to 8 F32 rows, on the weights as the file stores them.
//
// A lane decodes 32 weights of a block at once, scales each weight with one
// fma, and every input row then takes one fma per weight. Contraction and
// reassociation are off inside the helpers, so a row's bits depend on K only:
// not on how many rows are computed together, nor on its place among them.
//
// Function names: rows{R}_g{G}. R input rows per threadgroup; a simdgroup
// holds G weight rows of 32 / G lanes. G follows from K alone.
#include <metal_stdlib>
using namespace metal;

struct Q5Block { half d; half dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; };
static_assert(sizeof(Q5Block) == 176, "wrong q5_K block size");

// Strides in values. `groups` matrices of n rows lie one behind the other.
struct Q5RowsArgs { int k, n, m, groups, x_row, x_group, o_row, o_group, round; };

static inline float4 q5_step(float4 w, float4 x, float4 sum) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    return fma(w, x, sum);
}

static inline float4 q5_weights(uchar4 q, float scale, float low) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    return fma(float4(q), float4(scale), float4(low));
}

static inline float q5_add(float a, float b) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    return a + b;
}

// The nearest BF16 value, ties to even, without the bfloat type of Metal 3.1.
static inline float q5_bf16(float v) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffff) > 0x7f800000) return v;
    return as_type<float>((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
}

// The fifth bit of four weights, where `mask` picks the sub-block.
static inline uchar4 q5_high(uchar4 h, uchar mask) {
    return select(uchar4(0), uchar4(16), (h & mask) != 0);
}

template <short R, short G>
kernel void q5_rows(device const uchar *weights [[buffer(0)]],
                    device const float *x [[buffer(1)]],
                    device float *out [[buffer(2)]],
                    constant Q5RowsArgs &p [[buffer(3)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short lanes = 32 / G, step = lanes / 8;
    const short lane = tiisg % lanes, first = lane % step, part = lane / step;
    const short pair = part / 4, at = 8 * (part % 4);
    const int blocks = p.k / 256, x0 = int(tg.y) * R, group = tg.z;
    const int row = (int(tg.x) * 2 + sg) * G + tiisg / lanes;
    device const Q5Block *b = (device const Q5Block *)weights
        + (ulong(group) * p.n + min(row, p.n - 1)) * blocks;
    const uchar4 bit = uchar4(1, 2, 16, 32) << uchar4(2 * pair);

    float4 sum[R];
    device const float *in[R];
    for (short r = 0; r < R; ++r) {
        sum[r] = 0;
        in[r] = x + long(group) * p.x_group + long(min(x0 + r, p.m - 1)) * p.x_row
            + first * 256 + 64 * pair + at;
    }
    for (int i = first; i < blocks; i += step) {
        device const Q5Block &q = b[i];
        device const packed_uchar4 *l = (device const packed_uchar4 *)(q.qs + 32 * pair + at);
        device const packed_uchar4 *h = (device const packed_uchar4 *)(q.qh + at);
        const uchar4 l0 = l[0], l1 = l[1], u0 = l[16], u1 = l[17], h0 = h[0], h1 = h[1];
        device const ushort *s = (device const ushort *)q.scales + pair;
        const ushort s0 = s[0], s2 = s[2], s4 = s[4];
        const uchar2 scale0 = as_type<uchar2>(ushort(s0 & 0x3f3f));
        const uchar2 scale1 = as_type<uchar2>(ushort((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)));
        const uchar2 low0 = as_type<uchar2>(ushort(s2 & 0x3f3f));
        const uchar2 low1 = as_type<uchar2>(ushort(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)));
        const float4 scale = float(q.d) * float4(float2(scale0), float2(scale1));
        const float4 low = -float(q.dmin) * float4(float2(low0), float2(low1));
        const float4 w0 = q5_weights((l0 & 15) | q5_high(h0, bit.x), scale.x, low.x);
        const float4 w1 = q5_weights((l1 & 15) | q5_high(h1, bit.x), scale.x, low.x);
        const float4 w2 = q5_weights((l0 >> 4) | q5_high(h0, bit.y), scale.y, low.y);
        const float4 w3 = q5_weights((l1 >> 4) | q5_high(h1, bit.y), scale.y, low.y);
        const float4 w4 = q5_weights((u0 & 15) | q5_high(h0, bit.z), scale.z, low.z);
        const float4 w5 = q5_weights((u1 & 15) | q5_high(h1, bit.z), scale.z, low.z);
        const float4 w6 = q5_weights((u0 >> 4) | q5_high(h0, bit.w), scale.w, low.w);
        const float4 w7 = q5_weights((u1 >> 4) | q5_high(h1, bit.w), scale.w, low.w);
        for (short r = 0; r < R; ++r) {
            device const packed_float4 *y = (device const packed_float4 *)in[r];
            float4 v = sum[r];
            v = q5_step(w0, y[0], v);
            v = q5_step(w1, y[1], v);
            v = q5_step(w2, y[8], v);
            v = q5_step(w3, y[9], v);
            v = q5_step(w4, y[32], v);
            v = q5_step(w5, y[33], v);
            v = q5_step(w6, y[40], v);
            v = q5_step(w7, y[41], v);
            sum[r] = v;
            in[r] += step * 256;
        }
    }
    for (short r = 0; r < R; ++r) {
        float v = q5_add(q5_add(sum[r].x, sum[r].y), q5_add(sum[r].z, sum[r].w));
        if (lanes >= 32) v = q5_add(v, simd_shuffle_down(v, 16));
        if (lanes >= 16) v = q5_add(v, simd_shuffle_down(v, 8));
        v = q5_add(v, simd_shuffle_down(v, 4));
        v = q5_add(v, simd_shuffle_down(v, 2));
        v = q5_add(v, simd_shuffle_down(v, 1));
        if (lane == 0 && row < p.n && x0 + r < p.m) {
            out[long(group) * p.o_group + long(x0 + r) * p.o_row + row] =
                p.round ? q5_bf16(v) : v;
        }
    }
}

typedef decltype(q5_rows<1, 1>) q5_rows_t;
template [[host_name("kernel_mul_mv_q5_K_rows1_g1")]] kernel q5_rows_t q5_rows<1, 1>;
template [[host_name("kernel_mul_mv_q5_K_rows2_g1")]] kernel q5_rows_t q5_rows<2, 1>;
template [[host_name("kernel_mul_mv_q5_K_rows3_g1")]] kernel q5_rows_t q5_rows<3, 1>;
template [[host_name("kernel_mul_mv_q5_K_rows4_g1")]] kernel q5_rows_t q5_rows<4, 1>;
template [[host_name("kernel_mul_mv_q5_K_rows5_g1")]] kernel q5_rows_t q5_rows<5, 1>;
template [[host_name("kernel_mul_mv_q5_K_rows1_g4")]] kernel q5_rows_t q5_rows<1, 4>;
template [[host_name("kernel_mul_mv_q5_K_rows2_g4")]] kernel q5_rows_t q5_rows<2, 4>;
template [[host_name("kernel_mul_mv_q5_K_rows3_g4")]] kernel q5_rows_t q5_rows<3, 4>;
template [[host_name("kernel_mul_mv_q5_K_rows4_g4")]] kernel q5_rows_t q5_rows<4, 4>;
template [[host_name("kernel_mul_mv_q5_K_rows5_g4")]] kernel q5_rows_t q5_rows<5, 4>;
