// Return a requantized MXFP8 matrix to its checkpoint's E4M3 grid, as BF16.
// One thread per 32 values: a source block, which is also one sub-block of
// Q4_K and Q5_K. Same arithmetic as the host decoders of `gguf`.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

struct Q8 { half d; int8_t qs[32]; };
struct Q4 { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct Q5 { half d; half dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; };
struct Q6 { uchar ql[128]; uchar qh[64]; int8_t scales[16]; half d; };

static inline void decode(device const Q8 *b, uint tid, thread float *x) {
    device const Q8 &q = b[tid];
    const float d = float(q.d);
    for (uint i = 0; i < 32; ++i) x[i] = float(q.qs[i]) * d;
}

static inline float2 scale_min(device const uchar *s, uint j) {
    return j < 4 ? float2(s[j] & 63, s[j + 4] & 63)
                 : float2((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
                          (s[j + 4] >> 4) | ((s[j] >> 6) << 4));
}

static inline void decode(device const Q4 *b, uint tid, thread float *x) {
    device const Q4 &q = b[tid / 8];
    const uint j = tid % 8;
    const float2 s = scale_min(q.scales, j) * float2(float(q.d), float(q.dmin));
    device const uchar *low = q.qs + 32 * (j / 2);
    for (uint i = 0; i < 32; ++i) {
        const uint v = (low[i] >> (4 * (j & 1))) & 15;
        x[i] = s.x * float(v) - s.y;
    }
}

static inline void decode(device const Q5 *b, uint tid, thread float *x) {
    device const Q5 &q = b[tid / 8];
    const uint j = tid % 8;
    const float2 s = scale_min(q.scales, j) * float2(float(q.d), float(q.dmin));
    device const uchar *low = q.qs + 32 * (j / 2);
    for (uint i = 0; i < 32; ++i) {
        const uint v = ((low[i] >> (4 * (j & 1))) & 15) + (((q.qh[i] >> j) & 1) << 4);
        x[i] = s.x * float(v) - s.y;
    }
}

static inline void decode(device const Q6 *b, uint tid, thread float *x) {
    device const Q6 &q = b[tid / 8];
    const uint j = tid % 8, half_ = j / 4, part = j % 4;
    device const uchar *low = q.ql + 64 * half_ + 32 * (part & 1);
    device const uchar *high = q.qh + 32 * half_;
    const float d = float(q.d);
    for (uint i = 0; i < 32; ++i) {
        const int v = int(((low[i] >> (4 * (part / 2))) & 15)
                          | (((high[i] >> (2 * part)) & 3) << 4)) - 32;
        x[i] = d * float(q.scales[2 * j + i / 16]) * float(v);
    }
}

template <typename Block>
kernel void restore(device const Block *in [[buffer(0)]],
                    device ushort *out [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    float x[32];
    decode(in, tid, x);
    float least = 0;
    for (uint i = 0; i < 32; ++i) least = max(least, fabs(x[i]));
    // E4M3 normals span fourteen octaves below a block's largest.
    least /= 8192.f;
    for (uint i = 0; i < 32; ++i) {
        const uint near = (as_type<uint>(x[i]) + (1u << 19)) & ~((1u << 20) - 1u);
        out[32 * tid + i] = fabs(x[i]) < least ? ushort(0) : ushort(near >> 16);
    }
}

template [[host_name("deepseek41_restore_q8_0")]] kernel void restore<Q8>(device const Q8 *, device ushort *, uint);
template [[host_name("deepseek41_restore_q4_K")]] kernel void restore<Q4>(device const Q4 *, device ushort *, uint);
template [[host_name("deepseek41_restore_q5_K")]] kernel void restore<Q5>(device const Q5 *, device ushort *, uint);
template [[host_name("deepseek41_restore_q6_K")]] kernel void restore<Q6>(device const Q6 *, device ushort *, uint);
