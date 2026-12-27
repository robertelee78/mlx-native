#include <metal_stdlib>
using namespace metal;
struct GlpProjection { uint rows, width, streams, rank, relu; };
// One thread's part of mean(streams) . probe. It asks for N of its values before
// it adds the first: reading them one by one waits for memory each time. The
// order of the sums does not depend on N.
template<typename T, uint S, uint N>
static inline float glp_dot(device const T *x, device const float *probe, uint width, uint tid) {
    float dot = 0.0f;
    for (ulong first = tid; first < width; first += N * 256) {
        float v[N][S], d[N];
#pragma unroll
        for (uint k = 0; k < N; ++k) {
            const ulong col = first + k * 256;
            const bool used = col < width;
#pragma unroll
            for (uint s = 0; s < S; ++s) v[k][s] = used ? float(x[ulong(s)*width+col]) : 0.0f;
            d[k] = used ? probe[col] : 0.0f;
        }
#pragma unroll
        for (uint k = 0; k < N; ++k) {
            float mean = 0.0f;
#pragma unroll
            for (uint s = 0; s < S; ++s) mean += v[k][s];
            mean /= float(S);
            if (first + k * 256 < width) dot = fma(mean, d[k], dot);
        }
    }
    return dot;
}
template<typename T>
kernel void glp_coeff(constant GlpProjection &p [[buffer(0)]],
    device const T *state [[buffer(1)]], device const float *probes [[buffer(2)]],
    device const float *bias [[buffer(3)]], device const float *strength [[buffer(4)]],
    device float *coeff [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint j = group.x, row = group.y;
    const float dose = strength[j];
    if (dose == 0.0f) { if (tid == 0) coeff[ulong(row)*p.rank+j] = 0.0f; return; }
    device const T *x = state + ulong(row)*p.streams*p.width;
    device const float *probe = probes + ulong(j)*p.width;
    float dot = p.streams == 4 ? glp_dot<T, 4, 8>(x, probe, p.width, tid)
                               : glp_dot<T, 1, 32>(x, probe, p.width, tid);
    threadgroup float partial[8];
    dot = simd_sum(dot);
    if (lane == 0) partial[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += partial[i];
        float z = total - bias[j];
        if (p.relu) z = max(z, 0.0f);
        coeff[ulong(row)*p.rank+j] = dose*z;
    }
}
template<typename T>
kernel void glp_apply(constant GlpProjection &p [[buffer(0)]],
    device T *state [[buffer(1)]], device const float *directions [[buffer(2)]],
    device const float *strength [[buffer(3)]], device const float *coeff [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]) {
    if (pos.x >= p.width) return;
    bool enabled = false;
    float update = 0.0f;
    for (uint j = 0; j < p.rank; ++j) {
        if (strength[j] == 0.0f) continue;
        enabled = true;
        update = fma(coeff[ulong(pos.y)*p.rank+j], directions[ulong(j)*p.width+pos.x], update);
    }
    // Do not read, convert or store disabled activations (including NaN payloads/-0).
    if (!enabled) return;
    for (uint s = 0; s < p.streams; ++s) {
        const ulong index = (ulong(pos.y)*p.streams+s)*p.width+pos.x;
        state[index] = T(float(state[index])-update);
    }
}
template [[host_name("glp_projection_coeff_f32")]] kernel decltype(glp_coeff<float>) glp_coeff<float>;
template [[host_name("glp_projection_coeff_bf16")]] kernel decltype(glp_coeff<bfloat>) glp_coeff<bfloat>;
template [[host_name("glp_projection_apply_f32")]] kernel decltype(glp_apply<float>) glp_apply<float>;
template [[host_name("glp_projection_apply_bf16")]] kernel decltype(glp_apply<bfloat>) glp_apply<bfloat>;
// The coefficients of an output that its caller spreads over four streams:
// probe . [post[0]*x, post[1]*x, post[2]*x, post[3]*x]. The probe spans the
// four streams, x is one stream wide. The spread row itself is never written.
kernel void glp_projection_coeff_lifted_f32(constant GlpProjection &p [[buffer(0)]],
    device const float *output [[buffer(1)]], device const float *post [[buffer(2)]],
    device const float *probes [[buffer(3)]],
    device const float *bias [[buffer(4)]], device const float *strength [[buffer(5)]],
    device float *coeff [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint j = group.x, row = group.y;
    const float dose = strength[j];
    if (dose == 0.0f) { if (tid == 0) coeff[ulong(row)*p.rank+j] = 0.0f; return; }
    const ulong width = p.width;
    device const float *x = output + row*width;
    device const float *probe = probes + ulong(j)*4*width;
    // One sum per stream. As in glp_dot, a block of reads comes before its sums.
    float4 dots = 0.0f;
    for (ulong first = tid; first < width; first += 8 * 256) {
        float v[8];
        float4 d[8];
#pragma unroll
        for (uint k = 0; k < 8; ++k) {
            const ulong col = first + k * 256;
            const bool used = col < width;
            v[k] = used ? x[col] : 0.0f;
            d[k] = used ? float4(probe[col], probe[width+col], probe[2*width+col], probe[3*width+col])
                        : float4(0.0f);
        }
#pragma unroll
        for (uint k = 0; k < 8; ++k) {
            if (first + k * 256 < width) dots = fma(float4(v[k]), d[k], dots);
        }
    }
    threadgroup float4 partial[8];
    dots = simd_sum(dots);
    if (lane == 0) partial[sg] = dots;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float4 total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += partial[i];
        device const float *w = post + ulong(row)*4;
        // The bias comes last: added first, it could be lost in a large sum.
        float z = 0.0f;
        for (uint s = 0; s < 4; ++s) z = fma(w[s], total[s], z);
        z -= bias[j];
        if (p.relu) z = max(z, 0.0f);
        coeff[ulong(row)*p.rank+j] = dose*z;
    }
}
