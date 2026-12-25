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
// As glp_apply, then every changed row of a stream gets its old length back:
// GLP's preserve_norm. One group owns one row of one stream. Rows without an
// active direction are not read again, converted or stored.
template<typename T>
kernel void glp_apply_norm(constant GlpProjection &p [[buffer(0)]],
    device T *state [[buffer(1)]], device const float *directions [[buffer(2)]],
    device const float *coeff [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    device const float *c = coeff + ulong(group.y)*p.rank;
    bool active = false;
    for (uint j = 0; j < p.rank; ++j) active = active || c[j] != 0.0f;
    if (!active) return;
    device T *x = state + (ulong(group.y)*p.streams+group.x)*p.width;
    float2 squares = 0.0f;
    for (ulong col = tid; col < p.width; col += 256) {
        float update = 0.0f;
        for (uint j = 0; j < p.rank; ++j) {
            if (c[j] != 0.0f) update = fma(c[j], directions[ulong(j)*p.width+col], update);
        }
        const float2 v = float2(float(x[col]), float(x[col])-update);
        squares = fma(v, v, squares);
    }
    threadgroup float2 partial[8];
    threadgroup float shared_scale;
    squares = simd_sum(squares);
    if (lane == 0) partial[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += partial[i];
        // A length of 1e-6 or less has no direction worth restoring. Squares
        // beyond F32 (a length above 1.8e19) leave the projected row as it is.
        const bool restore = all(total > 1e-12f) && all(isfinite(total));
        shared_scale = restore ? sqrt(total.x) / sqrt(total.y) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = shared_scale;
    for (ulong col = tid; col < p.width; col += 256) {
        float update = 0.0f;
        for (uint j = 0; j < p.rank; ++j) {
            if (c[j] != 0.0f) update = fma(c[j], directions[ulong(j)*p.width+col], update);
        }
        x[col] = T((float(x[col])-update)*scale);
    }
}
template [[host_name("glp_projection_coeff_f32")]] kernel decltype(glp_coeff<float>) glp_coeff<float>;
template [[host_name("glp_projection_coeff_bf16")]] kernel decltype(glp_coeff<bfloat>) glp_coeff<bfloat>;
template [[host_name("glp_projection_apply_f32")]] kernel decltype(glp_apply<float>) glp_apply<float>;
template [[host_name("glp_projection_apply_bf16")]] kernel decltype(glp_apply<bfloat>) glp_apply<bfloat>;
template [[host_name("glp_projection_apply_norm_f32")]] kernel decltype(glp_apply_norm<float>) glp_apply_norm<float>;
template [[host_name("glp_projection_apply_norm_bf16")]] kernel decltype(glp_apply_norm<bfloat>) glp_apply_norm<bfloat>;
