#include <metal_stdlib>
using namespace metal;
struct GlpProjection { uint rows, width, streams, rank, relu; };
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
    float dot = 0.0f;
    for (ulong col = tid; col < p.width; col += 256) {
        float mean = 0.0f;
        for (uint s = 0; s < p.streams; ++s) mean += float(state[(ulong(row)*p.streams+s)*p.width+col]);
        mean /= float(p.streams);
        dot = fma(mean, probes[ulong(j)*p.width+col], dot);
    }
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
