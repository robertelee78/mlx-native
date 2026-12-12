// Operation-level boundaries from official DeepSeek-V4.1 inference/vision.py.
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
struct DeepSeek41VisionRopeParams {
    uint width;
    uint heads;
    uint dim;
    uint patch_start;
    uint elements;
    uint bf16;
    float theta;
    uint padding;
};

kernel void deepseek41_vision_rope_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant DeepSeek41VisionRopeParams &p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    if (id >= p.elements / 2) return;
    const uint half_dim = p.dim / 2;
    const uint quarter = p.dim / 4;
    const uint row = id / half_dim;
    const uint pair = id % half_dim;
    const uint patch = p.patch_start + row / p.heads;
    const uint position = pair < quarter ? patch / p.width : patch % p.width;
    const float frequency = 1.0f / pow(p.theta, float(2 * (pair % quarter)) / float(half_dim));
    const float angle = float(position) * frequency;
    const float c = cos(angle);
    const float s = sin(angle);
    const uint base = row * p.dim + pair;
    const float a = input[base];
    const float b = input[base + half_dim];
    // Preserve the official independent F32 products/adds (no contraction).
    const float first = a * c - b * s;
    const float second = b * c + a * s;
    output[base] = p.bf16 ? float(bfloat(first)) : first;
    output[base + half_dim] = p.bf16 ? float(bfloat(second)) : second;
}

struct DeepSeek41VisionUnfoldParams {
    uint height;
    uint width;
    uint channels;
    uint out_width;
    uint elements;
};

kernel void deepseek41_vision_unfold3x3_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant DeepSeek41VisionUnfoldParams &p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    if (id >= p.elements) return;
    const uint block = id / (p.channels * 9);
    const uint within = id % (p.channels * 9);
    const uint channel = within / 9;
    const uint y = (block / p.out_width) * 3 + (within % 9) / 3;
    const uint x = (block % p.out_width) * 3 + within % 3;
    output[id] = y < p.height && x < p.width
        ? input[(y * p.width + x) * p.channels + channel] : 0.0f;
}

// Erf polynomial: Copyright (c) 2023 Apple Inc., MIT license.
// Adapted from ml-explore/mlx bfd62a50f4de77cb04d4d8fcde6554ddc771ca04,
// mlx/backend/metal/kernels/erf.h, SHA-256
// b21aed8264221739a9177e758ad2f17de5ee6e2ee6c45a7bc271f89ad0478b60.
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included
// in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
// The pinned implementation reports <1 ulp error; this implements erf, NOT
// the different tanh approximation to GELU. F32 saturation avoids polynomial
// overflow for |a| >= 4, where erf already rounds to +/-1 in F32.
inline float deepseek41_vision_erf(float a) {
    const float t = abs(a);
    if (t >= 4.0f) return copysign(1.0f, a);
    const float s = a * a;
    float r;
    if (t > 0.927734375f) {
        r = fma(-1.72853470e-5f, t, 3.83197126e-4f);
        const float u = fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = fma(r, s, u);
        r = fma(r, t, -1.06777877e-1f);
        r = fma(r, t, -6.34846687e-1f);
        r = fma(r, t, -1.28717512e-1f);
        r = fma(r, t, -t);
        return copysign(1.0f - exp(r), a);
    }
    r = -5.96761703e-4f;
    r = fma(r, s, 4.99119423e-3f);
    r = fma(r, s, -2.67681349e-2f);
    r = fma(r, s, 1.12819925e-1f);
    r = fma(r, s, -3.76125336e-1f);
    r = fma(r, s, 1.28379166e-1f);
    return fma(r, a, a);
}

struct DeepSeek41VisionActivationParams {
    uint elements;
    uint bf16;
};

kernel void deepseek41_vision_gelu_erf_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant DeepSeek41VisionActivationParams &p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    if (id >= p.elements) return;
    const float x = input[id];
    const float value = (0.5f * x) * (1.0f + deepseek41_vision_erf(x * 0.70710678118654752440f));
    output[id] = p.bf16 ? float(bfloat(value)) : value;
}

kernel void deepseek41_vision_swiglu_bf16_f32(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DeepSeek41VisionActivationParams &p [[buffer(3)]],
    uint id [[thread_position_in_grid]]) {
    if (id >= p.elements) return;
    const float g = gate[id];
    const float activated = float(bfloat(g / (1.0f + exp(-g))));
    output[id] = float(bfloat(activated * up[id]));
}

// The served graph materializes each stage of the stable sigmoid in BF16.
kernel void deepseek41_vision_served_swiglu(
    constant uint &elements [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *up [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= elements) return;
    const bfloat g = bfloat(gate[i]);
    const float e = float(bfloat(precise::exp(abs(float(g)))));
    const float tail = float(bfloat(1.f / float(bfloat(1.f + e))));
    const bfloat prob = bfloat(float(g) < 0 ? tail : 1.f - tail);
    out[i] = float(bfloat(float(bfloat(float(g) * float(prob))) * up[i]));
}

kernel void deepseek41_vision_served_gelu(
    constant uint &elements [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= elements) return;
    const float t = float(bfloat(x[i] * 0.70703125f));
    const float e = float(bfloat(deepseek41_vision_erf(t)));
    const float r = float(bfloat(x[i] * float(bfloat(e + 1.f))));
    out[i] = float(bfloat(r * 0.5f));
}
