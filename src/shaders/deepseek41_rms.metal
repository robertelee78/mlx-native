#include <metal_stdlib>
using namespace metal;

struct Dsv41RmsParams {
    uint width;
    uint projection;
    float epsilon;
};

// One SIMD group per row. Mirror the CPU diagnostic reduction: four
// interleaved groups of eight, with 16-way carries before the final fold.
// A tree sum can shift an HC coefficient enough to cross a BF16 midpoint.
kernel void deepseek41_rms_f32(
    constant Dsv41RmsParams &p [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const float *values [[buffer(2)]],
    device float *output [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint base = row * p.width;
    float small = 0, medium = 0, large = 0;
    for (uint i = lane; i < p.width; i += 32) {
        const float x = input[base + i];
        small += x * x;
        if ((i & 511) >= 480) {
            medium += small;
            small = 0;
            if ((i & 8191) >= 8160) {
                large += medium;
                medium = 0;
            }
        }
    }
    const float partial = (small + medium) + large;
    float group = partial;
    for (ushort i = 8; i < 32; i += 8)
        group += simd_shuffle(partial, ushort((lane & 7) + i));
    float sum = simd_shuffle(group, 0);
    for (ushort i = 1; i < 8; i++) sum += simd_shuffle(group, i);

    const float mean = sum / float(p.width);
    const float rms = sqrt(mean + p.epsilon);
    const float reciprocal = 1.0f / rms;
    const float inv = fma(fma(-rms, reciprocal, 1.0f), reciprocal, reciprocal);
    if (p.projection) {
        if (lane < 24) output[row * 24 + lane] = values[row * 24 + lane] * inv;
    } else {
        for (uint i = lane; i < p.width; i += 32)
            output[base + i] = (input[base + i] * inv) * values[i];
    }
}
