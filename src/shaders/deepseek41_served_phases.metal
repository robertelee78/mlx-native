#include <metal_stdlib>
using namespace metal;

// One group per row, one lane per adjacent channel pair. Keep the reciprocal
// separate from the position multiply: periods are already rounded to F32.
kernel void deepseek41_served_phases_forward(
    constant uint2& span [[buffer(0)]],
    device const float* periods [[buffer(1)]],
    device float* phases [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint pair [[thread_index_in_threadgroup]]) {
    const float pos = float(span.y) * float(span.x + row);
    const float angle = pos * (1.0f / periods[pair]);
    const uint offset = row * 64 + pair * 2;
    phases[offset] = metal::fast::cos(angle);
    phases[offset + 1] = metal::fast::sin(angle);
}
