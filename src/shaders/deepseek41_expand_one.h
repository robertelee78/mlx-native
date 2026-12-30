#ifndef MLX_DEEPSEEK41_EXPAND_ONE
#define MLX_DEEPSEEK41_EXPAND_ONE
#include <metal_stdlib>
using namespace metal;

// Identical order and rounding to served_hc_expand for the four F32 streams
// of one row.
struct DS41ExpandOne {
    device const float *residual;
    device const float *post;
    device const float *comb;
    device float *stream;

    inline void store(uint row, uint col, uint width, float update) const thread {
        const uint first = row * 4;
        float4 z = 0;
        for (uint j = 0; j < 4; ++j) {
            const float v = residual[(first + j) * width + col];
            for (uint k = 0; k < 4; ++k) z[k] = fma(comb[(first + j) * 4 + k], v, z[k]);
        }
        for (uint k = 0; k < 4; ++k)
            stream[(first + k) * width + col] = float(bfloat(fma(update, post[first + k], z[k])));
    }
};
#endif
