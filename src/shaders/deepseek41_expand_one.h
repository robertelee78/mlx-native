#ifndef MLX_DEEPSEEK41_EXPAND_ONE
#define MLX_DEEPSEEK41_EXPAND_ONE
#include <metal_stdlib>
using namespace metal;

// Identical order and rounding to served_hc_expand for the four F32 streams.
struct DS41ExpandOne {
    device const float *residual;
    device const float *post;
    device const float *comb;
    device float *stream;

    inline void store(uint col, uint width, float update) const thread {
        float4 z = 0;
        for (uint j = 0; j < 4; ++j) {
            const float v = residual[j * width + col];
            for (uint k = 0; k < 4; ++k) z[k] = fma(comb[j * 4 + k], v, z[k]);
        }
        for (uint k = 0; k < 4; ++k)
            stream[k * width + col] = float(bfloat(fma(update, post[k], z[k])));
    }
};
#endif
