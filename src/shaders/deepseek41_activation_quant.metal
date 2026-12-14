#ifndef MLX_DEEPSEEK41_ACTIVATION_QUANT
#include "deepseek41_activation_quant.h"
#endif

#define AQ_ENCODED(NAME, FORMAT) \
kernel void NAME( \
        constant DeepSeek41ActivationQuantParams &p [[buffer(0)]], \
        device const ushort *input [[buffer(1)]], \
        device uchar *values [[buffer(2)]], \
        device uchar *scales [[buffer(3)]], \
        device atomic_uint *status [[buffer(4)]], \
        uint2 group [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_threadgroup]]) { \
    aq_group<FORMAT, false>(p, input, nullptr, values, scales, status, group, lane); \
}

#define AQ_FAKE(NAME, FORMAT) \
kernel void NAME( \
        constant DeepSeek41ActivationQuantParams &p [[buffer(0)]], \
        device ushort *data [[buffer(1)]], \
        device atomic_uint *status [[buffer(2)]], \
        uint2 group [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_threadgroup]]) { \
    aq_group<FORMAT, true>(p, data, data, nullptr, nullptr, status, group, lane); \
}

AQ_ENCODED(deepseek41_activation_quant_fp8_e4m3_e8m0_b32, 0)
AQ_FAKE(deepseek41_activation_quant_fp8_e4m3_e8m0_b32_fake_bf16, 0)
AQ_ENCODED(deepseek41_activation_quant_mxfp4_e2m1_e8m0_b32, 1)
AQ_FAKE(deepseek41_activation_quant_mxfp4_e2m1_e8m0_b32_fake_bf16, 1)
AQ_ENCODED(deepseek41_activation_quant_kvfp4_e2m1_e4m3_b16, 2)
AQ_FAKE(deepseek41_activation_quant_kvfp4_e2m1_e4m3_b16_fake_bf16, 2)
