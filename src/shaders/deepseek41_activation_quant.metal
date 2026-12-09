#include <metal_stdlib>
using namespace metal;

// Separate V4.1 entrypoints. The block-64 and rotated kernels are not reused.
struct DeepSeek41ActivationQuantParams {
    uint rows;
    uint width;
};

inline uint aq_round_shift_even(uint value, uint shift) {
    if (shift == 0) return value;
    if (shift >= 32) return 0;
    const uint integer = value >> shift;
    const uint remainder = value & ((1u << shift) - 1u);
    const uint halfway = 1u << (shift - 1u);
    return integer + uint(remainder > halfway || (remainder == halfway && (integer & 1u)));
}

// Saturating finite E4M3, including its subnormals and both signs of zero.
inline uchar aq_e4m3_code(float value) {
    const uint raw = as_type<uint>(value);
    const uint sign = (raw >> 24) & 0x80u;
    const uint magnitude = min(raw & 0x7fffffffu, 0x43e00000u); // 448
    const int exponent = int(magnitude >> 23) - 127;
    const uint significand = (magnitude & 0x7fffffu) | 0x800000u;
    uint code;
    if (exponent < -6) {
        code = aq_round_shift_even(significand, uint(14 - exponent));
    } else {
        code = uint((exponent + 7) * 8) + aq_round_shift_even(significand, 20) - 8u;
    }
    return uchar(sign | min(code, 126u));
}

inline float aq_e4m3_value(uchar code) {
    const uint magnitude = uint(code) & 0x7fu;
    const uint exponent = magnitude >> 3;
    const uint mantissa = magnitude & 7u;
    const uint bits = exponent == 0
        ? as_type<uint>(float(mantissa) * 0.001953125f)
        : ((exponent + 120u) << 23) | (mantissa << 20);
    return as_type<float>(bits | ((uint(code) & 0x80u) << 24));
}

inline uchar aq_e2m1_code(float value, ushort input_bits) {
    const float x = min(fabs(value), 6.0f);
    uint code;
    if (x <= 0.25f) code = 0;
    else if (x < 0.75f) code = 1;
    else if (x <= 1.25f) code = 2;
    else if (x < 1.75f) code = 3;
    else if (x <= 2.5f) code = 4;
    else if (x < 3.5f) code = 5;
    else if (x <= 5.0f) code = 6;
    else code = 7;
    return uchar(code | ((uint(input_bits) >> 12) & 8u));
}

inline float aq_e2m1_value(uchar code) {
    constexpr float levels[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return as_type<float>(as_type<uint>(levels[uint(code) & 7u])
        | ((uint(code) & 8u) << 28));
}

// Divide BF16 by an exact power of two without flushing BF16 subnormals or
// losing signed zero. Quotients below F32's normal range round to zero in
// both destination formats, so their magnitude need not be materialized.
inline float aq_bf16_div_pow2(ushort value, int scale_exponent) {
    const uint sign = (uint(value) & 0x8000u) << 16;
    const uint magnitude = uint(value) & 0x7fffu;
    if (magnitude == 0) return as_type<float>(sign);
    uint bits;
    int exponent;
    if ((magnitude >> 7) == 0) {
        bits = as_type<uint>(float(magnitude));
        exponent = int((bits >> 23) & 255u) - 133 - scale_exponent;
    } else {
        bits = magnitude << 16;
        exponent = int(bits >> 23) - scale_exponent;
    }
    if (exponent <= 0) return as_type<float>(sign);
    return as_type<float>(sign | (uint(exponent) << 23) | (bits & 0x7fffffu));
}

// IEEE F32 multiplication by 2^exponent, including subnormal reconstruction
// and overflow. Returning bits avoids any subsequent arithmetic flushing.
inline uint aq_mul_pow2_bits(float value, int exponent) {
    const uint raw = as_type<uint>(value);
    const uint sign = raw & 0x80000000u;
    if ((raw & 0x7fffffffu) == 0) return sign;
    const int output_exponent = int((raw >> 23) & 255u) + exponent;
    if (output_exponent >= 255) return sign | 0x7f800000u;
    if (output_exponent <= 0) {
        return sign | aq_round_shift_even((raw & 0x7fffffu) | 0x800000u,
                                          uint(1 - output_exponent));
    }
    return sign | (uint(output_exponent) << 23) | (raw & 0x7fffffu);
}

inline ushort aq_bf16_round(uint bits) {
    if ((bits & 0x7f800000u) == 0x7f800000u) return ushort(bits >> 16);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// FORMAT: 0=FP8/E8M0 per32, 1=FP4/E8M0 per32, 2=FP4/E4M3 per16.
// One SIMD group owns one quantization group, without global scratch or copies.
template<uint FORMAT, bool FAKE>
inline void aq_group(
        constant DeepSeek41ActivationQuantParams &p,
        device const ushort *input,
        device ushort *fake_output,
        device uchar *values,
        device uchar *scales,
        device atomic_uint *status,
        uint2 group, uint lane) {
    constexpr uint block = FORMAT == 2 ? 16u : 32u;
    if (group.y >= p.rows || group.x >= p.width / block) return;
    const ulong base = ulong(group.y) * p.width + ulong(group.x) * block;
    const ushort raw = lane < block ? input[base + lane] : ushort(0);
    const uint magnitude = uint(raw) & 0x7fffu;
    if (simd_any(magnitude >= 0x7f80u)) {
        if (lane == 0) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    const uint max_bits = simd_max(magnitude) << 16;
    uchar scale_code;
    float scale;
    int scale_exponent = 0;
    float normalized;
    if (FORMAT == 2) {
        // Round the scale BEFORE quantization. The nonzero E4M3 floor is 2^-9.
        const float maximum = max(as_type<float>(max_bits), 0.01171875f);
        scale_code = aq_e4m3_code(precise::divide(maximum, 6.0f));
        scale = aq_e4m3_value(scale_code);
        // Any BF16 subnormal is far below half the smallest scaled FP4 step.
        const float x = magnitude < 0x80u
            ? as_type<float>((uint(raw) & 0x8000u) << 16)
            : as_type<float>(uint(raw) << 16);
        normalized = precise::divide(x, scale);
    } else {
        const float floor = FORMAT == 0 ? 1.0e-4f : 7.052966104933725e-38f;
        const float inverse = FORMAT == 0 ? (1.0f / 448.0f) : (1.0f / 6.0f);
        // Association is intentional: the reference multiplies the reciprocal.
        const uint product = as_type<uint>(max(as_type<float>(max_bits), floor) * inverse);
        const uint exponent = (product >> 23) + uint((product & 0x7fffffu) != 0);
        scale_code = uchar(exponent);
        scale = as_type<float>(exponent << 23);
        scale_exponent = int(exponent) - 127;
        normalized = aq_bf16_div_pow2(raw, scale_exponent);
    }
    const uchar code = FORMAT == 0 ? aq_e4m3_code(normalized) : aq_e2m1_code(normalized, raw);
    if (FAKE) {
        if (lane < block) {
            const float quantized = FORMAT == 0 ? aq_e4m3_value(code) : aq_e2m1_value(code);
            const uint result = FORMAT == 2 ? as_type<uint>(quantized * scale)
                                          : aq_mul_pow2_bits(quantized, scale_exponent);
            fake_output[base + lane] = aq_bf16_round(result);
        }
    } else {
        if (lane == 0) scales[ulong(group.y) * (p.width / block) + group.x] = scale_code;
        if (FORMAT == 0) {
            values[base + lane] = code;
        } else {
            const uint high = simd_shuffle_down(uint(code), 1);
            if (lane < block && (lane & 1u) == 0) {
                values[(base + lane) / 2] = code | (high << 4);
            }
        }
    }
}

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
