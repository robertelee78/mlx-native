// Scalar reference fixture generator. No production dependency.
// Reference A: 3c809f44383bcebc318b8cddd8c6d11aaa861e9b
// Reference B: 4c4de092d03c1be09101c03adde849b0d7a93a40
// A ggml/src/ggml-impl.h SHA256 c84c8f9e3c246504602f5cd388ba54e36691e46bf150e4d70ae857bb823c985f
// A ggml/src/ggml-quants.c SHA256 bcda33625707fdfcb1367cdd2bb1a2f017430162ec9623abc84ad17459698f73
// B ggml/src/ggml-impl.h SHA256 7bb6f965854445fc53206300931e5b45bbea8e878f2858a858995720f300fd31
// B ggml/src/ggml-quants.c SHA256 bfb2b340b80c0f4e5772ca5594325ef2ed576d99b3a23e3d84777e21c3a737d9
// Selected function bodies below are verbatim; scaffolding and inputs are local.
// Regenerate: clang -std=c11 -O0 tests/support/storage_reference.c -o /tmp/storage-reference
//            /tmp/storage-reference > tests/fixtures/adr066_storage.txt
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GGML_RESTRICT restrict
#define QK_MXFP4 32
#define QK_MXFP8 32
#define GGML_E8M0_TO_FP32 ggml_e8m0_to_fp32
#define GGML_E8M0_TO_FP32_HALF ggml_e8m0_to_fp32_half
typedef struct { uint8_t e, qs[16]; } block_mxfp4;
typedef struct { uint8_t e, qs[32]; } block_mxfp8;
static const int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
static inline float ggml_e8m0_to_fp32(uint8_t x) {
    uint32_t bits;  // Stores the raw bit representation of the float

    // Handle special case for minimum exponent (denormalized float)
    if (x == 0) {
        // Bit pattern for 2^(-127):
        // - Sign bit: 0 (positive)
        // - Exponent: 0 (denormalized number)
        // - Mantissa: 0x400000 (0.5 in fractional form)
        // Value = 0.5 * 2^(-126) = 2^(-127)
        bits = 0x00400000;
    }
    // note: disabled as we don't need to handle NaNs
    //// Handle special case for NaN (all bits set)
    //else if (x == 0xFF) {
    //    // Standard quiet NaN pattern:
    //    // - Sign bit: 0
    //    // - Exponent: all 1s (0xFF)
    //    // - Mantissa: 0x400000 (quiet NaN flag)
    //    bits = 0x7FC00000;
    //}
    // Normalized values (most common case)
    else {
        // Construct normalized float by shifting exponent into position:
        // - Exponent field: 8 bits (positions 30-23)
        // - Mantissa: 0 (implicit leading 1)
        // Value = 2^(x - 127)
        bits = (uint32_t) x << 23;
    }

    float result;  // Final float value
                   // Safely reinterpret bit pattern as float without type-punning issues
    memcpy(&result, &bits, sizeof(float));
    return result;
}

static inline float ggml_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;

    // For x < 2: use precomputed denormal patterns
    if (x < 2) {
        // 0x00200000 = 2^(-128), 0x00400000 = 2^(-127)
        bits = 0x00200000 << x;
    }
    // For x >= 2: normalized exponent adjustment
    else {
        // 0.5 * 2^(x-127) = 2^(x-128) = normalized with exponent (x-1)
        bits = (uint32_t)(x - 1) << 23;
    }
    // Note: NaNs are not handled here

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
}

static inline float ggml_f8_e4m3_to_fp32(uint8_t x) {
    const uint8_t ax = x & 0x7F;
    if (ax == 0x7F) {
        // OCP FP8 defines both 0x7F and 0xFF as NaN; the sign need not be preserved.
        return NAN;
    }

    const int exp = (ax >> 3) & 0xF;
    const int man = ax & 0x7;
    // OCP FP8 rev. 1.1, section 5.1: subnormal magnitude = M * 2^-9; normal magnitude = (1 + M / 8) * 2^(E - 7).
    const float value = exp == 0
        ? ldexpf((float) man, -9)
        : ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return x & 0x80 ? -value : value;
}

static inline float ggml_e4m3_to_fp32(uint8_t x) {
    const int sign = x & 0x80;
    const int exp  = (x >> 3) & 0xF;
    const int man  = x & 0x7;
    float v;
    if (exp == 0xF && man == 0x7) {
        v = NAN;
    } else if (exp == 0) {
        v = ldexpf((float) man, -9);
    } else {
        v = ldexpf((float) (8 + man), exp - 10);
    }
    return sign ? -v : v;
}

void dequantize_row_mxfp4(const block_mxfp4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK_MXFP4;

    assert(k % qk == 0);

    const int nb = k / qk;

    for (int i = 0; i < nb; i++) {
        const float d = GGML_E8M0_TO_FP32_HALF(x[i].e);

        for (int j = 0; j < qk/2; ++j) {
            const int8_t x0 = kvalues_mxfp4[x[i].qs[j] & 0x0F];
            const int8_t x1 = kvalues_mxfp4[x[i].qs[j] >>   4];

            y[i*qk + j + 0   ] = x0*d;
            y[i*qk + j + qk/2] = x1*d;
        }
    }
}

void dequantize_row_mxfp8(const block_mxfp8 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK_MXFP8;

    assert(k % qk == 0);

    const int64_t nb = k / qk;

    for (int64_t i = 0; i < nb; i++) {
        // exact: e4m3 * 2^(e-127) is representable in fp32 for every code and scale
        const float d = x[i].e == 0xFF ? NAN : GGML_E8M0_TO_FP32(x[i].e);

        for (int j = 0; j < qk; ++j) {
            y[i*qk + j] = ggml_e4m3_to_fp32(x[i].qs[j])*d;
        }
    }
}

static uint32_t seed = 0x0661017;
static uint8_t next_byte(void) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return (uint8_t)seed;
}
static void emit(const char *kind, const uint8_t *bytes, int n, const float *out, int count) {
    printf("%s ", kind);
    for (int i=0; i<n; ++i) printf("%02x", bytes[i]);
    putchar(' ');
    for (int i=0; i<count; ++i) {
        uint32_t bits; memcpy(&bits, &out[i], sizeof(bits));
        printf("%08x", bits);
    }
    putchar('\n');
}
int main(void) {
    float out[256];
    uint8_t fp8[256];
    for (int i=0; i<256; ++i) { fp8[i]=(uint8_t)i; out[i]=ggml_f8_e4m3_to_fp32(fp8[i]); }
    emit("f8_e4m3", fp8, 256, out, 256);
    for (int e=0; e<256+16; ++e) {
        block_mxfp4 a; block_mxfp8 b;
        a.e=b.e=e<256?(uint8_t)e:next_byte();
        for (int j=0; j<16; ++j) a.qs[j]=e<256?(uint8_t)(j|((15-j)<<4)):next_byte();
        for (int j=0; j<32; ++j) b.qs[j]=e<256?(uint8_t)((e*32+j)&255):next_byte();
        dequantize_row_mxfp4(&a,out,32); emit("mxfp4",(const uint8_t *)&a,17,out,32);
        dequantize_row_mxfp8(&b,out,32); emit("mxfp8",(const uint8_t *)&b,33,out,32);
    }
}
