// Developer-only row fixture generator, never linked into production.
// Reference A: 3c809f44383bcebc318b8cddd8c6d11aaa861e9b.
// ggml-quants.c SHA256 bcda33625707fdfcb1367cdd2bb1a2f017430162ec9623abc84ad17459698f73.
// The four dequantizer bodies and get_scale_min_k4 below are verbatim from A.
// FP8/MXFP8 bodies and their pinned A/B provenance are reused without changes.
// BF16 conversion below follows A ggml-impl.h's RN-even/quiet-NaN policy.
// Build only after the candidate is frozen:
// clang -std=c11 -O0 -ffp-contract=off tests/support/engram_rows_reference.c -o /tmp/engram-rows-reference
// /tmp/engram-rows-reference > tests/fixtures/adr066_engram_rows.txt
// Columns: kind, encoded-row hex, expected BF16 bits, expected F32 bits.
#define main storage_fixture_main
#include "storage_reference.c"
#undef main

#define QK8_0 32
#define QK_K 256
#define QK4_NL 32
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
typedef struct { uint16_t d, dmin; uint8_t scales[12], qh[32], qs[128]; } block_q5_K;
typedef struct { uint8_t ql[128], qh[64]; int8_t scales[16]; uint16_t d; } block_q6_K;
typedef struct { uint16_t d; uint8_t qs[16]; } block_iq4_nl;
_Static_assert(sizeof(block_q8_0) == 34, "Q8_0 layout");
_Static_assert(sizeof(block_q5_K) == 176, "Q5_K layout");
_Static_assert(sizeof(block_q6_K) == 210, "Q6_K layout");
_Static_assert(sizeof(block_iq4_nl) == 18, "IQ4_NL layout");
static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
static float half_to_float(uint16_t bits) {
    _Float16 value;
    memcpy(&value, &bits, sizeof(value));
    return (float)value;
}
#define GGML_FP16_TO_FP32 half_to_float

void dequantize_row_q8_0(const block_q8_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK8_0;

    assert(k % qk == 0);

    const int nb = k / qk;

    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);

        for (int j = 0; j < qk; ++j) {
            y[i*qk + j] = x[i].qs[j]*d;
        }
    }
}

static inline void get_scale_min_k4(int j, const uint8_t * GGML_RESTRICT q, uint8_t * GGML_RESTRICT d, uint8_t * GGML_RESTRICT m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

void dequantize_row_q5_K(const block_q5_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    for (int i = 0; i < nb; i++) {
        const uint8_t * ql = x[i].qs;
        const uint8_t * qh = x[i].qh;

        const float d = GGML_FP16_TO_FP32(x[i].d);
        const float min = GGML_FP16_TO_FP32(x[i].dmin);

        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

void dequantize_row_q6_K(const block_q6_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT ql = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT sc = x[i].scales;

        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequantize_row_iq4_nl(const block_iq4_nl * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    const int64_t nb = k / QK4_NL;

    for (int i = 0; i < nb; i++) {

        const uint8_t * qs = x[i].qs;

        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < QK4_NL/2; ++j) {
            y[j+       0] = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j+QK4_NL/2] = d * kvalues_iq4nl[qs[j] >>  4];
        }
        y  += QK4_NL;
        qs += QK4_NL/2;
    }
}

static uint16_t bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffff) > 0x7f800000) return (bits >> 16) | 64;
    return (bits + (0x7fff + ((bits >> 16) & 1))) >> 16;
}
static void row_record(const char *kind, const void *input, int bytes, const float out[256], int raw_bf16) {
    const uint8_t *encoded = input;
    printf("%s ", kind);
    for (int i = 0; i < bytes; ++i) printf("%02x", encoded[i]);
    putchar(' ');
    for (int i = 0; i < 256; ++i) {
        uint16_t bits;
        if (raw_bf16) memcpy(&bits, encoded + 2*i, 2);
        else bits = bf16_bits(out[i]);
        printf("%04x", bits);
    }
    putchar(' ');
    for (int i = 0; i < 256; ++i) {
        uint32_t bits;
        memcpy(&bits, out + i, 4);
        printf("%08x", bits);
    }
    putchar('\n');
}
static void random_bytes(void *input, int bytes) {
    uint8_t *out = input;
    for (int i = 0; i < bytes; ++i) out[i] = next_byte();
}
static const uint16_t scales[] = {
    0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x0401, 0x3555,
    0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e01,
    0x7c01, 0xfe01, 0x3c04, 0x3c0c, 0xbc04, 0xbc0c, 0x3bff,
};
int main(void) {
    const uint16_t endian = 1;
    assert(*(const uint8_t *)&endian == 1);
    float out[256];
    // All 256 FP8 codes at every E8M0 scale, including BF16 subnormal ties,
    // finite overflow, signed zero, NaN codes and the fork's NaN scale.
    for (int e = 0; e < 256; ++e) {
        block_mxfp8 blocks[8];
        for (int b = 0; b < 8; ++b) {
            blocks[b].e = e;
            for (int j = 0; j < 32; ++j) blocks[b].qs[j] = 32*b+j;
        }
        dequantize_row_mxfp8(blocks, out, 256);
        row_record("mxfp8", blocks, sizeof(blocks), out, 0);
    }
    uint8_t fp8[256];
    for (int i = 0; i < 256; ++i) { fp8[i] = i; out[i] = ggml_f8_e4m3_to_fp32(i); }
    row_record("f8_e4m3", fp8, sizeof(fp8), out, 0);
    const int nscale = sizeof(scales) / sizeof(scales[0]);
    for (int r = 0; r < nscale + 64; ++r) {
        block_q8_0 q8[8]; block_iq4_nl iq4[8]; block_q5_K q5; block_q6_K q6;
        random_bytes(q8, sizeof(q8)); random_bytes(iq4, sizeof(iq4));
        random_bytes(&q5, sizeof(q5)); random_bytes(&q6, sizeof(q6));
        if (r < nscale) {
            for (int b = 0; b < 8; ++b) {
                q8[b].d = iq4[b].d = scales[(r+b) % nscale];
                for (int j = 0; j < 32; ++j) q8[b].qs[j] = (int8_t)(32*b+j);
                for (int j = 0; j < 16; ++j) iq4[b].qs[j] = j | ((15-j) << 4);
            }
            q5.d = scales[r]; q5.dmin = scales[(r+7) % nscale];
            q6.d = scales[r];
            for (int j = 0; j < 16; ++j) q6.scales[j] = (int8_t)(17*j);
            // Packed scale/min high bits, both qh selectors, and all quants.
            for (int j = 0; j < 12; ++j) q5.scales[j] = (uint8_t)(r*31+j*23);
        }
        dequantize_row_q8_0(q8, out, 256); row_record("q8_0", q8, sizeof(q8), out, 0);
        dequantize_row_q5_K(&q5, out, 256); row_record("q5_k", &q5, sizeof(q5), out, 0);
        dequantize_row_q6_K(&q6, out, 256); row_record("q6_k", &q6, sizeof(q6), out, 0);
        dequantize_row_iq4_nl(iq4, out, 256); row_record("iq4_nl", iq4, sizeof(iq4), out, 0);
    }
    // Every BF16 payload, including signaling NaNs, is already destination dtype.
    for (int r = 0; r < 256; ++r) {
        uint16_t raw[256];
        for (int i = 0; i < 256; ++i) {
            raw[i] = 256*r+i;
            uint32_t bits = (uint32_t)raw[i] << 16;
            memcpy(out+i, &bits, 4);
        }
        row_record("bf16", raw, sizeof(raw), out, 1);
    }
    return ferror(stdout) ? 1 : 0;
}
