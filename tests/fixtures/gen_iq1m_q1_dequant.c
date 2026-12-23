// Developer-only scalar-reference fixture generator; not part of the crate build.
// Reference revision: 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098.
// ggml-common.h SHA256: ff5e1db99778d9d418d88a289e25390dd125429e98c96bc92abf06503518a89d
// ggml-quants.c SHA256: dcaf2b907467d7a156b6bd4404cfff2a81a7ad1b59ce00cead1aaa7673a6715d
// Build ggml-quants.c and this file exactly as gen_iq_n3_dequant.c describes, then:
//   "$R/gen_iq1m_q1_dequant" tests/fixtures/iq1m_q1_dequant_v1.bin
// Format (LE): IQ1_M, Q1_0 then Q2_0; each is wire:u32, block_bytes:u32, block_values:u32,
// block_count:u32, packed blocks, block_count*block_values F32 values.
#include "ggml-quants.h"
#include <stdio.h>
#include <string.h>

// 64 blocks of 32 indices cover all 2048 grid entries.
#define STRUCTURED 64
#define RANDOM 32
#define EDGE 12
#define BLOCKS (STRUCTURED + RANDOM + EDGE)

static const uint16_t edge[EDGE] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x7c00, 0xfc00,
};
static uint32_t state = 0x6633a25bu;
static uint32_t random_u32(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
static void section(FILE * f, uint32_t wire, const void * blocks, uint32_t bytes,
                    uint32_t values, const float * expected) {
    const uint32_t head[4] = {wire, bytes, values, BLOCKS};
    fwrite(head, 4, 4, f);
    fwrite(blocks, bytes, BLOCKS, f);
    fwrite(expected, sizeof(float), BLOCKS * values, f);
}

int main(int argc, char ** argv) {
    static block_iq1_m m[BLOCKS];
    static block_q1_0 q[BLOCKS];
    static block_q2_0 t[BLOCKS];
    static float expected[BLOCKS * QK_K];
    _Static_assert(sizeof(block_iq1_m) == 56 && sizeof(block_q1_0) == 18
        && sizeof(block_q2_0) == 18, "layout");
    if (argc != 2) return 2;
    for (int n = 0; n < BLOCKS; ++n) {
        uint16_t d = 0x3401;
        if (n >= STRUCTURED + RANDOM) d = edge[n - STRUCTURED - RANDOM];
        else if (n >= STRUCTURED) d = ((random_u32() % 30u + 1u) << 10) | (random_u32() & 0x83ffu);
        q[n].d = d;
        for (int i = 0; i < 16; ++i) q[n].qs[i] = n < STRUCTURED ? 16*n + i : random_u32();
        for (int i = 0; i < 4; ++i) {
            const uint32_t s = n < STRUCTURED ? (n + i) * 0x249u + i * 0x53u : random_u32();
            m[n].scales[i] = (s & 0x0fffu) | (((d >> (4*i)) & 15u) << 12);
        }
        for (int l = 0; l < 32; ++l) {
            const unsigned index = n < STRUCTURED ? ((32*n + l) * 73u) & 2047u : random_u32() & 2047u;
            const unsigned high = (index >> 8) | (((n + l) & 1u) << 3);
            m[n].qs[l] = index;
            m[n].qh[l / 2] |= high << (4 * (l % 2));
        }
    }
    for (int n = 0; n < BLOCKS; ++n) memcpy(&t[n], &q[n], sizeof(t[n]));
    FILE * f = fopen(argv[1], "wb");
    if (!f) return 1;
    dequantize_row_iq1_m(m, expected, BLOCKS * QK_K);
    section(f, GGML_TYPE_IQ1_M, m, sizeof(*m), QK_K, expected);
    dequantize_row_q1_0(q, expected, BLOCKS * QK1_0);
    section(f, GGML_TYPE_Q1_0, q, sizeof(*q), QK1_0, expected);
    dequantize_row_q2_0(t, expected, BLOCKS * QK2_0);
    section(f, GGML_TYPE_Q2_0, t, sizeof(*t), QK2_0, expected);
    return fclose(f) != 0;
}
