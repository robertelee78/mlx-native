// Developer-only scalar-reference fixture generator; not part of the crate build.
// Reference revision: 3c809f44383bcebc318b8cddd8c6d11aaa861e9b.
// ggml-common.h SHA256: 0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c
// ggml-quants.c SHA256: bcda33625707fdfcb1367cdd2bb1a2f017430162ec9623abc84ad17459698f73
//
// R is a checkout of that exact revision (or the resolved source/header subset).
// From the mlx-native root, on little-endian Apple Silicon:
//   cc -O2 -std=gnu11 -fno-fast-math -ffp-contract=off -fno-vectorize \
//      -fno-slp-vectorize -I"$R/ggml/include" -I"$R/ggml/src" \
//      -I"$R/ggml/src/ggml-cpu" -c "$R/ggml/src/ggml-quants.c" -o "$R/n3-quants.o"
//   cc -O2 -std=gnu11 -fno-fast-math -ffp-contract=off \
//      -I"$R/ggml/include" -I"$R/ggml/src" \
//      tests/fixtures/gen_iq_n3_dequant.c "$R/n3-quants.o" \
//      -Wl,-dead_strip -o "$R/gen_iq_n3_dequant"
//   "$R/gen_iq_n3_dequant" tests/fixtures/iq_n3_dequant_v1.bin
//   "$R/gen_iq_n3_dequant" --n4-n5 tests/fixtures/iq_n4_n5_dequant_v1.bin
//
// The unmodified reference translation unit supplies all dequantizers/tables.
// Dead stripping discards unrelated quantizers and their unresolved references.
// Binary format (LE): magic[8], header_bytes:u32, UTF-8 provenance header,
// then two (N3) or three (N4/N5) sections: wire_id:u32, block_bytes:u32, block_count:u32,
// block_count packed blocks, block_count*256 F32 bits as u32.
#include "ggml-quants.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STRUCTURED_BLOCKS 32
#define RANDOM_BLOCKS 16
#define EDGE_BLOCKS 16
#define BLOCKS (STRUCTURED_BLOCKS + RANDOM_BLOCKS + EDGE_BLOCKS)
// IQ1_S needs 64 blocks of 32 indices to cover all 2048 grid entries.
#define N45_STRUCTURED_BLOCKS 64
#define N45_BLOCKS (N45_STRUCTURED_BLOCKS + RANDOM_BLOCKS + EDGE_BLOCKS)
#define SEED 0x6633a25bu

_Static_assert(GGML_TYPE_IQ3_XXS == 18, "IQ3_XXS wire ID");
_Static_assert(GGML_TYPE_IQ2_S == 22, "IQ2_S wire ID");
_Static_assert(QK_K == 256, "block values");
_Static_assert(sizeof(block_iq3_xxs) == 98, "IQ3_XXS bytes");
_Static_assert(sizeof(block_iq2_s) == 82, "IQ2_S bytes");
_Static_assert(GGML_TYPE_IQ3_S == 21 && sizeof(block_iq3_s) == 110, "IQ3_S layout");
_Static_assert(GGML_TYPE_IQ2_XS == 17 && sizeof(block_iq2_xs) == 74, "IQ2_XS layout");
_Static_assert(GGML_TYPE_IQ1_S == 19 && sizeof(block_iq1_s) == 50, "IQ1_S layout");
_Static_assert(sizeof(float) == 4, "F32 bytes");

static const uint16_t edge[EDGE_BLOCKS] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
    0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e35, 0xfe35, 0x7c01, 0xfc01,
};

static uint32_t state = SEED;
static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void write_bytes(FILE * f, const void * bytes, size_t length) {
    if (fwrite(bytes, 1, length, f) != length) {
        perror("fixture write");
        exit(1);
    }
}
static void write_u32(FILE * f, uint32_t word) {
    const uint8_t bytes[4] = {word, word >> 8, word >> 16, word >> 24};
    write_bytes(f, bytes, sizeof(bytes));
}

static void write_section(FILE * f, uint32_t wire, const void * blocks, uint32_t bytes,
                          uint32_t count, const float * expected) {
    write_u32(f, wire);
    write_u32(f, bytes);
    write_u32(f, count);
    write_bytes(f, blocks, bytes * count);
    write_bytes(f, expected, count * QK_K * sizeof(float));
}

static void structured_iq3(block_iq3_xxs * b, int n) {
    memset(b, 0, sizeof(*b));
    b->d = 0x3401;
    for (int i = 0; i < 64; ++i) b->qs[i] = (64*n + i)*73;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux = ((n + ib) & 15u) << 28;
        for (int l = 0; l < 4; ++l) aux |= (((32*n + 4*ib + l)*37u) & 127u) << (7*l);
        memcpy(b->qs + 64 + 4*ib, &aux, sizeof(aux));
    }
}

static void structured_iq2(block_iq2_s * b, int n) {
    memset(b, 0, sizeof(*b));
    b->d = 0xb401;
    for (int ib = 0; ib < 8; ++ib) {
        b->scales[ib] = ((n + 2*ib) & 15u) | (((n + 2*ib + 9) & 15u) << 4);
        for (int l = 0; l < 4; ++l) {
            const unsigned lane = 4*ib + l;
            const unsigned index = ((32*n + lane)*73u) & 1023u;
            b->qs[lane] = index;
            b->qh[ib] |= (index >> 8) << (2*l);
            b->qs[32 + lane] = (32*n + lane)*37u;
        }
    }
}

static void generate_n3(FILE * f) {
    static block_iq3_xxs iq3[BLOCKS];
    static block_iq2_s iq2[BLOCKS];
    static float expected[BLOCKS*QK_K];
    for (int i = 0; i < BLOCKS; ++i) {
        structured_iq3(iq3 + i, i);
        structured_iq2(iq2 + i, i);
        if (i >= STRUCTURED_BLOCKS && i < STRUCTURED_BLOCKS + RANDOM_BLOCKS) {
            for (size_t j = 0; j < sizeof(iq3[i].qs); ++j) iq3[i].qs[j] = random_u32();
            for (size_t j = 0; j < sizeof(iq2[i].qs); ++j) iq2[i].qs[j] = random_u32();
            for (size_t j = 0; j < sizeof(iq2[i].qh); ++j) iq2[i].qh[j] = random_u32();
            for (size_t j = 0; j < sizeof(iq2[i].scales); ++j) iq2[i].scales[j] = random_u32();
            // Signed finite normal FP16 scales, including non-power-of-two mantissas.
            iq3[i].d = ((random_u32() % 30u + 1u) << 10) | (random_u32() & 0x83ffu);
            iq2[i].d = ((random_u32() % 30u + 1u) << 10) | (random_u32() & 0x83ffu);
        } else if (i >= STRUCTURED_BLOCKS + RANDOM_BLOCKS) {
            iq3[i].d = iq2[i].d = edge[i - STRUCTURED_BLOCKS - RANDOM_BLOCKS];
        }
    }
    dequantize_row_iq3_xxs(iq3, expected, BLOCKS*QK_K);
    write_section(f, GGML_TYPE_IQ3_XXS, iq3, sizeof(*iq3), BLOCKS, expected);
    dequantize_row_iq2_s(iq2, expected, BLOCKS*QK_K);
    write_section(f, GGML_TYPE_IQ2_S, iq2, sizeof(*iq2), BLOCKS, expected);
}

static void random_block(void * block, size_t bytes) {
    uint8_t * payload = block;
    for (size_t j = 2; j < bytes; ++j) payload[j] = random_u32();
    const uint16_t exponent = (random_u32() % 30u + 1u) << 10;
    const uint16_t d = exponent | (random_u32() & 0x83ffu);
    memcpy(block, &d, sizeof(d));
}

static void generate_n4_n5(FILE * f) {
    static block_iq3_s iq3[N45_BLOCKS];
    static block_iq2_xs iq2[N45_BLOCKS];
    static block_iq1_s iq1[N45_BLOCKS];
    static float expected[N45_BLOCKS*QK_K];
    for (int n = 0; n < N45_BLOCKS; ++n) {
        if (n >= N45_STRUCTURED_BLOCKS && n < N45_STRUCTURED_BLOCKS + RANDOM_BLOCKS) {
            random_block(iq3 + n, sizeof(*iq3));
            random_block(iq2 + n, sizeof(*iq2));
            random_block(iq1 + n, sizeof(*iq1));
            continue;
        }
        iq3[n].d = iq1[n].d = 0x3401;
        iq2[n].d = 0xb401;
        if (n >= N45_STRUCTURED_BLOCKS + RANDOM_BLOCKS) {
            iq3[n].d = iq2[n].d = iq1[n].d = edge[n - N45_STRUCTURED_BLOCKS - RANDOM_BLOCKS];
        }
        for (int ib = 0; ib < 8; ++ib) {
            iq3[n].scales[ib/2] |= ((n + ib) & 15u) << (4*(ib%2));
            iq2[n].scales[ib] = ((n + 2*ib) & 15u) | (((n + 2*ib + 9) & 15u) << 4);
            iq1[n].qh[ib] = ((n + ib) & 15u) << 12;
            for (int j = 0; j < 8; ++j) {
                const unsigned index = ((64*n + 8*ib + j)*73u) & 511u;
                iq3[n].qs[8*ib + j] = index;
                iq3[n].qh[ib] |= (index >> 8) << j;
            }
            for (int l = 0; l < 4; ++l) {
                const unsigned lane = 4*ib + l;
                const unsigned index = ((32*n + lane)*73u) & 2047u;
                const unsigned signs = (32*n + lane)*37u;
                iq3[n].signs[lane] = signs;
                iq2[n].qs[lane] = (index & 511u) | ((signs & 127u) << 9);
                iq1[n].qs[lane] = index;
                iq1[n].qh[ib] |= (index >> 8) << (3*l);
            }
        }
    }
    dequantize_row_iq3_s(iq3, expected, N45_BLOCKS*QK_K);
    write_section(f, GGML_TYPE_IQ3_S, iq3, sizeof(*iq3), N45_BLOCKS, expected);
    dequantize_row_iq2_xs(iq2, expected, N45_BLOCKS*QK_K);
    write_section(f, GGML_TYPE_IQ2_XS, iq2, sizeof(*iq2), N45_BLOCKS, expected);
    dequantize_row_iq1_s(iq1, expected, N45_BLOCKS*QK_K);
    write_section(f, GGML_TYPE_IQ1_S, iq1, sizeof(*iq1), N45_BLOCKS, expected);
}

int main(int argc, char ** argv) {
    const int n45 = argc == 3 && strcmp(argv[1], "--n4-n5") == 0;
    if (!n45 && argc != 2) { fprintf(stderr, "usage: %s [--n4-n5] output.bin\n", argv[0]); return 2; }
    const uint32_t endian = 1;
    if (*(const uint8_t *)&endian != 1) { fputs("requires little endian\n", stderr); return 2; }
    FILE * f = fopen(argv[argc - 1], "wb");
    if (!f) { perror("fixture open"); return 1; }
    char header[512];
    const int length = snprintf(header, sizeof(header),
        "reference_revision=3c809f44383bcebc318b8cddd8c6d11aaa861e9b\n"
        "ggml_common_h_sha256=0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c\n"
        "ggml_quants_c_sha256=bcda33625707fdfcb1367cdd2bb1a2f017430162ec9623abc84ad17459698f73\n"
        "structured_blocks=%d\nrandom_blocks=%d\nedge_blocks=%d\nseed=0x%08x\n"
        "oracle=unmodified_scalar_c_dequantizers\n"
        "fp_flags=-fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize\n",
        n45 ? N45_STRUCTURED_BLOCKS : STRUCTURED_BLOCKS, RANDOM_BLOCKS, EDGE_BLOCKS, SEED);
    if (length < 0 || (size_t)length >= sizeof(header)) { fputs("invalid header\n", stderr); return 1; }
    write_bytes(f, n45 ? "N45IQ001" : "N3IQD001", 8);
    write_u32(f, length);
    write_bytes(f, header, length);
    if (n45) generate_n4_n5(f);
    else generate_n3(f);
    if (fclose(f)) { perror("fixture close"); return 1; }
    return 0;
}
