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
//
// The unmodified reference translation unit supplies both dequantizers/tables.
// Dead stripping discards unrelated quantizers and their unresolved references.
// Binary format (LE): magic[8], header_bytes:u32, UTF-8 provenance header,
// then two sections: wire_id:u32, block_bytes:u32, block_count:u32,
// block_count packed blocks, block_count*256 F32 bits as u32.
#include "ggml-quants.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STRUCTURED_BLOCKS 32
#define RANDOM_BLOCKS 16
#define EDGE_BLOCKS 16
#define BLOCKS (STRUCTURED_BLOCKS + RANDOM_BLOCKS + EDGE_BLOCKS)
#define SEED 0x6633a25bu

_Static_assert(GGML_TYPE_IQ3_XXS == 18, "IQ3_XXS wire ID");
_Static_assert(GGML_TYPE_IQ2_S == 22, "IQ2_S wire ID");
_Static_assert(QK_K == 256, "block values");
_Static_assert(sizeof(block_iq3_xxs) == 98, "IQ3_XXS bytes");
_Static_assert(sizeof(block_iq2_s) == 82, "IQ2_S bytes");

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

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s output.bin\n", argv[0]); return 2; }
    const uint32_t endian = 1;
    if (*(const uint8_t *)&endian != 1) { fputs("requires little endian\n", stderr); return 2; }
    static block_iq3_xxs iq3[BLOCKS];
    static block_iq2_s iq2[BLOCKS];
    static float expected[BLOCKS*QK_K];
    const uint16_t edge[EDGE_BLOCKS] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
        0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e35, 0xfe35, 0x7c01, 0xfc01,
    };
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
    FILE * f = fopen(argv[1], "wb");
    if (!f) { perror("fixture open"); return 1; }
    const char header[] =
        "reference_revision=3c809f44383bcebc318b8cddd8c6d11aaa861e9b\n"
        "ggml_common_h_sha256=0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c\n"
        "ggml_quants_c_sha256=bcda33625707fdfcb1367cdd2bb1a2f017430162ec9623abc84ad17459698f73\n"
        "structured_blocks=32\nrandom_blocks=16\nedge_blocks=16\nseed=0x6633a25b\n"
        "oracle=unmodified_scalar_c_dequantizers\n"
        "fp_flags=-fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize\n";
    write_bytes(f, "N3IQD001", 8);
    write_u32(f, sizeof(header) - 1);
    write_bytes(f, header, sizeof(header) - 1);
    write_u32(f, GGML_TYPE_IQ3_XXS);
    write_u32(f, sizeof(block_iq3_xxs));
    write_u32(f, BLOCKS);
    write_bytes(f, iq3, sizeof(iq3));
    dequantize_row_iq3_xxs(iq3, expected, BLOCKS*QK_K);
    for (int i = 0; i < BLOCKS*QK_K; ++i) {
        uint32_t bits; memcpy(&bits, expected + i, 4); write_u32(f, bits);
    }
    write_u32(f, GGML_TYPE_IQ2_S);
    write_u32(f, sizeof(block_iq2_s));
    write_u32(f, BLOCKS);
    write_bytes(f, iq2, sizeof(iq2));
    dequantize_row_iq2_s(iq2, expected, BLOCKS*QK_K);
    for (int i = 0; i < BLOCKS*QK_K; ++i) {
        uint32_t bits; memcpy(&bits, expected + i, 4); write_u32(f, bits);
    }
    if (fclose(f)) { perror("fixture close"); return 1; }
    return 0;
}
