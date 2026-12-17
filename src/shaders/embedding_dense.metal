#include <metal_stdlib>
using namespace metal;

struct EmbeddingDenseParams {
    uint vocab_size;
    uint embed_dim;
    uint n_tokens;
    uint reserved;
};

template <typename T, bool BF16_BOUNDARY = false>
inline void embedding_gather_dense_impl(
    device const T *weights,
    device const uint *token_ids,
    device float *output,
    constant EmbeddingDenseParams &p,
    uint2 gid) {
    const uint column = gid.x;
    const uint token_index = gid.y;
    if (column >= p.embed_dim || token_index >= p.n_tokens) {
        return;
    }
    const uint token = token_ids[token_index];
    if (token >= p.vocab_size) {
        output[token_index * p.embed_dim + column] = 0.0f;
        return;
    }
    const float value = float(weights[token * p.embed_dim + column]);
    output[token_index * p.embed_dim + column] =
        BF16_BOUNDARY ? float(bfloat(value)) : value;
}

kernel void embedding_gather_bf16_f32(
    device const bfloat *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    embedding_gather_dense_impl(weights, token_ids, output, p, gid);
}

kernel void embedding_gather_f16_f32(
    device const half *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    embedding_gather_dense_impl(weights, token_ids, output, p, gid);
}

kernel void embedding_gather_f32_f32(
    device const float *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    embedding_gather_dense_impl(weights, token_ids, output, p, gid);
}

kernel void embedding_gather_bf16_f32_bf16_boundary(
    device const bfloat *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    embedding_gather_dense_impl<bfloat, true>(weights, token_ids, output, p, gid);
}

kernel void embedding_gather_f16_f32_bf16_boundary(
    device const half *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    embedding_gather_dense_impl<half, true>(weights, token_ids, output, p, gid);
}

kernel void embedding_gather_f32_f32_bf16_boundary(
    device const float *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    embedding_gather_dense_impl<float, true>(weights, token_ids, output, p, gid);
}

kernel void embedding_gather_bf16_hc4(
    device const ushort *weights [[buffer(0)]],
    device const uint *token_ids [[buffer(1)]],
    device ushort *output [[buffer(2)]],
    constant EmbeddingDenseParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.embed_dim || gid.y >= p.n_tokens) return;
    const uint token = token_ids[gid.y];
    const ushort bits = token < p.vocab_size
        ? weights[size_t(token) * p.embed_dim + gid.x] : 0;
    // bfloat(float(x)) can be folded to x. Match a separately materialized
    // F32 gather and BF16 cast even for NaNs and signed subnormals.
    const ushort magnitude = bits & 0x7fff;
    const ushort value = magnitude > 0x7f80 ? 0x7fc0
                       : magnitude < 0x0080 ? (bits & 0x8000) : bits;
    const size_t base = size_t(gid.y) * 4 * p.embed_dim + gid.x;
    for (uint h = 0; h < 4; ++h) output[base + size_t(h) * p.embed_dim] = value;
}
