# mlx-native

[![Crates.io](https://img.shields.io/crates/v/mlx-native.svg)](https://crates.io/crates/mlx-native)
[![docs.rs](https://docs.rs/mlx-native/badge.svg)](https://docs.rs/mlx-native)
[![License: MIT AND Apache-2.0 AND BSL-1.0](https://img.shields.io/badge/License-MIT%20AND%20Apache--2.0%20AND%20BSL--1.0-blue.svg)](#license)

Pure-Rust Metal GPU compute library for transformer inference on Apple Silicon. Built as the GPU backend for the [hf2q](https://github.com/robertelee78/hf2q) inference engine.

## When to use this

mlx-native is the right tool when **all** of these hold:

- You're running transformer (or Mamba / Gated DeltaNet) **inference on Apple Silicon**
- Your weights are **GGUF, MLX-quant, or safetensors** (no PyTorch checkpoints, no ONNX)
- You want **low Metal decode latency** and are willing to drive a kernel-dispatch API
- You're fine assembling the forward pass yourself — there is no `Tensor` type, no `Module` system, no model zoo

Reach for **[candle](https://github.com/huggingface/candle)** instead if you need autograd / training, multi-backend support (CUDA / CPU / WASM), Python bindings, ONNX import, a built-in model zoo, or a high-level tensor algebra surface. The two are complementary: candle is "PyTorch-shaped Rust ML framework," mlx-native is the Metal compute backend of a GGUF-native inference engine.

### What we do that candle's Metal backend doesn't

- **One `MTLCommandBuffer` + one `ComputeCommandEncoder` per forward pass** (`GraphExecutor` / `GraphSession`) — candle's Metal backend defaults to flushing into a fresh command buffer every 50 dispatches (`CANDLE_METAL_COMPUTE_PER_BUFFER`, verified in `candle-metal-kernels/src/metal/commands.rs`)
- **TurboQuant KV cache** — Lloyd-Max codebooks (2 / 3 / 4-bit nibble-packed) and byte-packed higher-bit (5 / 6 / 8-bit) variants, with fused Hadamard incoherence transform
- **MoE routing on GPU** — `moe_gate` + `moe_softmax_topk` + V3 parallel SG-tournament top-K (`fused_moe_routing_f32`, default-on), expert-routed quantized matmul, and prepared staged-M8 Q4_K/Q6_K gate/up/down projections with BF16 intermediates (no CPU round-trip for top-k expert selection)
- **Custom Metal kernels for state-space models** — `gated_delta_net` (+ chunk variants), `ssm_conv`, `ssm_norm_gate`, `tri_solve`, `cumsum`
- **Shape-specialized prefill** — D=256 / D=512 tiled flash-attention kernels (bf16 + F16 / BF16 `_resume` dispatchers) tuned for production model shapes (Qwen3, Gemma 4)
- **Fused norm-family kernels** — `fused_norm_add`, `fused_residual_norm`, `fused_post_attn_triple_norm`, `fused_post_ff_norm2_endlayer` (+ `_v2` default-on), `fused_moe_wsum_norm_add`, `fused_moe_wsum_post_ff_norm2_endlayer_v2`, `fused_head_norm_rope` (+ batch family)
- **Precompiled `.metallib` at packaging time** — 112 shaders baked in; eliminates cold-start MSL compile (`MLX_PRECOMPILED_METALLIB` default-on; set `=0` to disable)
- **GPU-resident sampling** — `softmax_sample` eliminates the logits-to-CPU readback on the hot path
- **Sliding-window KV cache copy with ring wrap** — single GPU kernel instead of CPU-side index math
- **Explicit barrier control** — `session.barrier()` and `session.barrier_between(reads, writes)` for precise GPU sync between dependent ops

### Trade-offs to know going in

- **Apple Silicon only.** No CPU, no CUDA, no WASM. If you need to ship cross-platform, this is the wrong layer.
- **No autograd.** A growing set of backward + optimizer kernels exists — SiLU / RMSNorm / softmax / log / row-sum / embedding-scatter / exp / divide / sqrt / outer-product / conv1d-depthwise-causal / MoE-weighted-sum / MoE-SwiGLU backward, differentiable affine qdq, Adam step, and `flash_attn_train` (forward + backward through attention with dQ/dK/dV) — but you wire the training loop yourself; there is no `Var` / `VarMap` / autodiff / `Module` system.
- **GGML matmul coverage is the inference subset, not the full set.** Q2_K, Q3_K, Q4_0, Q5_0, Q8_0, and Q6_K have dense mat-vec / mat-mat plus expert-routed variants; the production shapes also use tensor-core paths where implemented. Q4_K and Q5_K have dense mat-vec / mat-mat plus expert-routed (`mm_id`) variants. Q5_1 and IQ4_NL have dense and expert-routed variants. Q1_0, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S are expert-only: mat-vec, simdgroup mat-mat and tensor mat-mat, not dense kernels. Unquantized GGUF F32, F16, and BF16 retain native typed storage and use the corresponding dense and expert-ID kernels; direct dense embedding gather supports all three. Q4_1, Q8_1, and Q8_K are not supported in the Metal matmul path. MLX-format affine quantization supports 4 / 6 / 8-bit (no 3-bit).
- **No high-level model code.** This is a kernel library; the consumer (e.g. hf2q) builds the actual transformer forward pass.

## Status

**Active development, pre-1.0.** API may change between minor versions (`0.x.0 → 0.(x+1).0` signals breaking changes). Public functions and structs evolve as new model families are added. Patch versions (`0.x.y → 0.x.(y+1)`) are non-breaking.

### Migrating to 0.29

Exhaustive matches on `GgmlType` must now handle `NVFP4`. It is a storage
type, not a dense or expert matmul capability. Use `gguf::inkling::ExpertCodec`
to repack a row or `GgufFile::inkling_expert_rows` to decode a selected row.
Do not substitute MXFP4 or cast a Rust enum discriminant to a GGUF type ID.

The single-file `inkling2_loop` profile requires the explicit
`gguf::inkling::ENCODING_KEY` and `ENCODING` pair. NVFP4 (wire 40) stores
64 lanes per 36 bytes; each `.weight` needs F32 `.amax` and `.scale` vectors
and a one-element `.outer_scale_denominator`. The direct scale must match
the per-expert F32 quotient bit for bit. In this profile wire 43 denotes
32-lane MXFP8 only, without outer companions. Header admission checks layout;
row reads validate factors and the requested payload. These are not generic
unmarked GGUF encodings.

0.29.1 adds three independent Metal operation families. Retain all buffers and
plans through completion and publish only the committed cache rows.

- `ops::grouped_delta` handles four-stream residual mixing, embedding gates
  and consecutive-head DeltaNet. Supply disjoint state generations and insert
  a barrier between dependent calls.
- `ops::qsa` uses a per-batch `QsaPlan` for ratio-four sparse attention.
  Keep pooled indexer keys separate from the attention KV cache.
- `ops::inkling_state` handles relative attention, convolution and depth/message
  updates. Allocate a distinct `VisitCache` per logical visit, even when weights
  are shared. Both this module and `ops::qsa` include output barriers.

### Migrating to 0.28

IQ3_XXS and IQ2_S add CPU decoding and expert-routed GPU operations, not dense
matmul support. This is a breaking pre-1.0 release:

- The Rust discriminants of `GgmlType::MXFP4`, `MXFP8` and `F8_E4M3` change
  from 17/18/19 to 19/20/21. Rust enum casts are not GGUF wire IDs; preserve
  explicit wire-format mappings rather than serializing these discriminants.
- Replace `quant::iq_tables::render_metal_iq2xxs_tables` with
  `render_metal_iq_tables`. The renderer now emits the complete shared IQ block.
- Replace `METAL_IQ2XXS_BEGIN` / `METAL_IQ2XXS_END` with
  `METAL_IQ_TABLES_BEGIN` / `METAL_IQ_TABLES_END` when updating generated blocks.

The old renderer and marker names are removed, without compatibility aliases.

### V4.1 vision operation inventory

`ops::deepseek41_vision` supplies operation-level contracts, not a model graph.
Its F32 activation views may carry explicitly BF16-rounded values; callers
preserve each completed producer boundary rather than narrowing through F16.
Outputs must be writable, in-bounds and disjoint from their inputs.

| Vision operation | Native route |
|---|---|
| Patch-14 embedding, QKV, output, MLP and aligner projections | Existing F32/BF16 dense kernels; F16 weights use `dispatch_dense_matvec_f16w_f32io` per row to preserve activation range |
| Linear biases, residual sums and completed BF16 boundaries | Existing row-bias, elementwise-add and cast APIs |
| RMSNorm, width 1024, F32 scales | `dispatch_rms_norm_with_precision` |
| QKV split and head-layout permutations | Existing `qkv_split` and `transpose` APIs |
| Split-full-head 2D RoPE, 16 heads × 64 | `dispatch_deepseek41_vision_rope`, including source-grid slices |
| Full bidirectional attention | `dispatch_flash_attn_prefill_bf16_d64_postscale`, head-major, noncausal; F32 score scaling, BF16 exp probabilities for PV, F32 denominator |
| SiLU then multiply, intermediate 2816 | `dispatch_deepseek41_vision_swiglu_bf16`, rounding both producers |
| Padded channel-major 3×3 aligner gather | `dispatch_deepseek41_vision_unfold3x3` |
| Default-erf GELU, width 5120 | `dispatch_deepseek41_vision_gelu`, not the legacy tanh approximation |

These routes do not establish image preprocessing, full-model quality,
performance or serving admission.

### Migrating to 0.27

`gguf::TensorInfo` now records `shard_index`. Single-file struct literals
must provide `shard_index: 0`; parsed split-set tensors retain their actual
physical owner. `tensor_data_offset()` remains the first shard's offset,
not a flattened address. Use `GgufFile::tensor_source(name).range()` for
the tensor's absolute range in its owning retained source.

`GgufFile::open` discovers and validates a complete set from its
`-00001-of-NNNNN.gguf` entry. Configure `with_tensor_exclusions` before
loading or mapping: excluded names refuse every Metal load/view path while
bounded CPU reads remain available through `tensor_source`. Exclusions do
not revoke previously obtained buffers. Storage plans report excluded
logical bytes separately from page-rounded Metal roots; incidental shared
pages remain charged, not credited as reclaimed memory.

`try_clone_shard_file(index)` clones the parser's retained source rather than
reopening its pathname, including metadata-only members. Use it when a
whole-set fingerprint must describe the same files as tensor loading.
Clones share seek positions; concurrent consumers should use positioned reads.

### Migrating to 0.24

Prepared Q4_K/Q6_K expert consumers now borrow opaque `GroupedM8ExpertPlanes`,
not `PreparedGroupedM8Experts`. Update explicit function-pointer and wrapper
signatures accordingly; both pending and completed owners dereference to the
common planes. Direct storage fields are private: use `storage_bytes()` for
immutable plane accounting.

To retire raw expert storage, pass owned `GroupedM8Preparation` requests to
`prepare_quantized_matmul_id_ggml_grouped_m8_batch`. It validates the whole batch
before encoding, submits once, and returns `CompletedGroupedM8Experts` only
after a checked wait. Completed handles retain no raw source. The asynchronous
`PreparedGroupedM8Experts` contract remains source-retaining; dropping unrelated
source aliases is not proof of completion. Drop caller-held aliases and drain
originating residency removals before claiming physical reclamation.

Integer preparation does not require the Metal tensor API. Established expert
MM/MV, masked, slotted, paired and fused consumers read the same canonical
planes with their own capability checks and caller-owned execution scratch.
Charge preparation's simultaneous raw/prepared peak and execution scratch
separately; this ownership API does not establish model admission or throughput.

### Migrating to 0.23

BF16 AF4G64 staged decode projections use a precision-specific split profile.
Their scratch requirement can exceed the legacy F32 requirement: use
`dflash2_af4g64_staged_partial_elements_with_precision` with the dispatch's
precision. The legacy getter remains correct for F32 and context prefill.
This caller contract change is a minor release, not a patch release.

### Migrating to 0.22

`MlxError` is now non-exhaustive; downstream matches must retain a wildcard arm.
Tensor-API availability has a typed error contract and cached, per-registry
capability queries. Optional routes must check availability before encoding;
do not treat arbitrary pipeline failures as evidence of missing hardware support.

Q4_K, Q5_K, and Q4_0 kernels now widen the block scale before dividing by 16.
Model bytes and storage types are unchanged, but affected arithmetic and generated
text can differ from 0.21.9. Revalidate pinned outputs and quality comparisons;
bitwise agreement with the old half-precision quotient is not a correctness gate.

Q5_K few-row projections also use one explicit F32 block term across widths.
Requalify numerical bounds and model quality rather than preserving outputs
from the previous arithmetic.

D128 BF16 prefill preserves the supplied BF16 query and scales the accumulated
F32 dot products. Q/K/V and output storage remain BF16. This removes an extra
BF16 scaling-rounding step that can destroy dot-product cancellation.
Requalify numerical outputs rather than preserving the previous output bits.

`EncoderSession::reset_for_next_stage_keeping()` returns an opaque
`SubmittedCommand` for the committed stage. Callers that pipeline stages must
keep and check every submitted stage at their next host wait; success of the
last command buffer alone does not prove earlier stages succeeded.

Registration-only buffer pools retain weak residency identity for buffers that
already own their registration. Pool-owned allocations still retain the set
strongly. An otherwise idle loading-thread pool therefore no longer keeps a
removed model's copied-weight residency alive.

Known diagnostic limitation on macOS 27.2: Shader Validation can report faults
or produce wrong values in the existing Q6_K, stock Q8_0 and Class-B Q4_K paths
([#160](https://github.com/robertelee78/mlx-native/issues/160),
[#162](https://github.com/robertelee78/mlx-native/issues/162),
[#166](https://github.com/robertelee78/mlx-native/issues/166)).
Those shader files are byte-identical to 0.21.9; the failures are not claimed
fixed here, and their cause and relevance to ordinary execution remain open.
Unqualified experimental rewrites are not included in this release.

### Changelog — unreleased

- **v0.27.2 / retained shard identity** — exposes retained source clones,
  including metadata-only members, for source-bound set fingerprints.
  No tensor arithmetic or residency policy changes.

- **v0.27.1 / V4.1 vision operations** — adds precise split-head RoPE,
  padded 3×3 unfold, default-erf GELU and BF16-boundary SwiGLU. An additive
  D64 BF16 flash route scales F32 scores without re-rounding Q; legacy
  attention entry points keep their existing arithmetic.

- **v0.27.0 / V4.1 native primitives** — adds MXFP4 expert MV/MM,
  selected CPU table-row decoding, reference-exact BF16 activation
  quantization, and split GGUF loading with named residency exclusions.
  The public shard ownership field requires the minor-version migration
  above. These capabilities do not admit or qualify a complete V4.1 model.

- **v0.24.0 / canonical expert ownership** — a consuming, checked batch producer
  returns source-free completed Q4_K/Q6_K expert planes. Shared legacy arithmetic
  reads raw or canonical storage without reconstructing a raw bank. Q6 stock
  and NR2 reductions explicitly retain their independently measured original
  FMA associations. Independent original MV/MM goldens, masked and fused paths,
  and source-lifetime tests pass on M5 with ordinary execution, Shader
  Validation and combined Shader/Metal API Validation. Full-model memory,
  quality and performance qualification remain downstream gates.
  Runtime pipeline identities bind the complete registered compiler input,
  including shared headers.

- **v0.23.2 / source-ordered BF16 draft RMS** —
  `ops::dflash2_rms_norm::dispatch_dflash2_rms_norm_bf16` uses scalar-column
  accumulation, eight ordered SIMD partials, and one completed BF16 result
  boundary in F32 storage. Input and weight values are unchanged; the dispatcher
  allocates no conversion or scratch buffers. The checked width is bound
  inline; only epsilon is read from the caller's parameter buffer. Generic RMS
  arithmetic and existing dispatch APIs are unchanged. This additive operation
  does not by itself qualify a downstream model or establish performance.
- **v0.23.1 / BF16 register inputs** — the prepared register projection's
  `_with_precision` API accepts physical BF16 input with BF16 logical output.
  It prepares the existing table and sums directly, without an intermediate
  F32 activation buffer, and validates the BF16 handle's logical byte extent.
  Existing F32 input arithmetic, preparation and scratch contracts are unchanged;
  F32 output precision still requires F32 input.
- **Reference decode plan** —
  `dflash2_af4g64_decode_uses_register(rows, columns)` exposes the pinned
  Apple10 narrow-grid arithmetic-family law on the same fixed 40-core reference
  as the staged split law. Callers supply complete eight-row/64-column tiles.
  Gate/up pairs retain their separate one-pass plan. This is not a measured
  performance recommendation for arbitrary devices.

- BF16 AF4G64 register projections preserve the pinned register kernel's packed
  accumulation association and split reduction order. Legacy F32 arithmetic is
  unchanged; requalify BF16 model outputs rather than preserving prior bits.
- `MlxBuffer::view_dtype` reinterprets a complete logical byte window without
  copying, with checked span, alignment and divisibility. Root ownership,
  residency and read-only mapping authority remain attached to the view.
- `dispatch_dflash2_af4g64_prefill_with_precision` accepts real, unpadded row
  counts with masked final tiles and caller-owned compact F32 partials. BF16
  prefill uses reference32 splits and an unshifted K walk; F32 retains the
  legacy staged walk. Use the legacy staged partial-size getter for prefill.
- AF4G64 staged/decode projections with explicit BF16 precision now use the
  reference8 split profile and retain the tile-spread K walk. Callers must size
  scratch with `dflash2_af4g64_staged_partial_elements_with_precision`; the
  matching `dflash2_af4g64_staged_splits_with_precision` exposes the run count.
  This selects four runs for a 6144-by-2048 projection. Legacy/F32 getters and
  dispatch, context-prefill reference32 splits (BF16 spread0), gate/up, and
  register projections are unchanged. This profile correction is not a
  full-model parity or performance qualification.

Supported model families used in production:
- **Qwen3 / Qwen3.5 / Qwen3.6** (dense + MoE, GGUF)
- **Qwen3-VL** (vision-tower kernels: im2col / bilinear-resize / 2×2 block-merge / feature-concat + `RopeMultiMode::Vision`)
- **Gemma 4** (dense, with SWA + softcap, GQA)
- **DeepSeek V4 Flash 0731** (compressed sparse attention + MoE kernels)
- **BERT-style** embeddings (bge-small-en-v1.5)
- Generic transformer kernels for custom architectures

## What is this?

A thin, safe wrapper around Apple's Metal framework focused on compute shader dispatch for neural network inference. It handles buffer management, MSL shader compilation, and GPU command encoding so callers can focus on graph construction and execution.

**Apple Silicon only** — leverages unified memory (`StorageModeShared`) for zero-copy CPU↔GPU buffer access.

## Design principles

- **No panics** — all public APIs return `Result<T, MlxError>`
- **Zero-copy** — `StorageModeShared` buffers on Apple Silicon unified memory
- **Thread-safe** — `MlxDevice` and `MlxBuffer` are `Send + Sync`
- **Lazy compilation** — MSL shaders compiled on first use, then cached
- **Buffer pooling** — power-of-two arena allocator for reuse
- **Single-encoder graphs** — `GraphExecutor` batches all dispatches in a forward pass into one `MTLCommandBuffer` + one `ComputeCommandEncoder`. Measured ~13× lower per-dispatch wall vs per-op-encoder patterns at typical Q/K/V projection shape (Q5_K, n=4096, k=2816) in `bench_encoder_pattern_compare`; matches candle's default 50-per-buffer flush at production shapes

## Quick start

A Q4_0 GGUF mat-vec dispatch:

```rust
use mlx_native::{
    quantized_matmul_ggml, GgmlQuantizedMatmulParams, GgmlType,
    MlxDevice, KernelRegistry, DType,
};

let device = MlxDevice::new()?;
let mut registry = KernelRegistry::new();

let input  = device.alloc_buffer(k * 4, DType::F32, vec![k])?;              // f32 input
let weight = /* mmap GGUF Q4_0 blocks into an MlxBuffer */;
let output = device.alloc_buffer(n * 4, DType::F32, vec![n])?;

let mut enc = device.command_encoder()?;
quantized_matmul_ggml(
    &mut enc, &mut registry, &device,
    &input, &weight, &output,
    &GgmlQuantizedMatmulParams {
        m: 1,
        n: n as u32,
        k: k as u32,
        ggml_type: GgmlType::Q4_0,
    },
)?;
enc.commit_and_wait()?;
```

For multi-op forward passes, use `GraphExecutor` to batch all dispatches into a single command buffer with one GPU sync:

```rust
let executor = GraphExecutor::new(MlxDevice::new()?); // takes ownership
let mut session = executor.begin()?;

session.rms_norm(/* ... */)?;
session.barrier();                  // explicit barrier between dependent ops
session.quantized_matmul_ggml(/* ... */)?;
session.barrier();
session.flash_attn_vec(/* ... */)?;

session.finish()?;                  // one commit_and_wait for the whole pass
```

## Key types

| Type | Purpose |
|------|---------|
| `MlxDevice` | Metal device + command queue (entry point) |
| `MlxBuffer` | Typed Metal buffer with shape/dtype metadata + byte_offset slicing |
| `MlxBufferPool` | Arena allocator with power-of-two bucketing |
| `CommandEncoder` | Compute command submission (single dispatch path) |
| `KernelRegistry` | Lazy MSL compilation + pipeline cache |
| `GraphExecutor` / `GraphSession` | Single-encoder batched forward passes |
| `ComputeGraph` | Recorded graph IR (capture, fuse, replay) |
| `EncoderSession` | Per-stage encoder lifecycle with MTLSharedEvent stage-fences (ADR-019, `HF2Q_ENCODER_SESSION=1`) |
| `SubmittedCommand` | Retained committed stage whose completion and status the caller checks |
| `DispatchRecord` | Pre-baked dispatch metadata to skip per-call pipeline lookup + env-var reads (ADR-029) |
| `DType` | Element data type enum (F32, F16, BF16, U8/16/32, I32) |
| `MlxError` | Unified error type |
| `GgufFile` / `TensorInfo` | GGUF model file mmap + metadata |
| `SafetensorsFile` | Safetensors mmap + tensor loading |

Hot-path command-buffer and compute-encoder factories are scoped for pool-less
long-lived Rust workers. Labeled or externally exposed command buffers scope
their destruction; unlabeled internal buffers take the direct release path.
Compute-encoder labels are cleared immediately after `endEncoding` captures
their trace row. The isolated regression proves bounded command-buffer,
CFString, and autorelease-pool populations across repeated labeled sync and
async waves.
See [the command-buffer lifetime note](https://github.com/robertelee78/mlx-native/blob/main/docs/command-buffer-autorelease-lifetime-2026-08-08.md).

Command submission also scopes Metal's temporary residency-snapshot ownership,
including empty loading-device commits. File mappings remain owned by the Metal
no-copy resource through raw handles, recorded bindings, and retained GPU commands.
Consumers do not need an ambient autorelease pool around submission.
Pools registering already-resident external buffers keep only a weak residency
identity: a long-lived registration-only pool cannot postpone the final
buffer-owned set retirement.

### Inkling expert rows

Use `gguf::inkling::ExpertCodec` for per-row packing and F32 expansion, or
`GgufFile::inkling_expert_rows` for bounded reads of a marked matrix. The
single-file `inkling2_loop` profile requires `inkling2_loop.expert_encoding`
equal to `nvfp4_64_amax_divisor_mxfp8_32_v1`. Wire 40 stores four E4M3 scales
and 64 E2M1 values in 36 bytes. Each `.weight` requires F32 siblings `.amax`
and `.scale` per expert and `.outer_scale_denominator` with one element.
The reader checks `.scale` bitwise against the direct F32 quotient before
decoding. Wire 43 in this profile is MXFP8 (one scale per 32 values), never
unscaled FP8; it has no outer companions. Unmarked NVFP4 and ambiguous
cross-profile files are unsupported. Raw buffers are storage, not a matmul
capability. Header parsing alone does not check payload values.

### Selected CPU table rows

`gguf::GgufRowDecoder` decodes selected 256-wide rows from MXFP8, F8_E4M3,
Q8_0, Q6_K, Q5_K, IQ4_NL, or BF16 storage into caller-owned BF16 output.
Construct it with the validated storage kind, row count, absolute byte offset,
and exact logical table extent. Wire-43 classification remains the GGUF
parser's responsibility; the row decoder does not infer an encoding.

Use `decode_bytes_bf16` with a bounded byte window, or `read_at_bf16` with an
absolute source range and an exact-read-at callback. Reuse one
`GgufRowWorkspace`; neither entry point allocates, maps the full table, sorts,
deduplicates, or caches rows. Selection order and duplicates are preserved.
Invalid selections fail before writes or I/O; a later read error can leave
earlier output rows complete, but does not write the failing row.

BF16 source bits are preserved. Other formats use the canonical F32 decoder
followed by BF16 round-to-nearest, ties-to-even. The CPU-only example
`cargo run --release --locked --example engram_rows_cpu -- 98304 5 bytes`
measures synthetic selected-row decoding, not SSD throughput or model serving.

### V4.1 activation quantization

`DeepSeek41ActivationQuantLayout` validates the format, row count and
supported width for FP8 E4M3/E8M0 block-32, unrotated MXFP4 block-32, or
compressed-KV FP4/E4M3 block-16. The encoded and in-place fake-quantization
dispatches consume physical BF16 buffers with caller-owned output/status
storage. Initialize the sticky U32 status to zero and inspect it after
checked command completion; nonfinite input sets bit zero. Valid finite
extrema retain the reference's reconstruction behavior, including infinity
where applicable. Activation planes are not GGUF weight blocks.

## GPU operations

### Attention
- `flash_attn_vec` — SIMD-vectorized decode-path SDPA (NWG-parallel)
- `flash_attn_vec_tq` / `flash_attn_vec_tq_hb` — TurboQuant-quantized KV variants (Lloyd-Max + Hadamard)
- `flash_attn_vec_hybrid` — F16-K + TQ-HB-V SDPA (memory savings without full KV quant cost)
- `flash_attn_vec_peer_port_f16` (+ `_nwg32` NWG=32 variant with reduce dispatcher) — verbatim peer kernel port for F16 decode
- `flash_attn_prefill` (D=128, D=256, D=512) — Tiled prefill with bf16 kernels, SWA mask, sentinel handling — plus F16/BF16 `_resume` dispatchers for restart from arbitrary `qL` offset
- `flash_attn_train` — forward + backward (`dQ` / `dK` / `dV` via FA-2 Algorithm 4) bf16 kernels at D=64 / D=256, the missing piece for transformer training on this backend
- `sdpa` / `sdpa_sliding` — Reference SDPA with optional sliding window; `do_causal` flag toggles causal vs bidirectional (DFlash drafter block-diffusion)
- `sdpa_decode` — Tiled decode-path SDPA with N_SG=4 simdgroups

### Matrix multiplication
- **GGUF formats**: F32, F16, BF16 typed storage plus Q2_K, Q3_K, Q4_0, Q5_0, Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, IQ4_NL, IQ4_XS and the IQ grids below — mat-vec + mul_mm kernels where implemented (reference inference subset — see `docs/peer-benchmarks.md`; tensor-core paths where implemented). Codec compatibility does not imply bitwise-identical matrix arithmetic with the reference.
- **GGUF expert-routed (`mm_id`)**: Q2_K, Q3_K, Q4_0, Q5_0, Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, IQ4_NL, IQ4_XS and the following expert-only grids support MoE routing. These grids provide `mv_id`, simdgroup `mm_id` and tensor `mm_id`, including compact schedules, with no dense kernel. Their CPU codecs follow the pinned scalar reference. Wire ID and bytes per 256 values: IQ2_XXS (16, 66), IQ2_XS (17, 74), IQ3_XXS (18, 98), IQ1_S (19, 50), IQ3_S (21, 110), IQ2_S (22, 82), IQ1_M (29, 56), Q1_0 (41, 36; one sign bit per value in 128-value blocks, no grid) and Q2_0 (42, 72; two bits per value in 64-value blocks, no grid). The IQ codebooks come from one Rust source (`mlx_native::quant::iq_tables`) that generates the Metal copies (`MLX_BLESS_IQ_TABLES=1 cargo test --locked --test iq_tables` rewrites them). On the M5 family, where the routing policy selects the tensor kernels (for Q5_0 only by opt-in) and command buffers retain their buffers (the default), a compact-schedule window of the pooled entry points with at most 2,048 experts and at least 16 routed rows per expert on average runs in tiles of up to 128 rows instead of 32, with the same result bits (exact conditions: [docs/moe-tall-expert-tiles-2026-12-24.md](docs/moe-tall-expert-tiles-2026-12-24.md)).
- **MXFP4 experts**: `mv_id`, simdgroup `mm_id` and tensor `mm_id` consume
  E2M1/E8M0 blocks directly, including paired gate/up over one routing map,
  slotted down projections, and uniform or compact schedules. MXFP4 remains
  unsupported by dense matmul. Native shape/parity checks and synthetic
  microbenchmarks do not qualify a complete model or its serving performance.
- **Native scalar expert-routed**: `dense_matmul_id` consumes F32, F16, or BF16 expert stacks in their stored bytes, F32 shared-per-token or slotted activations, and U32 expert IDs. Direct execution is one dispatch; the bit-identical grouped route uses two dispatches, a primitive-owned pre-map scratch-reuse barrier, a map-to-multiply barrier, and caller-owned scratch. `calibrate_dense_matmul_id_routes` measures balanced and maximally skewed distinct routing for every exact case declared by a model activation, freezes a pointer-free/epoch-scoped route plan bound to the compiled pipeline identities and value-independence theorem digest, and defaults every unproven or unstable case to Direct. Each exact shape empirically proves one current weight representative with adversarial F32 activations and routing under both profiles; shared source-identical expert-base/address/widen/F32-FMA/reduction helpers then authorize its other declared layer-local weight identities without retaining them. A later width may use Direct only when its complete width-independent contract was admitted; undeclared dtype, N/K, top-k, expert count/stride, layout, or multiplicity still fails. Cached Grouped timing metadata reruns the exact-shape representative proof before activation; no static M threshold or prior model pointer selects production work. Required Direct proof failure aborts without a plan. Every nonzero proof/timing attempt is followed by exactly one empty cleanup boundary before deferred cache eviction and fully validated, deadline-gated plan publication.
- **MLX format**: 4/6/8-bit affine quantization (`quantized_matmul`)
- **MLX fused dequant+matmul**: `qmm_affine_t_f32` + `qmm_affine_t_f32_tiled` (2.29× over non-tiled), simdgroup-MMA `qmm_affine_t_f32_simd` / `qmm_affine_simd4` variants, and packed-U32 `qmm_affine_t_packed_simd4_b4`
- **MoE expert-routed**: `dense_matmul_id` for native scalar weights; `quantized_matmul_id` / `_id_ggml` / `_id_into` for quantized weights (top_k=1 tensor-mm fast path; `_into` accepts caller-provided output buffer); `quantized_matmul_id_ggml_pooled_pair` reuses one large-prefill routing schedule across two compatible expert projections
- **Dense BF16**: exact tensor/simdgroup, row, and four-row-tiled kernels behind
  a frozen pre-serve calibrated route plan (`dense_matmul_bf16_f32_auto`)
- **Dense F16**: `dense_gemm_f16`, `dense_matvec_f16`

For prepared Q4_K/Q6_K allocation budgets, call
`mlx_native::ops::repacked_gguf_mm::repacked_gguf_weight_bytes(n, k, ggml_type)`.
It shares the constructor's checked layout and includes repacked planes,
metadata, and eagerly retained split-grid partials, even for serial dispatch.
Charge the retained raw source backing, allocator rounding/caches, and command
resources separately. Invalid or unrepresentable layouts return an error before
allocation; this size is not a device-memory admission decision.

To share execution scratch instead of retaining it per weight, prepare a
`PreparedGgufWeightPlanes` with `prepare_repacked_gguf_weight_planes` and size
its immutable storage with `repacked_gguf_weight_plane_bytes`. Query
`repacked_gguf_mm_scratch_bytes` for the actual row count and
`RepackedGgufMmExecution::{Auto, OnePass}`, then pass writable F32 scratch to
`dispatch_repacked_gguf_mm_with_scratch`. Serial, one-pass and single-split
executions require none. This API accepts F32 or BF16 inputs and preserves the
corresponding established arithmetic and split policy. Scratch must not overlap
accessed inputs, outputs or weights, and mapped read-only storage is rejected.
End every scratch reader with a barrier before queued reuse; retain its owner
through the checked success/error drain. Concurrent execution needs distinct
scratch or an explicit ordering contract. Charge source backing and execution
scratch separately; a smaller prepared-weight allocation is not an admission
or performance verdict.

Before an artifact producer or model graph claims a packed-affine route, query
`packed_affine_capability(PackedAffineRequest)`. The versioned, serializable
result distinguishes executable scalar fallbacks from routes specialized for
the requested decode-QMV, prompt-QMM, width-N, or embedding-gather regime. It
reports dense row-wise SIMD for supported 4/8-bit layouts, the 6-bit dense
scalar fallback, the BF16 expert-offset route, the F32 expert-ID route, and F32
4/6-bit embedding gathers. Unsupported requests include a typed rejection code.
This is an execution contract, not a throughput estimate—measure the exact
shape on the target Apple Silicon device.

GGUF artifact producers and mixed-precision allocators should likewise query
`ggml_capability(GgmlCapabilityRequest)`. Its serializable response exposes
the dense, batched, permuted-output, fused gate/up, expert schedule, and
embedding route for an exact public entry point, shape, workload regime, and
explicit routing policy. Correct but non-specialized fallbacks are explicit—
for example, prompt-shaped dense IQ4_XS is executable through matvec but has no
dense-MM route, and the expert-only IQ formats report dense requests as unsupported.
The matching `*_with_policy` dispatch APIs consume that exact
policy rather than rereading environment overrides. Use
`ggml_routing_policy_from_environment()` once at model load when compatibility
with the legacy environment-backed entry points is required; serialize that
returned value into the execution receipt and pass it to every capability
query, explicit dispatch, and pre-baked dispatch-record builder. Device selection between
tensor-API and simdgroup MM kernels remains labeled runtime-trace and measured
kernel-profile evidence, not an inferred speed claim.

Native scalar expert stacks are the deliberate exception to that GGML-block
authority: query `dense_matmul_id_capability` and use its independent
`DENSE_MATMUL_ID_SCHEMA_VERSION` receipt. `ggml_capability` does not admit a
scalar `Expert*` invocation, and its rejection must not be reinterpreted as a
request to materialize, dequantize, or requantize the stored matrix. Production
route selection for an admitted scalar expert case is bound separately to the
frozen activation plan, exact full-shape contract, compiled pipeline
identities, and value-independence theorem digest. The plan/cache retain no
weight pointer; receipts distinguish empirical representative-shape proofs
from the declared identities authorized by that theorem. Secondary worker
registries install that route only through
`freeze_dense_matmul_id_plan_for_cases`, which revalidates the same activation
epoch, device, exact case union, logical weight-identity digest, pipelines, and
theorem without retaining the borrowed buffers.
Use `resolve_dense_matmul_id_auto_route` when a caller must validate the exact
plan/epoch/device/shape/weight extent before it mutates a graph encoder; the
resolver is the same one used by auto dispatch and submits no work.

See [the GGUF execution capability decision](https://github.com/robertelee78/mlx-native/blob/main/docs/gguf-execution-capability-2026-08-19.md)
for allocator boundaries and remaining device-proof requirements.

### Logical activation precision

`mlx_native::ops::ActivationPrecision::{F32, Bf16}` selects completed-producer
precision through explicit `*_with_precision` dispatchers for RMS normalization,
scalar multiplication, dense/GGUF embedding gathers, dynamic convolution, and
AF4G64 register/staged projections, including staged gate/up.
BF16 uses round-to-nearest-even after F32 accumulation, inside the existing
producer dispatch: no extra activation allocation, copy, or rounding pass.
Split-reduction partials stay F32; gate/up producers round before SiLU.
Existing entry points retain their F32 behavior.

Call `CommandEncoder::memory_barrier()` between dependent dispatches as before.
Precision selection does not change synchronization ownership or establish a
model's precision policy, numerical conformance, or performance qualification.

### Normalization
- `rms_norm` — RMS normalization (f32 + triple-output variants)
- `l2_norm` — L2 normalization
- `fused_residual_norm` — RMS norm + residual add (`_f32`, `_bf16`, `_scalar_f32` variants)
- `fused_norm_add` — MoE weighted_sum + RMS norm + add (`_f32`, `_bf16`, `_no_weight_bf16`, `_scalar_f32` variants)
- `fused_post_attn_triple_norm_f32` (+ `_v2`) — post-attention norm trio
- `fused_post_ff_norm2_endlayer_f32` (+ `_v2` default-on) — post-FFN norm + residual at layer end
- `fused_moe_wsum_norm_add` / `_dnorm_add` — MoE weighted-sum + norm + add
- `fused_moe_wsum_post_ff_norm2_endlayer_f32_v2` — MoE-FFN end-of-layer fusion
- `fused_head_norm_rope` — Per-head RMS norm + RoPE (`_f32`, `_bf16`, plus `_batch_*` family for prefill including `_batch_f32_with_bf16` and `_batch_f32_with_bf16_f32_perm`)

### Activation & gating
- `gelu` — GeLU activation (F32, BF16)
- `silu_mul` — SwiGLU (SiLU + elementwise multiply)
- `fused_gelu_mul_bf16` — fused GeLU + elementwise multiply (bf16)
- `sigmoid_mul` — Sigmoid-gated multiply
- `softmax`, `softcap`, `scale_mask_softmax` — Softmax variants (float4-vectorized)
- `softmax_sample` — Sampling from logits

### Position encoding
- `rope` — Standard RoPE
- `rope_multi` — Multi-axis RoPE with IMROPE (Qwen3.5) and Vision (Qwen3-VL ViT 2D positions) modes

### MoE
- `moe_gate` — Gate logits → weights
- `moe_softmax_topk` — GPU softmax + top-k expert selection
- `fused_moe_routing_f32` / `_batch_f32` — V3 parallel SG-tournament top-K (default-on, +11.5% vs V2)
- `moe_dispatch` — Per-expert matvec sequence with proper barriers
- `moe_weighted_reduce` — Weighted sum across selected experts

### Speculative decoding
- `dflash2_dynamic_conv` — grouped two-stage, two-tap lane-local dynamic convolution with a residual prepare mode
- `dflash2_top16` / `dflash2_edges` / `dflash2_path` — deterministic top-16 candidate extraction and coherent rank-256 predecessor/successor path selection for up to four lanes
- `dflash2_verify_rows` — allocation-free per-lane verification-width planning for proposal trees up to 64 rows
- `dflash2_attention_pack` — exact eight-row non-causal proposal attention packing/mask construction, transactional BF16 sliding-ring commit, and checkpoint mask-row injection

### State-space (Mamba/Gated DeltaNet)
- `ssm_conv` — Depthwise causal 1D convolution + SiLU
- `ssm_norm_gate` — Norm + gate fusion (eliminates CPU bridge)
- `gated_delta_net` — Fused GDN kernel (decode)
- `gated_delta_net_chunk` / `_chunk_o` / `_kkt` / `_recompute_wu` — chunk-mode forward
- `chunk_gated_delta_rule` / `_tri_solve_invert` — chunk-rule decomposition with triangular inversion
- `compute_g_beta` — GDN g/beta computation
- `tri_solve` — Lower-triangular unit-diagonal forward substitution
- `cumsum` — Cumulative sum

### Memory & layout
- `kv_cache_copy` — Linear + sliding-window KV cache copy (with ring-wrap)
- `kv_cache_copy_seq_bf16` / `_seq_bf16_to_bf16_head_major` — BF16 sequence-batched cache copies (incl. head-major layout for prefill)
- `embedding` — Embedding lookup
- `gather` — Indexed gather (F16, nibble-packed)
- `transpose`, `permute_021` — Layout conversions
- `copy`, `offset_copy` — Strided copy
- `argmax`, `argsort`, `top_k` — Reductions

### Dispatch pre-bake (ADR-029)
Pre-baked `DispatchRecord` objects skip per-dispatch pipeline lookups, env-var reads, and parameter packing — meaningful on short-prompt decode hot paths.
- `build_q6k_nr2_m1_record` — dense Q6_K mv NR2 m=1
- `build_q6k_id_nr2_m1_record` — MoE Q6_K_ID NR2 m=1
- `build_q8_0_id_decode_record` — MoE Q8_0_ID regular decode
- `build_rms_norm_decode_record` — per-(dtype, rows, dim) RMSNorm decode

### Vision / ViT (Qwen3-VL prelude)
- `im2col_2d_3ch_f32` + `add_bias_row_2d_f32` — patch-embed helpers
- `bilinear_resize_2d_f32` — antialiased 2-D resize
- `block_merge_2x2_f32` — 2×2 spatial merge / permutation
- `feature_concat_f32` — strided channel-axis concat

### Hadamard / TurboQuant
- `hadamard` — Standalone FWHT (D=128/256/512)
- `hadamard_quantize_kv` — Fused Hadamard + KV quantization
- `tq_dequantize_kv` — TurboQuant KV dequantization

### Quantize / dequantize (qdq)
- `qdq_q4_0_f32`, `qdq_q8_0_f32` — GPU-side dequant for legacy GGUF blocks
- `qdq_affine_init_f32` / `qdq_affine_forward_f32` — MLX-format affine qdq with differentiable variants
- `qdq_affine_backward_scales_f32`, `qdq_affine_backward_biases_f32` — backward through quantization parameters

### Backward & training kernels
- `flash_attn_train_fwd_bf16_{d64,d256}` + `flash_attn_train_bwd_bf16_{d64,d256}` — attention forward (with logsumexp output) and backward (dQ / dK / dV via FA-2 Algorithm 4)
- `silu_backward_f32`, `softmax_backward`, `log_backward_f32`, `row_sum_backward_f32`, `exp_backward_f32`, `divide_backward_f32`, `sqrt_backward_f32`
- `rms_norm_compute_rms_inv` + `rms_norm_backward_dx` + `rms_norm_backward_dw`
- `outer_product` forward + backward
- `conv1d_depthwise_causal` forward + backward
- `take_along_axis` (gather + scatter-backward)
- `moe_weighted_sum_seq` backward; `moe_swiglu_seq` fused backward
- `embedding_lookup_f32` + `embedding_scatter_add_f32` (forward + scatter-add backward)
- `adam_update_f32` — fused Adam optimizer step (m / v moments + bias-correction)
- `slice_2d_cols_f32` + `copy_2d_cols_into_f32` — strided 2-D slice / scatter for column-major training layouts

## Weight loading

Load safetensors and GGUF models directly into Metal buffers via mmap:

```rust
use mlx_native::{MlxDevice, SafetensorsFile, GgufFile};

let device = MlxDevice::new()?;

// Safetensors — returns (dtype, shape, buffer)
use std::path::Path;
let st = SafetensorsFile::open(Path::new("model.safetensors"))?;
let (dtype, shape, buf) =
    st.load_tensor("model.layers.0.self_attn.q_proj.weight", &device)?;

// GGUF — raw block format passed through to GPU (no intermediate dequant)
let gguf = GgufFile::open(Path::new("model-Q4_K_M.gguf"))?;
for name in gguf.tensor_names() {
    let buf = gguf.load_tensor(name, &device)?;
    /* ... */
}
```

## Verification and publication

Automatic CI checks the reference naming policy and package hygiene. It does
not establish Metal correctness or release readiness. Before publication, the
release owner runs the affected primitive and caller tests on suitable Apple
Silicon, checks the declared Rust minimum and semver compatibility, and verifies
the exact packaged sources and consumers. Retain source, archive, binary and
device identities, actual execution origins, results and unresolved failures.

Release profiles retain symbols in the consumer and build-tool artifacts.
Rust before 1.98 can misalign Mach-O string pools when stripping; macOS 27's
loader rejects affected proc-macro dylibs even when their signatures verify.
These profiles preserve the linker's alignment without changing optimization.

The full MXFP4 paired cases remain unchanged. Their largest working set exceeds
the tested 7 GiB hosted M1 VM's capacity; use capacity-qualified owned hardware:

```sh
env -u MLX_MM_ID_TEST_ALLOW_NO_TENSOR cargo +1.96.0 test --locked \
  --test mxfp4_experts mxfp4_pair_ -- --test-threads=1 --nocapture
```

Run applicable consumers against the extracted release archive as well. An
unavailable device or an unrun case is not qualification. The manual
[`publish-package` workflow](.github/workflows/publish-package.yml) publishes
only the exact source, version and archive checksum validated beforehand.

## Third-party licenses

This crate includes Metal kernels and dispatch code derived from:
- [candle](https://github.com/huggingface/candle) (Apache-2.0) — see `LICENSE-APACHE-candle`
- [llama.cpp](https://github.com/ggerganov/llama.cpp) (MIT) — see `LICENSE-MIT-llamacpp`
- [Splash](https://github.com/incoai/splash) (Apache-2.0) — see `LICENSE-APACHE-splash`
- [SLEEF](https://github.com/shibatch/sleef) (BSL-1.0) — V4.1 softmax exponential coefficients; see `LICENSE-BOOST-sleef`

Derived-kernel provenance and peer comparisons are consolidated in `docs/peer-benchmarks.md`.

## License

The packaged crate combines MIT-licensed code with Apache-2.0 and BSL-1.0
components. See [LICENSE](LICENSE), [`LICENSE-APACHE-candle`](LICENSE-APACHE-candle),
[`LICENSE-APACHE-splash`](LICENSE-APACHE-splash) and
[`LICENSE-BOOST-sleef`](LICENSE-BOOST-sleef).
