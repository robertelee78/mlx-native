# Tall expert tiles for prompts

Date: 2026-12-24. Release: 0.29.54.

Expert products (`quantized_matmul_id_ggml_pooled*`, the gate/up pair, the
slotted down product and the NVFP4 forms) run in tiles of up to 128 routed rows
by 64 columns when all of these hold:

- the routing policy selects the compact route schedule and the tensor kernels
  (for Q5_0 only by its opt-in), and command buffers retain their buffers (the
  default),
- the GPU is of the M5 family, whose lane layout the kernels use to load their
  operands,
- the window has at least 16 routed rows per expert on average, and at most 2,048
  experts,
- K and N are at most 2^31 - 129 and routed rows times K is below 2^34, so that
  the 32-bit counters of the kernels cover them.

Every other call keeps the 32-row tiles, and no caller changes anything. A
routing policy without tensor kernels (from the environment:
`HF2Q_DISABLE_TENSOR_MM_ID`) has no tall tiles either.

## What it does

1. `kernel_mul_mm_id_rows_half` copies the F32 input to F16. The 32-row tiles
   round it the same way, once for every tile that reads it.
2. `map0c` lists the routes in 128-row tiles.
3. `kernel_mul_mm_id_<type>_tensor_f32_tall`: 256 threads decode 64 columns by
   128 weights to F16 in thread-group memory; each of eight SIMD groups
   multiplies its 16 rows by all 64 columns and keeps the sums in registers. A
   SIMD group without rows skips its products.

The gate/up pair shares the F16 copy and the schedule. A later product that
reuses the schedule but cannot use tall tiles (Q5_0 without its opt-in, prepared
F16 planes) gets a new one with 32-row tiles.

The F16 copy lives in `IdMmScratch`, is allocated on first use and takes two
bytes per input value of the largest call: 32 MiB for 4,096 rows, 8 routes and
a width of 512. The capability report does not count it.

## Result bits

They are the same as with 32-row tiles: both round weights and input to F16 and
the tensor units add the products in the same order.
`test_mm_id_compact_schedule` compares the public entry points with the uniform
grid for 12 types. A stand-alone program that is not in this repository compared
the kernels for all 22 block types, also at row counts, widths and column counts
that are not multiples of a tile, for shared and slotted input, and with 128-row
and 32-row schedules (136 cases, all equal).

## Speed

M5 Ultra, 256 experts, top 8, made-up weights, skewed routes, GPU time with the
F16 copy but without `map0c`, median of five command buffers of 30 products, in
10^12 products per second (before -> after):

| Type | 512 x 2048, 1,024 rows | 512 x 2048, 4,096 rows | 2048 x 512 slotted, 1,024 rows | 2048 x 512 slotted, 4,096 rows |
|---|---|---|---|---|
| Q4_K | 19.5 -> 23.5 | 25.5 -> 40.9 | 20.6 -> 23.1 | 26.1 -> 37.4 |
| Q5_K | 16.4 -> 21.3 | 21.9 -> 39.2 | 17.4 -> 20.8 | 22.7 -> 35.9 |
| Q6_K | 16.0 -> 19.6 | 21.6 -> 38.8 | 15.8 -> 19.1 | 20.9 -> 35.0 |
| Q8_0 | 16.8 -> 18.5 | 24.9 -> 39.7 | 16.8 -> 17.3 | 24.5 -> 33.5 |
| IQ3_S | 19.8 -> 24.5 | 25.0 -> 41.0 | 20.2 -> 24.4 | 24.4 -> 38.3 |

With 8 rows per expert some types tie or lose up to 4 percent, hence the limit.

In hf2q (Qwen4-35B-A3B Q4_K_M, commit 2d1cb48ae, two runs each) the time to the
first token went from 1.72 to 1.58 s for 10,000 tokens, from 9.97 to 9.20 s for
58,000 and from 13.78 to 12.79 s for 76,000 behind a cached prefix, with the
same text. Not measured on an M5 Max or M5 Pro.

## Tried and dropped

- F32 input read in place: 27 to 32 instead of 35 to 42 at 4,096 rows.
- 32 rows per SIMD group: slower at every size.
- Weights decoded into the registers of each SIMD group, without thread-group
  memory: slower than these tiles for K-quants and Q8_0, because every group
  decodes them again.
