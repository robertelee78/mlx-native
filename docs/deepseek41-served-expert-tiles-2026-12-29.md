# DeepSeek-V4.1 served wide experts: split tile schedule (2026-12-29)

Scope: `dispatch_deepseek41_served_experts`, compact BF16 route on M5
(`served_mxfp4.rs`, kernels in `deepseek41_served_experts.metal`, schedule in
`kernel_mul_mm_id_map0c_*`). Apple M5 Ultra, random MXFP4 banks of the real
shape (384 experts, 5120 -> 2304 gate+up, 2304 -> 5120 down), Zipf(0.8)
routing with six distinct experts per token, GPU start/end times, medians of
A B B A runs. Outputs are bit-identical to the previous schedule in every
row of the tables (BF16 activations, BF16 and F32 down products, poisoned
maps, and a ladder with every tile height 1..=128).

## Change

The compact schedule can now be split: tiles of at least `split_rows` rows
stay on the first list, the others (at most one per expert) form a second
list, and the schedule kernel writes each list's exact tile count into
indirect grids. The served dispatch uses it in two ways:

- up to 2560 tokens: 64-row tiles as before, launched for the exact count;
- beyond: 128-row tiles for tiles of 65 rows or more, the 64-row kernels
  for the rest, both without an empty threadgroup and without a barrier
  between the two lists.

The product kernels are unchanged.

| tokens | gate+up old | new | down old | new | both |
|---|---|---|---|---|---|
| 2000 | 8.80 ms | 8.73 | 4.39 | 4.33 | -1.0 % |
| 4096 | 14.15 | 13.52 | 6.73 | 6.53 | -3.9 % |
| 4877 | 16.09 | 15.42 | 7.86 | 7.53 | -4.2 % |
| 6144 | 19.21 | 18.45 | 9.26 | 8.95 | -3.8 % |
| 8192 | 24.43 | 23.62 | 11.66 | 11.57 | -2.5 % |

Flatter routing gains less (Zipf 0.4 at 4877 tokens: -2.0 %), steeper
routing the same (Zipf 1.1: -4.3 %).

## What bounds these products

Measured per 384 tiles of the gate+up pass (72 column groups each):

- The matrix products alone, with no loads, staging or barriers, take
  17.9 ms for 128 rows per expert (about 130 TFLOPS) and scale with the
  16-row stripes that are live. The full kernel takes 20.3 ms there.
- Reading and staging an expert's weights with one live stripe takes
  5.9 ms: 4.8 GB at about 800 GB/s. Tile shape does not change it.
- So a prompt whose experts are full is bound by the products, and one
  whose experts hold a few rows by the delivery of their weights. At 4877
  tokens the products of the live stripes are three quarters of the time.

## Measured and rejected (all bit-identical unless noted)

- 32x32 fragments, or K32 instead of two K16 fragments: time follows the
  products computed; 32-row granularity computes 9 % more rows.
- Two 16-row stripes per SIMD group (sums in registers or in cooperative
  tensors): +35 % to +50 %.
- More SIMD groups per tile (256 or 512 rows on 512 or 1024 threads): +8 %
  to +50 %, also when every group is live.
- Separate SIMD groups that only fetch weights: +8 % on full tiles.
- 256 values of K per rendezvous: needs 32 KB of threadgroup memory, +50 %.
  The footprint alone slows sparse tiles (17 KB -> 30 KB: +57 % at 16 rows
  per expert); removing the two padding fragments per channel costs +35 %.
- Staging in fragment order instead of channel order: +3 % to +20 %.
- Table lookup of the 4-bit codes from device memory: +6 % to +10 %.
- One 16-byte load per pair of staged fragments: no change.
- Tile order (heaviest first, interleaved, column-major, slabs): within
  noise at 4877 tokens; heaviest first is 6 % slower at 2000.
- One kernel that gives small tiles two column groups per threadgroup:
  +2 % to +6 %.
- A third list of 32-row tiles on two SIMD groups: no gain over 64 rows.
- Row filters inside the kernels instead of two lists: the empty
  threadgroups cost the whole gain.
