// DeepSeek-V4.1 block candidates and masked top-512. All comparisons operate
// on IEEE payloads, independent of the compiler's fast-math/denormal settings.
#include <metal_stdlib>
using namespace metal;

struct CandidateParams {
    uint queries;
    uint width;
    uint start;
    uint ratio;
    uint block_size;
    uint blocks;
    uint capacity;
    int offset;
};

inline uint candidate_reachable(constant CandidateParams &p, uint row) {
    return min(p.width, (p.start + row % p.queries + 1u) / p.ratio);
}

// Unsigned order with both zeros equal and key 0 reserved for -inf/invalid.
inline uint candidate_key(uint bits) {
    const uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u || bits == 0xff800000u) return 0;
    return (bits >> 31) ? 0x80000000u - magnitude : 0x80000000u + magnitude;
}

kernel void deepseek41_candidate_maxima_f32(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *scores   [[buffer(1)]],
        device uint *maxima         [[buffer(2)]],
        uint2 gid                   [[thread_position_in_grid]]) {
    if (gid.x >= p.blocks) return;
    const uint valid = candidate_reachable(p, gid.y);
    const uint begin = gid.x * p.block_size;
    const uint end = min(begin + p.block_size, valid);
    uint best = 0xff800000u;
    if (begin < valid && end == valid) {
        best = 0x7f800000u;
    } else {
        uint high = 0;
        for (uint i = begin; i < end; ++i) {
            const uint bits = scores[ulong(gid.y) * p.width + i];
            const uint key = candidate_key(bits);
            if (key > high) {
                high = key;
                best = bits;
            }
        }
    }
    maxima[ulong(gid.y) * p.blocks + gid.x] = best;
}

// A row is either the block maxima or the ordered sparse positions expanded
// from the compact mask. Return (ordered score, original position).
template <bool compact>
inline uint2 candidate_at(device const uint *scores, device const int *mask,
                          uint size, uint valid, uint i) {
    uint pos = i;
    if (mask != nullptr) {
        const int block = mask[i / size];
        if (block < 0 || uint(block) > valid / size) return uint2(0);
        pos = uint(block) * size + i % size;
    }
    // The compact stream is in candidate order, but ties and returned IDs
    // always refer to the original key positions, including masked gaps.
    return uint2(pos < valid ? candidate_key(scores[compact ? i : pos]) : 0u, pos);
}

// Select the kth key in four MSB-first histogram passes, not k scans. Eight
// SIMD groups each own one contiguous stripe range and a private histogram.
// The returned second component is the quota at the exact cutoff score.
template <bool compact, bool stripes>
inline uint2 candidate_cutoff(
        device const uint *scores, device const int *mask,
        uint size, uint valid, uint n, uint k,
        uint begin, uint end, uint tid, uint sg, uint lane,
        threadgroup atomic_uint *bins, threadgroup uint2 *shared, thread uint2 &counts) {
    if (n <= k) return uint2(0);
    uint better = 0, equal = 0;
    uint prefix = 0, known = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 8 * 256; i += 256) {
            atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = begin; base < end; base += 32) {
            const uint i = base + lane;
            const uint key = i < end ? candidate_at<compact>(scores, mask, size, valid, i).x : 0u;
            const uint digit = (key >> shift) & 255u;
            const uint vote = uint(i < end && (key & known) == prefix);
            // Exact ties and wholly masked stripes need only a single add.
            const bool same = simd_all(digit == simd_broadcast_first(digit));
            const uint votes = same ? simd_sum(vote) : vote;
            if (votes && (!same || lane == 0)) {
                atomic_fetch_add_explicit(bins + sg * 256 + digit, votes, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint digit = 255u - (sg * 32u + lane);
        uint count = 0;
        for (uint g = 0; g < 8; ++g) {
            count += atomic_load_explicit(bins + g * 256 + digit, memory_order_relaxed);
        }
        uint before = simd_prefix_exclusive_sum(count);
        if (lane == 31) shared[sg].x = before + count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0; g < sg; ++g) before += shared[g].x;
        if (before < k && k <= before + count) {
            shared[8] = uint2(prefix | (digit << shift), k - before);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shared[8].x;
        k = shared[8].y;
        known |= 255u << shift;
        if (stripes) {
            // A better key first exceeds the cutoff at exactly one digit:
            // each pass counted only keys matching the preceding prefix.
            const uint chosen = (prefix >> shift) & 255u;
            for (uint j = lane; j < 256; j += 32) {
                if (j > chosen)
                    better += atomic_load_explicit(bins + 256 * sg + j, memory_order_relaxed);
            }
            if (!shift) equal = atomic_load_explicit(bins + 256 * sg + chosen, memory_order_relaxed);
            // The next cooperative reset writes other SIMD groups' bins.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (stripes) counts = uint2(simd_sum(better), equal);
    return uint2(prefix, prefix == 0 ? 0u : k);
}

// Rank by original position within the winners. Count strictly-better and
// tied keys separately so the first quota ties win, including across stripes.
template <bool compact = false, bool stripes = false>
inline void candidate_select(
        device const uint *scores, device const int *mask, device int *out,
        uint size, uint valid, uint n, uint k, int offset,
        uint tid, uint sg, uint lane,
        threadgroup atomic_uint *bins, threadgroup uint2 *shared) {
    const bool masked = mask != nullptr;
    for (uint i = tid; i < k; i += 256) {
        out[i] = masked && i < valid ? int(i) + offset : -1;
    }
    // Every reachable position wins regardless of the level-two mask.
    if (masked && valid <= k) return;
    threadgroup_barrier(mem_flags::mem_device);

    const uint span = ((n + 255u) / 256u) * 32u;
    const uint begin = sg * span;
    const uint end = min(n, begin + span);
    uint2 counts;
    const uint2 cut = candidate_cutoff<compact, stripes>(scores, mask, size, valid, n, k,
                                                       begin, end, tid, sg, lane, bins, shared, counts);
    if (!stripes || n <= k) {
        uint better = 0, equal = 0;
        for (uint i = begin + lane; i < end; i += 32) {
            const uint key = candidate_at<compact>(scores, mask, size, valid, i).x;
            better += uint(key > cut.x);
            equal += uint(key == cut.x);
        }
        counts = uint2(simd_sum(better), simd_sum(equal));
    }
    if (lane == 0) shared[sg] = counts;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 prior = uint2(0);
    uint total_better = 0;
    for (uint g = 0; g < 8; ++g) {
        total_better += shared[g].x;
        if (g < sg) prior += shared[g];
    }
    // If fewer than k scores beat -inf, the remaining slots belong to the
    // earliest gaps. A winner at position j with rank r has j-r earlier gaps;
    // its final slot is r + min(j-r, missing). The identity initialization
    // above already supplies every unoccupied slot, without a full-row scan.
    const uint missing = k - total_better - cut.y;
    for (uint base = begin; base < end; base += 32) {
        const uint i = base + lane;
        const uint2 item = i < end ? candidate_at<compact>(scores, mask, size, valid, i) : uint2(0);
        const uint gt = uint(item.x > cut.x);
        const uint eq = uint(item.x == cut.x);
        const uint earlier = prior.x + simd_prefix_exclusive_sum(gt);
        const uint ties = prior.y + simd_prefix_exclusive_sum(eq);
        if (gt || (eq && ties < cut.y)) {
            const uint rank = earlier + min(ties, cut.y);
            const uint slot = masked ? min(item.y, rank + missing) : rank;
            if (slot < k) out[slot] = int(item.y) + offset;
        }
        prior += uint2(simd_sum(gt), simd_sum(eq));
    }
}

kernel void deepseek41_candidate_blocks_i32(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *maxima   [[buffer(1)]],
        device int *candidates      [[buffer(2)]],
        uint row                    [[threadgroup_position_in_grid]],
        uint tid                    [[thread_index_in_threadgroup]],
        uint sg                     [[simdgroup_index_in_threadgroup]],
        uint lane                   [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[8 * 256];
    threadgroup uint2 shared[9];
    const uint n = (candidate_reachable(p, row) + p.block_size - 1) / p.block_size;
    candidate_select(maxima + ulong(row) * p.blocks, nullptr,
                     candidates + ulong(row) * p.capacity, 1, n, n, p.capacity, 0,
                     tid, sg, lane, bins, shared);
}

// Served index scores contain only finite values or -inf (including
// nonfinite dots). Unlike block maxima, no newest position is pinned.
template <bool stripes>
kernel void served_index_topk(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *scores   [[buffer(1)]],
        device int *output          [[buffer(2)]],
        constant uint2 &layout      [[buffer(3)]],
        uint row                    [[threadgroup_position_in_grid]],
        uint tid                    [[thread_index_in_threadgroup]],
        uint sg                     [[simdgroup_index_in_threadgroup]],
        uint lane                   [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[8 * 256];
    threadgroup uint2 shared[9];
    const uint n = candidate_reachable(p, row);
    candidate_select<false, stripes>(scores + ulong(row) * p.width, nullptr,
                                     output + ulong(row) * layout.x + layout.y,
                                     1, n, n, p.capacity, p.offset, tid, sg, lane, bins, shared);
}

template [[host_name("deepseek41_served_index_topk_i32")]]
kernel decltype(served_index_topk<false>) served_index_topk<false>;
template [[host_name("deepseek41_served_stripes_i32")]]
kernel decltype(served_index_topk<true>) served_index_topk<true>;

// Only trailing -1 padding is legal. Check before scattering winners by ID.
inline bool bad_candidate(device const int *mask, uint i, int block, uint limit) {
    return block != -1 && (uint(block) >= limit ||
        (i > 0 && (mask[i - 1] < 0 || mask[i - 1] >= block)));
}

template <bool compact>
inline void masked_topk(
        constant CandidateParams &p, device const uint *scores,
        device const int *candidates, device int *output, uint stride, uint column,
        uint row, uint tid, uint sg, uint lane,
        threadgroup atomic_uint *bins, threadgroup uint2 *shared) {
    const uint valid = candidate_reachable(p, row);
    const uint reachable_blocks = (valid + p.block_size - 1) / p.block_size;
    device const int *mask = candidates + ulong(row) * p.capacity;
    device int *out = output + ulong(row) * stride + column;

    // A malformed external mask must not cause duplicate destination writes.
    bool bad = false;
    for (uint i = tid; i < p.capacity; i += 256) {
        bad |= bad_candidate(mask, i, mask[i], reachable_blocks);
    }
    const bool group_bad = simd_any(bad);
    if (lane == 0) shared[sg].x = uint(group_bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint invalid = 0;
    for (uint g = 0; g < 8; ++g) invalid |= shared[g].x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (invalid) {
        for (uint i = tid; i < 512; i += 256) out[i] = -1;
        return;
    }
    const uint width = compact ? p.capacity * p.block_size : p.width;
    candidate_select<compact>(scores + ulong(row) * width, mask, out, p.block_size,
                              valid, p.capacity * p.block_size, 512, p.offset,
                              tid, sg, lane, bins, shared);
}

kernel void deepseek41_candidate_masked_topk_i32(
        constant CandidateParams &p  [[buffer(0)]],
        device const uint *scores    [[buffer(1)]],
        device const int *candidates [[buffer(2)]],
        device int *output           [[buffer(3)]],
        constant uint &stride        [[buffer(4)]],
        constant uint &column        [[buffer(5)]],
        uint row                     [[threadgroup_position_in_grid]],
        uint tid                     [[thread_index_in_threadgroup]],
        uint sg                      [[simdgroup_index_in_threadgroup]],
        uint lane                    [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[8 * 256];
    threadgroup uint2 shared[9];
    masked_topk<false>(p, scores, candidates, output, stride, column, row, tid, sg, lane, bins, shared);
}

kernel void deepseek41_candidate_gathered_topk_i32(
        constant CandidateParams &p  [[buffer(0)]],
        device const uint *scores    [[buffer(1)]],
        device const int *candidates [[buffer(2)]],
        device int *output           [[buffer(3)]],
        constant uint &stride        [[buffer(4)]],
        constant uint &column        [[buffer(5)]],
        uint row                     [[threadgroup_position_in_grid]],
        uint tid                     [[thread_index_in_threadgroup]],
        uint sg                      [[simdgroup_index_in_threadgroup]],
        uint lane                    [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[8 * 256];
    threadgroup uint2 shared[9];
    masked_topk<true>(p, scores, candidates, output, stride, column, row, tid, sg, lane, bins, shared);
}

// The direct top-k excludes nonfinite scores; the independent candidate
// pass uses +inf to pin its latest block. Do not conflate the orderings.
inline uint served_rank(uint bits) {
    return bits == 0x7f800000u ? 0u : candidate_key(bits);
}

// One group per short decode row. Keep contiguous stripes in registers:
// both the tie break and the final output order are original position.
// Dense rows share a 512-word list of winning octets between passes.
// Gathered rows already have an ordered octet mask and need only one pass.
template <uint S, bool blocks, uint capacity = 512>
inline void register_select(thread uint (&keys)[S], threadgroup atomic_uint *bins,
                            threadgroup uint2 *scan, threadgroup int *selected,
                            device int *out, int offset, uint tid, uint sg, uint lane,
                            device const int *mask = nullptr) {
    uint prefix = 0, known = 0, quota = capacity;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 2048; i += 1024) {
            atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < S; ++i) {
            const uint digit = (keys[i] >> shift) & 255u;
            const uint vote = uint((keys[i] & known) == prefix);
            const bool same = simd_all(digit == simd_broadcast_first(digit));
            const uint votes = same ? simd_sum(vote) : vote;
            if (votes && (!same || lane == 0)) {
                atomic_fetch_add_explicit(bins + 256 * (sg & 7) + digit, votes, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Only the first eight SIMD groups reduce the histograms. All
        // groups must reach the barriers before reusing either workspace.
        const uint digit = 255 - (tid & 255);
        uint count = 0;
        if (tid < 256) {
            for (uint i = 0; i < 8; ++i) {
                count += atomic_load_explicit(bins + 256 * i + digit, memory_order_relaxed);
            }
        }
        uint before = simd_prefix_exclusive_sum(count);
        if (lane == 31) scan[sg].x = before + count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            for (uint i = 0; i < sg; ++i) before += scan[i].x;
            if (before < quota && quota <= before + count) {
                scan[32] = uint2(prefix | (digit << shift), quota - before);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = scan[32].x;
        quota = scan[32].y;
        known |= 255u << shift;
    }
    if (!prefix) quota = 0; // never let padding or -inf win
    uint2 counts = 0;
    #pragma unroll
    for (uint i = 0; i < S; ++i) counts += uint2(keys[i] > prefix, keys[i] == prefix);
    uint2 prior = simd_prefix_exclusive_sum(counts);
    if (lane == 31) scan[sg] = prior + counts;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 total = scan[lane];
    prior += simd_shuffle(simd_prefix_exclusive_sum(total), ushort(sg));
    const uint end = simd_sum(total.x) + quota;
    if (capacity == 2048 || mask == nullptr) {
        for (uint j = end + tid; j < capacity; j += 1024) {
            if (blocks) selected[j] = -1;
            else out[j] = -1;
        }
    }
    #pragma unroll
    for (uint i = 0; i < S; ++i) {
        const uint2 here(keys[i] > prefix, keys[i] == prefix);
        if (here.x || (here.y && prior.y < quota)) {
            const uint rank = prior.x + min(quota, prior.y);
            const uint pos = S * tid + i;
            if constexpr (capacity == 2048) {
                out[rank] = mask == nullptr ? int(pos) + offset : mask[pos];
            } else if (blocks) {
                selected[rank] = int(pos);
            } else if (mask != nullptr) {
                // Match candidate_select: earliest gaps win any missing -inf ties.
                const uint key = uint(mask[pos / 8]) * 8 + pos % 8;
                out[min(key, rank + 512 - end)] = int(key) + offset;
            } else if (selected == nullptr) {
                out[rank] = int(pos) + offset;
            } else {
                out[rank] = selected[pos / 8] * 8 + int(pos % 8) + offset;
            }
        }
        prior += here;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<uint S, bool publish, bool save_ranks = false>
inline void register_row(int offset, device const uint *scores,
                         device int *out, device int *candidates,
                         threadgroup atomic_uint *bins, threadgroup uint2 *scan,
                         threadgroup int *selected, uint valid, uint tid, uint sg, uint lane,
                         uint reachable = 0) {
    // The direct top 512 can only come from the 512 best octets. Publication
    // has a different rank: +inf is valid and the newest octet is pinned.
    uint peaks[S], blocks[S];
    #pragma unroll
    for (uint i = 0; i < S; ++i) {
        const uint first = (tid * S + i) * 8;
        uint best = 0, block = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            if (first + j < valid) {
                const uint bits = scores[first + j];
                best = max(best, served_rank(bits));
                if constexpr (publish || save_ranks) block = max(block, candidate_key(bits));
            }
        }
        peaks[i] = best;
        if constexpr (save_ranks) {
            if (first < valid) {
                const bool newest = uint(offset) + first + 8 >= reachable;
                candidates[first / 8] = as_type<int>(newest ? candidate_key(0x7f800000u) : block);
            }
        }
        if constexpr (publish) {
            const bool newest = first < valid && first + 8 >= valid;
            blocks[i] = newest ? candidate_key(0x7f800000u) : block;
        }
    }
    if constexpr (publish) {
        register_select<S, false, 2048>(blocks, bins, scan, nullptr, candidates, 0, tid, sg, lane);
    }
    register_select<S, true>(peaks, bins, scan, selected, out, 0, tid, sg, lane);
    uint keys[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const int block = selected[tid / 2];
        const uint pos = uint(block) * 8 + tid % 2 * 4 + i;
        keys[i] = block >= 0 && pos < valid ? served_rank(scores[pos]) : 0;
    }
    register_select<4, false>(keys, bins, scan, selected, out, offset, tid, sg, lane);
}

template <uint S>
kernel void register_topk(constant CandidateParams &p [[buffer(0)]],
                          device const uint *scores [[buffer(1)]],
                          device int *out [[buffer(2)]],
                          constant uint2 &layout [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    threadgroup int selected[512];
    const uint valid = candidate_reachable(p, row);
    scores += ulong(row) * p.width;
    out += ulong(row) * layout.x + layout.y;
    register_row<S, false>(p.offset, scores, out, nullptr, bins, scan, selected, valid, tid, sg, lane);
}

kernel void deepseek41_served_publish_9(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *scores [[buffer(1)]],
        device int *out [[buffer(2)]],
        device int *candidates [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    threadgroup int selected[512];
    register_row<9, true>(p.offset, scores, out, candidates, bins, scan, selected,
                          candidate_reachable(p, 0), tid, sg, lane);
}

template [[host_name("deepseek41_served_register_5")]]
kernel decltype(register_topk<5>) register_topk<5>;
template [[host_name("deepseek41_served_register_16")]]
kernel decltype(register_topk<16>) register_topk<16>;

// A global winner must be one of its chunk's 512 best entries. Keep
// chunk lists in source order, so register_select also breaks global
// score ties by position. Scratch holds raw row-local IDs, not offsets.
kernel void deepseek41_served_chunk_32k(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *scores [[buffer(1)]],
        device int *ids [[buffer(2)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    threadgroup int selected[512];
    const uint base = group.x * p.block_size;
    const uint limit = candidate_reachable(p, group.y);
    const uint valid = min(p.block_size, limit - min(limit, base));
    scores += ulong(group.y) * p.width + base;
    ids += (ulong(group.y) * p.blocks + group.x) * 512;
    register_row<4, false>(int(base), scores, ids, nullptr, bins, scan, selected,
                           valid, tid, sg, lane);
}

// After the direct lists, each row has one rank per octet followed by
// one ordered top-2048 per 16K octets. Even a partial slab has a full
// list, padded with -1. Only the last visible octet of the ROW is pinned.
inline uint slab_count(constant CandidateParams &p) { return (p.blocks + 3) / 4; }
inline uint octet_count(constant CandidateParams &p) { return (p.width + 7) / 8; }
inline uint peak_base(constant CandidateParams &p, uint row) {
    return p.queries * p.blocks * 512 + row * (octet_count(p) + slab_count(p) * 2048);
}

kernel void deepseek41_publish_chunk_32k(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *scores [[buffer(1)]],
        device int *workspace [[buffer(2)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    threadgroup int selected[512];
    const uint base = group.x * p.block_size;
    const uint limit = candidate_reachable(p, group.y);
    const uint valid = min(p.block_size, limit - min(limit, base));
    device int *ranks = workspace + peak_base(p, group.y) + base / 8;
    device int *ids = workspace + (group.y * p.blocks + group.x) * 512;
    scores += ulong(group.y) * p.width + base;
    register_row<4, false, true>(int(base), scores, ids, ranks, bins, scan, selected,
                                 valid, tid, sg, lane, limit);
}

// A global winner must win its own slab. Preserve position order on both
// passes so equal scores across slab boundaries keep the earliest IDs.
kernel void deepseek41_peak_slab(
        constant CandidateParams &p [[buffer(0)]],
        device int *workspace [[buffer(1)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    const uint limit = (candidate_reachable(p, group.y) + 7) / 8;
    device int *ranks = workspace + peak_base(p, group.y);
    device int *ids = ranks + octet_count(p) + group.x * 2048;
    const uint base = group.x * 16384;
    uint keys[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        const uint pos = base + tid * 16 + i;
        keys[i] = pos < limit ? as_type<uint>(ranks[pos]) : 0;
    }
    register_select<16, false, 2048>(keys, bins, scan, nullptr, ids, int(base), tid, sg, lane);
}

template<uint S>
kernel void merge_peak_slabs(
        constant CandidateParams &p [[buffer(0)]],
        device const int *workspace [[buffer(1)]],
        device int *out [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    device const int *ranks = workspace + peak_base(p, row);
    device const int *ids = ranks + octet_count(p);
    uint keys[S];
    #pragma unroll
    for (uint i = 0; i < S; ++i) {
        const uint pos = tid * S + i;
        const int id = pos < slab_count(p) * 2048 ? ids[pos] : -1;
        keys[i] = id < 0 ? 0 : as_type<uint>(ranks[id]);
    }
    register_select<S, false, 2048>(keys, bins, scan, nullptr, out + row * 2048, 0,
                                     tid, sg, lane, ids);
}

template [[host_name("deepseek41_peak_merge_4")]]
kernel decltype(merge_peak_slabs<4>) merge_peak_slabs<4>;
template [[host_name("deepseek41_peak_merge_8")]]
kernel decltype(merge_peak_slabs<8>) merge_peak_slabs<8>;
template [[host_name("deepseek41_peak_merge_16")]]
kernel decltype(merge_peak_slabs<16>) merge_peak_slabs<16>;

template<uint S>
kernel void served_merge_chunks(
        constant CandidateParams &p [[buffer(0)]],
        device const uint *scores [[buffer(1)]],
        device const int *ids [[buffer(2)]],
        device int *out [[buffer(3)]],
        constant uint2 &layout [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    threadgroup int selected[512];
    scores += ulong(row) * p.width;
    ids += ulong(row) * p.blocks * 512;
    uint keys[S];
    #pragma unroll
    for (uint i = 0; i < S; ++i) {
        const uint pos = tid * S + i;
        const int id = pos < p.blocks * 512 ? ids[pos] : -1;
        keys[i] = id < 0 ? 0 : served_rank(scores[id]);
    }
    register_select<S, true>(keys, bins, scan, selected, out, 0, tid, sg, lane);
    if (tid < 512) {
        const int winner = selected[tid];
        out[ulong(row) * layout.x + layout.y + tid] = winner < 0 ? -1 : ids[winner] + p.offset;
    }
}

template [[host_name("deepseek41_served_merge_4")]]
kernel decltype(served_merge_chunks<4>) served_merge_chunks<4>;
template [[host_name("deepseek41_served_merge_8")]]
kernel decltype(served_merge_chunks<8>) served_merge_chunks<8>;
template [[host_name("deepseek41_served_merge_16")]]
kernel decltype(served_merge_chunks<16>) served_merge_chunks<16>;

// One thread owns two contiguous octets. Validate the mask before any
// scatter, including when all causally visible positions fit in the output.
kernel void deepseek41_gathered_register_i32(
        constant CandidateParams &p  [[buffer(0)]],
        device const uint *scores    [[buffer(1)]],
        device const int *candidates [[buffer(2)]],
        device int *output           [[buffer(3)]],
        constant uint &stride        [[buffer(4)]],
        constant uint &column        [[buffer(5)]],
        uint row                     [[threadgroup_position_in_grid]],
        uint tid                     [[thread_index_in_threadgroup]],
        uint sg                      [[simdgroup_index_in_threadgroup]],
        uint lane                    [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    const uint valid = candidate_reachable(p, row);
    device const int *mask = candidates + ulong(row) * 2048;
    scores += ulong(row) * 16384;
    device int *out = output + ulong(row) * stride + column;
    bool bad = false;
    uint keys[16];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint index = tid * 2 + i;
        const int block = mask[index];
        bad |= bad_candidate(mask, index, block, (valid + 7) / 8);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint pos = uint(block) * 8 + j;
            keys[i * 8 + j] = block >= 0 && pos < valid ? candidate_key(scores[index * 8 + j]) : 0;
        }
    }
    const bool group_bad = simd_any(bad);
    if (!lane) scan[sg].x = uint(group_bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool invalid = simd_any(scan[lane].x != 0);
    if (tid < 512) out[tid] = !invalid && tid < valid ? int(tid) + p.offset : -1;
    if (invalid || valid <= 512) return;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    register_select<16, false>(keys, bins, scan, nullptr, out, p.offset, tid, sg, lane, mask);
}

// A whole row of at most 1024 * S keys in registers: one selection pass, no
// list of octets. Same winners, ties and order as the wider paths.
template <uint S>
kernel void dense_register(constant CandidateParams &p [[buffer(0)]],
                           device const uint *scores [[buffer(1)]],
                           device int *out [[buffer(2)]],
                           constant uint2 &layout [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    const uint valid = candidate_reachable(p, row);
    scores += ulong(row) * p.width;
    out += ulong(row) * layout.x + layout.y;
    uint keys[S];
    #pragma unroll
    for (uint i = 0; i < S; ++i) {
        const uint pos = tid * S + i;
        keys[i] = pos < valid ? served_rank(scores[pos]) : 0;
    }
    register_select<S, false>(keys, bins, scan, nullptr, out, p.offset, tid, sg, lane);
}
template [[host_name("deepseek41_dense_register_4")]]
kernel decltype(dense_register<4>) dense_register<4>;
template [[host_name("deepseek41_dense_register_8")]]
kernel decltype(dense_register<8>) dense_register<8>;
template [[host_name("deepseek41_dense_register_16")]]
kernel decltype(dense_register<16>) dense_register<16>;

// The masked selection over dense scores of at most 1024 * S listed keys.
// Position `tid * S + i` counts in the mask, which holds `capacity` octets.
template <uint S>
kernel void masked_register(constant CandidateParams &p [[buffer(0)]],
                            device const uint *scores [[buffer(1)]],
                            device const int *candidates [[buffer(2)]],
                            device int *output [[buffer(3)]],
                            constant uint &stride [[buffer(4)]],
                            constant uint &column [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint bins[2048];
    threadgroup uint2 scan[33];
    const uint valid = candidate_reachable(p, row);
    device const int *mask = candidates + ulong(row) * p.capacity;
    scores += ulong(row) * p.width;
    device int *out = output + ulong(row) * stride + column;
    bool bad = false;
    uint keys[S];
    int block = -1;
    #pragma unroll
    for (uint i = 0; i < S; ++i) {
        const uint slot = tid * S + i, index = slot / 8;
        if (i == 0 || slot % 8 == 0) {
            block = index < p.capacity ? mask[index] : -1;
            if (index < p.capacity) bad |= bad_candidate(mask, index, block, (valid + 7) / 8);
        }
        const uint pos = uint(block) * 8 + slot % 8;
        keys[i] = block >= 0 && pos < valid ? candidate_key(scores[pos]) : 0;
    }
    const bool group_bad = simd_any(bad);
    if (!lane) scan[sg].x = uint(group_bad);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool invalid = simd_any(scan[lane].x != 0);
    if (tid < 512) out[tid] = !invalid && tid < valid ? int(tid) + p.offset : -1;
    if (invalid || valid <= 512) return;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    register_select<S, false>(keys, bins, scan, nullptr, out, p.offset, tid, sg, lane, mask);
}
template [[host_name("deepseek41_masked_register_4")]]
kernel decltype(masked_register<4>) masked_register<4>;
template [[host_name("deepseek41_masked_register_8")]]
kernel decltype(masked_register<8>) masked_register<8>;
template [[host_name("deepseek41_masked_register_16")]]
kernel decltype(masked_register<16>) masked_register<16>;
