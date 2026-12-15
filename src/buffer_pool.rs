//! [`MlxBufferPool`] — arena-style GPU buffer allocator with reuse.
//!
//! Buffers are bucketed by power-of-two sizes.  When a buffer is released back
//! to the pool, it is added to the free list for its size bucket.  A subsequent
//! `alloc` call will reuse a free buffer of compatible (>= requested) size
//! rather than allocating new Metal memory.
//!
//! Two return-path patterns are supported and **must not be mixed within a
//! single arena cycle**:
//!
//! * **Per-buffer** via [`release`](MlxBufferPool::release) — explicit return
//!   of a single buffer to the free list, suitable for ad-hoc patterns where
//!   the caller knows the precise lifetime of each buffer.
//! * **Arena bulk** via [`reset`](MlxBufferPool::reset) — bulk-return of every
//!   buffer handed out by [`alloc`](MlxBufferPool::alloc) since the previous
//!   reset.  Suitable for per-inference / per-decode-token arena patterns
//!   where no individual buffer's lifetime crosses the reset boundary.
//!
//! Internally, every `alloc` records an ARC-cloned `metal::Buffer` handle so
//! that `reset` can bulk-recycle without requiring callers to enumerate every
//! buffer individually.  ARC retain on `metal::Buffer` is cheap (refcount inc).

#[path = "buffer_pool/carry.rs"]
mod carry;
#[path = "buffer_pool/growth.rs"]
mod growth;
#[path = "buffer_pool/telemetry.rs"]
mod telemetry;
pub use telemetry::{PoolMemorySnapshot, PoolMemoryUnavailable, PoolRootCapacity};
pub use growth::GrowthLimitedMlxBufferPool;

use std::collections::HashMap;

use crate::buffer::MlxBuffer;
use crate::device::MlxDevice;
use crate::dtypes::DType;
use crate::error::{MlxError, Result};

/// Arena-style buffer pool that reuses Metal buffer allocations.
///
/// # Design
///
/// * Buffers are bucketed by their allocated size rounded up to the nearest
///   power of two.  This reduces fragmentation at the cost of occasionally
///   over-allocating by up to 2x.
/// * `release()` returns a single buffer; `reset()` returns all outstanding
///   buffers handed out since the last reset.
/// * The `MlxDevice` is passed in at every [`alloc`] call (rather than stored
///   in the pool).  This keeps the pool free of lifetime parameters so it
///   can be embedded in any owner struct (e.g. the per-decode-token
///   `DecodeBuffers` cache in hf2q's qwen35 forward path).
///
/// # Why an arena reset matters
///
/// In the per-decode-token hot path, each token allocates ~1750 Metal buffers
/// for scratch / intermediate / parameter storage across attention, FFN, and
/// linear-attention layers.  Direct `MlxDevice::alloc_buffer()` calls hit
/// Metal's allocator each time (5-30 µs each); pooling reuses the underlying
/// `metal::Buffer` objects across token boundaries so steady-state allocation
/// cost amortizes to near zero.  See ADR-012 §Optimize / Task #15 for the
/// MoE dwq46 0.90× parity gap that motivated this work.
pub struct MlxBufferPool {
    growth: Option<crate::legacy_growth::Binding>,
    carry: Option<Box<carry::Carry>>,
    /// Free buffers keyed by their power-of-two bucket size.
    free: HashMap<usize, Vec<crate::root_authority::KnownRoot>>,
    /// Buffers handed out by [`alloc`] since the last [`reset`].  Each entry
    /// holds an ARC-cloned `metal::Buffer` so the pool's reference keeps the
    /// underlying GPU allocation alive even after the caller's `MlxBuffer`
    /// goes out of scope.  [`reset`] drains this into [`free`].
    in_use: Vec<(usize, crate::root_authority::KnownRoot)>,
    /// Residency set that owns the allocations registered by this pool.
    residency_set: Option<crate::residency::ResidencySet>,
    /// Non-owning binding for buffers that own their own membership. A
    /// registration-only pool must not keep an otherwise retired set alive.
    residency_identity: Option<crate::residency::WeakResidencySet>,
    /// Unique Metal buffers this pool added to the residency set, keyed by
    /// their stable contents pointer. This avoids double-removing buffers if
    /// callers mix release/reset despite that pattern being unsupported.
    resident_buffers: HashMap<usize, crate::root_authority::KnownRoot>,
}

impl Default for MlxBufferPool {
    fn default() -> Self {
        Self::new()
    }
}

impl MlxBufferPool {
    /// Create a new empty buffer pool.  The Metal device is passed to
    /// [`alloc`] at every call site, so the pool itself is lifetime-free.
    pub fn new() -> Self {
        Self {
            growth: None,
            carry: None,
            free: HashMap::new(),
            in_use: Vec::new(),
            residency_set: None,
            residency_identity: None,
            resident_buffers: HashMap::new(),
        }
    }

    /// Allocate a buffer from the pool.
    ///
    /// If a free buffer of compatible size exists in the pool, it is reused
    /// (with updated dtype/shape metadata).  Otherwise a new Metal buffer is
    /// allocated from `device` at the bucket size so future reuse is
    /// possible for any request up to that bucket.
    ///
    /// Each successful `alloc` registers the buffer in the pool's in-use
    /// list (ARC clone — cheap), so a subsequent [`reset`] returns it to
    /// the free list automatically.
    pub fn alloc(
        &mut self,
        device: &MlxDevice,
        byte_len: usize,
        dtype: DType,
        shape: Vec<usize>,
    ) -> Result<MlxBuffer> {
        let (buffer, added_residency) = self.alloc_inner(device, byte_len, dtype, shape, true)?;
        if added_residency {
            if let Some(set) = self.residency_set.as_ref() {
                set.commit();
            }
        }
        Ok(buffer)
    }

    /// Allocate a buffer without clearing a fresh Metal allocation.
    ///
    /// This has the same arena tracking, residency registration, and reuse
    /// behavior as [`alloc`](Self::alloc), but the contents of a newly
    /// allocated buffer are unspecified. Reused pool buffers are already not
    /// cleared between arena cycles.
    ///
    /// Callers must fully initialize every logical byte that any CPU or GPU
    /// operation can read. Prefer [`alloc`](Self::alloc) unless complete
    /// producer coverage has been established for the entire graph that uses
    /// the buffer.
    pub fn alloc_uninitialized(
        &mut self,
        device: &MlxDevice,
        byte_len: usize,
        dtype: DType,
        shape: Vec<usize>,
    ) -> Result<MlxBuffer> {
        let (buffer, added_residency) = self.alloc_inner(device, byte_len, dtype, shape, false)?;
        if added_residency {
            if let Some(set) = self.residency_set.as_ref() {
                set.commit();
            }
        }
        Ok(buffer)
    }

    /// Allocate several buffers and commit residency-set updates once.
    pub fn alloc_batch<I>(&mut self, device: &MlxDevice, requests: I) -> Result<Vec<MlxBuffer>>
    where
        I: IntoIterator<Item = (usize, DType, Vec<usize>)>,
    {
        let mut buffers = Vec::new();
        let mut added_residency = false;

        for (byte_len, dtype, shape) in requests {
            let (buffer, added) = self.alloc_inner(device, byte_len, dtype, shape, true)?;
            added_residency |= added;
            buffers.push(buffer);
        }

        if added_residency {
            if let Some(set) = self.residency_set.as_ref() {
                set.commit();
            }
        }

        Ok(buffers)
    }

    fn alloc_inner(
        &mut self,
        device: &MlxDevice,
        byte_len: usize,
        dtype: DType,
        shape: Vec<usize>,
        zero_fresh: bool,
    ) -> Result<(MlxBuffer, bool)> {
        let (bucket, metal_buf, fresh) = match &self.growth {
            Some(binding) => binding.select(device, byte_len, shape.len(), &mut self.free)?,
            None => {
                let bucket = bucket_size(byte_len);
                if let Some(list) = self.free.get_mut(&bucket).filter(|v| !v.is_empty()) {
                    list.last().unwrap().check_device(device.metal_device())?;
                    let root = list.pop().unwrap();
                    if let Some(carry) = &mut self.carry {
                        let untouched = &mut carry.untouched[bucket.trailing_zeros() as usize];
                        *untouched = (*untouched).min(list.len());
                    }
                    (bucket, root, false)
                } else {
                    self.pay_for_fresh(bucket);
                    (bucket, device.new_shared_buffer(bucket)?, true)
                }
            }
        };
        let publication = crate::root_authority::publication_guard();
        metal_buf.check_device(device.metal_device())?;
        let mut added_residency = false;
        if fresh {
            let raw = &metal_buf;
            // ADR-015 iter61a-2 (broken-window B-W-1 residual fix): `alloc`
            // and `alloc_batch` zero-init every fresh pool allocation. The
            // same MTLResourceOptions::
            // StorageModeShared recycling that affects MlxDevice::alloc_buffer
            // (closed in iter61a, src/device.rs) ALSO affects the pool's
            // fresh-allocation path. iter61a closed device-direct allocations
            // but the per-decode-token / per-prefill-chunk arena pool grew its
            // free list via this `new_buffer` call without zero-init — so on
            // the FIRST cold-process prefill (where the pool is empty and
            // every alloc takes the fresh path), kernels reading scratch /
            // intermediate buffers before fully populating them propagated
            // recycled-page garbage into logits. Empirically: 5/5 cold-run
            // first-token logit dumps on 27B-dwq46 produced 5 distinct
            // hashes, with max abs logit diff up to 5.06 across runs and
            // 248044/248044 logits differing — far above kernel-reduction
            // ULP noise, consistent with structural memory contamination.
            //
            // Cost: one memset per fresh allocation. Reused buffers skip
            // this entirely. `alloc_uninitialized` also skips it for
            // graphs whose callers have proven complete producer coverage.
            //
            // Safety: `raw.metal().contents()` is non-null (verified above), points
            // to exactly `bucket` bytes of `StorageModeShared` memory we
            // just allocated and have exclusive access to. The buffer is
            // not yet wrapped in `MlxBuffer` and not yet in `in_use` /
            // residency set, so no other thread or GPU dispatch references
            // it. Writing zero bytes is well-defined for any DType.
            if zero_fresh {
                unsafe {
                    std::ptr::write_bytes(raw.metal().contents() as *mut u8, 0, bucket);
                }
            }
            added_residency = self.register_residency_allocation(device, raw)?;
        }

        // Track the handout so reset() can recycle it.  ARC clone is cheap.
        self.in_use.push((bucket, metal_buf.clone()));

        // `metal_buf` owns the power-of-two bucket capacity, but callers asked
        // for exactly `byte_len` logical bytes.  Preserve that distinction in
        // the returned handle.  Treating the whole bucket as logical data
        // breaks strict kernel boundaries (for example a 20 KiB Q4_K
        // embedding row lives in a 32 KiB bucket) and lets overlap/size
        // validation reason about bytes outside the tensor.
        let bucket_view = MlxBuffer::from_known(metal_buf, dtype, shape.clone())?;
        let logical_view = bucket_view.data_view(0, byte_len, dtype, shape)?;

        publication.complete();
        Ok((logical_view, added_residency))
    }

    /// Return a single buffer to the pool's free list for future reuse.
    ///
    /// The Metal memory is **not** deallocated — it stays resident on the GPU
    /// for fast reuse.  `release` is the per-buffer alternative to [`reset`];
    /// see the module docs for guidance on which to use.
    ///
    /// **Mixing `release` and `reset` within the same arena cycle is not
    /// supported** — the pool's in-use list does not deduplicate, so a buffer
    /// returned via `release` and then bulk-returned via `reset` would land in
    /// the free list twice (each entry holds an ARC clone of the same Metal
    /// buffer; the duplication wastes a free-list slot but is not a memory
    /// leak — both clones drop together once popped).  Pick one pattern per
    /// arena cycle.
    ///
    /// File-backed buffers are external immutable resources, not pool
    /// allocations. Passing one to `release` drops that handle instead of
    /// retaining a Metal view after its mmap owner is gone.
    pub fn release(&mut self, buffer: MlxBuffer) {
        if buffer.is_file_backed() {
            return;
        }
        let bucket = bucket_size(buffer.byte_len());
        let metal_buf = buffer.into_inner();
        if metal_buf.check().is_err() {
            return;
        }
        self.free.entry(bucket).or_default().push(metal_buf);
    }

    /// Bulk-return every buffer handed out by [`alloc`] since the last reset
    /// to the pool's free list.
    ///
    /// # Caller contract
    ///
    /// All `MlxBuffer` values returned by `alloc` since the last reset must be
    /// out-of-scope (dropped) at the time `reset` is called.  Reset transfers
    /// the pool's ARC clones to the free list, where they become available to
    /// subsequent [`alloc`] calls.  If a caller is still holding an `MlxBuffer`
    /// and a later `alloc` re-issues the underlying buffer, the two callers
    /// will share GPU memory (aliasing).  The Metal ARC keeps the storage
    /// alive in either case, but writes from the new caller will be visible
    /// to the stale caller — a correctness bug, not a memory error.
    ///
    /// In Rust's ownership model, locally-bound `MlxBuffer` values fall out of
    /// scope at the end of their lexical block, making the per-decode-token
    /// arena pattern safe by construction:
    ///
    /// ```ignore
    /// loop {
    ///     pool.reset();          // start of token — recycle previous token's buffers
    ///     forward_pass(&pool);   // many alloc(), no explicit release
    /// }                          // forward_pass returns; locals dropped
    /// ```
    pub fn reset(&mut self) {
        for (bucket, metal_buf) in self.in_use.drain(..) {
            self.free.entry(bucket).or_default().push(metal_buf);
        }
    }

    /// Register an externally-allocated buffer with this pool's residency set
    /// without taking ownership.
    ///
    /// # Why this exists
    ///
    /// [`alloc`](Self::alloc) bucket-rounds requests up to the next power of
    /// two, which is acceptable for transient per-token scratch (the worst
    /// case is ~2× over-allocation on a few megabytes) but unacceptable for
    /// large static weight tensors.  hf2q's Qwen3.5-MoE weight set totals
    /// ~17.26 GB; bucket-rounding would balloon that to ~25.55 GB
    /// (+8.3 GB / +48% blowup) — unshippable on a 128 GB unified-memory
    /// M5 Max once KV cache and intermediates are layered on top.
    ///
    /// `register_existing` provides a *residency-only* path: the caller
    /// allocates the buffer at its exact size via
    /// [`MlxDevice::alloc_buffer`](crate::MlxDevice::alloc_buffer) (or
    /// loads it via [`GgufFile::load_tensor_into_pool`](crate::GgufFile::load_tensor_into_pool)),
    /// retains the [`MlxBuffer`] handle, and asks the pool to add the
    /// underlying Metal allocation to its residency set so it gets the
    /// MTLResidencySet hint on the next dispatch.
    ///
    /// # Ownership semantics
    ///
    /// * The pool **does not** take ownership of the buffer.  The caller's
    ///   `MlxBuffer` handle remains the canonical owner.
    /// * The pool **does not** recycle this buffer on [`reset`](Self::reset)
    ///   (it is not added to `in_use`).
    /// * The pool **does** include this buffer in its residency set so it
    ///   is hinted-resident on the next encoder dispatch.
    /// * On pool [`Drop`], the residency-set membership is removed but the
    ///   underlying Metal buffer is **not** freed — the caller's `MlxBuffer`
    ///   handle keeps the ARC alive.
    ///
    /// # `HF2Q_NO_RESIDENCY=1` escape hatch
    ///
    /// When the environment variable `HF2Q_NO_RESIDENCY=1` is set, the
    /// process boots its [`MlxDevice`](crate::MlxDevice) without any
    /// residency set (see `device.rs`).  In that mode this method returns
    /// `Ok(())` without touching anything — operators who suspect a
    /// residency-induced regression can opt out without recompiling.
    ///
    /// # Idempotence
    ///
    /// Registering the same buffer twice (identified by its
    /// `metal::Buffer.contents()` pointer) is a no-op on the second call —
    /// the residency set membership is tracked in a `HashMap` keyed by
    /// contents pointer.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::InvalidArgument` if the buffer was allocated on a
    /// different residency-enabled device than this pool's live binding.
    pub fn register_existing(&mut self, device: &MlxDevice, buffer: &MlxBuffer) -> Result<()> {
        buffer
            .known_root_clone()
            .check_device(device.metal_device())?;
        // ADR-015 iter8e (Phase 3b): MlxDevice::alloc_buffer now
        // auto-registers each new buffer with the device's residency set
        // via Arc<MlxBufferStorage>. If this caller's buffer already owns
        // its registration, short-circuit — re-registering would double-add
        // and the pool's Drop would issue a stray removeAllocation: against
        // a buffer the storage's RAII path will also remove.
        if let Some(buffer_set) = buffer.residency_set() {
            let Some(device_set) = device.residency_set() else {
                return Err(MlxError::InvalidArgument(
                    "MlxBuffer is registered with a residency set, but device has none".into(),
                ));
            };
            if !buffer_set.same_owner(device_set) {
                return Err(MlxError::InvalidArgument(
                    "MlxBufferPool cannot register a buffer from a different residency-enabled device"
                        .into(),
                ));
            }
            // Preserve the live same-device contract without owning a set
            // whose allocation lifetime belongs entirely to buffer storage.
            self.bind_residency_identity(device_set)?;
            return Ok(());
        }

        let added = self.register_residency_allocation(device, &buffer.known_root_clone())?;
        if added {
            if let Some(set) = self.residency_set.as_ref() {
                // Batched-add path: explicit commit (counts in the
                // commit-call counter) preserves the
                // `commit_called_after_alloc_batch`-style semantics.
                set.commit();
            }
        }
        Ok(())
    }

    fn bind_residency_identity(&mut self, set: &crate::residency::ResidencySet) -> Result<()> {
        if let Some(bound) = self.residency_identity.as_ref() {
            if bound.same_owner(set) {
                return Ok(());
            }
            if bound.is_alive() {
                return Err(MlxError::InvalidArgument(
                    "MlxBufferPool cannot mix residency-enabled devices".into(),
                ));
            }
        }
        self.residency_identity = Some(set.downgrade());
        Ok(())
    }

    /// Return all free buffers' count (for diagnostics).
    pub fn free_count(&self) -> usize {
        self.free.values().map(|v| v.len()).sum()
    }

    /// Total number of bytes held in the free list.
    pub fn free_bytes(&self) -> usize {
        self.free
            .iter()
            .map(|(&bucket, bufs)| bucket * bufs.len())
            .sum()
    }

    /// Number of buffers currently in-use (alloc'd but not yet reset).
    pub fn in_use_count(&self) -> usize {
        self.in_use.len()
    }

    /// Clear all free buffers, releasing Metal memory.  Does not affect
    /// in-use tracking.
    pub fn clear(&mut self) {
        self.carry = None;
        let mut removed_any = false;

        if let Some(set) = self.residency_set.as_ref() {
            for metal_buf in self.free.values().flatten() {
                let key = buffer_key(metal_buf);
                if let Some(resident_buf) = self.resident_buffers.remove(&key) {
                    set.remove_allocation(resident_buf.metal());
                    removed_any = true;
                }
            }

            if removed_any {
                set.commit();
            }
        }

        self.free.clear();
    }

    fn register_residency_allocation(
        &mut self,
        device: &MlxDevice,
        buffer: &crate::root_authority::KnownRoot,
    ) -> Result<bool> {
        let Some(device_set) = device.residency_set() else {
            return Ok(false);
        };

        self.bind_residency_identity(device_set)?;
        if self.residency_set.is_none() {
            self.residency_set = Some(device_set.clone());
        }

        let key = buffer_key(buffer);

        // 2026-05-03 — HF2Q_PROFILE_RESIDENCY_ABORT instrumentation gate.
        // Falsifies/confirms the host-pointer-collision hypothesis behind
        // the SIGABRT inside `-[IOGPUMetalResidencySet addAllocation:]`
        // (6 macOS DiagnosticReports captured 2026-05-02 22:30 → 2026-05-03 07:15,
        // all identical stack: abort ← addAllocation ← register_residency_allocation
        // ← MlxBufferPool::alloc ← qwen35 forward-pass alloc site after long
        // decode). When set, prints one line per call:
        //   [RESIDENCY] N=<resident_count> key=<host_ptr> mtl=<obj_ptr> dup=<bool>
        // dup=true means the host_ptr (`buffer.contents() as usize`) collides
        // with a previously-registered allocation, possibly representing a
        // DIFFERENT MTLBuffer ARC (Apple recycled the host page). In that
        // case the existing dedup HashMap returns "skip" and Apple sees the
        // new MTLBuffer as never-added — which is fine. The interesting case
        // is dup=false but Apple aborts on the addAllocation: that means the
        // MTLBuffer is somehow already-known to Apple's set despite our
        // HashMap saying it isn't. Logged BEFORE the addAllocation so the
        // log line precedes any abort.
        let mtl_ptr =
            (&**buffer.metal() as *const metal::BufferRef as *const std::ffi::c_void) as usize;
        let dup = self.resident_buffers.contains_key(&key);
        if std::env::var("HF2Q_PROFILE_RESIDENCY_ABORT").is_ok() {
            eprintln!(
                "[RESIDENCY] N={} key=0x{:x} mtl=0x{:x} dup={}",
                self.resident_buffers.len(),
                key,
                mtl_ptr,
                dup,
            );
        }

        if !dup {
            device_set.add_allocation(buffer.metal());
            self.resident_buffers.insert(key, buffer.clone());
            return Ok(true);
        }

        Ok(false)
    }

    fn remove_all_residency_allocations(&mut self) {
        let Some(set) = self.residency_set.as_ref() else {
            return;
        };

        if self.resident_buffers.is_empty() {
            return;
        }

        for buffer in self.resident_buffers.values() {
            set.remove_allocation(buffer.metal());
        }
        set.commit();
        self.resident_buffers.clear();
    }
}

impl Drop for MlxBufferPool {
    fn drop(&mut self) {
        self.remove_all_residency_allocations();
    }
}

/// Round `n` up to the nearest power of two.
///
/// Returns 1 for n == 0 (though callers should never request 0 bytes).
fn bucket_size(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    n.next_power_of_two()
}

#[inline]
fn buffer_key(buffer: &crate::root_authority::KnownRoot) -> usize {
    buffer.metal().contents() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bucket_size_powers() {
        assert_eq!(bucket_size(0), 1);
        assert_eq!(bucket_size(1), 1);
        assert_eq!(bucket_size(2), 2);
        assert_eq!(bucket_size(3), 4);
        assert_eq!(bucket_size(4), 4);
        assert_eq!(bucket_size(5), 8);
        assert_eq!(bucket_size(1023), 1024);
        assert_eq!(bucket_size(1024), 1024);
        assert_eq!(bucket_size(1025), 2048);
    }

    #[test]
    fn test_pool_arena_reset_recycles_in_use() {
        // Per-decode-token arena pattern: alloc many, drop locals, reset, alloc again.
        // Subsequent allocs must reuse the same Metal buffers (verified by ARC-cloned
        // contents pointer).
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();

        // Cycle 1: allocate three buffers in different buckets, then drop them
        // (locals fall out of scope at the end of the block).
        let (ptr_a, ptr_b, ptr_c) = {
            let buf_a = pool
                .alloc(&device, 1024, DType::F32, vec![256])
                .expect("alloc a");
            let buf_b = pool
                .alloc(&device, 2048, DType::F32, vec![512])
                .expect("alloc b");
            let buf_c = pool
                .alloc(&device, 1024, DType::F32, vec![256])
                .expect("alloc c");
            (
                buf_a.contents_ptr(),
                buf_b.contents_ptr(),
                buf_c.contents_ptr(),
            )
        };
        assert_eq!(pool.in_use_count(), 3);
        assert_eq!(pool.free_count(), 0);

        // Reset returns all three to free.
        pool.reset();
        assert_eq!(pool.in_use_count(), 0);
        assert_eq!(pool.free_count(), 3);

        // Cycle 2: allocate compatible-bucket buffers, must reuse the same
        // underlying Metal buffers (contents_ptr equal).
        let buf_d = pool
            .alloc(&device, 1024, DType::F32, vec![256])
            .expect("alloc d");
        let buf_e = pool
            .alloc(&device, 2048, DType::F32, vec![512])
            .expect("alloc e");
        let ptr_d = buf_d.contents_ptr();
        let ptr_e = buf_e.contents_ptr();

        // Pointers must come from {a, b, c} — bucket 1024 reuse for d (matches a or c),
        // bucket 2048 reuse for e (matches b).
        assert!(
            ptr_d == ptr_a || ptr_d == ptr_c,
            "buf_d {:?} must reuse one of a {:?} / c {:?}",
            ptr_d,
            ptr_a,
            ptr_c,
        );
        assert_eq!(ptr_e, ptr_b, "buf_e must reuse b (only 2048-bucket buffer)");

        // After cycle-2 alloc, free has 1 (the unused 1024-bucket buffer) + in_use 2.
        assert_eq!(pool.in_use_count(), 2);
        assert_eq!(pool.free_count(), 1);
    }

    #[test]
    fn allocation_initialization_contracts_are_explicit() {
        let device = MlxDevice::new().expect("device");

        let mut zeroed_pool = MlxBufferPool::new();
        let zeroed = zeroed_pool
            .alloc(&device, 37, DType::U8, vec![37])
            .expect("allocate zeroed buffer");
        assert!(
            zeroed
                .as_logical_slice::<u8>()
                .expect("read zeroed buffer")
                .iter()
                .all(|&byte| byte == 0),
            "alloc must clear every logical byte of a fresh allocation"
        );

        let mut uninitialized_pool = MlxBufferPool::new();
        let original_ptr = {
            let mut buffer = uninitialized_pool
                .alloc_uninitialized(&device, 37, DType::U8, vec![37])
                .expect("allocate uninitialized buffer");
            buffer
                .as_logical_mut_slice::<u8>()
                .expect("write uninitialized buffer")
                .fill(0x5a);
            buffer.contents_ptr()
        };
        uninitialized_pool.reset();

        let reused = uninitialized_pool
            .alloc_uninitialized(&device, 37, DType::U8, vec![37])
            .expect("reuse uninitialized buffer");
        assert_eq!(reused.contents_ptr(), original_ptr);
        assert!(
            reused
                .as_logical_slice::<u8>()
                .expect("read reused buffer")
                .iter()
                .all(|&byte| byte == 0x5a),
            "alloc_uninitialized must preserve the pool's no-clear reuse behavior"
        );
    }

    #[test]
    fn pooled_cpu_views_honor_logical_shape_and_slice_offset() {
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();
        let mut buffer = pool
            .alloc(&device, 140, DType::I32, vec![35])
            .expect("allocate non-power-of-two logical tensor");

        assert_eq!(buffer.byte_len(), 256, "pool retains bucket capacity");
        assert_eq!(
            buffer.data_byte_len(),
            140,
            "pool exposes only the requested logical bytes"
        );
        assert_eq!(
            buffer
                .as_logical_slice::<i32>()
                .expect("logical view")
                .len(),
            35
        );
        buffer
            .as_logical_mut_slice::<i32>()
            .expect("logical mutable view")
            .copy_from_slice(&[0_i32; 35]);

        let mut tail = buffer.slice_view(4 * 4, 3);
        tail.as_logical_mut_slice::<i32>()
            .expect("offset mutable view")
            .copy_from_slice(&[7, 8, 9]);
        assert_eq!(
            &buffer.as_logical_slice::<i32>().expect("parent view")[4..7],
            &[7, 8, 9]
        );
    }

    #[test]
    fn test_pool_reset_with_no_alloc_is_idempotent() {
        // Empty reset must be a no-op.  No MlxDevice required — pool
        // operations on an empty pool don't touch the device; the
        // smoke check used to live here was incidental and triggered
        // the unused-variable warning since `device` was bound but
        // never consumed.
        let mut pool = MlxBufferPool::new();
        pool.reset();
        assert_eq!(pool.in_use_count(), 0);
        assert_eq!(pool.free_count(), 0);
        // Multiple resets without intervening alloc — still no-op.
        pool.reset();
        pool.reset();
        assert_eq!(pool.in_use_count(), 0);
    }

    #[test]
    fn test_register_existing_does_not_recycle_on_reset() {
        // Externally-allocated buffer registered via register_existing must
        // NOT be added to the in_use list — reset() should leave the caller's
        // ownership intact and the buffer must remain valid after the pool
        // is dropped.
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();

        // Allocate the buffer EXTERNALLY (via device.alloc_buffer, not
        // pool.alloc) — this is the no-bucket-rounding path hf2q uses for
        // static weight tensors.
        let external = device
            .alloc_buffer(4096, DType::U8, vec![4096])
            .expect("alloc external");
        let external_ptr = external.contents_ptr();

        // Register with the pool's residency set.
        pool.register_existing(&device, &external)
            .expect("register_existing");

        // in_use must remain empty (external buffer is not arena-recycled).
        assert_eq!(pool.in_use_count(), 0);

        // reset() must be a no-op for externally-registered buffers.
        pool.reset();
        assert_eq!(pool.in_use_count(), 0);
        assert_eq!(pool.free_count(), 0);

        // Drop the pool. The external MlxBuffer must still be valid — its
        // metal::Buffer ARC is held by `external`, not by the pool.
        drop(pool);
        assert_eq!(external.contents_ptr(), external_ptr);
        // Confirm the buffer is still accessible (no UAF).
        let slice: &[u8] = external.as_slice().expect("slice still valid");
        assert_eq!(slice.len(), 4096);
    }

    #[test]
    fn test_register_existing_idempotent() {
        // Registering the same buffer twice must not duplicate the residency
        // membership (resident_buffers HashMap is keyed by contents pointer).
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();

        let external = device
            .alloc_buffer(2048, DType::U8, vec![2048])
            .expect("alloc external");

        pool.register_existing(&device, &external)
            .expect("register 1");
        pool.register_existing(&device, &external)
            .expect("register 2 (idempotent)");

        // Drop the pool (Drop::drop runs remove_all_residency_allocations).
        // No double-remove panic is the actual assertion here.
        drop(pool);
        // Buffer still valid.
        let _slice: &[u8] = external.as_slice().expect("still valid");
    }

    #[test]
    fn test_register_existing_no_residency_env_is_noop() {
        // With HF2Q_NO_RESIDENCY=1 the device boots without a residency set,
        // so register_existing has no set to register against and must
        // return Ok(()) as a no-op without touching anything.
        //
        // This test runs serially with other residency-env tests via the
        // shared TEST_LOCK in tests/test_residency_set.rs — but unit tests
        // here run in the same process and could race with that integration
        // test if both are running. We mitigate by:
        //   1. Reading + restoring the original env value.
        //   2. Resetting the residency env-cache flag before AND after.
        //
        // The unit-test name is uniquely keyed; cargo test by default
        // single-threads tests within the same binary only when --test-threads=1
        // is set. We accept that this test could flake under -j > 1 with
        // the integration tests; in practice cargo test schedules unit and
        // integration test binaries separately.
        let prev = std::env::var("HF2Q_NO_RESIDENCY").ok();
        crate::residency::reset_residency_env_cache_for_test();
        std::env::set_var("HF2Q_NO_RESIDENCY", "1");

        let device = MlxDevice::new().expect("device");
        assert!(
            !device.residency_sets_enabled(),
            "device should boot without residency under HF2Q_NO_RESIDENCY=1",
        );

        let mut pool = MlxBufferPool::new();
        let external = device
            .alloc_buffer(1024, DType::U8, vec![1024])
            .expect("alloc external");

        // register_existing must succeed as a no-op.
        pool.register_existing(&device, &external)
            .expect("register_existing under HF2Q_NO_RESIDENCY=1 should succeed");

        // Pool's internal residency_set must remain None.
        assert!(pool.residency_set.is_none());
        assert!(pool.resident_buffers.is_empty());

        // Cleanup env.
        match prev {
            Some(v) => std::env::set_var("HF2Q_NO_RESIDENCY", v),
            None => std::env::remove_var("HF2Q_NO_RESIDENCY"),
        }
        crate::residency::reset_residency_env_cache_for_test();
    }

    #[test]
    fn test_pool_release_remains_supported_for_compat() {
        // The existing per-buffer release() pattern still works.  Mixing
        // release+reset within the same arena cycle is documented as
        // unsupported but technically lands a duplicate clone in free —
        // verify the duplicate is harmless (alloc still picks up a buffer).
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();

        let buf = pool
            .alloc(&device, 1024, DType::F32, vec![256])
            .expect("alloc");
        assert_eq!(pool.in_use_count(), 1);
        pool.release(buf);
        // release() does NOT remove from in_use; that's acceptable per the
        // documented contract (don't mix patterns).  Free has the released one.
        assert_eq!(pool.free_count(), 1);
        assert_eq!(pool.in_use_count(), 1);

        // Allocating again pulls from free first.
        let _buf2 = pool
            .alloc(&device, 1024, DType::F32, vec![256])
            .expect("alloc 2");
        assert_eq!(pool.free_count(), 0);
        assert_eq!(pool.in_use_count(), 2);
    }

    #[test]
    #[ignore = "requires separately reviewed 1024-byte Metal allocation control"]
    fn test_pool_release_view_preserves_root_extent_bucket() {
        use metal::foreign_types::ForeignType;

        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();
        let parent = device
            .alloc_buffer(1024, DType::F32, vec![256])
            .expect("parent");
        let view = parent.slice_view(0, 16);
        assert_eq!(view.data_byte_len(), 64);
        assert_eq!(view.byte_len(), 1024);
        assert_eq!(view.metal_buffer().length(), 1024);
        let identity = parent.metal_buffer().as_ptr() as usize;
        drop(parent);
        pool.release(view);
        assert_eq!(pool.free.get(&bucket_size(1024)).map(Vec::len), Some(1));
        assert!(!pool.free.contains_key(&bucket_size(64)));
        let reused = pool
            .alloc(&device, 1024, DType::F32, vec![256])
            .expect("reuse");
        assert_eq!(reused.metal_buffer().as_ptr() as usize, identity);
        assert_eq!(pool.free_count(), 0);
        println!("NATIVE57_ACTUAL_LEGACY_VIEW_COMPLETE roots=1 bytes=1024 logical=64 gpu=false");
    }
}
