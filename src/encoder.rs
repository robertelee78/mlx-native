//! [`CommandEncoder`] — batched GPU command submission.
//!
//! Wraps a Metal command buffer.  Encode one or more compute kernel dispatches,
//! then call [`commit_and_wait`](CommandEncoder::commit_and_wait) to submit the
//! entire batch and block until the GPU finishes.
//!
//! # Persistent compute encoder
//!
//! A single Metal `ComputeCommandEncoder` is kept alive across multiple
//! dispatches within the same command buffer.  This avoids the overhead of
//! creating and ending a new compute encoder per dispatch — the same pattern
//! candle uses (`compute_per_buffer`).  On a forward pass with ~800 dispatches
//! this saves ~800 encoder create/end cycles.
//!
//! # Capture mode (Phase 4e.1)
//!
//! When `start_capture()` is called, subsequent dispatches are recorded into a
//! `Vec<CapturedNode>` instead of being encoded into Metal.  `memory_barrier()`
//! records a barrier sentinel.  Call `take_capture()` to extract the recorded
//! graph for later replay via `ComputeGraph::encode_sequential()`.

use std::cell::Cell;
use std::ffi::CStr;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU64, Ordering};

use metal::foreign_types::ForeignType;
use metal::{
    CommandBuffer, CommandQueue, ComputeCommandEncoderRef, ComputePipelineState,
    ComputePipelineStateRef, CounterSampleBuffer, CounterSampleBufferDescriptor,
    MTLCommandBufferStatus, MTLCounterSamplingPoint, MTLDispatchType, MTLSize, MTLStorageMode,
    NSRange,
};
use objc::runtime::Object;
#[allow(unused_imports)]
use objc::{msg_send, sel, sel_impl};
use serde::{Deserialize, Serialize};

use crate::buffer::MlxBuffer;
use crate::device::metal_device_registry_id;
use crate::error::{MlxError, Result};
use crate::mem_ranges::MemRanges;
use crate::residency::ResidencySet;

/// A buffer or inline-bytes binding for a compute kernel argument slot.
pub enum KernelArg<'a> {
    /// Bind an existing Metal buffer at the given index.
    Buffer(&'a MlxBuffer),
    /// Bind an existing Metal buffer at the given index with a byte offset.
    BufferWithOffset(&'a MlxBuffer, u64),
    /// Bind inline bytes (small constant data) at the given index.
    /// The data must be `Pod` and is copied into the command encoder.
    Bytes(&'a [u8]),
}

/// Pre-baked dispatch record for hot decode paths.
///
/// ADR-029 — first piece of the multi-week
/// "Option A" refactor that the gemma4 decode gap analysis localized
/// to per-dispatch CPU orchestration (forward_mlx::forward_decode →
/// encode_one_layer → dispatch_qmatmul → quantized_matmul_ggml →
/// dispatch_mv → encoder.encode_threadgroups_with_args).
///
/// At gemma4 decode m=1, every dispatch within the inner loop has
/// load-time-immutable shape: the kernel pipeline, threadgroup
/// geometry, params struct bytes, and binding-slot layout are fully
/// determined by the weight + ggml_type and never change across the
/// thousands of decode tokens that follow.  `DispatchRecord` captures
/// that state once at model-load (or on first-call lazy-init) so the
/// hot path skips:
///   - `KernelRegistry::get_pipeline*` HashMap lookups
///   - match expressions over `ggml_type` for kernel-name + geometry
///   - `MTLSize::new` construction (already-known values)
///   - param-struct field stores + bytemuck::bytes_of conversion
///
/// Only the runtime-varying buffers (input, output) need to be passed
/// to [`CommandEncoder::dispatch_record`].  Weight buffers are baked
/// inline via the `bake_buffers` slot list.
///
/// # Bake-time invariants
///
/// - `buffer_slots.len() == bake_buffers.len() + runtime_buffer_count`
///   for the call site contract; the call site documents
///   `runtime_buffer_count` and the order of runtime buffers.
/// - `params_bytes.len()` is whatever the kernel's `KernelArg::Bytes`
///   expects (typically 8-byte aligned per Metal struct layout).
/// - `threadgroup_mem` is `(slot, byte_length)` pairs; empty when the
///   kernel doesn't request `[[threadgroup]]` memory.
///
/// # Coherence
///
/// `dispatch_record` produces a byte-identical Metal command stream
/// to the equivalent `encode_threadgroups_with_args*` call.  Capture
/// mode is supported (replays into `CapturedNode::Dispatch` exactly
/// like the unbaked path).  See `dispatch_record` for the lockstep.
#[derive(Clone)]
pub struct DispatchRecord {
    /// Pipeline reference, looked up once at bake time.
    pub pipeline: ComputePipelineState,
    /// Threadgroup count.
    pub threadgroups: MTLSize,
    /// Threads per threadgroup.
    pub threads_per_tg: MTLSize,
    /// Threadgroup shared-memory bindings: `(slot_index, byte_length)`.
    /// Empty when the kernel doesn't allocate `[[threadgroup]]` memory.
    pub threadgroup_mem: Vec<(u64, u64)>,
    /// Pre-encoded params struct bytes (bound as `KernelArg::Bytes`).
    /// Empty when the kernel has no inline-bytes parameter.
    pub params_bytes: Vec<u8>,
    /// Slot index for `params_bytes`.  Ignored when `params_bytes` is empty.
    pub params_slot: u64,
    /// Slot indices for runtime buffer arguments, in caller order.
    /// `dispatch_record` zips `runtime_buffers` against this list.
    pub buffer_slots: Vec<u64>,
    /// `CapturedOpKind` used when the encoder is in capture mode.
    pub op_kind: CapturedOpKind,
    /// Diagnostic label (kernel name) for debug/timing.
    pub kernel_name: String,
}

/// Convert a `Pod` value to a byte slice suitable for `KernelArg::Bytes`.
///
/// # Safety
///
/// The caller must ensure `T` has the same layout as the corresponding
/// MSL struct in the shader (matching field order, sizes, and alignment).
pub fn as_bytes<T: bytemuck::Pod>(val: &T) -> &[u8] {
    bytemuck::bytes_of(val)
}

// ---------------------------------------------------------------------------
// Capture-mode types (Phase 4e.1 — Graph IR)
// ---------------------------------------------------------------------------

/// A recorded kernel argument binding.
///
/// When the encoder is in capture mode, each `set_buffer` / `set_bytes` call
/// is stored as a `RecordedBinding` instead of being applied to Metal.
#[derive(Clone)]
pub enum RecordedBinding {
    /// A Metal buffer at the given offset.
    Buffer {
        metal_buffer: metal::Buffer,
        offset: u64,
    },
    /// Inline bytes (small constant data, copied).
    Bytes(Vec<u8>),
}

/// How to dispatch the recorded kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchKind {
    /// `dispatch_threads(grid_size, threadgroup_size)` — Metal picks threadgroup count.
    Threads,
    /// `dispatch_thread_groups(threadgroups, threadgroup_size)` — caller specifies threadgroup count.
    ThreadGroups,
}

/// One dispatch that was actually encoded into this command encoder while an
/// explicit receipt scope was active. Unlike graph capture, this observation
/// does not replace execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncodedKernelDispatch {
    pub pipeline_label: String,
    pub dispatch_kind: DispatchKind,
    pub grid: [u64; 3],
    pub threads_per_threadgroup: [u64; 3],
    pub threadgroup_memory: Vec<(u64, u64)>,
}

struct EncodedDispatchReceiptState {
    dispatches: Vec<EncodedKernelDispatch>,
    max_dispatches: usize,
    overflowed: bool,
}

/// Operation kind tag for captured nodes, used by the fusion pass (4e.2).
///
/// When the encoder is in capture mode, each dispatch can be tagged with an
/// `OpKind` so the fusion pass can identify fuseable sequences without
/// inspecting pipeline names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapturedOpKind {
    /// RMS normalization (with learned scale).
    RmsNorm,
    /// Elementwise multiply.
    ElemMul,
    /// Elementwise add.
    ElemAdd,
    /// Scaled dot-product attention (NOT reorderable — breaks lookahead).
    Sdpa,
    /// Softmax (NOT reorderable — breaks lookahead).
    Softmax,
    /// Any other operation — treated as reorderable by the graph optimizer.
    Other,
}

impl CapturedOpKind {
    /// Whether this captured op kind is safe to reorder past in the graph
    /// optimizer (Phase 4e.3).
    ///
    /// The `h_safe` whitelist for graph-optimize reorder (reference
    /// convention).  Non-safe ops break the 64-node
    /// lookahead — the reorder pass cannot look past them.
    pub fn is_reorderable(&self) -> bool {
        match self {
            Self::Sdpa | Self::Softmax => false,
            Self::RmsNorm | Self::ElemMul | Self::ElemAdd | Self::Other => true,
        }
    }

    /// Stable string label suitable for embedding in the per-dispatch
    /// profile dump (ADR-015).  Matches the variant name —
    /// `Other` is preserved verbatim so an aggregate-by-op_kind sort
    /// produces a clean "what isn't yet labeled" bucket.
    pub fn name(&self) -> &'static str {
        match self {
            Self::RmsNorm => "RmsNorm",
            Self::ElemMul => "ElemMul",
            Self::ElemAdd => "ElemAdd",
            Self::Sdpa => "Sdpa",
            Self::Softmax => "Softmax",
            Self::Other => "Other",
        }
    }
}

/// A memory range annotation: (start_address, end_address).
///
/// Represents a contiguous GPU buffer region for conflict detection in the
/// reorder pass (Phase 4e.3).  Addresses are CPU-visible `contents_ptr()`
/// values, which on Apple Silicon unified memory equal the GPU addresses.
pub type MemRange = (usize, usize);

/// A single captured compute dispatch or barrier sentinel.
///
/// Created when the encoder is in capture mode.  Replayed later by
/// `ComputeGraph::encode_sequential()`.
#[derive(Clone)]
pub enum CapturedNode {
    /// A compute dispatch to replay.
    Dispatch {
        /// Pipeline state object to bind.
        pipeline: ComputePipelineState,
        /// Kernel argument bindings: (slot_index, binding).
        bindings: Vec<(u64, RecordedBinding)>,
        /// Grid or threadgroup count (interpretation depends on `dispatch_kind`).
        threads_per_grid: MTLSize,
        /// Threads per threadgroup.
        threads_per_threadgroup: MTLSize,
        /// Optional threadgroup memory allocations: (index, byte_length).
        threadgroup_memory: Vec<(u64, u64)>,
        /// Whether this is a dispatch_threads or dispatch_thread_groups call.
        dispatch_kind: DispatchKind,
        /// Operation kind tag for the fusion pass (4e.2).
        /// Defaults to `Other` if not explicitly set via `set_op_kind()`.
        op_kind: CapturedOpKind,
        /// Read buffer ranges for reorder conflict detection (4e.3).
        /// Populated from `barrier_between` calls in capture mode.
        reads: Vec<MemRange>,
        /// Write buffer ranges for reorder conflict detection (4e.3).
        /// Populated from `barrier_between` calls in capture mode.
        writes: Vec<MemRange>,
    },
    /// A memory barrier sentinel — forces a barrier at replay time.
    Barrier,
}

/// Opaque capture preserving optional diagnostic side attachments. Legacy
/// take_capture/from_nodes deliberately carry no trusted observation lineage.
pub struct ObservedCapture {
    pub(crate) nodes: Vec<CapturedNode>,
    pub(crate) scopes: Option<crate::submission_observer::CapturedScopes>,
}

/// Convert a slice of buffer references into capture-mode
/// [`MemRange`] tuples.  Used by the [`CommandEncoder::dispatch_tracked*`]
/// family in capture mode — equivalent to the conversion
/// `GraphSession::barrier_between` does at `graph.rs:1452-1465`.
///
/// `(start, end)` uses `contents_ptr() + byte_offset` as the start
/// and `contents_ptr() + byte_offset + slice_extent` as the end.
fn ranges_from_buffers(bufs: &[&MlxBuffer]) -> Vec<MemRange> {
    bufs.iter()
        .map(|b| {
            let base = b.contents_ptr() as usize + b.byte_offset() as usize;
            let extent = b.data_byte_len();
            (base, base + extent)
        })
        .collect()
}

/// Apply a slice of `KernelArg` bindings to a compute encoder.
///
/// `KernelArg::Buffer(buf)` propagates the `MlxBuffer::byte_offset()` so
/// `slice_view`-derived sub-buffers are honored automatically — the
/// kernel sees memory starting at the slice's offset. This matches the
/// documented contract of `slice_view` and the offset-handling in the
/// other binding paths in this file (`encode`, `encode_threadgroups`,
/// `encode_threadgroups_with_shared`, replay). Without it, every
/// `slice_view`-derived buffer bound via `KernelArg::Buffer` silently
/// exposes the entire underlying allocation — surfaced by hf2q's
/// nomic-bert cosine parity bisection (cosine 0.098 → 0.999962
/// after fix).
///
/// `KernelArg::BufferWithOffset(buf, offset)` continues to use the
/// explicit `offset` argument verbatim (callers asking for an explicit
/// offset get exactly that, even on sliced buffers). The two API
/// surfaces are intentional: implicit (sliced views auto-propagate) vs.
/// explicit (caller-controlled).
#[inline]
fn apply_bindings(encoder: &ComputeCommandEncoderRef, bindings: &[(u64, KernelArg<'_>)]) {
    for &(index, ref arg) in bindings {
        match arg {
            KernelArg::Buffer(buf) => {
                encoder.set_buffer(index, Some(buf.metal_buffer()), buf.byte_offset());
            }
            KernelArg::BufferWithOffset(buf, offset) => {
                encoder.set_buffer(index, Some(buf.metal_buffer()), *offset);
            }
            KernelArg::Bytes(bytes) => {
                encoder.set_bytes(index, bytes.len() as u64, bytes.as_ptr() as *const _);
            }
        }
    }
}

/// Number of times `commit_and_wait()` has been called (CPU sync points).
static SYNC_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of times an encode method has been called (GPU dispatches).
static DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of `MTLCommandBuffer` instances created via `CommandEncoder::new`.
/// Increments once per `device.command_encoder()` call.  Used by hf2q's
/// `HF2Q_DECODE_PROFILE` instrumentation to measure command-buffer
/// overhead per decode token (ADR-012 §Optimize / Task #15 follow-up).
static CMD_BUF_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of `MTLCommandBuffer` instances actually submitted to Metal.
///
/// Unlike [`CMD_BUF_COUNT`], this counter advances at the three primitive
/// `cmd_buf.commit()` sites, so callers can distinguish command-buffer
/// creation from GPU submission. Both synchronous and asynchronous commits
/// are included; waits remain separately observable through [`SYNC_COUNT`].
static COMMIT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of `memory_barrier()` calls that reached the
/// `objc::msg_send![encoder, memoryBarrierWithScope:]` site.  Capture-mode
/// no-ops and pre-encoder no-ops are excluded so the count reflects
/// actual MTL barriers issued.
///
/// Always tracked — the increment is one atomic op, ~5 ns.  ADR-015 H4
/// (Wave 2b hard gate #2) requires per-barrier counter resolution to
/// confirm-or-falsify the barrier-coalescing lever; xctrace TimeProfiler
/// at 1 ms sampling cannot resolve `memory_barrier` even though it fires
/// ~440×/token (`docs/ADR-015-mlx-native-single-cb-decode.md` §"P3a' live
/// profile pass" hypothesis register row H4).
static BARRIER_COUNT: AtomicU64 = AtomicU64::new(0);

/// Total nanoseconds spent inside the `objc::msg_send!` barrier site,
/// summed across all calls.  ONLY updated when the env var
/// `MLX_PROFILE_BARRIERS=1` is set on the process (cached on first
/// `memory_barrier` call).  When disabled the timing path is a single
/// branch + the unconditional barrier dispatch — same hot-path cost as
/// before this counter was added.
///
/// Why env-gated: timing adds 2 × `Instant::now()` (~50–100 ns each via
/// `mach_absolute_time`) per barrier.  At ~440 barriers/token that is
/// ~22–44 µs/token of measurement overhead — comparable to what we are
/// trying to measure.  Production must keep this off; profiling runs
/// opt-in.
static BARRIER_NS: AtomicU64 = AtomicU64::new(0);

/// ADR-040 §0.21 decode-gap probe — accumulated GPU-busy time (sum of
/// `GPUEndTime - GPUStartTime` across `commit_and_wait` command buffers), in ns.
/// Gated by `HF2Q_GPU_BUSY=1` (reads two ObjC props per sync only when set).
/// Compare `gpu_busy_ns()` to the wall-clock of a workload to split GPU-busy
/// from CPU-encode/idle: GPU-busy ≪ wall-clock ⇒ CPU-encode/launch bound.
static GPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);
static GPU_BUSY_ON: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("HF2Q_GPU_BUSY").as_deref() == Ok("1"));

/// Read accumulated GPU-busy ns (see [`GPU_BUSY_NS`]).
pub fn gpu_busy_ns() -> u64 {
    GPU_BUSY_NS.load(Ordering::Relaxed)
}

/// Reset all counters to zero.
pub fn reset_counters() {
    SYNC_COUNT.store(0, Ordering::Relaxed);
    DISPATCH_COUNT.store(0, Ordering::Relaxed);
    CMD_BUF_COUNT.store(0, Ordering::Relaxed);
    COMMIT_COUNT.store(0, Ordering::Relaxed);
    BARRIER_COUNT.store(0, Ordering::Relaxed);
    BARRIER_NS.store(0, Ordering::Relaxed);
    GPU_BUSY_NS.store(0, Ordering::Relaxed);
    AUTO_BARRIER_COUNT.store(0, Ordering::Relaxed);
    AUTO_BARRIER_CONCURRENT.store(0, Ordering::Relaxed);
}

/// Read the current value of `SYNC_COUNT`.
///
/// Each call to `commit_and_wait()` increments this counter.
pub fn sync_count() -> u64 {
    SYNC_COUNT.load(Ordering::Relaxed)
}

/// Read the current value of `DISPATCH_COUNT`.
///
/// Each call to `encode()`, `encode_threadgroups()`, or
/// `encode_threadgroups_with_shared()` increments this counter.
pub fn dispatch_count() -> u64 {
    DISPATCH_COUNT.load(Ordering::Relaxed)
}

/// Per-pipeline dispatch bucket support (ADR-028).
///
/// Env-gated via `MLX_DISP_BUCKET=1`.  When enabled, every
/// `encode*` call records its pipeline's label in a global hash map.
/// This gives a per-kernel breakdown for finding *which* kernels make
/// up the per-token dispatch budget.
fn pipeline_buckets() -> &'static std::sync::Mutex<std::collections::HashMap<String, u64>> {
    static BUCKETS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, u64>>> =
        std::sync::OnceLock::new();
    BUCKETS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Cached env-flag check — single load on the hot path.
fn pipeline_bucket_enabled() -> bool {
    static CACHED: AtomicI8 = AtomicI8::new(-1);
    let v = CACHED.load(Ordering::Relaxed);
    if v >= 0 {
        return v == 1;
    }
    let on = std::env::var("MLX_DISP_BUCKET").as_deref() == Ok("1");
    CACHED.store(if on { 1 } else { 0 }, Ordering::Relaxed);
    on
}

/// Record a dispatch into the per-pipeline bucket if the env-flag is on.
/// Called from every `encode*` site alongside the `DISPATCH_COUNT` bump.
#[inline]
pub(crate) fn bucket_dispatch(pipeline: &ComputePipelineStateRef) {
    if !pipeline_bucket_enabled() {
        return;
    }
    let label = pipeline.label();
    if label.is_empty() {
        return;
    }
    if let Ok(mut t) = pipeline_buckets().lock() {
        *t.entry(label.to_string()).or_insert(0) += 1;
    }
}

/// Public dump of `MLX_DISP_BUCKET` data: `Vec<(label, count)>` sorted
/// descending by count.  Returns empty when env-flag is off / never
/// recorded.
pub fn pipeline_dispatch_buckets() -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = if let Ok(t) = pipeline_buckets().lock() {
        t.iter().map(|(k, v)| (k.clone(), *v)).collect()
    } else {
        Vec::new()
    };
    v.sort_by(|a, b| b.1.cmp(&a.1));
    v
}

/// Reset the per-pipeline dispatch buckets (typically called at decode
/// start to ignore prefill / warmup contributions).
pub fn reset_pipeline_dispatch_buckets() {
    if let Ok(mut t) = pipeline_buckets().lock() {
        t.clear();
    }
}

/// Read the current value of `CMD_BUF_COUNT`.
///
/// Each `CommandEncoder::new` (i.e. each `MlxDevice::command_encoder()`)
/// increments this counter.  Useful for diagnosing per-dispatch Metal
/// command-buffer overhead in inner loops.
pub fn cmd_buf_count() -> u64 {
    CMD_BUF_COUNT.load(Ordering::Relaxed)
}

/// Read the number of command buffers submitted to Metal.
///
/// Every primitive synchronous or asynchronous `MTLCommandBuffer::commit`
/// increments this counter exactly once. A command buffer that was allocated
/// but never committed is therefore excluded.
pub fn commit_count() -> u64 {
    COMMIT_COUNT.load(Ordering::Relaxed)
}

/// Read the current value of `BARRIER_COUNT`.
///
/// Each `memory_barrier()` call that reaches the underlying
/// `objc::msg_send![encoder, memoryBarrierWithScope:]` site increments this
/// counter.  Capture-mode no-ops and pre-encoder no-ops are excluded.
/// ADR-015 H4 hypothesis: ~440 barriers/token on the qwen35 decode hot
/// path (verify against this counter).
pub fn barrier_count() -> u64 {
    BARRIER_COUNT.load(Ordering::Relaxed)
}

/// Read the total nanoseconds spent in the `memoryBarrierWithScope:`
/// `objc::msg_send!` site.  Only non-zero when `MLX_PROFILE_BARRIERS=1`
/// was in the environment at the time of the first `memory_barrier()`
/// call (the env check is cached on first use).
///
/// Combined with [`barrier_count`] this gives µs/barrier =
/// `barrier_total_ns() / 1000 / barrier_count()`.
pub fn barrier_total_ns() -> u64 {
    BARRIER_NS.load(Ordering::Relaxed)
}

/// Whether barrier timing is enabled (env-gated, cached on first check).
///
/// Reading the env var via `std::env::var` is itself non-trivial; using
/// `OnceLock` caches the decision so the per-barrier branch is a single
/// atomic-load + compare.
fn barrier_profile_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MLX_PROFILE_BARRIERS")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Runtime-flippable gate for the encode trace, so a caller can scope the dump
/// to a single region (e.g. just `lm_head_batched`) instead of every dispatch.
static ENCODE_TRACE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// DIAGNOSTIC: enable/disable the per-dispatch + per-barrier encode trace at
/// runtime (scoped dump). See [`encode_trace_enabled`].
pub fn set_encode_trace(active: bool) {
    ENCODE_TRACE_ACTIVE.store(active, Ordering::Relaxed);
}

/// DIAGNOSTIC (MLX_ENCODE_TRACE=1 OR [`set_encode_trace(true)`]): log every
/// dispatch + memory_barrier as it is encoded, with the active-encoder pointer —
/// a textual command-stream dump to verify barrier placement/ordering relative
/// to dispatches (codex-requested for the mN lm_head→softcap race).
///
/// The environment variable is read once, at the first dispatch or barrier of
/// the process. This gate sits on every threadgroup dispatch and every
/// barrier, and a lookup of an unset variable there costs 64 ns in a process
/// with a hundred variables (M5 Max): 0.7 ms of encode-thread CPU in a
/// decode cycle of 9,000 dispatches and 1,700 barriers. [`set_encode_trace`]
/// remains the gate that can change while the process runs.
#[inline]
fn encode_trace_enabled() -> bool {
    static FROM_ENVIRONMENT: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("MLX_ENCODE_TRACE").as_deref() == Ok("1"));
    ENCODE_TRACE_ACTIVE.load(Ordering::Relaxed) || *FROM_ENVIRONMENT
}

/// Whether `MLX_UNRETAINED_REFS=1` is set in the process environment.
///
/// ADR-015 — when true, `CommandEncoder::new_with_residency` opens
/// each `MTLCommandBuffer` via
/// [`CommandQueueRef::new_command_buffer_with_unretained_references`]
/// instead of the default `commandBuffer`.  Per-token decode CBs using
/// `[queue commandBufferWithUnretainedReferences]`
/// gain ~3-5% wall on M-series GPUs by skipping per-buffer-binding ARC
/// retains on submit.
///
/// **Caller-side prerequisite.**  Every Metal buffer bound to a dispatch
/// must outlive the CB — see the docstring on
/// [`CommandEncoder::new_with_residency`] for the full caller contract.
/// In hf2q, the per-decode-token `MlxBufferPool` (`buffer_pool.rs`)
/// already keeps ARC clones alive in its `in_use` list across the entire
/// decode token; routing transient scratches through that pool is the
/// canonical way to satisfy the contract.
///
/// Cached on first read via `OnceLock` to keep the per-CB-construction
/// branch single-atomic-load fast.  Default OFF so any production decode
/// run that does NOT explicitly set the var preserves retained-refs
/// behavior verbatim.
/// Return the process-cached reference mode used by actual command-buffer
/// construction and rotation. `true` means bound GPU resources must be kept
/// alive explicitly until completion; retaining the command buffer is not enough.
///
/// The first call initializes the SAME native decision as encoder construction
/// from `MLX_UNRETAINED_REFS` (only the exact string `"1"` enables it). Later
/// environment changes do not change that decision. Call before allocating or
/// mutating GPU state when a caller needs to refuse unretained-reference mode.
/// This performs no Metal/device/queue operation and is not a completion or
/// allocation-lifetime proof. It does not expose a raw command buffer or taint
/// observation. On non-Metal hosts it describes the cached configuration only;
/// it does not claim that a Metal encoder can be constructed there.
pub fn command_buffer_uses_unretained_references() -> bool {
    unretained_refs_enabled()
}

fn unretained_refs_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MLX_UNRETAINED_REFS")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Whether `HF2Q_PIPELINE_TG_MULT_HINT=1` is set.  Cached on first read.
///
/// ADR-029 safety gate: when this flag is ON, every
/// pipeline created via `KernelRegistry` has
/// `threadGroupSizeIsMultipleOfThreadExecutionWidth(true)`.  Apple's
/// Metal spec says this is UB unless every dispatched threadgroup is
/// a multiple of 32.  `assert_tg_size_multiple_of_32_if_hinted()`
/// asserts the constraint before each dispatch, converting UB to a
/// safe panic with diagnostic info.
fn pipeline_tg_mult_hint_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("HF2Q_PIPELINE_TG_MULT_HINT")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// ADR-029 — runtime safety check for
/// `HF2Q_PIPELINE_TG_MULT_HINT=1`.
///
/// When the env flag is ON, the Metal pipeline descriptor sets
/// `threadGroupSizeIsMultipleOfThreadExecutionWidth(true)`, which
/// requires every dispatched threadgroup to have
/// `tg.x * tg.y * tg.z % 32 == 0` on Apple silicon (where
/// `threadExecutionWidth == 32`).  Violating this is **undefined behavior**
/// per the Metal spec — the GPU may produce garbage, hang, or panic.
///
/// This function panics with a clear message before dispatching so an
/// offending site is caught immediately instead of silently corrupting
/// output.  Returns immediately (one atomic-load cost) when the env
/// flag is OFF.  Includes the pipeline's label in the panic message
/// (Step 1r) so the offending kernel can be identified without a
/// debugger.
#[inline]
fn assert_tg_size_multiple_of_32_if_hinted(tg: MTLSize, pipeline: &ComputePipelineStateRef) {
    if !pipeline_tg_mult_hint_enabled() {
        return;
    }
    let total = tg.width.saturating_mul(tg.height).saturating_mul(tg.depth);
    if total % 32 != 0 {
        let label = pipeline.label();
        panic!(
            "ADR-029 Step 1q safety: HF2Q_PIPELINE_TG_MULT_HINT=1 requires \
             threadgroup_size.x * y * z to be a multiple of 32 (Apple's \
             threadExecutionWidth).  Got tg=({}, {}, {}) → total={} → \
             {} mod 32 = {}.  Pipeline label: \"{}\".  Either fix the \
             dispatch site to use a multiple-of-32 threadgroup, or unset \
             HF2Q_PIPELINE_TG_MULT_HINT.",
            tg.width,
            tg.height,
            tg.depth,
            total,
            total,
            total % 32,
            label
        );
    }
}

/// Whether `HF2Q_AUTO_BARRIER=1` is set in the process environment.
///
/// ADR-015 —when true, every [`CommandEncoder::dispatch_tracked`]
/// call consults a [`MemRanges`](crate::mem_ranges::MemRanges) tracker
/// and auto-emits a `memoryBarrierWithScope:` exactly when the new
/// dispatch's read/write ranges conflict with previously-recorded
/// ranges (a concurrency check following the reference-implementation
/// pattern).
/// When false, `dispatch_tracked` collapses to the same code path as
/// `encode*` — no tracking, no auto-barriers — preserving sourdough
/// behavior for any caller that opts into the tracked API but runs
/// without the env gate.
///
/// Cached on first read via `OnceLock`.  Default OFF — production
/// decode/prefill keeps its hand-placed `enc.memory_barrier()` calls
/// until the migration to auto-barrier.
pub(crate) fn auto_barrier_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("HF2Q_AUTO_BARRIER")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Number of `memory_barrier()` calls auto-emitted by
/// [`CommandEncoder::dispatch_tracked`] under
/// `HF2Q_AUTO_BARRIER=1`.  Disjoint from [`BARRIER_COUNT`] —
/// auto-barriers also bump `BARRIER_COUNT` since they go through
/// `memory_barrier()`, so this counter measures only the
/// auto-emitted subset.
static AUTO_BARRIER_COUNT: AtomicU64 = AtomicU64::new(0);

/// Number of `dispatch_tracked` calls whose mem-ranges check returned
/// "concurrent" (no barrier needed).  Together with
/// [`AUTO_BARRIER_COUNT`] this measures the elision rate of the
/// dataflow barrier: `concurrent / (concurrent + barriers)` is the
/// fraction of dispatches that ran inside the previous concurrent
/// group rather than starting a new one.
static AUTO_BARRIER_CONCURRENT: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// ADR-015 —per-dispatch GPU sampling support
// ---------------------------------------------------------------------------

/// Hard cap on per-CB sample-buffer sample count (Risk R4 in
/// PROFILING-KIT-DESIGN §A.7).
///
/// Empirically verified on Apple Silicon (M-series, macOS 26): the
/// underlying `MTLCounterSampleBufferDescriptor.sampleCount` is bounded
/// by a per-buffer **byte-size** limit of 32768 B.  At 8 bytes per
/// `MTLCounterResultTimestamp` sample that maps to a sample-count
/// ceiling of `32_768 / 8 = 4096`.  We allocate two samples per
/// dispatch (start + end), so this ceiling = 2048 dispatches per CB.
/// Decode CBs (~120 dispatches) fit comfortably; long prefill CBs
/// (~6K dispatches per design §A.7) will truncate after 2048 — see
/// [`Self::sample_dispatch_pre`] for the truncation path.  Future
/// iter can chunk-resolve every 2K dispatches.
///
/// The original design constant of 32_768 (PROFILING-KIT-DESIGN §A.7)
/// was based on Apple's documented ~64K-per-buffer "practical" limit,
/// but the measured constraint on this hardware is the 32 KB byte
/// budget.  Setting the budget below that would underutilize the
/// buffer; setting it above causes
/// `newCounterSampleBufferWithDescriptor` to fail with `Invalid sample
/// buffer length: <bytes> B. Expected range: 8 -> 32768`.
const MAX_SAMPLES_PER_CB: u64 = 4096;

/// Whether the per-CB warning about a missing `MTLCommonCounterSetTimestamp`
/// has been emitted yet.  Risk R1: if `device.counter_sets()` does not
/// return a set named `"timestamp"` (case-insensitive), we degrade the
/// per-dispatch path to a no-op and log once via stderr.
static TIMESTAMP_SET_WARN_LOGGED: AtomicU64 = AtomicU64::new(0);

/// Pending per-dispatch metadata that pairs with sample indices `2i`
/// (start) and `2i+1` (end) inside the CB's `MTLCounterSampleBuffer`.
/// Resolved by `CommandEncoder::resolve_dispatch_samples` at CB
/// commit-time and converted to [`crate::kernel_profile::DispatchEntry`]
/// before being pushed to the global table.
#[derive(Clone, Debug)]
struct PendingDispatchMeta {
    op_kind: &'static str,
    dispatch_index: u32,
}

/// Read the cumulative number of auto-emitted barriers across all
/// encoders since process start (or last [`reset_counters`]).
pub fn auto_barrier_count() -> u64 {
    AUTO_BARRIER_COUNT.load(Ordering::Relaxed)
}

/// Read the cumulative number of `dispatch_tracked` calls that did NOT
/// emit a barrier (ran concurrent with the previous group).
pub fn auto_barrier_concurrent_count() -> u64 {
    AUTO_BARRIER_CONCURRENT.load(Ordering::Relaxed)
}

/// Issue the underlying Metal `memoryBarrierWithScope:` ObjC msg_send.
///
/// Held in its own `#[inline(never)]` function so xctrace / Instruments
/// has a stable Rust frame to attribute barrier time against, separate
/// from the surrounding encoder accounting.  Per ADR-015 §P3a' Codex
/// review Q2: TimeProfiler at 1 ms sampling cannot see this site when
/// inlined; an explicit non-inline frame plus the [`BARRIER_NS`] counter
/// closes the H4 hard gate.
#[inline(never)]
fn issue_metal_buffer_barrier(encoder: &ComputeCommandEncoderRef) {
    // MTLBarrierScopeBuffers = 1 << 0 = 1.
    const MTL_BARRIER_SCOPE_BUFFERS: u64 = 1;
    unsafe {
        let _: () = objc::msg_send![encoder, memoryBarrierWithScope: MTL_BARRIER_SCOPE_BUFFERS];
    }
}

/// Owned Metal command buffer whose label-sensitive Objective-C release is scoped.
///
/// Metal label setters copy/retain their NSString values until the labeled
/// owner is destroyed. Pooling only the setter drains the input temporary but
/// does not scope autorelease work triggered while releasing the labeled
/// command buffer. Long-lived pool-less Rust workers therefore need labeled or
/// externally exposed owners to release inside a narrow autorelease pool. A
/// command buffer that stays on mlx-native's unlabeled path has no copied
/// NSString owner and can take the direct release path.
struct PooledCommandBuffer {
    command_buffer: ManuallyDrop<CommandBuffer>,
    pool_drop_required: Cell<bool>,
}

impl PooledCommandBuffer {
    fn new(command_buffer: CommandBuffer) -> Self {
        Self {
            command_buffer: ManuallyDrop::new(command_buffer),
            pool_drop_required: Cell::new(false),
        }
    }

    #[inline]
    fn require_pooled_drop(&self) {
        self.pool_drop_required.set(true);
    }
}

impl Deref for PooledCommandBuffer {
    type Target = CommandBuffer;

    fn deref(&self) -> &Self::Target {
        &self.command_buffer
    }
}

impl Drop for PooledCommandBuffer {
    fn drop(&mut self) {
        if self.pool_drop_required.get() {
            objc::rc::autoreleasepool(|| unsafe {
                ManuallyDrop::drop(&mut self.command_buffer);
            });
        } else {
            // Factory autoreleases were already drained at construction. An
            // unlabeled, non-escaped owner has no copied NSString lifetime to
            // discharge, so avoid a high-rate empty pool boundary.
            unsafe {
                ManuallyDrop::drop(&mut self.command_buffer);
            }
        }
    }
}

/// Source of [`CommandEncoder::instance_id`] values.
static NEXT_ENCODER_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// A batched compute command encoder.
///
/// Keeps a single Metal `ComputeCommandEncoder` alive across multiple
/// dispatches.  The encoder is created on the first dispatch and ended
/// only when the command buffer is committed.  This mirrors candle's
/// `compute_per_buffer` pattern and avoids per-dispatch encoder overhead.
///
/// # Typical usage
///
/// ```ignore
/// let mut enc = device.command_encoder()?;
/// // Multiple dispatches share the same compute encoder:
/// enc.encode_threadgroups(pipeline1, &buffers1, tg1, tg_size1);
/// enc.encode_threadgroups(pipeline2, &buffers2, tg2, tg_size2);
/// enc.commit_and_wait()?;
/// ```
pub struct CommandEncoder {
    cmd_buf: PooledCommandBuffer,
    /// Owned clone of the originating command queue.
    ///
    /// ADR-019: stored at `new_with_residency` time so
    /// downstream lifecycle code (e.g. `EncoderSession::reset_for_next_stage`
    /// in Phase 0b-B) can open a fresh `CommandBuffer` from the same queue
    /// after a non-blocking `commit_stage()`. metal-rs 0.33's
    /// `CommandQueue` type is `Send + Sync` via `foreign_obj_type!` in
    /// metal-rs 0.33,
    /// so adding this field preserves the existing unsafe `Send` impl
    /// on `CommandEncoder` (declared below).
    ///
    /// ADR-019 (CONSUMED): read by
    /// [`Self::reset_command_buffer`] to spawn a fresh `CommandBuffer`
    /// after a non-blocking `commit*` so `EncoderSession::reset_for_next_stage`
    /// can chain stage CBs without re-constructing the encoder. Holding a
    /// clone here (rather than a `&CommandQueue` borrow) avoids a lifetime
    /// parameter on `CommandEncoder` that would propagate through every
    /// consumer in mlx-native and hf2q.
    queue: CommandQueue,
    // SAFETY marker: see unsafe Send impl below.
    /// Raw pointer to the persistent compute encoder.
    /// Non-null when a compute pass is active.
    /// The encoder borrows from `cmd_buf` but we cannot express this
    /// lifetime in safe Rust, so we use a raw pointer.
    /// SAFETY: the pointer is valid as long as `cmd_buf` is alive and
    /// `end_encoding()` has not been called on it.
    active_encoder: *const ComputeCommandEncoderRef,
    /// Only a live, already-issued buffer fence can satisfy a graph conflict.
    live_fenced: bool,
    /// When `Some`, dispatches are recorded here instead of being encoded
    /// into Metal.  Set via `start_capture()`, extracted via `take_capture()`.
    capture: Option<Vec<CapturedNode>>,
    observation: Option<crate::submission_observer::CommandObservation>,
    capture_scopes: Option<crate::submission_observer::CapturedScopes>,
    observation_has_work: bool,
    observation_replay_bound: bool,
    /// Scoped receipt of dispatches that were actually encoded. This remains
    /// `None` on the ordinary hot path and is mutually exclusive with graph
    /// capture, which records instead of executing.
    encoded_dispatch_receipt: Option<EncodedDispatchReceiptState>,
    /// Op kind tag for the NEXT captured dispatch.  Set via `set_op_kind()`,
    /// consumed (reset to `Other`) when a dispatch is captured.
    pending_op_kind: CapturedOpKind,
    /// Pending read buffer ranges for the NEXT captured dispatch.
    /// Set via `set_pending_buffer_ranges()`, consumed when the next dispatch
    /// is captured.  Used by the reorder pass (Phase 4e.3).
    pending_reads: Vec<MemRange>,
    /// Pending write buffer ranges for the NEXT captured dispatch.
    pending_writes: Vec<MemRange>,
    /// ADR-015:residency set whose pending add/remove
    /// staging is flushed at every `commit*` boundary.
    ///
    /// Cloned from the device at `device.command_encoder()` time. `None`
    /// when residency sets are disabled (HF2Q_NO_RESIDENCY=1, macOS<15,
    /// or test-only `CommandEncoder::new` from a residency-less queue).
    residency_set: Option<ResidencySet>,
    /// ADR-015: dataflow barrier inference state.
    ///
    /// Populated only when `HF2Q_AUTO_BARRIER=1` is set at process
    /// start (cached via [`auto_barrier_enabled`]).  Each
    /// [`Self::dispatch_tracked`] call consults this state to decide
    /// whether a Metal memory barrier is required; on conflict the
    /// barrier is emitted, the state is reset, and the new dispatch's
    /// ranges seed the next concurrent group.  When the env gate is
    /// off, `dispatch_tracked` collapses to its untracked equivalent
    /// and this field is left empty for the encoder's lifetime.
    ///
    /// The field is always present (zero-sized when empty) so the
    /// gate-off branch is a single bool-load + early return rather
    /// than an allocation/Option indirection.
    mem_ranges: MemRanges,
    /// ADR-015 (per-dispatch profiling): the sample buffer for
    /// `MTLCounterSampleBuffer.sampleCounters` calls that bracket every
    /// `encode*` dispatch in this CB.  Lazily allocated on first
    /// dispatch when `MLX_PROFILE_DISPATCH=1`; `None` otherwise.
    /// Released (set to `None`) inside `resolve_dispatch_samples` after
    /// the CB completes — re-allocated on the next `encode*` if the env
    /// gate stays set.
    sample_buffer: Option<CounterSampleBuffer>,
    /// ADR-015:pending per-dispatch metadata that pairs with
    /// sample indices `2*i` and `2*i+1` inside `sample_buffer`.  Each
    /// `encode*` call appends one entry (when sampling is active);
    /// `resolve_dispatch_samples` drains the vec at commit time.
    pending_dispatch_meta: Vec<PendingDispatchMeta>,
    /// ADR-015:0-based dispatch ordinal within the current CB.
    /// Incremented in every `encode*` site after taking the pending
    /// op_kind; reset to 0 inside `resolve_dispatch_samples`.
    dispatch_in_cb: u32,
    /// ADR-015:most recent label set via `apply_labels`, used
    /// as the per-dispatch `cb_label` field.  `String::new()` until
    /// `commit_and_wait_labeled` / `commit_labeled` is called.
    last_label: String,
    /// Process-unique identity of this encoder object. Stable across
    /// `commit*` and [`Self::commit_wait_and_rotate`] (which keep the
    /// object and swap only its command buffer); a new encoder gets a new
    /// value. Keys caller-owned state recorded against this encoder, such
    /// as an `IdMmScratch` routing schedule.
    instance_id: u64,
    /// [`crate::command_timeline`]: host time this command buffer's first
    /// compute encoder was opened; `0.0` when recording is off or nothing
    /// has been encoded.
    timeline_encode_begin_s: f64,
}

/// SAFETY: CommandEncoder is safe to Send across threads provided that:
/// 1. Only one thread accesses the encoder at a time (exclusive ownership).
/// 2. The encoder is not used concurrently from multiple threads.
///
/// Metal command buffers and compute encoders are thread-safe for exclusive
/// access (Apple documentation: "You can create command buffers, encode
/// commands, and submit them from any thread"). The raw pointer
/// `active_encoder` borrows from `cmd_buf` and is valid as long as
/// `cmd_buf` is alive — this invariant holds across thread boundaries
/// because both fields move together.
///
/// This matches the reference pattern of encoding command buffers on GCD
/// worker threads via `dispatch_apply`, and is used for the dual-buffer
/// pipeline where buf1 is encoded on a worker thread while buf0 executes.
unsafe impl Send for CommandEncoder {}

/// Block until `cmd_buf` has run; record the wait with the command's
/// observation and the command timeline, and return its terminal status.
fn wait_observed(
    cmd_buf: &PooledCommandBuffer,
    queue: &CommandQueue,
    observation: Option<&crate::submission_observer::CommandObservation>,
) -> MTLCommandBufferStatus {
    let begin = observation.and_then(|_| crate::submission_observer::clock_ns());
    let timeline_begin =
        crate::command_timeline::enabled().then(crate::command_timeline::now_seconds);
    cmd_buf.wait_until_completed();
    if let Some(wait_begin_s) = timeline_begin {
        crate::command_timeline::waited(
            cmd_buf,
            wait_begin_s,
            crate::command_timeline::now_seconds(),
        );
    }
    let status = cmd_buf.status();
    if let Some(observer) = observation {
        crate::submission_observer::inspect_retired_after_wait(
            &**queue as *const metal::CommandQueueRef as u64,
        );
        observer.drained(begin, crate::submission_observer::clock_ns(), status as u64);
        observer.completed_gpu_timing(|| crate::gpu_timestamps::read(cmd_buf));
    }
    status
}

/// Map a terminal command-buffer status to the crate's result.
fn completed_status(
    status: MTLCommandBufferStatus,
    cmd_buf: &PooledCommandBuffer,
) -> Result<()> {
    match status {
        MTLCommandBufferStatus::Completed => Ok(()),
        MTLCommandBufferStatus::Error => Err(MlxError::CommandBufferError(
            command_buffer_error_message(cmd_buf),
        )),
        status => Err(MlxError::CommandBufferError(format!(
            "Unexpected command buffer status after wait: {:?}",
            status
        ))),
    }
}

/// A command buffer that was committed without a host wait and has left its
/// encoder: the opaque owner of its completion and status.
///
/// [`EncoderSession::reset_for_next_stage_keeping`] hands one out instead of
/// releasing the committed command buffer when the session moves on, so a
/// caller that submits several stages before it waits can still wait for
/// every one of them and read every status: command buffers of one queue
/// may overlap, and the status of the last one says nothing about the
/// earlier ones. The handle exposes no Metal object. A submission observer
/// attached to the command sees its drain when the handle waits and its
/// retirement when the handle is dropped, exactly as for a command that
/// stayed with its encoder.
///
/// [`EncoderSession::reset_for_next_stage_keeping`]: crate::EncoderSession::reset_for_next_stage_keeping
pub struct SubmittedCommand {
    cmd_buf: PooledCommandBuffer,
    queue: CommandQueue,
    observation: Option<crate::submission_observer::CommandObservation>,
}

impl SubmittedCommand {
    /// Block until the command buffer has run.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::CommandBufferError` if the GPU reports an error.
    pub fn wait_until_completed(&self) -> Result<()> {
        let status = wait_observed(&self.cmd_buf, &self.queue, self.observation.as_ref());
        completed_status(status, &self.cmd_buf)
    }
}

impl Drop for SubmittedCommand {
    fn drop(&mut self) {
        if let Some(observation) = self.observation.take() {
            crate::submission_observer::retire_command(observation, &self.queue, &self.cmd_buf);
        }
    }
}

fn command_buffer_error_message(command_buffer: &metal::CommandBufferRef) -> String {
    unsafe {
        let error: *mut Object = msg_send![command_buffer, error];
        if error.is_null() {
            return "GPU command buffer completed with error status (no NSError)".into();
        }
        let description: *mut Object = msg_send![error, localizedDescription];
        if description.is_null() {
            return "GPU command buffer completed with error status (no description)".into();
        }
        let text: *const std::os::raw::c_char = msg_send![description, UTF8String];
        if text.is_null() {
            return "GPU command buffer completed with error status (invalid description)".into();
        }
        CStr::from_ptr(text).to_string_lossy().into_owned()
    }
}

impl CommandEncoder {
    /// Create a new command encoder from the given command queue.
    ///
    /// This immediately creates a Metal command buffer.
    ///
    /// # Why retained references
    ///
    /// We use the regular `commandBuffer` (Metal retains every bound
    /// resource for the lifetime of the buffer) rather than
    /// `commandBufferWithUnretainedReferences`.  Unretained refs give an
    /// additional perf bump (~3-5% on M-series GPUs), but the
    /// hf2q dispatch pattern allocates many transient scratch buffers
    /// inside helper functions (`apply_proj` → `weight_bf16_owned`,
    /// `apply_pre_norm` → `params`, etc.) that go out of scope at the
    /// helper's return.  With unretained refs the metal::Buffer's ARC
    /// drops to zero, freeing the underlying GPU memory before the
    /// dispatch executes.  Verified 2026-04-26: switching to unretained
    /// hits "Command buffer error: GPU command buffer completed with
    /// error status" on the first MoE FFN dispatch.
    ///
    /// To enable unretained refs in the future, every helper that
    /// allocates and dispatches must thread its scratch buffers up to a
    /// caller scope that outlives the eventual commit, OR all such
    /// scratch must come from the per-decode-token pool (which already
    /// ARC-retains in its in_use list).  Today the lm_head + router-
    /// download paths are still unpooled.
    #[allow(dead_code)]
    pub(crate) fn new(queue: &CommandQueue) -> Result<Self> {
        Self::new_with_residency(queue, None)
    }

    /// Create a new command encoder, optionally bound to a residency set so
    /// `commit*` boundaries can flush deferred add/remove staging.
    ///
    /// ADR-015:the encoder's `commit_and_wait`,
    /// `commit_and_wait_labeled`, `commit`, `commit_labeled`,
    /// `commit_wait_with_gpu_time` all call
    /// [`ResidencySet::flush_pending`](ResidencySet::flush_pending) before
    /// submitting the Metal command buffer. This converts the
    /// per-allocation `[set commit]` storm
    /// (~880 commits/decode-token) into
    /// at most one commit per CB submission (batch addAllocation in
    /// loop, commit ONCE).
    ///
    /// ADR-015: when the `MLX_UNRETAINED_REFS=1` env var is set at
    /// process start, this constructor uses
    /// [`CommandQueueRef::new_command_buffer_with_unretained_references`]
    /// instead of `new_command_buffer`.  `commandBufferWithUnretainedReferences`
    /// skips Metal's per-buffer-binding ARC-retain on submit and saves
    /// ~3-5% on M-series GPUs (per the docstring above).
    ///
    /// **Caller contract under unretained refs.**  Every Metal buffer bound
    /// to a dispatch in this CB MUST outlive the CB's GPU completion.  In
    /// the hf2q decode path, that means every transient scratch must be
    /// either (a) backed by the per-decode-token arena pool
    /// (`MlxBufferPool` keeps an ARC clone in `in_use` until the next
    /// `reset` — see `buffer_pool.rs:60`) or (b) hoisted to a caller scope
    /// that lives across the terminal `commit_and_wait_labeled`.  Helpers
    /// in `apply_proj` / `apply_pre_norm` / lm_head cast / router-download
    /// that allocated transients via `device.alloc_buffer` and dropped
    /// them at function return MUST be lifted to `pooled_alloc_buffer`
    /// before `MLX_UNRETAINED_REFS=1` is enabled, or the first MoE FFN
    /// dispatch will crash with "Command buffer error: GPU command buffer
    /// completed with error status" (verified 2026-04-26).
    ///
    /// The default (`MLX_UNRETAINED_REFS` unset) preserves retained-refs
    /// behavior verbatim — this is the sourdough-safe path.
    pub(crate) fn new_with_residency(
        queue: &CommandQueue,
        residency_set: Option<ResidencySet>,
    ) -> Result<Self> {
        crate::submission_observer::native_creation();
        // `-[MTLCommandQueue commandBuffer*]` follows Cocoa's autorelease
        // convention. Long-lived Rust inference threads do not otherwise
        // have a per-request autorelease-pool boundary, so retaining the
        // returned object with `to_owned()` alone leaves the autoreleased
        // reference (and every resource retained by the completed CB) alive
        // indefinitely. Drain that temporary reference immediately while
        // preserving the owned retain returned from this closure.
        let cmd_buf = objc::rc::autoreleasepool(|| {
            if unretained_refs_enabled() {
                queue
                    .new_command_buffer_with_unretained_references()
                    .to_owned()
            } else {
                queue.new_command_buffer().to_owned()
            }
        });
        CMD_BUF_COUNT.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            cmd_buf: PooledCommandBuffer::new(cmd_buf),
            queue: queue.to_owned(),
            active_encoder: std::ptr::null(),
            live_fenced: false,
            capture: None,
            observation: None,
            capture_scopes: None,
            observation_has_work: false,
            observation_replay_bound: false,
            encoded_dispatch_receipt: None,
            pending_op_kind: CapturedOpKind::Other,
            pending_reads: Vec::new(),
            pending_writes: Vec::new(),
            residency_set,
            mem_ranges: MemRanges::new(),
            sample_buffer: None,
            pending_dispatch_meta: Vec::new(),
            dispatch_in_cb: 0,
            last_label: String::new(),
            instance_id: NEXT_ENCODER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            timeline_encode_begin_s: 0.0,
        })
    }

    /// Process-unique identity of this encoder object; see the field docs.
    pub(crate) fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Enable capture mode.
    ///
    /// All subsequent dispatch and barrier calls will be recorded into a
    /// `Vec<CapturedNode>` instead of being encoded into Metal.
    /// Call `take_capture()` to extract the recorded nodes.
    pub fn start_capture(&mut self) {
        self.capture = Some(Vec::with_capacity(128));
        if let Some(observer) = &self.observation {
            self.capture_scopes = match observer.capture_scopes() {
                Ok(scopes) => Some(scopes),
                Err(_) => {
                    observer.invalid();
                    None
                }
            };
        }
    }

    /// Whether the encoder is currently in capture mode.
    pub fn is_capturing(&self) -> bool {
        self.capture.is_some()
    }

    /// Extract the captured nodes, ending capture mode.
    ///
    /// Returns `None` if capture mode was not active.
    pub fn take_capture(&mut self) -> Option<Vec<CapturedNode>> {
        self.capture_scopes = None;
        self.capture.take()
    }

    pub fn take_observed_capture(&mut self) -> Option<ObservedCapture> {
        self.capture.take().map(|nodes| {
            if let Some(tags) = &self.capture_scopes {
                tags.aligned(nodes.len());
            }
            ObservedCapture {
                nodes,
                scopes: self.capture_scopes.take(),
            }
        })
    }

    /// Explicit opt-in before this CB has encoded/committed any work. The epoch
    /// identifies a fresh invocation, not a timeless slot or tensor shape.
    pub fn enable_submission_observation(&mut self, epoch: u64) -> Result<()> {
        if self.observation_has_work || self.observation.is_some() {
            return Err(MlxError::InvalidArgument(
                "observation requires a fresh encoder".into(),
            ));
        }
        let observer = crate::submission_observer::CommandObservation::create(
            &*self.queue as *const metal::CommandQueueRef as u64,
            metal_device_registry_id(self.queue.device()),
            epoch,
        )
        .map_err(|e| MlxError::InvalidArgument(e.into()))?;
        if self.capture.is_some() {
            self.capture_scopes = Some(
                observer
                    .capture_scopes()
                    .map_err(|e| MlxError::InvalidArgument(e.into()))?,
            );
        }
        self.observation = Some(observer);
        Ok(())
    }

    pub fn set_observation_scope(
        &mut self,
        scope: Option<crate::submission_observer::ObservationScope>,
    ) {
        if let Some(observer) = &mut self.observation {
            observer.set_scope(scope);
        }
    }

    /// Explicit same-invocation opaque-auxiliary scope for CB rotation only.
    /// The caller must independently declare it auxiliary; never pass a saved
    /// Known tensor/row witness. CURRENT scope is separate and never inherited.
    /// Default None stays unknown after rotation. This encodes no GPU work.
    pub fn set_observation_rotation_scope(
        &mut self,
        scope: Option<crate::submission_observer::ObservationScope>,
    ) -> Result<()> {
        self.observation
            .as_mut()
            .ok_or_else(|| {
                MlxError::InvalidArgument(
                    "rotation fallback requires an enabled observation".into(),
                )
            })?
            .set_rotation_scope(scope)
            .map_err(|error| MlxError::InvalidArgument(error.into()))
    }

    pub fn set_observation_replay_bindings(
        &mut self,
        bindings: &[(
            crate::submission_observer::ObservationScope,
            crate::submission_observer::ObservationScope,
        )],
    ) -> Result<()> {
        if self.observation_has_work {
            return Err(MlxError::InvalidArgument(
                "replay bindings precede encoding".into(),
            ));
        }
        self.observation
            .as_mut()
            .ok_or_else(|| MlxError::InvalidArgument("observer not enabled".into()))?
            .replay_map(bindings)
            .map_err(|e| MlxError::InvalidArgument(e.into()))
    }

    pub(crate) fn observation_enabled(&self) -> bool {
        self.observation.is_some()
    }
    pub(crate) fn observation_command_id(&self) -> Option<u64> {
        self.observation.as_ref().map(|o| o.id())
    }

    pub(crate) fn bind_observed_replay(
        &mut self,
        scope: Option<crate::submission_observer::ObservationScope>,
        permit: Option<crate::submission_observer::ReplayPermit>,
    ) {
        if let Some(observer) = &mut self.observation {
            observer.bind_replay(scope, permit);
        }
        self.observation_replay_bound = true;
    }

    fn push_captured(&mut self, node: CapturedNode) {
        self.observation_has_work = true;
        let scope = self.observation.as_ref().and_then(|o| o.scope);
        if let Some(nodes) = &mut self.capture {
            if let Some(tags) = &mut self.capture_scopes {
                tags.aligned(nodes.len());
                tags.push(scope);
            }
            nodes.push(node);
        }
    }

    pub(crate) fn start_encoded_dispatch_receipt(&mut self, max_dispatches: usize) -> Result<()> {
        if self.capture.is_some() {
            return Err(MlxError::InvalidArgument(
                "cannot observe executed dispatches while graph capture is active".into(),
            ));
        }
        if self.encoded_dispatch_receipt.is_some() {
            return Err(MlxError::InvalidArgument(
                "an encoded-dispatch receipt scope is already active".into(),
            ));
        }
        if max_dispatches == 0 || max_dispatches > 4096 {
            return Err(MlxError::InvalidArgument(format!(
                "encoded-dispatch receipt bound must be in 1..=4096, got {max_dispatches}"
            )));
        }
        self.encoded_dispatch_receipt = Some(EncodedDispatchReceiptState {
            dispatches: Vec::with_capacity(max_dispatches),
            max_dispatches,
            overflowed: false,
        });
        Ok(())
    }

    pub(crate) fn device_registry_id(&self) -> u64 {
        metal_device_registry_id(self.queue.device())
    }

    pub(crate) fn take_encoded_dispatch_receipt(&mut self) -> Result<Vec<EncodedKernelDispatch>> {
        let state = self.encoded_dispatch_receipt.take().ok_or_else(|| {
            MlxError::InvalidArgument("no encoded-dispatch receipt scope is active".into())
        })?;
        if state.overflowed {
            return Err(MlxError::InvalidArgument(format!(
                "encoded-dispatch receipt exceeded its {}-dispatch bound",
                state.max_dispatches
            )));
        }
        Ok(state.dispatches)
    }

    #[inline]
    fn record_encoded_dispatch(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        dispatch_kind: DispatchKind,
        grid: MTLSize,
        threads_per_threadgroup: MTLSize,
        threadgroup_memory: &[(u64, u64)],
    ) {
        self.observation_has_work = true;
        if let Some(observer) = &mut self.observation {
            observer.dispatch(crate::submission_observer::DispatchGeometry {
                pipeline_identity: pipeline as *const ComputePipelineStateRef as u64,
                dispatch_kind,
                grid: [grid.width, grid.height, grid.depth],
                threads_per_threadgroup: [
                    threads_per_threadgroup.width,
                    threads_per_threadgroup.height,
                    threads_per_threadgroup.depth,
                ],
            });
        }
        if let Some(state) = self.encoded_dispatch_receipt.as_mut() {
            if state.dispatches.len() >= state.max_dispatches {
                state.overflowed = true;
                return;
            }
            state.dispatches.push(EncodedKernelDispatch {
                pipeline_label: pipeline.label().to_string(),
                dispatch_kind,
                grid: [grid.width, grid.height, grid.depth],
                threads_per_threadgroup: [
                    threads_per_threadgroup.width,
                    threads_per_threadgroup.height,
                    threads_per_threadgroup.depth,
                ],
                threadgroup_memory: threadgroup_memory.to_vec(),
            });
        }
    }

    /// Tag the NEXT captured dispatch with the given operation kind.
    ///
    /// The tag is consumed (reset to `Other`) after the next dispatch is
    /// captured.  Only meaningful in capture mode — has no effect on
    /// direct-dispatch encoding.
    ///
    /// Used by op dispatch functions to annotate captures for the fusion
    /// pass (Phase 4e.2).
    pub fn set_op_kind(&mut self, kind: CapturedOpKind) {
        self.pending_op_kind = kind;
    }

    /// Consume and return the pending op kind, resetting it to `Other`.
    fn take_pending_op_kind(&mut self) -> CapturedOpKind {
        let kind = self.pending_op_kind;
        self.pending_op_kind = CapturedOpKind::Other;
        kind
    }

    /// Stash buffer range annotations for the NEXT captured dispatch.
    ///
    /// Called by `GraphSession::barrier_between()` in capture mode to record
    /// which buffers the next dispatch reads from and writes to.  The ranges
    /// are consumed by the next `encode_*` call and attached to the captured
    /// `CapturedNode::Dispatch`.
    ///
    /// Only meaningful in capture mode — has no effect on direct-dispatch.
    pub fn set_pending_buffer_ranges(&mut self, reads: Vec<MemRange>, writes: Vec<MemRange>) {
        self.pending_reads = reads;
        self.pending_writes = writes;
    }

    /// Patch the last captured dispatch node's empty reads/writes with the
    /// given ranges. No-op if not capturing, or if the last node isn't a
    /// Dispatch, or if its ranges are already populated.
    ///
    /// Used by `GraphSession::track_dispatch` in recording mode to annotate
    /// dispatches that were called without a preceding `barrier_between`.
    pub fn annotate_last_dispatch_if_missing(
        &mut self,
        reads: Vec<MemRange>,
        writes: Vec<MemRange>,
    ) {
        if let Some(ref mut nodes) = self.capture {
            if let Some(CapturedNode::Dispatch {
                reads: r,
                writes: w,
                ..
            }) = nodes.last_mut()
            {
                if r.is_empty() && !reads.is_empty() {
                    *r = reads;
                }
                if w.is_empty() && !writes.is_empty() {
                    *w = writes;
                }
            }
        }
    }

    /// Consume and return the pending buffer range annotations.
    fn take_pending_buffer_ranges(&mut self) -> (Vec<MemRange>, Vec<MemRange>) {
        let reads = std::mem::take(&mut self.pending_reads);
        let writes = std::mem::take(&mut self.pending_writes);
        (reads, writes)
    }

    /// Record buffer bindings into `RecordedBinding` form.
    fn record_buffer_bindings(buffers: &[(u64, &MlxBuffer)]) -> Vec<(u64, RecordedBinding)> {
        buffers
            .iter()
            .map(|&(index, buf)| {
                (
                    index,
                    RecordedBinding::Buffer {
                        metal_buffer: buf.metal_buffer().clone(),
                        offset: buf.byte_offset(),
                    },
                )
            })
            .collect()
    }

    /// Record `KernelArg` bindings into `RecordedBinding` form.
    ///
    /// `KernelArg::Buffer(buf)` records `buf.byte_offset()` so capture →
    /// replay round-trips of `slice_view`-derived buffers preserve their
    /// offsets, matching `record_buffer_bindings`'s behavior at line 382.
    fn record_arg_bindings(bindings: &[(u64, KernelArg<'_>)]) -> Vec<(u64, RecordedBinding)> {
        bindings
            .iter()
            .map(|(index, arg)| {
                let recorded = match arg {
                    KernelArg::Buffer(buf) => RecordedBinding::Buffer {
                        metal_buffer: buf.metal_buffer().clone(),
                        offset: buf.byte_offset(),
                    },
                    KernelArg::BufferWithOffset(buf, offset) => RecordedBinding::Buffer {
                        metal_buffer: buf.metal_buffer().clone(),
                        offset: *offset,
                    },
                    KernelArg::Bytes(bytes) => RecordedBinding::Bytes(bytes.to_vec()),
                };
                (*index, recorded)
            })
            .collect()
    }

    /// Get or create the persistent compute encoder.
    ///
    /// On the first call, creates a new compute encoder from the command
    /// buffer.  On subsequent calls, returns the existing one.
    ///
    /// SAFETY: The returned reference borrows from `self.cmd_buf` which is
    /// alive for the lifetime of this `CommandEncoder`.  The raw pointer is
    /// valid until `end_active_encoder()` is called.
    #[inline]
    fn get_or_create_encoder(&mut self) -> &ComputeCommandEncoderRef {
        // All live dispatches (including indirect and replay) borrow the
        // encoder here. Treat any borrow as work, even a pipeline change.
        self.live_fenced = false;
        if self.active_encoder.is_null() {
            // Use MTLDispatchTypeConcurrent to allow independent dispatches
            // to overlap on the GPU.  Memory barriers are inserted between
            // dependent dispatches via `memory_barrier()`.
            //
            // ADR-015 probe: HF2Q_FORCE_SERIAL_DISPATCH=1 falls back
            // to MTLDispatchType::Serial — every dispatch waits for the
            // previous to complete, eliminating concurrent-dispatch race
            // windows. Used to falsify Hypothesis (g): missing memory_barrier
            // calls between dependent dispatches cause cold-run logit
            // non-determinism via thread-race on a shared buffer.
            let dispatch_type = if std::env::var("HF2Q_FORCE_SERIAL_DISPATCH")
                .map(|v| v == "1")
                .unwrap_or(false)
            {
                MTLDispatchType::Serial
            } else {
                MTLDispatchType::Concurrent
            };
            // ADR-040 §0.21c-track2 ROOT FIX (codex):
            // `compute_command_encoder_*` returns a borrowed reference to an
            // AUTORELEASED object (metal-rs commandbuffer.rs warning /
            // gfx-rs/metal-rs#128). Take the explicit +1 retain inside a
            // local pool, then drain the temporary autorelease immediately.
            // The +1 remains balanced by `release` in `end_active_encoder`.
            self.active_encoder = objc::rc::autoreleasepool(|| {
                let encoder = self
                    .cmd_buf
                    .compute_command_encoder_with_dispatch_type(dispatch_type);
                let _: () = unsafe { msg_send![encoder, retain] };
                encoder as *const ComputeCommandEncoderRef
            });
            if self.timeline_encode_begin_s == 0.0 && crate::command_timeline::enabled() {
                self.timeline_encode_begin_s = crate::command_timeline::now_seconds();
            }
        }
        // SAFETY: active_encoder is non-null and points to a valid encoder
        // owned by cmd_buf.
        unsafe { &*self.active_encoder }
    }

    /// End the active compute encoder if one exists.
    #[inline]
    fn end_active_encoder(&mut self) {
        if !self.active_encoder.is_null() {
            let enc = self.active_encoder;
            // SAFETY: the pointer was obtained from
            // cmd_buf.new_compute_command_encoder(), retained exactly once,
            // and has not been ended yet. Scope both endEncoding and the
            // balancing release so autorelease work owned by Metal labels is
            // drained on pool-less inference workers.
            objc::rc::autoreleasepool(|| unsafe {
                (&*enc).end_encoding();
                // Metal's trace row captures the encoder label at
                // endEncoding. Clear the copied NSString immediately after
                // that boundary so completed encoders do not retain one
                // CFString each for the lifetime of a pool-less worker.
                let nil_label: *const Object = std::ptr::null();
                let _: () = msg_send![enc, setLabel: nil_label];
                let _: () = msg_send![enc, release];
            });
            self.active_encoder = std::ptr::null();
            self.live_fenced = false;
        }
    }

    /// Commit and synchronously time the current profiling stage, then open
    /// a fresh command buffer for subsequent work. This is deliberately a
    /// diagnostic-only primitive: callers must gate it because the wait
    /// defeats normal command-buffer pipelining.
    pub fn profile_stage_boundary(&mut self, label: &str) -> Result<()> {
        self.commit_and_wait_labeled(label)?;
        self.reset_command_buffer();
        Ok(())
    }

    /// Insert a memory barrier with scope `MTLBarrierScopeBuffers`.
    ///
    /// When the encoder uses `MTLDispatchTypeConcurrent`, all dispatches can
    /// execute concurrently unless separated by a barrier.  Call this between
    /// dispatches where the later dispatch reads a buffer written by an
    /// earlier one.
    ///
    /// Emits `[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]`
    /// (reference-implementation pattern).
    #[allow(unexpected_cfgs)]
    pub fn memory_barrier(&mut self) {
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Barrier);
            return;
        }
        if self.active_encoder.is_null() {
            return;
        }
        BARRIER_COUNT.fetch_add(1, Ordering::Relaxed);
        // ADR-029: when HF2Q_AUTO_BARRIER=1, hand-placed
        // barriers must reset the MemRanges tracker so partial migration to
        // `dispatch_tracked_*` stays correct.  A hand-placed `memory_barrier()`
        // drains the GPU at this point; any tracked dispatch after it
        // should start with a fresh cumulative state instead of false-
        // conflicting against ranges recorded before this barrier.
        // No-op under default HF2Q_AUTO_BARRIER=0 (tracker is empty).
        if auto_barrier_enabled() {
            self.mem_ranges.reset();
        }
        // SAFETY: active_encoder is non-null and valid.
        let encoder = unsafe { &*self.active_encoder };
        if encode_trace_enabled() {
            eprintln!("[ENCODE-TRACE] BARRIER  enc={:p}", self.active_encoder);
        }
        if barrier_profile_enabled() {
            // mach_absolute_time path — only on when MLX_PROFILE_BARRIERS=1.
            let start = std::time::Instant::now();
            issue_metal_buffer_barrier(encoder);
            let elapsed_ns = start.elapsed().as_nanos() as u64;
            BARRIER_NS.fetch_add(elapsed_ns, Ordering::Relaxed);
        } else {
            issue_metal_buffer_barrier(encoder);
        }
        self.live_fenced = true;
    }

    /// Whether a barrier already follows everything encoded so far.
    pub(crate) fn is_fenced(&self) -> bool {
        self.live_fenced
    }

    /// A native op can finish with its own fence, outside GraphSession's
    /// conflict tracker. Preserve every explicit barrier and captured node.
    #[inline]
    pub(crate) fn fence_graph_conflict(&mut self) {
        if !self.live_fenced || self.capture.is_some() {
            self.memory_barrier();
        }
    }

    /// Copy an exact raw byte range between Metal buffers in this command
    /// buffer without mapping either range through the CPU.
    ///
    /// Offsets are relative to each [`MlxBuffer`] logical view, so nested
    /// [`MlxBuffer::slice_view`] offsets compose correctly. The copy is
    /// ordered after any preceding compute work and before subsequent compute
    /// work by ending the active compute encoder and encoding one Metal blit.
    ///
    /// Metal does not define this primitive as `memmove`: non-identical
    /// overlapping physical ranges of the same allocation are rejected.
    /// Copying a range onto itself is an explicit no-op. Graph capture is
    /// rejected because [`CapturedNode`] currently represents compute
    /// dispatches and barriers only; silently omitting a blit would corrupt a
    /// captured cache-growth sequence.
    pub fn blit_copy_bytes(
        &mut self,
        source: &MlxBuffer,
        source_offset: u64,
        destination: &MlxBuffer,
        destination_offset: u64,
        byte_len: u64,
    ) -> Result<()> {
        self.observation_has_work = true;
        const OP: &str = "CommandEncoder::blit_copy_bytes";

        let source_end = source_offset.checked_add(byte_len).ok_or_else(|| {
            MlxError::InvalidArgument(format!("{OP}: source range overflows u64"))
        })?;
        let destination_end = destination_offset.checked_add(byte_len).ok_or_else(|| {
            MlxError::InvalidArgument(format!("{OP}: destination range overflows u64"))
        })?;
        if source_end > source.data_byte_len() as u64 {
            return Err(MlxError::InvalidArgument(format!(
                "{OP}: source range [{source_offset}, {source_end}) exceeds logical length {}",
                source.data_byte_len()
            )));
        }
        if destination_end > destination.data_byte_len() as u64 {
            return Err(MlxError::InvalidArgument(format!(
                "{OP}: destination range [{destination_offset}, {destination_end}) exceeds logical length {}",
                destination.data_byte_len()
            )));
        }
        if !destination.is_cpu_writable() {
            return Err(MlxError::InvalidArgument(format!(
                "{OP}: destination must have writable backing"
            )));
        }

        let physical_source = source
            .byte_offset()
            .checked_add(source_offset)
            .ok_or_else(|| {
                MlxError::InvalidArgument(format!("{OP}: physical source offset overflows u64"))
            })?;
        let physical_destination = destination
            .byte_offset()
            .checked_add(destination_offset)
            .ok_or_else(|| {
                MlxError::InvalidArgument(format!(
                    "{OP}: physical destination offset overflows u64"
                ))
            })?;

        let same_allocation = source.metal_buffer().as_ptr() == destination.metal_buffer().as_ptr();
        if same_allocation && physical_source == physical_destination {
            return Ok(());
        }
        if byte_len == 0 {
            return Ok(());
        }
        let physical_source_end = physical_source.checked_add(byte_len).ok_or_else(|| {
            MlxError::InvalidArgument(format!("{OP}: physical source range overflows u64"))
        })?;
        let physical_destination_end =
            physical_destination.checked_add(byte_len).ok_or_else(|| {
                MlxError::InvalidArgument(format!("{OP}: physical destination range overflows u64"))
            })?;
        if same_allocation
            && physical_source < physical_destination_end
            && physical_destination < physical_source_end
        {
            return Err(MlxError::InvalidArgument(format!(
                "{OP}: overlapping same-buffer ranges are unsupported; use a disjoint destination bank"
            )));
        }
        if self.capture.is_some() {
            return Err(MlxError::InvalidArgument(format!(
                "{OP}: raw byte blits are not supported during graph capture"
            )));
        }

        self.end_active_encoder();
        objc::rc::autoreleasepool(|| {
            let blit = self.cmd_buf.new_blit_command_encoder();
            blit.copy_from_buffer(
                source.metal_buffer(),
                physical_source,
                destination.metal_buffer(),
                physical_destination,
                byte_len,
            );
            blit.end_encoding();
        });

        if let Some(observer) = &self.observation {
            observer.noncompute();
        }

        // Ending the compute pass plus the ordered blit is a full scheduling
        // boundary. A later tracked dispatch starts a fresh dependency group.
        self.mem_ranges.reset();
        Ok(())
    }

    /// Set the compute pipeline state for subsequent dispatches.
    ///
    /// This begins a new compute pass if one is not already active.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipelineStateRef) {
        let encoder = self.get_or_create_encoder();
        encoder.set_compute_pipeline_state(pipeline);
    }

    /// Bind a buffer to a compute kernel argument slot.
    ///
    /// The `index` corresponds to the `[[buffer(N)]]` attribute in the MSL shader.
    pub fn set_buffer(&self, index: u64, buffer: &MlxBuffer) {
        let _ = (index, buffer);
    }

    /// Dispatch threads on the GPU.
    pub fn dispatch_threads(&self, grid_size: MTLSize, threadgroup_size: MTLSize) {
        let _ = (grid_size, threadgroup_size);
    }

    /// Encode a complete compute pass: set pipeline, bind buffers, dispatch.
    ///
    /// Reuses the persistent compute encoder — no per-dispatch encoder
    /// creation overhead.
    ///
    /// # Arguments
    ///
    /// * `pipeline`         — The compiled compute pipeline to execute.
    /// * `buffers`          — Slice of `(index, &MlxBuffer)` pairs for buffer bindings.
    /// * `grid_size`        — Total number of threads to launch.
    /// * `threadgroup_size` — Threads per threadgroup.
    pub fn encode(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        buffers: &[(u64, &MlxBuffer)],
        grid_size: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Dispatch {
                pipeline: pipeline.to_owned(),
                bindings: Self::record_buffer_bindings(buffers),
                threads_per_grid: grid_size,
                threads_per_threadgroup: threadgroup_size,
                threadgroup_memory: Vec::new(),
                dispatch_kind: DispatchKind::Threads,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: encoder_ptr aliases &self via active_encoder which we
        // know is non-null after get_or_create_encoder; this pattern is
        // used throughout the file (see memory_barrier).
        let encoder = unsafe { &*encoder_ptr };
        encoder.set_compute_pipeline_state(pipeline);
        for &(index, buf) in buffers {
            encoder.set_buffer(index, Some(buf.metal_buffer()), buf.byte_offset());
        }
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        encoder.dispatch_threads(grid_size, threadgroup_size);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::Threads,
            grid_size,
            threadgroup_size,
            &[],
        );
    }

    /// Encode a compute pass using threadgroups instead of raw thread counts.
    ///
    /// Reuses the persistent compute encoder — no per-dispatch encoder
    /// creation overhead.
    pub fn encode_threadgroups(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        buffers: &[(u64, &MlxBuffer)],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Dispatch {
                pipeline: pipeline.to_owned(),
                bindings: Self::record_buffer_bindings(buffers),
                threads_per_grid: threadgroups,
                threads_per_threadgroup: threadgroup_size,
                threadgroup_memory: Vec::new(),
                dispatch_kind: DispatchKind::ThreadGroups,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        if encode_trace_enabled() {
            eprintln!(
                "[ENCODE-TRACE] DISPATCH(tg) enc={:p} pipeline={:p} tgs=({},{},{})",
                encoder_ptr,
                pipeline as *const _,
                threadgroups.width,
                threadgroups.height,
                threadgroups.depth
            );
        }
        encoder.set_compute_pipeline_state(pipeline);
        for &(index, buf) in buffers {
            encoder.set_buffer(index, Some(buf.metal_buffer()), buf.byte_offset());
        }
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        encoder.dispatch_thread_groups(threadgroups, threadgroup_size);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::ThreadGroups,
            threadgroups,
            threadgroup_size,
            &[],
        );
    }

    /// Encode a compute pass using threadgroups with shared threadgroup memory.
    ///
    /// Like [`encode_threadgroups`](Self::encode_threadgroups), but additionally
    /// allocates threadgroup memory at the specified indices.  This is required
    /// for kernels that use `threadgroup` memory (e.g. reductions in rms_norm
    /// and softmax).
    ///
    /// # Arguments
    ///
    /// * `pipeline`         — The compiled compute pipeline to execute.
    /// * `buffers`          — Slice of `(index, &MlxBuffer)` pairs for buffer bindings.
    /// * `threadgroup_mem`  — Slice of `(index, byte_length)` pairs for threadgroup memory.
    /// * `threadgroups`     — Number of threadgroups to dispatch.
    /// * `threadgroup_size` — Threads per threadgroup.
    pub fn encode_threadgroups_with_shared(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        buffers: &[(u64, &MlxBuffer)],
        threadgroup_mem: &[(u64, u64)],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Dispatch {
                pipeline: pipeline.to_owned(),
                bindings: Self::record_buffer_bindings(buffers),
                threads_per_grid: threadgroups,
                threads_per_threadgroup: threadgroup_size,
                threadgroup_memory: threadgroup_mem.to_vec(),
                dispatch_kind: DispatchKind::ThreadGroups,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        if encode_trace_enabled() {
            eprintln!(
                "[ENCODE-TRACE] DISPATCH(tg+sh) enc={:p} pipeline={:p} tgs=({},{},{})",
                encoder_ptr,
                pipeline as *const _,
                threadgroups.width,
                threadgroups.height,
                threadgroups.depth
            );
        }
        encoder.set_compute_pipeline_state(pipeline);
        for &(index, buf) in buffers {
            encoder.set_buffer(index, Some(buf.metal_buffer()), buf.byte_offset());
        }
        for &(index, byte_length) in threadgroup_mem {
            encoder.set_threadgroup_memory_length(index, byte_length);
        }
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        encoder.dispatch_thread_groups(threadgroups, threadgroup_size);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::ThreadGroups,
            threadgroups,
            threadgroup_size,
            threadgroup_mem,
        );
    }

    /// Encode a dispatch with mixed buffer/bytes bindings (dispatch_threads).
    ///
    /// Reuses the persistent compute encoder.
    pub fn encode_with_args(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        grid_size: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Dispatch {
                pipeline: pipeline.to_owned(),
                bindings: Self::record_arg_bindings(bindings),
                threads_per_grid: grid_size,
                threads_per_threadgroup: threadgroup_size,
                threadgroup_memory: Vec::new(),
                dispatch_kind: DispatchKind::Threads,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        encoder.set_compute_pipeline_state(pipeline);
        apply_bindings(encoder, bindings);
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        encoder.dispatch_threads(grid_size, threadgroup_size);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::Threads,
            grid_size,
            threadgroup_size,
            &[],
        );
    }

    /// Encode a dispatch with mixed buffer/bytes bindings (dispatch_thread_groups).
    ///
    /// Reuses the persistent compute encoder.
    pub fn encode_threadgroups_with_args(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Dispatch {
                pipeline: pipeline.to_owned(),
                bindings: Self::record_arg_bindings(bindings),
                threads_per_grid: threadgroups,
                threads_per_threadgroup: threadgroup_size,
                threadgroup_memory: Vec::new(),
                dispatch_kind: DispatchKind::ThreadGroups,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        if encode_trace_enabled() {
            eprintln!(
                "[ENCODE-TRACE] DISPATCH enc={:p} pipeline={:p} tgs=({},{},{})",
                encoder_ptr,
                pipeline as *const _,
                threadgroups.width,
                threadgroups.height,
                threadgroups.depth
            );
        }
        encoder.set_compute_pipeline_state(pipeline);
        apply_bindings(encoder, bindings);
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        encoder.dispatch_thread_groups(threadgroups, threadgroup_size);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::ThreadGroups,
            threadgroups,
            threadgroup_size,
            &[],
        );
    }

    /// Encode a dispatch with mixed buffer/bytes bindings and shared memory.
    ///
    /// Reuses the persistent compute encoder.
    pub fn encode_threadgroups_with_args_and_shared(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        threadgroup_mem: &[(u64, u64)],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();
        if self.capture.is_some() {
            self.push_captured(CapturedNode::Dispatch {
                pipeline: pipeline.to_owned(),
                bindings: Self::record_arg_bindings(bindings),
                threads_per_grid: threadgroups,
                threads_per_threadgroup: threadgroup_size,
                threadgroup_memory: threadgroup_mem.to_vec(),
                dispatch_kind: DispatchKind::ThreadGroups,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        if encode_trace_enabled() {
            eprintln!(
                "[ENCODE-TRACE] DISPATCH(args+sh) enc={:p} pipeline={:p} tgs=({},{},{})",
                encoder_ptr,
                pipeline as *const _,
                threadgroups.width,
                threadgroups.height,
                threadgroups.depth
            );
        }
        encoder.set_compute_pipeline_state(pipeline);
        apply_bindings(encoder, bindings);
        for &(index, byte_length) in threadgroup_mem {
            encoder.set_threadgroup_memory_length(index, byte_length);
        }
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        encoder.dispatch_thread_groups(threadgroups, threadgroup_size);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::ThreadGroups,
            threadgroups,
            threadgroup_size,
            threadgroup_mem,
        );
    }

    /// Encode a threadgroup dispatch whose grid the GPU reads at run time
    /// from `indirect` (three `u32` threadgroup counts at `indirect_offset`
    /// bytes into the buffer's view, written by an earlier dispatch that a
    /// barrier orders before this one).
    ///
    /// `maximum_threadgroups` bounds the grid the buffer may hold. The kernel
    /// MUST return at once for threadgroups outside the live grid: graph
    /// capture records a direct dispatch of `maximum_threadgroups`, which is
    /// also what dispatch observers and receipts report.
    #[allow(unexpected_cfgs)]
    pub fn encode_threadgroups_indirect_with_args(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        indirect: &MlxBuffer,
        indirect_offset: u64,
        maximum_threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        if self.capture.is_some() {
            self.encode_threadgroups_with_args(
                pipeline,
                bindings,
                maximum_threadgroups,
                threadgroup_size,
            );
            return;
        }
        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(pipeline);
        let op_kind = self.take_pending_op_kind();
        let _ = self.take_pending_buffer_ranges();
        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        encoder.set_compute_pipeline_state(pipeline);
        apply_bindings(encoder, bindings);
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        assert_tg_size_multiple_of_32_if_hinted(threadgroup_size, pipeline);
        // SAFETY: `indirect` outlives the command buffer (the caller keeps
        // its bound buffers alive until completion, as for every binding) and
        // the selector is MTLComputeCommandEncoder's indirect dispatch.
        unsafe {
            let _: () = msg_send![
                encoder,
                dispatchThreadgroupsWithIndirectBuffer: &**indirect.metal_buffer()
                indirectBufferOffset: indirect.byte_offset() + indirect_offset
                threadsPerThreadgroup: threadgroup_size
            ];
        }
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            DispatchKind::ThreadGroups,
            maximum_threadgroups,
            threadgroup_size,
            &[],
        );
    }

    // -----------------------------------------------------------------
    // ADR-015 —dataflow-driven auto-barrier dispatch family.
    //
    // These mirrors of `encode_threadgroups*_with_args*` take explicit
    // `reads: &[&MlxBuffer]` and `writes: &[&MlxBuffer]` slices.  When
    // the process started with `HF2Q_AUTO_BARRIER=1`, the encoder's
    // [`MemRanges`] tracker checks the new ranges against the
    // cumulative state since the last barrier; on conflict it emits
    // `memory_barrier()` and resets the state before recording the
    // new ranges.  When the env gate is unset, the check is skipped
    // entirely and the dispatch is applied identically to the
    // matching `encode_*` method — sourdough-safe by construction.
    //
    // Capture mode: the `reads`/`writes` ranges are recorded onto the
    // captured node via the existing `pending_reads`/`pending_writes`
    // mechanism, so a `dispatch_tracked` call inside capture mode is
    // equivalent to `set_pending_buffer_ranges + encode_*`.
    //
    // This API surface is opt-in; every call to `dispatch_tracked`
    // from a production code path lives behind an explicit caller
    // decision.
    // -----------------------------------------------------------------

    /// Auto-barrier-aware dispatch with [`KernelArg`] bindings (uses
    /// `dispatch_thread_groups`).
    ///
    /// Behaves identically to
    /// [`encode_threadgroups_with_args`](Self::encode_threadgroups_with_args)
    /// when `HF2Q_AUTO_BARRIER` is unset.  When set, consults the
    /// per-encoder [`MemRanges`] tracker:
    ///
    /// * Conflict (RAW/WAR/WAW on a same-buffer range) → emit
    ///   `memory_barrier()`, increment [`AUTO_BARRIER_COUNT`], reset
    ///   the tracker, then dispatch and seed the new concurrent group
    ///   with this dispatch's ranges.
    /// * No conflict → increment [`AUTO_BARRIER_CONCURRENT`], record
    ///   the ranges into the cumulative state, dispatch.
    pub fn dispatch_tracked_threadgroups_with_args(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        reads: &[&MlxBuffer],
        writes: &[&MlxBuffer],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        // Capture mode: stash ranges + delegate to the standard encode.
        // The ranges flow through `pending_reads`/`pending_writes` and
        // attach to the captured `Dispatch` node — identical to what
        // `GraphSession::barrier_between` already does in capture mode.
        if self.is_capturing() {
            let read_ranges = ranges_from_buffers(reads);
            let write_ranges = ranges_from_buffers(writes);
            self.set_pending_buffer_ranges(read_ranges, write_ranges);
            self.encode_threadgroups_with_args(pipeline, bindings, threadgroups, threadgroup_size);
            return;
        }

        if auto_barrier_enabled() {
            self.maybe_auto_barrier(reads, writes);
        }

        self.encode_threadgroups_with_args(pipeline, bindings, threadgroups, threadgroup_size);
    }

    /// Auto-barrier-aware dispatch with [`KernelArg`] bindings + shared
    /// threadgroup memory.
    ///
    /// See [`dispatch_tracked_threadgroups_with_args`](Self::dispatch_tracked_threadgroups_with_args)
    /// for the behavioral contract; this variant additionally takes a
    /// `threadgroup_mem` slice that is forwarded to
    /// [`encode_threadgroups_with_args_and_shared`](Self::encode_threadgroups_with_args_and_shared).
    ///
    /// The 8-argument signature mirrors the existing
    /// `encode_threadgroups_with_args_and_shared` plus the two
    /// dataflow slices; `clippy::too_many_arguments` is allowed
    /// because each parameter is load-bearing for either the dispatch
    /// (pipeline/bindings/threadgroups/threadgroup_size/shared_mem)
    /// or the auto-barrier (reads/writes).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_tracked_threadgroups_with_args_and_shared(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        threadgroup_mem: &[(u64, u64)],
        reads: &[&MlxBuffer],
        writes: &[&MlxBuffer],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        if self.is_capturing() {
            let read_ranges = ranges_from_buffers(reads);
            let write_ranges = ranges_from_buffers(writes);
            self.set_pending_buffer_ranges(read_ranges, write_ranges);
            self.encode_threadgroups_with_args_and_shared(
                pipeline,
                bindings,
                threadgroup_mem,
                threadgroups,
                threadgroup_size,
            );
            return;
        }

        if auto_barrier_enabled() {
            self.maybe_auto_barrier(reads, writes);
        }

        self.encode_threadgroups_with_args_and_shared(
            pipeline,
            bindings,
            threadgroup_mem,
            threadgroups,
            threadgroup_size,
        );
    }

    /// Auto-barrier-aware dispatch using `(slot, &MlxBuffer)` bindings
    /// (uses `dispatch_thread_groups`).
    ///
    /// Convenience wrapper for callers that don't need
    /// [`KernelArg::Bytes`] inline-byte arguments.  See
    /// [`dispatch_tracked_threadgroups_with_args`](Self::dispatch_tracked_threadgroups_with_args)
    /// for behavioral contract.
    pub fn dispatch_tracked_threadgroups(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        buffers: &[(u64, &MlxBuffer)],
        reads: &[&MlxBuffer],
        writes: &[&MlxBuffer],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        if self.is_capturing() {
            let read_ranges = ranges_from_buffers(reads);
            let write_ranges = ranges_from_buffers(writes);
            self.set_pending_buffer_ranges(read_ranges, write_ranges);
            self.encode_threadgroups(pipeline, buffers, threadgroups, threadgroup_size);
            return;
        }

        if auto_barrier_enabled() {
            self.maybe_auto_barrier(reads, writes);
        }

        self.encode_threadgroups(pipeline, buffers, threadgroups, threadgroup_size);
    }

    /// Auto-barrier-aware dispatch using `(slot, &MlxBuffer)` bindings
    /// **plus shared threadgroup memory** (uses `dispatch_thread_groups`).
    ///
    /// Mirrors [`encode_threadgroups_with_shared`](Self::encode_threadgroups_with_shared)
    /// — convenience variant for kernels that allocate threadgroup
    /// memory (reductions in `rms_norm`, `softmax`, etc.) but don't
    /// need [`KernelArg::Bytes`] inline-byte arguments.  See
    /// [`dispatch_tracked_threadgroups_with_args`](Self::dispatch_tracked_threadgroups_with_args)
    /// for the behavioral contract; the only addition here is the
    /// `threadgroup_mem` slice forwarded to the underlying encode.
    ///
    /// Used by the 5 `rms_norm.rs` callsites
    /// (`/opt/mlx-native/src/ops/rms_norm.rs:124,236,443, 516,589`)
    /// that use `encode_threadgroups_with_shared` and need dataflow
    /// tracking for auto-barrier migration.
    ///
    /// 7-argument signature; `clippy::too_many_arguments` is allowed
    /// because each parameter is load-bearing for either the dispatch
    /// (pipeline/buffers/threadgroups/threadgroup_size/shared_mem) or
    /// the auto-barrier (reads/writes).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_tracked_threadgroups_with_shared(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        buffers: &[(u64, &MlxBuffer)],
        threadgroup_mem: &[(u64, u64)],
        reads: &[&MlxBuffer],
        writes: &[&MlxBuffer],
        threadgroups: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        if self.is_capturing() {
            let read_ranges = ranges_from_buffers(reads);
            let write_ranges = ranges_from_buffers(writes);
            self.set_pending_buffer_ranges(read_ranges, write_ranges);
            self.encode_threadgroups_with_shared(
                pipeline,
                buffers,
                threadgroup_mem,
                threadgroups,
                threadgroup_size,
            );
            return;
        }

        if auto_barrier_enabled() {
            self.maybe_auto_barrier(reads, writes);
        }

        self.encode_threadgroups_with_shared(
            pipeline,
            buffers,
            threadgroup_mem,
            threadgroups,
            threadgroup_size,
        );
    }

    /// Auto-barrier-aware `dispatch_threads` variant with
    /// [`KernelArg`] bindings.
    ///
    /// Mirrors [`encode_with_args`](Self::encode_with_args) — the
    /// `dispatch_threads` (per-thread grid) flavor, as opposed to the
    /// `dispatch_thread_groups` flavor of
    /// [`dispatch_tracked_threadgroups_with_args`](Self::dispatch_tracked_threadgroups_with_args).
    /// See that method for the behavioral contract.
    ///
    /// Callers using per-thread grids — `rope.rs:108` (IMROPE),
    /// `sigmoid_mul.rs:76` (sigmoid-mul), and `encode_helpers.rs:41`
    /// (kv_cache_copy) — need a `dispatch_threads` flavor of the
    /// tracked dispatch because their grid sizes are expressed in
    /// threads, not threadgroups.
    ///
    /// Note: the simpler `(slot, &MlxBuffer)` form (from
    /// [`encode`](Self::encode)) is a special case of this method —
    /// callers can wrap each binding as `KernelArg::Buffer(buf)` to
    /// reuse this single tracked variant rather than introducing a
    /// fifth one.
    pub fn dispatch_tracked_threads_with_args(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, KernelArg<'_>)],
        reads: &[&MlxBuffer],
        writes: &[&MlxBuffer],
        grid_size: MTLSize,
        threadgroup_size: MTLSize,
    ) {
        if self.is_capturing() {
            let read_ranges = ranges_from_buffers(reads);
            let write_ranges = ranges_from_buffers(writes);
            self.set_pending_buffer_ranges(read_ranges, write_ranges);
            self.encode_with_args(pipeline, bindings, grid_size, threadgroup_size);
            return;
        }

        if auto_barrier_enabled() {
            self.maybe_auto_barrier(reads, writes);
        }

        self.encode_with_args(pipeline, bindings, grid_size, threadgroup_size);
    }

    /// Dispatch a pre-baked record.
    ///
    /// ADR-029 — fast path for decode hot kernels
    /// whose pipeline + threadgroup geometry + params bytes are
    /// load-time-immutable.  `runtime_buffers` must be in the same
    /// order as `rec.buffer_slots`.
    ///
    /// Equivalent Metal command stream to:
    /// ```ignore
    /// encoder.encode_threadgroups_with_args_and_shared(
    ///     &rec.pipeline,
    ///     bindings,  // = runtime_buffers zipped with buffer_slots + (params_slot, Bytes(&rec.params_bytes))
    ///     &rec.threadgroup_mem,
    ///     rec.threadgroups,
    ///     rec.threads_per_tg,
    /// );
    /// ```
    /// — but skips the kernel-name lookup, ggml_type match arms,
    /// MTLSize::new, and param-struct field stores that the unbaked
    /// path performs on every call.
    ///
    /// Capture mode and auto-barrier are supported identically to
    /// `encode_threadgroups_with_args_and_shared`.  The caller is
    /// expected to have called `set_pending_buffer_ranges` (capture)
    /// or rely on auto-barrier for dataflow correctness before this
    /// call, matching the contract of the unbaked dispatch_tracked_*
    /// family.
    pub fn dispatch_record(&mut self, rec: &DispatchRecord, runtime_buffers: &[&MlxBuffer]) {
        debug_assert_eq!(
            rec.buffer_slots.len(),
            runtime_buffers.len(),
            "dispatch_record: runtime_buffers count must match buffer_slots ({}); got {}",
            rec.buffer_slots.len(),
            runtime_buffers.len(),
        );

        DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
        bucket_dispatch(&rec.pipeline);
        let op_kind_override = self.take_pending_op_kind();
        // If a caller set an op_kind override via set_op_kind(), honor it;
        // otherwise use the baked op_kind from the record.
        let op_kind = if matches!(op_kind_override, CapturedOpKind::Other) {
            rec.op_kind
        } else {
            op_kind_override
        };
        let (pending_reads, pending_writes) = self.take_pending_buffer_ranges();

        if self.capture.is_some() {
            // Reconstruct bindings for replay — runtime buffers first,
            // params bytes (if any) last.  Order matches what the
            // baked-path runtime encoding produces below.
            let cap = runtime_buffers.len() + if rec.params_bytes.is_empty() { 0 } else { 1 };
            let mut bindings: Vec<(u64, RecordedBinding)> = Vec::with_capacity(cap);
            for (slot, buf) in rec.buffer_slots.iter().zip(runtime_buffers.iter()) {
                bindings.push((
                    *slot,
                    RecordedBinding::Buffer {
                        metal_buffer: buf.metal_buffer().to_owned(),
                        offset: buf.byte_offset(),
                    },
                ));
            }
            if !rec.params_bytes.is_empty() {
                bindings.push((
                    rec.params_slot,
                    RecordedBinding::Bytes(rec.params_bytes.clone()),
                ));
            }
            self.push_captured(CapturedNode::Dispatch {
                pipeline: rec.pipeline.clone(),
                bindings,
                threads_per_grid: rec.threadgroups,
                threads_per_threadgroup: rec.threads_per_tg,
                threadgroup_memory: rec.threadgroup_mem.clone(),
                dispatch_kind: DispatchKind::ThreadGroups,
                op_kind,
                reads: pending_reads,
                writes: pending_writes,
            });
            return;
        }

        self.ensure_sample_buffer();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above — encoder reference outlives this scope
        // because `get_or_create_encoder` only mutates the `Option` wrapper.
        let encoder = unsafe { &*encoder_ptr };
        encoder.set_compute_pipeline_state(&rec.pipeline);
        for (slot, buf) in rec.buffer_slots.iter().zip(runtime_buffers.iter()) {
            encoder.set_buffer(*slot, Some(buf.metal_buffer()), buf.byte_offset());
        }
        if !rec.params_bytes.is_empty() {
            encoder.set_bytes(
                rec.params_slot,
                rec.params_bytes.len() as u64,
                rec.params_bytes.as_ptr() as *const _,
            );
        }
        for &(idx, len) in rec.threadgroup_mem.iter() {
            encoder.set_threadgroup_memory_length(idx, len);
        }
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        // Skip assert_tg_size_multiple_of_32_if_hinted: bake-time
        // construction already validated the geometry.
        encoder.dispatch_thread_groups(rec.threadgroups, rec.threads_per_tg);
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            &rec.pipeline,
            DispatchKind::ThreadGroups,
            rec.threadgroups,
            rec.threads_per_tg,
            &rec.threadgroup_mem,
        );
    }

    /// Run the dataflow check, emit a barrier on conflict, and record
    /// the dispatch's ranges into the cumulative state.
    ///
    /// Always called *before* the underlying `encode_*` method
    /// applies the dispatch.  Mirrors the peer
    /// pattern (`concurrency_check + concurrency_reset +
    /// concurrency_add` around each node).
    fn maybe_auto_barrier(&mut self, reads: &[&MlxBuffer], writes: &[&MlxBuffer]) {
        if self.mem_ranges.check_dispatch(reads, writes) {
            // Concurrent — no barrier needed; just record the new ranges.
            self.mem_ranges.add_dispatch(reads, writes);
            AUTO_BARRIER_CONCURRENT.fetch_add(1, Ordering::Relaxed);
        } else {
            // Conflict — emit barrier, reset state, seed new group.
            //
            // `memory_barrier()` itself increments `BARRIER_COUNT` and,
            // when `MLX_PROFILE_BARRIERS=1`, accumulates `BARRIER_NS`.
            // We additionally bump `AUTO_BARRIER_COUNT` so the
            // "auto-emitted vs hand-placed" subset is queryable.
            self.memory_barrier();
            self.mem_ranges.reset();
            self.mem_ranges.add_dispatch(reads, writes);
            AUTO_BARRIER_COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Force a barrier and reset the auto-barrier tracker.
    ///
    /// Use at boundaries where the caller knows a barrier is required
    /// regardless of dataflow — typically before reading data back to
    /// CPU, or at the end of an op group whose internal dependencies
    /// the tracker can't see (e.g. host-driven memcpy).
    ///
    /// Equivalent to `memory_barrier()` plus a `MemRanges::reset()`
    /// when `HF2Q_AUTO_BARRIER=1`; equivalent to plain
    /// `memory_barrier()` otherwise.
    pub fn force_barrier_and_reset_tracker(&mut self) {
        self.memory_barrier();
        if auto_barrier_enabled() {
            self.mem_ranges.reset();
        }
    }

    /// Diagnostic accessor — number of ranges currently recorded in
    /// this encoder's [`MemRanges`] tracker.  Always zero unless
    /// `HF2Q_AUTO_BARRIER=1` and at least one `dispatch_tracked` call
    /// has fired since the last conflict.
    #[inline]
    pub fn mem_ranges_len(&self) -> usize {
        self.mem_ranges.len()
    }

    /// Replay a single captured dispatch node into this encoder.
    ///
    /// This is the inverse of capture: it takes a previously recorded
    /// `CapturedNode::Dispatch` and encodes it into the live Metal encoder.
    /// Barrier nodes are handled by the caller (ComputeGraph::encode_sequential).
    ///
    /// Does NOT increment `DISPATCH_COUNT` — that was already counted at
    /// capture time.
    pub fn replay_dispatch(
        &mut self,
        pipeline: &ComputePipelineStateRef,
        bindings: &[(u64, RecordedBinding)],
        threadgroup_memory: &[(u64, u64)],
        threads_per_grid: MTLSize,
        threads_per_threadgroup: MTLSize,
        dispatch_kind: DispatchKind,
    ) {
        // It would run at once, before what the open recording holds.
        assert!(
            self.capture.is_none(),
            "a recording cannot be replayed while another is made"
        );
        if !std::mem::take(&mut self.observation_replay_bound) {
            if let Some(observer) = &mut self.observation {
                observer.bind_replay(None, None);
            }
        }

        // ADR-015: mirror the per-dispatch sampling
        // scaffold here so capture-mode-recorded graphs (graph.rs
        // encode_sequential / encode_with_barriers / encode_chunk_with
        // _barriers) still produce per-dispatch entries.  The replay
        // path bypasses encode*; without this hook the per-dispatch
        // table would be silently empty for any model that uses
        // `GraphExecutor::begin_recorded`.
        //
        // Captured `op_kind` is forwarded via `pending_op_kind`: the
        // graph replay layer at graph.rs:197/236/727 sets it from the
        // CapturedNode.op_kind before calling replay_dispatch.
        self.ensure_sample_buffer();
        let op_kind = self.take_pending_op_kind();
        let encoder_ptr = self.get_or_create_encoder() as *const ComputeCommandEncoderRef;
        // SAFETY: see encode() above.
        let encoder = unsafe { &*encoder_ptr };
        encoder.set_compute_pipeline_state(pipeline);
        for (index, binding) in bindings {
            match binding {
                RecordedBinding::Buffer {
                    metal_buffer,
                    offset,
                } => {
                    encoder.set_buffer(*index, Some(metal_buffer), *offset);
                }
                RecordedBinding::Bytes(bytes) => {
                    encoder.set_bytes(*index, bytes.len() as u64, bytes.as_ptr() as *const _);
                }
            }
        }
        for &(index, byte_length) in threadgroup_memory {
            encoder.set_threadgroup_memory_length(index, byte_length);
        }
        let pre_idx = self.sample_dispatch_pre(encoder, op_kind);
        match dispatch_kind {
            DispatchKind::Threads => {
                assert_tg_size_multiple_of_32_if_hinted(threads_per_threadgroup, pipeline);
                encoder.dispatch_threads(threads_per_grid, threads_per_threadgroup);
            }
            DispatchKind::ThreadGroups => {
                assert_tg_size_multiple_of_32_if_hinted(threads_per_threadgroup, pipeline);
                encoder.dispatch_thread_groups(threads_per_grid, threads_per_threadgroup);
            }
        }
        self.sample_dispatch_post(encoder, pre_idx);
        self.record_encoded_dispatch(
            pipeline,
            dispatch_kind,
            threads_per_grid,
            threads_per_threadgroup,
            threadgroup_memory,
        );
    }

    /// Flush any pending residency-set add/remove staging.
    ///
    /// Hooked at every commit boundary so per-allocation
    /// [`ResidencySet::add_allocation`](ResidencySet::add_allocation) and
    /// [`ResidencySet::remove_allocation`](ResidencySet::remove_allocation)
    /// calls (as fired by `MlxDevice::alloc_buffer` and
    /// `MlxBufferStorage::Drop`) collapse into at most ONE `[set commit]`
    /// per CB submission (batch addAllocation in loop,
    /// commit ONCE).
    #[inline]
    fn flush_residency_pending(&self) {
        if let Some(set) = self.residency_set.as_ref() {
            set.keep_alive();
            if crate::command_timeline::enabled() {
                // A residency-set commit runs on the committing thread
                // before the command is handed to Metal; show it.
                let begin = crate::command_timeline::now_seconds();
                if set.flush_pending() {
                    crate::command_timeline::mark_at("residency_commit_begin", begin);
                    crate::command_timeline::mark("residency_commit_end");
                }
            } else {
                set.flush_pending();
            }
        }
    }

    // ----------------------------------------------------------------
    // ADR-015 —per-dispatch sample buffer lifecycle
    // ----------------------------------------------------------------

    /// Allocate the per-CB `MTLCounterSampleBuffer` if it has not been
    /// allocated yet for this CB.
    ///
    /// No-op when `MLX_PROFILE_DISPATCH` is unset, when the buffer is
    /// already present, or when the device does not expose a counter
    /// set named `"timestamp"` (Risk R1 — graceful degrade with a
    /// one-shot stderr warning).
    ///
    /// The sample buffer is sized to [`MAX_SAMPLES_PER_CB`] (32_768).
    /// This is the start-+-end pair budget — i.e. ≤ 16,384 dispatches
    /// per CB.  Above that ceiling, additional dispatches will skip
    /// sampling (see [`Self::sample_dispatch_pre`]).
    #[inline]
    fn ensure_sample_buffer(&mut self) {
        if !crate::kernel_profile::is_dispatch_enabled() {
            return;
        }
        if self.sample_buffer.is_some() {
            return;
        }
        // Discover the timestamp counter set.  metal-rs 0.33 does not
        // export the `MTLCommonCounterSetTimestamp` constant, so we
        // name-match `"timestamp"` case-insensitively.  Reach the
        // device via the cmd_buf's `device` selector (metal-rs 0.33
        // exposes `CommandQueue::device` but not `CommandBuffer::device`,
        // so we go through ObjC directly).
        let device: &metal::DeviceRef = unsafe {
            let cb = &**self.cmd_buf;
            msg_send![cb, device]
        };
        // ADR-015 —Apple Silicon hardware constraint (NEW Risk
        // discovered at impl time, supersedes design §A.7).  M-series
        // GPUs (verified: AGXG17XFamilyComputeContext = M5 Max series,
        // macOS 26) only support counter sampling AtStageBoundary —
        // i.e. between compute *passes*, not between dispatches inside
        // a persistent compute encoder.  Calling
        // `sampleCountersInBuffer:atSampleIndex:withBarrier:` on such
        // hardware aborts with `failed assertion ... not supported on
        // this device`.  The persistent-encoder design (mlx-native uses
        // ONE compute encoder per CB to amortize ~800 encoder
        // create/end cycles per forward pass — see `get_or_create_
        // encoder` docstring) is incompatible with stage-boundary-only
        // sampling, so on Apple Silicon we degrade per-dispatch
        // profiling to a no-op and log once.  Per-CB profiling is
        // unaffected (it uses MTLCommandBuffer.GPUStartTime/
        // GPUEndTime, which are always available).
        //
        // Future: if Apple ever ships AtDispatchBoundary support on
        // Apple Silicon, this branch becomes a true cap check.  For
        // now, the kit infrastructure is in place; only the sample-
        // point cooperates.
        if !device.supports_counter_sampling(MTLCounterSamplingPoint::AtDispatchBoundary) {
            if TIMESTAMP_SET_WARN_LOGGED
                .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                eprintln!(
                    "[mlx-native] MLX_PROFILE_DISPATCH=1 ignored: \
                     device {:?} does NOT support \
                     MTLCounterSamplingPointAtDispatchBoundary \
                     (Apple Silicon limitation; only AtStageBoundary \
                     is supported, which is incompatible with the \
                     persistent compute-encoder pattern). \
                     MLX_PROFILE_CB=1 still produces per-CB GPU times.",
                    device.name()
                );
            }
            return;
        }
        // `metal` 0.33's `DeviceRef::counter_sets()` unconditionally sends
        // `count` to the returned NSArray. Some otherwise counter-capable
        // Apple GPUs (hosted M1 reproduced this) return Objective-C nil here;
        // messaging `count` through that wrapper aborts before Rust can
        // degrade gracefully. Inspect the nullable API directly and retain no
        // borrowed wrapper beyond descriptor construction.
        let counter_sets: *mut Object = unsafe { msg_send![device, counterSets] };
        if counter_sets.is_null() {
            if TIMESTAMP_SET_WARN_LOGGED
                .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                eprintln!(
                    "[mlx-native] MLX_PROFILE_DISPATCH=1 ignored: \
                     device {:?} returned nil from MTLDevice.counterSets",
                    device.name()
                );
            }
            return;
        }
        let counter_set_count: metal::NSUInteger = unsafe { msg_send![counter_sets, count] };
        let mut timestamp_set: *mut Object = std::ptr::null_mut();
        for index in 0..counter_set_count {
            let candidate: *mut Object = unsafe { msg_send![counter_sets, objectAtIndex: index] };
            if candidate.is_null() {
                continue;
            }
            let name: *mut Object = unsafe { msg_send![candidate, name] };
            if name.is_null() {
                continue;
            }
            let utf8: *const std::os::raw::c_char = unsafe { msg_send![name, UTF8String] };
            if !utf8.is_null()
                && unsafe { CStr::from_ptr(utf8) }
                    .to_string_lossy()
                    .eq_ignore_ascii_case("timestamp")
            {
                timestamp_set = candidate;
                break;
            }
        }
        if timestamp_set.is_null() {
            // Risk R1: device does not expose a timestamp set.
            // Log once and degrade to no-op (sample_buffer stays None).
            if TIMESTAMP_SET_WARN_LOGGED
                .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                eprintln!(
                    "[mlx-native] MLX_PROFILE_DISPATCH=1 ignored: \
                     device {:?} exposes no MTLCommonCounterSetTimestamp",
                    device.name()
                );
            }
            return;
        }
        // Build descriptor.  StorageMode::Shared is required by
        // resolveCounterRange (MTLCounters.h:185-188).
        let descriptor = CounterSampleBufferDescriptor::new();
        // SAFETY: `timestamp_set` is a non-null `id<MTLCounterSet>` returned
        // by the live NSArray above. `setCounterSet:` retains it for the
        // descriptor, and this reference is used only for that call.
        let timestamp_set_ref: &metal::CounterSetRef =
            unsafe { &*(timestamp_set as *const metal::CounterSetRef) };
        descriptor.set_counter_set(timestamp_set_ref);
        descriptor.set_storage_mode(MTLStorageMode::Shared);
        // Do not attach an Objective-C label here. This descriptor is
        // allocated once per profiled command buffer, while the profiler's
        // durable identity already comes from Rust-owned dispatch metadata.
        // A Metal `copy` label would add another high-rate CFString owner on
        // pool-less inference workers without improving the exported table.
        descriptor.set_sample_count(MAX_SAMPLES_PER_CB);
        match device.new_counter_sample_buffer_with_descriptor(&descriptor) {
            Ok(buf) => {
                self.sample_buffer = Some(buf);
            }
            Err(e) => {
                if TIMESTAMP_SET_WARN_LOGGED
                    .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    eprintln!(
                        "[mlx-native] MLX_PROFILE_DISPATCH=1 ignored: \
                         newCounterSampleBufferWithDescriptor failed: {}",
                        e
                    );
                }
                self.sample_buffer = None;
            }
        }
    }

    /// Insert the start-of-dispatch counter sample (sample index `2*i`)
    /// and queue the per-dispatch metadata.  Returns the dispatch
    /// ordinal `i` so the caller can emit the matching post-sample.
    ///
    /// No-op when sampling is inactive — returns 0 in that case (the
    /// returned value is only consumed when the sample buffer is
    /// active, so this is safe).
    ///
    /// `with_barrier:true` is mandatory: the encoder uses
    /// `MTLDispatchTypeConcurrent` and without the barrier the start
    /// timestamp would race against any in-flight dispatch (PROFILING-
    /// KIT-DESIGN §A.5).
    #[inline]
    fn sample_dispatch_pre(
        &mut self,
        encoder: &ComputeCommandEncoderRef,
        op_kind: CapturedOpKind,
    ) -> Option<u32> {
        let sb = self.sample_buffer.as_ref()?;
        let i = self.dispatch_in_cb;
        let pre_idx = (i as u64).checked_mul(2)?;
        if pre_idx >= MAX_SAMPLES_PER_CB {
            // Ceiling exceeded — skip sampling for the remainder of
            // this CB.  Risk R4 (PROFILING-KIT-DESIGN §A.7): future
            // iter can chunk-resolve every N dispatches; for now we
            // accept truncation with a one-shot warning (re-uses the
            // R1 warn flag).
            return None;
        }
        encoder.sample_counters_in_buffer(sb, pre_idx, true);
        self.pending_dispatch_meta.push(PendingDispatchMeta {
            op_kind: op_kind.name(),
            dispatch_index: i,
        });
        Some(i)
    }

    /// Insert the end-of-dispatch counter sample (sample index `2*i+1`)
    /// matching the most recent [`Self::sample_dispatch_pre`].
    ///
    /// No-op when sampling is inactive or when `pre_idx` is `None`.
    #[inline]
    fn sample_dispatch_post(&mut self, encoder: &ComputeCommandEncoderRef, pre_idx: Option<u32>) {
        let i = match pre_idx {
            Some(v) => v,
            None => return,
        };
        let sb = match self.sample_buffer.as_ref() {
            Some(b) => b,
            None => return,
        };
        let post_idx = match (i as u64).checked_mul(2).and_then(|v| v.checked_add(1)) {
            Some(v) if v < MAX_SAMPLES_PER_CB => v,
            _ => return,
        };
        encoder.sample_counters_in_buffer(sb, post_idx, true);
        // Bump the per-CB ordinal only after both samples committed
        // successfully so a truncation skip leaves the meta queue
        // length matching the buffer's resolved range.
        self.dispatch_in_cb = i.saturating_add(1);
    }

    /// Resolve the per-CB sample buffer, push entries into
    /// [`crate::kernel_profile`], and reset per-CB state.
    ///
    /// Called from [`Self::commit_and_wait_labeled`] after the CB
    /// completes; the caller is responsible for ensuring the GPU has
    /// finished (otherwise `resolveCounterRange` returns garbage).
    ///
    /// On the first resolve after a [`crate::kernel_profile::reset`],
    /// also captures a `(cpu_ns, gpu_ticks)` pair via
    /// `device.sampleTimestamps` so subsequent ticks→ns conversion
    /// uses a fresh scale factor.
    fn resolve_dispatch_samples(&mut self, cb_label: &str) -> Result<()> {
        let sb = match self.sample_buffer.take() {
            Some(b) => b,
            None => {
                self.pending_dispatch_meta.clear();
                self.dispatch_in_cb = 0;
                return Ok(());
            }
        };
        let n = self.pending_dispatch_meta.len();
        if n == 0 {
            self.dispatch_in_cb = 0;
            return Ok(());
        }
        // Refresh the (cpu, gpu) scale pair on every resolve; the
        // device call is cheap and keeps us robust against driver-side
        // timebase changes between CBs.
        let mut cpu_t: u64 = 0;
        let mut gpu_t: u64 = 0;
        let device: &metal::DeviceRef = unsafe {
            let cb = &**self.cmd_buf;
            msg_send![cb, device]
        };
        device.sample_timestamps(&mut cpu_t, &mut gpu_t);
        crate::kernel_profile::record_clock_pair(cpu_t, gpu_t);
        let length = (n as u64).saturating_mul(2);
        let data = sb.resolve_counter_range(NSRange {
            location: 0,
            length,
        });
        // `resolve_counter_range` returns one NSUInteger per sample.
        // Pair them up: data[2i] = start, data[2i+1] = end.
        for (i, meta) in self.pending_dispatch_meta.drain(..).enumerate() {
            let start_idx = 2 * i;
            let end_idx = 2 * i + 1;
            if end_idx >= data.len() {
                break;
            }
            let start_raw = data[start_idx] as u64;
            let end_raw = data[end_idx] as u64;
            let start_ns = crate::kernel_profile::convert_gpu_ticks_to_ns(start_raw);
            let end_ns = crate::kernel_profile::convert_gpu_ticks_to_ns(end_raw);
            let gpu_ns = end_ns.saturating_sub(start_ns);
            crate::kernel_profile::record_dispatch(crate::kernel_profile::DispatchEntry {
                cb_label: cb_label.to_string(),
                op_kind: meta.op_kind,
                dispatch_index: meta.dispatch_index,
                gpu_ns,
                start_gpu_ns: start_ns,
                end_gpu_ns: end_ns,
            });
        }
        // Buffer dropped at end of scope releases the underlying
        // CounterSampleBuffer; per-CB lifetime correctly bounded.
        drop(sb);
        self.dispatch_in_cb = 0;
        Ok(())
    }

    fn commit_observed(&mut self) {
        self.observation_has_work = true;
        let begin = self
            .observation
            .as_ref()
            .and_then(|_| crate::submission_observer::clock_ns());
        let timeline_begin =
            crate::command_timeline::enabled().then(crate::command_timeline::now_seconds);
        // Metal can autorelease a residency snapshot while committing, even
        // for an empty command. The command/queue retain in-flight owners;
        // discharge only the caller thread's temporary ownership here.
        objc::rc::autoreleasepool(|| self.cmd_buf.commit());
        if let Some(commit_begin_s) = timeline_begin {
            crate::command_timeline::committed(
                &self.cmd_buf,
                &self.last_label,
                self.timeline_encode_begin_s,
                commit_begin_s,
                crate::command_timeline::now_seconds(),
                DISPATCH_COUNT.load(Ordering::Relaxed),
                BARRIER_COUNT.load(Ordering::Relaxed),
            );
        }
        if let Some(observer) = &self.observation {
            observer.submitted(begin, crate::submission_observer::clock_ns());
        } else {
            crate::submission_observer::unobserved_commit();
        }
    }

    fn wait_observed(&self) -> MTLCommandBufferStatus {
        wait_observed(&self.cmd_buf, &self.queue, self.observation.as_ref())
    }

    /// Commit the command buffer and block until the GPU finishes execution.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::CommandBufferError` if the GPU reports an error.
    pub fn commit_and_wait(&mut self) -> Result<()> {
        SYNC_COUNT.fetch_add(1, Ordering::Relaxed);

        // End the persistent compute encoder before committing.
        self.end_active_encoder();

        // ADR-015:flush deferred residency-set
        // add/remove staging so the residency hint covers any buffers
        // referenced by this CB. Single commit per CB boundary; no-op
        // when no residency set or no staged changes.
        self.flush_residency_pending();

        COMMIT_COUNT.fetch_add(1, Ordering::Relaxed);
        self.commit_observed();
        let completed_status = self.wait_observed();

        // ADR-040 §0.21 — accumulate GPU-busy time (gated; 2 ObjC reads/sync).
        if *GPU_BUSY_ON {
            let (gpu_start, gpu_end): (f64, f64) = unsafe {
                let cb = &**self.cmd_buf;
                let s: f64 = msg_send![cb, GPUStartTime];
                let e: f64 = msg_send![cb, GPUEndTime];
                (s, e)
            };
            let ns = ((gpu_end - gpu_start).max(0.0) * 1_000_000_000.0) as u64;
            GPU_BUSY_NS.fetch_add(ns, Ordering::Relaxed);
        }

        match completed_status {
            MTLCommandBufferStatus::Completed => Ok(()),
            MTLCommandBufferStatus::Error => Err(MlxError::CommandBufferError(
                command_buffer_error_message(&self.cmd_buf),
            )),
            status => Err(MlxError::CommandBufferError(format!(
                "Unexpected command buffer status after wait: {:?}",
                status
            ))),
        }
    }

    pub(crate) fn add_completed_handler(
        &self,
        handler: &block::Block<(&metal::CommandBufferRef,), ()>,
    ) {
        self.cmd_buf.add_completed_handler(handler);
    }

    /// Commit + wait, accumulating GPU wall-clock time under `label` into
    /// the [`crate::kernel_profile`] global table when `MLX_PROFILE_CB=1`
    /// is set.  When the env var is unset, this is identical to
    /// [`commit_and_wait`](Self::commit_and_wait) — zero overhead.
    ///
    /// Used by hf2q's decode hot path to attribute per-cb GPU time to
    /// labeled phases (per-layer attn, per-layer ffn, output_head, etc.)
    /// without manually wiring `commit_wait_with_gpu_time` everywhere.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::CommandBufferError` if the GPU reports an error.
    pub fn commit_and_wait_labeled(&mut self, label: &str) -> Result<()> {
        // ADR-015 —propagate `label` to MTLCommandBuffer.setLabel and
        // (if a compute encoder is active) MTLComputeCommandEncoder.setLabel
        // BEFORE end_encoding/commit so xctrace's
        // `metal-application-encoders-list` table populates `cmdbuffer-label`
        // and `encoder-label` columns with the semantic phase name (e.g.
        // `layer.attn_moe_ffn`, `output_head.fused_norm_lm_argmax`,
        // `layer.delta_net.ops1-9`).  Joined to per-CB GPU duration via
        // `metal-gpu-submission-to-command-buffer-id` (sub_id ↔ encoder_id) →
        // `metal-gpu-execution-points` (per-dispatch start/end), this enables
        // per-phase µs/token attribution comparing hf2q vs llama side-by-side
        // (label attribution path). Cost is one or two bounded ObjC label
        // setters per CB submission (CB plus an active compute encoder) and
        // keeps traces attributable without requiring profile-mode execution.
        self.apply_labels(label);
        // ADR-015:record GPU time AND resolve per-dispatch samples
        // when either env gate is set.  Per-dispatch sampling force-enables
        // the per-CB path so cross-validation per Risk R3 always has a
        // ground-truth comparator.
        let need_gpu_time =
            crate::kernel_profile::is_enabled() || crate::kernel_profile::is_dispatch_enabled();
        if need_gpu_time {
            let (start_s, end_s) = self.commit_wait_with_gpu_time()?;
            let ns = ((end_s - start_s).max(0.0) * 1_000_000_000.0) as u64;
            if crate::kernel_profile::is_enabled() {
                crate::kernel_profile::record(label, ns);
            }
            if crate::kernel_profile::is_dispatch_enabled() {
                self.resolve_dispatch_samples(label)?;
            }
            Ok(())
        } else {
            self.commit_and_wait()
        }
    }

    /// Async commit, but with profiling label.  When `MLX_PROFILE_CB=1`
    /// is set, redirects to a synchronous [`commit_and_wait_labeled`]
    /// call to capture per-cb GPU time (this defeats async pipelining
    /// while profiling, which is the whole point — profile-mode is slow
    /// but informative).  When unset, identical to [`commit`](Self::commit).
    pub fn commit_labeled(&mut self, label: &str) {
        // ADR-015 —see `commit_and_wait_labeled` for rationale.
        if crate::kernel_profile::is_enabled() {
            // Profile mode: force sync to capture GPU time.  apply_labels is
            // called inside commit_and_wait_labeled — do NOT call it twice
            // here (would double the ObjC msg_send under MLX_PROFILE_CB=1).
            // Errors are logged via stderr because the void return matches
            // commit().
            if let Err(e) = self.commit_and_wait_labeled(label) {
                eprintln!("[mlx-native] commit_labeled({}) failed: {}", label, e);
            }
        } else {
            // Async path: apply labels here so xctrace MST traces capture
            // per-CB phase attribution under default decode (no
            // `MLX_PROFILE_CB`).
            self.apply_labels(label);
            self.commit();
        }
    }

    /// Apply `label` to the underlying `MTLCommandBuffer` and, if a compute
    /// encoder is currently active, to the `MTLComputeCommandEncoder`.
    ///
    /// Called from [`commit_labeled`] and [`commit_and_wait_labeled`] BEFORE
    /// the encoder is ended / the CB is committed so xctrace's
    /// `metal-application-encoders-list` table picks up the label on the
    /// row emitted at the encoder's `endEncoding` / CB submission boundary.
    /// Single ObjC `msg_send` per call (two if an encoder is active); sub-µs
    /// on M5 Max. The setters execute whether or not xctrace is recording so
    /// an external capture can attach without changing the graph.
    ///
    /// Skipped (debug-only assert) if `label` is empty — empty labels would
    /// produce an indistinguishable trace row from the metal-rs default
    /// `Command Buffer 0` placeholder.
    #[inline]
    fn apply_labels(&mut self, label: &str) {
        debug_assert!(
            !label.is_empty(),
            "commit_*_labeled called with empty label"
        );
        if label.is_empty() {
            return;
        }
        self.cmd_buf.require_pooled_drop();
        // metal-rs creates an autoreleased NSString for every `set_label`
        // call. Both Metal properties are `copy`, so this pool drains the
        // setter inputs only. The copied CB label is bounded by
        // PooledCommandBuffer destruction; the copied compute-encoder label
        // is cleared immediately after endEncoding in end_active_encoder.
        objc::rc::autoreleasepool(|| {
            self.cmd_buf.set_label(label);
            if !self.active_encoder.is_null() {
                // SAFETY: active_encoder is non-null and points to a live
                // encoder owned by cmd_buf — same invariant as
                // get_or_create_encoder / memory_barrier.
                unsafe { &*self.active_encoder }.set_label(label);
            }
        });
        // ADR-015:capture the most recent label for per-dispatch
        // entries.  Cheap String allocation — only happens at CB commit
        // boundaries, not per dispatch.
        self.last_label.clear();
        self.last_label.push_str(label);
    }

    /// Commit + wait, returning `(gpu_start_s, gpu_end_s)` CFTimeInterval
    /// timestamps from `MTLCommandBuffer`'s `GPUStartTime`/`GPUEndTime`
    /// properties.  Both are mach-absolute CFTimeInterval seconds (double).
    ///
    /// Intended for `HF2Q_PROFILE_GPU_TS=1` per-bucket GPU wall-clock
    /// attribution.  Adds exactly two ObjC property reads per call on top
    /// of the regular `commit_and_wait` — measured well under 1 μs on
    /// M5 Max.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::CommandBufferError` if the GPU reports an error.
    pub fn commit_wait_with_gpu_time(&mut self) -> Result<(f64, f64)> {
        self.commit_and_wait()?;
        // SAFETY: cmd_buf is a valid MTLCommandBuffer that has been
        // committed and awaited.  GPUStartTime / GPUEndTime return
        // CFTimeInterval (double precision seconds).  See
        // https://developer.apple.com/documentation/metal/mtlcommandbuffer/1639925-gpustarttime
        let (gpu_start, gpu_end): (f64, f64) = unsafe {
            let cb = &**self.cmd_buf;
            let s: f64 = msg_send![cb, GPUStartTime];
            let e: f64 = msg_send![cb, GPUEndTime];
            (s, e)
        };
        Ok((gpu_start, gpu_end))
    }

    /// Commit the command buffer WITHOUT blocking.
    ///
    /// The GPU begins executing the encoded commands immediately.  Call
    /// [`wait_until_completed`](Self::wait_until_completed) later to block
    /// the CPU and check for errors.  This allows the CPU to continue doing
    /// other work (e.g. preparing the next batch) while the GPU runs.
    pub fn commit(&mut self) {
        self.end_active_encoder();
        // ADR-015:same flush hook as commit_and_wait —
        // this is the async-pipeline path that production decode uses.
        self.flush_residency_pending();
        COMMIT_COUNT.fetch_add(1, Ordering::Relaxed);
        self.commit_observed();
    }

    /// ADR-040 §25 — accumulate this (async-committed) command buffer's GPU-busy
    /// time into the global accumulator, for HF2Q_GPU_BUSY profiling of the
    /// CB-pipelined decode path (where chunks `commit()` async and only the last
    /// `commit_and_wait()`s — without this, the async chunks' GPU time is missed,
    /// undercounting GPU-busy). Call ONLY after the CB is known complete (e.g.
    /// after a later same-queue `commit_and_wait` returned). No-op when the
    /// HF2Q_GPU_BUSY gate is off.
    pub fn accumulate_gpu_busy(&self) {
        if *GPU_BUSY_ON {
            let ns = self.completed_gpu_interval_ns();
            GPU_BUSY_NS.fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// Nonblocking raw endpoints from THIS actual healthy completed CB. No
    /// wait, recommit, rotation, observer drain, raw escape or clock conversion.
    /// Read before rotation; Unknown is never a zero-time measurement.
    pub fn completed_gpu_timestamps(&self) -> crate::CompletedGpuTimestamps {
        crate::gpu_timestamps::read(&self.cmd_buf)
    }

    /// Return this completed command buffer's GPU interval in nanoseconds.
    ///
    /// Call only after a successful completion wait. Unlike
    /// [`Self::accumulate_gpu_busy`], this accessor is intentionally ungated
    /// so an independent profiler can request stage timing without enabling
    /// the process-wide accumulator.
    pub fn completed_gpu_interval_ns(&self) -> u64 {
        let (gpu_start, gpu_end): (f64, f64) = unsafe {
            let cb = &**self.cmd_buf;
            let s: f64 = msg_send![cb, GPUStartTime];
            let e: f64 = msg_send![cb, GPUEndTime];
            (s, e)
        };
        ((gpu_end - gpu_start).max(0.0) * 1_000_000_000.0) as u64
    }

    /// Block until a previously committed command buffer completes.
    ///
    /// Must be called after [`commit`](Self::commit).  Do not call after
    /// [`commit_and_wait`](Self::commit_and_wait) — that method already waits.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::CommandBufferError` if the GPU reports an error.
    pub fn wait_until_completed(&self) -> Result<()> {
        completed_status(self.wait_observed(), &self.cmd_buf)
    }

    /// Like [`wait_until_completed`](Self::wait_until_completed), but the
    /// thread stays awake for up to `limit`. The end is seen a little sooner,
    /// and the work after it starts on a CPU that has not slowed down. Only for
    /// a command that is about to end.
    pub fn watch_until_completed(&self, limit: std::time::Duration) -> Result<()> {
        let start = std::time::Instant::now();
        while !matches!(
            self.cmd_buf.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) && start.elapsed() < limit
        {
            std::hint::spin_loop();
        }
        self.wait_until_completed()
    }

    /// Borrow the underlying Metal command buffer.
    ///
    /// The caller can attach Objective-C properties (including labels), so
    /// conservatively scope this owner's eventual release.
    #[inline]
    pub fn metal_command_buffer(&self) -> &CommandBuffer {
        if let Some(observer) = &self.observation {
            observer.raw_escape();
        }
        self.cmd_buf.require_pooled_drop();
        &self.cmd_buf
    }

    /// Borrow the residency set bound to this encoder, if one exists.
    ///
    /// ADR-019:exposed `pub(crate)` so
    /// [`crate::EncoderSession`] can route caller-driven add/remove
    /// requests through the same `Arc<ResidencySetInner>` the encoder
    /// itself flushes at every `commit*` boundary. The single-set
    /// invariant from `device.rs::MlxDevice` is preserved — both the
    /// encoder's `flush_residency_pending` and the session's delegated
    /// add/remove operate on the SAME residency set. Returns `None` when
    /// residency sets are disabled (HF2Q_NO_RESIDENCY=1, macOS<15, or
    /// `CommandEncoder::new` from a residency-less queue).
    #[inline]
    pub(crate) fn residency_set(&self) -> Option<&ResidencySet> {
        self.residency_set.as_ref()
    }

    /// Reopen `cmd_buf` with a fresh `CommandBuffer` from the originating queue.
    ///
    /// ADR-019:enables multi-stage chaining. After a
    /// non-blocking `commit*` has handed the prior CB to Metal, this method
    /// rotates `cmd_buf` to a freshly-allocated CB on the same queue and
    /// resets every per-CB scratch field so the next dispatch is encoded
    /// onto the new CB.
    ///
    /// # Caller contract
    ///
    /// Only valid when `active_encoder.is_null()` (the persistent compute
    /// encoder must have been ended via `end_active_encoder()`, which both
    /// `commit_and_wait` and `commit` already do). Calling this method
    /// while a compute encoder is open would leak the encoder (the new
    /// `cmd_buf` does not own it) and trip Metal's "Command encoder
    /// released without endEncoding" assertion when the prior `cmd_buf`
    /// drops. Callers are [`crate::EncoderSession::reset_for_next_stage`]
    /// only — the session has already committed before invoking this.
    ///
    /// # F2 / F11 / F12 fence preservation
    ///
    /// - **F2 — residency-rescission**: this method does NOT re-flush
    ///   the residency set. The prior `commit*` already flushed; staged
    ///   add/remove since then will flush at the next `commit*` on the
    ///   new CB. The residency-set Arc clone is preserved.
    /// - **F11 — zero-init alloc_buffer**: untouched (no buffer allocs).
    /// - **F12 — `HF2Q_FORCE_SERIAL_DISPATCH`**: the new CB will lazily
    ///   open its compute encoder via `get_or_create_encoder`, which
    ///   re-reads the env var; the falsification probe still fires on
    ///   the new CB.
    ///
    /// # Counter semantics
    ///
    /// Bumps `CMD_BUF_COUNT` exactly once per call, matching the
    /// `new_with_residency` accounting. Does NOT bump `SYNC_COUNT` (no
    /// commit/wait happens here).
    pub(crate) fn reset_command_buffer(&mut self) {
        let (cmd_buf, observation) = self.rotate_command_buffer();
        // Retire the command that leaves against this encoder's queue, then
        // release its command buffer.
        if let Some(observation) = observation {
            crate::submission_observer::retire_command(observation, &self.queue, &cmd_buf);
        }
    }

    /// [`Self::reset_command_buffer`], handing the command buffer that
    /// leaves to the caller: the caller committed it without a wait and
    /// wants its completion and status later. The rotation is the same one;
    /// the difference is who releases the old command buffer, and when its
    /// observation retires (when the returned handle is dropped). Only this
    /// path takes a reference to the queue, for that later retirement.
    pub(crate) fn reset_command_buffer_keeping(&mut self) -> SubmittedCommand {
        let (cmd_buf, observation) = self.rotate_command_buffer();
        SubmittedCommand {
            cmd_buf,
            queue: self.queue.to_owned(),
            observation,
        }
    }

    /// Put a fresh command buffer in place and reset the per-command state.
    /// Returns the command buffer that leaves and its observation: the
    /// caller retires and releases them, or keeps them.
    fn rotate_command_buffer(
        &mut self,
    ) -> (
        PooledCommandBuffer,
        Option<crate::submission_observer::CommandObservation>,
    ) {
        self.end_active_encoder();
        debug_assert!(
            self.active_encoder.is_null(),
            "reset_command_buffer: active_encoder should be null after \
             end_active_encoder — caller should commit before reset"
        );
        let cmd_buf = objc::rc::autoreleasepool(|| {
            if unretained_refs_enabled() {
                self.queue
                    .new_command_buffer_with_unretained_references()
                    .to_owned()
            } else {
                self.queue.new_command_buffer().to_owned()
            }
        });
        CMD_BUF_COUNT.fetch_add(1, Ordering::Relaxed);
        let next_observation = self
            .observation
            .as_ref()
            .and_then(|old| match old.rotate() {
                Ok(next) => Some(next),
                Err(_) => {
                    old.invalid();
                    None
                }
            });
        let old_observation = self.observation.take();
        let old_cmd_buf = std::mem::replace(&mut self.cmd_buf, PooledCommandBuffer::new(cmd_buf));
        self.observation = next_observation;
        self.observation_has_work = false;
        self.observation_replay_bound = false;
        // Per-CB scratch state — every field that's documented as being
        // bounded by a CB lifetime resets here.
        self.active_encoder = std::ptr::null();
        self.live_fenced = false;
        self.dispatch_in_cb = 0;
        self.timeline_encode_begin_s = 0.0;
        self.last_label.clear();
        self.pending_dispatch_meta.clear();
        // `mem_ranges` is a per-CB barrier inference state; clearing on
        // CB rotation matches the `commit_and_wait` post-commit invariant
        // (any new CB starts with no pending hazards). The field's own
        // `clear` is invoked via `MemRanges::default` here to avoid
        // exposing internals.
        self.mem_ranges = MemRanges::new();
        // `sample_buffer` is dropped explicitly inside
        // `resolve_dispatch_samples` after a CB completes; we leave it
        // in whatever state the prior commit left it (typically `None`
        // after `commit_and_wait` finishes). A stale `Some` here would
        // be visible only under `MLX_PROFILE_DISPATCH=1` which fires its
        // own one-shot warning; not worth a special case.
        // `capture` (if Some) persists across CB rotation — capture mode
        // accumulates across stages within a session by design.
        // `pending_op_kind` / `pending_reads` / `pending_writes` only
        // hold tags for the NEXT dispatch and are consumed when that
        // dispatch fires — leaving them as-is is correct.
        (old_cmd_buf, old_observation)
    }

    /// Commit, wait for GPU completion, AND rotate to a fresh command
    /// buffer in one shot — for callers that need a CPU sync point
    /// mid-pipeline but want to continue dispatching ops onto the
    /// same logical encoder.
    ///
    /// Use case: hf2q's ADR-033 §Pi imatrix intercept fires
    /// `commit_and_wait` to sync the input buffer before reading it
    /// on the CPU (per `forward.rs` doc "Syncs the input buffer
    /// (commit_and_wait via the shared encoder)"), then immediately
    /// continues with the original matmul dispatch. Without rotating
    /// the CB, the next dispatch hits Metal's
    /// `MTLCommandBufferStatusCommitted` assertion at
    /// `setCurrentCommandEncoder:` line 323.
    ///
    /// Equivalent to `commit_and_wait()` + an internal-only
    /// `reset_command_buffer()`. Bumps `SYNC_COUNT` and
    /// `CMD_BUF_COUNT` exactly once each.
    ///
    /// # Errors
    ///
    /// Returns `MlxError::CommandBufferError` if the commit-side GPU
    /// reports an error. The CB-rotation half is infallible.
    pub fn commit_wait_and_rotate(&mut self) -> Result<()> {
        self.commit_and_wait()?;
        self.reset_command_buffer();
        Ok(())
    }

    /// Encode an `MTLSharedEvent` wait at `value` on the current CB.
    ///
    /// ADR-019:pairs with [`Self::encode_signal_event`]
    /// to express the inter-CB ordering D3 stage boundaries need. The new
    /// CB's GPU work blocks until the prior CB's signal lands on the same
    /// event at >= `value`.
    ///
    /// # Caller contract
    ///
    /// Must be called BEFORE any compute encoder is opened on the new
    /// CB — the wait is a CB-level op that must precede every dispatch
    /// in the new CB to actually order them. [`crate::EncoderSession::reset_for_next_stage`]
    /// fires this immediately after `reset_command_buffer`, before any
    /// dispatch lazy-opens the encoder.
    #[inline]
    pub(crate) fn encode_wait_for_event(&self, event: &metal::EventRef, value: u64) {
        debug_assert!(
            self.active_encoder.is_null(),
            "encode_wait_for_event called with an open compute encoder \
             — wait must precede the first dispatch on the new CB"
        );
        self.cmd_buf.encode_wait_for_event(event, value);
        if let Some(observer) = &self.observation {
            observer.noncompute();
        }
    }

    /// End the active compute encoder, encode a stage-fence signal, and
    /// commit the CB non-blocking — atomically from the caller's view.
    ///
    /// ADR-019:this is the helper
    /// [`crate::EncoderSession::fence_stage`] uses to thread the signal
    /// between the encoder-end and the CB-commit boundaries that
    /// `commit_labeled` would otherwise serialize. Sequence:
    ///
    /// 1. Apply `label` (when `Some`) to the command buffer and the still-open
    ///    compute encoder, matching the ordinary labeled commit paths.
    /// 2. End the persistent compute encoder so `encodeSignalEvent:` is
    ///    encoded at CB-level, not encoder-level. Metal validates that
    ///    `encodeSignalEvent:` outside any encoder pass is the only legal
    ///    placement. Ending also captures and then clears the encoder label;
    ///    the command buffer retains its own copy for submission tracing.
    /// 3. Encode `encodeSignalEvent:event:value:new_value` at CB-level.
    /// 4. Flush the residency-set pending staging (matches the
    ///    `commit_labeled` / `commit` flush at encoder.rs:2004).
    /// 5. Commit the CB non-blocking (matches `commit()` at
    ///    encoder.rs:2026).
    ///
    /// # Counter semantics
    ///
    /// Bumps `SYNC_COUNT` zero times (non-blocking). Bumps
    /// `CMD_BUF_COUNT` zero times (no new CB allocated here —
    /// [`Self::reset_command_buffer`] does that on the next stage).
    ///
    /// # Errors
    ///
    /// Infallible (matches `commit()` semantics — errors surface only
    /// at `wait_until_completed`).
    pub(crate) fn fence_signal_and_commit(
        &mut self,
        event: &metal::EventRef,
        new_value: u64,
        label: Option<&str>,
    ) {
        // Step 1: apply the label while the compute encoder is still active,
        // matching commit_labeled / commit_and_wait_labeled. Instruments
        // snapshots the encoder label at endEncoding; applying it afterward
        // would label only the command buffer and silently lose per-encoder
        // attribution for fenced stages.
        if let Some(l) = label {
            self.apply_labels(l);
        }
        // Step 2: end the active compute encoder. encode_signal_event's
        // debug_assert requires this be done before the CB-level signal.
        self.end_active_encoder();
        // Step 3: encode the signal at CB-level.
        self.cmd_buf.encode_signal_event(event, new_value);
        if let Some(observer) = &self.observation {
            observer.noncompute();
        }
        // Step 4 + 5: same as commit() — flush residency staging, then
        // hand the CB to Metal.
        self.flush_residency_pending();
        COMMIT_COUNT.fetch_add(1, Ordering::Relaxed);
        self.commit_observed();
    }
}

impl CommandEncoder {
    fn retire_observation(&mut self) {
        if let Some(observation) = self.observation.take() {
            crate::submission_observer::retire_command(observation, &self.queue, &self.cmd_buf);
        }
    }
}

impl Drop for CommandEncoder {
    fn drop(&mut self) {
        // End the persistent compute encoder before the command buffer
        // is dropped, otherwise Metal will assert:
        // "Command encoder released without endEncoding"
        self.end_active_encoder();
        self.retire_observation();
    }
}
