//! # mlx-native
//!
//! Pure-Rust Metal GPU compute library for MLX-compatible inference on Apple
//! Silicon.
//!
//! This crate provides a thin, safe wrapper around Apple's Metal framework
//! focused on compute shader dispatch for neural network inference.  It is
//! designed to be the GPU backend for the `hf2q` inference engine.
//!
//! ## Key Types
//!
//! | Type | Purpose |
//! |------|---------|
//! | [`MlxDevice`]       | Metal device + command queue (entry point) |
//! | [`CommandEncoder`]   | Batched compute command submission |
//! | [`MlxBuffer`]        | Typed Metal buffer with shape/dtype metadata |
//! | [`MlxBufferPool`]    | Arena allocator with power-of-two bucketing |
//! | [`KernelRegistry`]   | Lazy MSL compilation + pipeline cache |
//! | [`DType`]            | Element data type enum |
//! | [`MlxError`]         | Unified error type (never panics) |
//!
//! ## Quick Start
//!
//! ```ignore
//! use mlx_native::{MlxDevice, DType};
//!
//! let device = MlxDevice::new()?;
//! let buf = device.alloc_buffer(1024, DType::F32, vec![256])?;
//! let encoder = device.command_encoder()?;
//! ```
//!
//! ## Design Principles
//!
//! * **No panics** — all public APIs return `Result<T, MlxError>`.
//! * **Zero-copy** — `StorageModeShared` buffers on Apple Silicon unified memory.
//! * **Thread-safe** — `MlxDevice` and `MlxBuffer` are `Send + Sync`.
//! * **Lazy compilation** — MSL shaders compiled on first use, then cached.

// Enforce the no-panic policy at compile time.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used)]
// The `objc` crate's `msg_send!` macro internally checks `cfg(feature = "cargo-clippy")`
// which triggers unexpected_cfgs warnings. Suppress at crate level since we can't
// control the macro expansion site.
#![allow(unexpected_cfgs)]

// ---- internal modules ----
#[macro_use]
mod error;
mod atomic_update;
mod buffer;
mod buffer_pool;
mod legacy_growth;
mod bounded_pool;
pub mod affine_capability;
mod device;
mod dtypes;
mod encoder;
mod encoder_session;
pub mod encoder_worker;
mod env_flags;
pub mod ggml_capability;
pub mod ggml_dispatch_trace;
mod kernel_registry;
mod mem_ranges;
mod residency;
mod ggml_routing_policy;
pub mod gguf;
pub mod kernel_profile;
pub mod command_timeline;
pub mod submission_observer;
pub mod graph;
pub mod metal_capture;
pub mod ops;
pub mod quant;
pub mod turboquant;
pub mod tq_oracle;
pub mod weight;

// ---- public re-exports ----
pub use buffer::MlxBuffer;
pub use affine_capability::{
    packed_affine_capability, AffineExecutionRegime, AffineIoDType, AffineOperation,
    PackedAffineCapability, PackedAffineKernelRoute, PackedAffineRejectionCode,
    PackedAffineRequest,
    PACKED_AFFINE_CAPABILITY_SCHEMA_VERSION,
};
pub use ggml_capability::{
    ggml_batched_matrix_bytes, ggml_capability, ggml_expert_bytes, ExpertMmSchedule,
    ggml_matrix_bytes, ggml_packed_row_bytes, GgmlBatchedInputLayout,
    GgmlCapability, GgmlCapabilityRequest, GgmlExpertInputLayout,
    GgmlExpertShape, GgmlInvocation, GgmlKernelRoute, GgmlRejectionCode,
    GgmlRoutingPolicy, GgmlScratchRequirement, GgmlTensorMmPreference,
    GgmlWorkloadClass, GGML_CAPABILITY_SCHEMA_VERSION,
};
pub use ggml_dispatch_trace::{
    GgmlDeviceIdentity, GgmlKernelDispatchReceipt, GgmlResolvedDispatchTrace,
    GgmlResolvedKernelRoute, GGML_RESOLVED_DISPATCH_TRACE_SCHEMA_VERSION,
};
pub use ggml_routing_policy::ggml_routing_policy_from_environment;
pub use buffer_pool::{
    GrowthLimitedMlxBufferPool, MlxBufferPool, PoolMemorySnapshot, PoolMemoryUnavailable,
    PoolRootCapacity,
};
pub use legacy_growth::{
    GrowthBucket, GrowthCounts, GrowthPoolKey, GrowthQuota, LegacyGrowthLimits,
    LegacyGrowthSnapshot, LegacyPoolGrowthAuthority,
};
pub use bounded_pool::{
    BoundedMlxBufferPool, BoundedPoolConfig, BoundedPoolError, BoundedPoolSnapshot, PoolLease,
    PoolRequest, ProcessPoolAuthority, ProcessPoolLimits, ReturnFailure,
};
pub use device::MlxDevice;
pub use dtypes::DType;
pub use encoder::{
    auto_barrier_concurrent_count, auto_barrier_count, barrier_count, barrier_total_ns,
    cmd_buf_count, command_buffer_uses_unretained_references, commit_count, dispatch_count, gpu_busy_ns,
    pipeline_dispatch_buckets,
    reset_counters, reset_pipeline_dispatch_buckets, set_encode_trace, sync_count, CapturedNode,
    CapturedOpKind, CommandEncoder, DispatchKind, DispatchRecord, EncodedKernelDispatch, KernelArg,
    ObservedCapture, RecordedBinding, SubmittedCommand,
};
pub use encoder_session::EncoderSession;
pub use mem_ranges::{BufferRange, MemRangeRole, MemRanges};
pub use error::{MlxError, Result};
pub use graph::{
    barrier_ns, barrier_ns_reset, ComputeGraph, GraphExecutor, GraphSession, OpKind,
};
pub use kernel_registry::{
    KernelPipelineIdentity, KernelPipelineOrigin, KernelRegistry,
    KERNEL_PIPELINE_IDENTITY_SCHEMA_VERSION,
};
// Test-only counters and gate-reset helpers.  Marked #[doc(hidden)] so
// they don't appear in published rustdoc; consumers should not depend
// on them outside test code.  Not feature-gated because integration
// tests in tests/ are a separate crate and cannot rely on the lib's
// `test` cfg flag.
#[doc(hidden)]
pub use residency::{
    macos_15_or_newer_for_test, reset_residency_env_cache_for_test,
    reset_residency_test_counters, residency_allocation_count_for_test,
    residency_commit_call_count_for_test,
};

// Re-export GGUF parser.
pub use gguf::{GgufFile, GgufMappedTensorStoragePlan, MetadataValue, TensorInfo};

// Re-export ops.
pub use ops::deepseek41_activation_quant::{
    dispatch_deepseek41_activation_fake_quant_bf16, dispatch_deepseek41_activation_quant_bf16,
    DeepSeek41ActivationFormat, DeepSeek41ActivationQuantLayout,
};
pub use ops::dense_bf16_auto::{
    calibrate_dense_bf16_routes, dense_matmul_bf16_f32_auto,
    trace_dense_matmul_bf16_f32_auto, DenseBf16BaseShape, DenseBf16CalibrationBatchReceipt,
    DenseBf16CalibrationCase, DenseBf16CalibrationLimits, DenseBf16DecisionSource,
    DenseBf16DispatchDecision, DenseBf16DispatchTrace, DenseBf16Route, DenseBf16RoutePlan,
    DenseBf16Shape,
};
pub use ops::dense_matmul_id::{
    dense_matmul_id, dense_matmul_id_capability, DenseMatmulIdCapability,
    DenseMatmulIdDispatchReceipt, DenseMatmulIdInputLayout, DenseMatmulIdMultiplicity,
    DenseMatmulIdParams, DenseMatmulIdRoute, DenseMatmulIdScratch, DenseMatmulIdScratchRequirement,
    DENSE_MATMUL_ID_SCHEMA_VERSION,
};
pub use ops::dense_matmul_id_auto::{
    calibrate_dense_matmul_id_routes, dense_matmul_id_auto,
    dense_matmul_id_value_independence_theorem_sha256, resolve_dense_matmul_id_auto_route,
    trace_dense_matmul_id, trace_dense_matmul_id_auto, DenseMatmulIdAutoDispatchReceipt,
    DenseMatmulIdCalibrationBatchReceipt, DenseMatmulIdCalibrationCase,
    DenseMatmulIdCalibrationDecision, DenseMatmulIdCalibrationLimits, DenseMatmulIdDecisionSource,
    DenseMatmulIdDispatchTrace, DenseMatmulIdRoutePlan, DenseMatmulIdRouteTiming,
    DenseMatmulIdRoutingProfile, DenseMatmulIdSelectionStatus, DenseMatmulIdShape,
    DenseMatmulIdTimingDistribution, DENSE_MATMUL_ID_ROUTE_SCHEMA_VERSION,
    DENSE_MATMUL_ID_VALUE_INDEPENDENCE_THEOREM,
};
pub use ops::dense_q4_auto::{
    calibrate_dense_q4_routes, trace_dense_q4_auto, validate_dense_q4_cartesian_acceptance,
    DenseQ4BaseShape, DenseQ4CalibrationBatchReceipt, DenseQ4CalibrationCase,
    DenseQ4CalibrationLimits, DenseQ4CartesianAcceptanceRequirements, DenseQ4DecisionSource,
    DenseQ4DispatchDecision, DenseQ4DispatchTrace, DenseQ4InputLayout, DenseQ4Route,
    DenseQ4RoutePlan, DenseQ4Shape, DENSE_Q4_ROUTE_SCHEMA_VERSION,
};
pub use ops::dense_mm_bf16::{dense_matmul_bf16_f32_tensor, DenseMmBf16F32Params};
pub use ops::dense_mm_f16::{dense_matmul_f16_f32_tensor, DenseMmF16F32Params};
pub use ops::dense_mm_f32_f32::{dense_matmul_f32_f32_tensor, DenseMmF32F32Params};
pub use ops::deepseek_hyper_connection::{
    dispatch_hc_head_weights, dispatch_hc_post, dispatch_hc_pre, dispatch_hc_split_sinkhorn,
    DEEPSEEK_HC_EPS, DEEPSEEK_HC_MULT, DEEPSEEK_HC_SINKHORN_ITERS,
};
pub use ops::dflash2_dynamic_conv::{
    dispatch_dflash2_dynamic_conv_f32, DFlash2ConvolutionStage, DFlash2DynamicConvParams,
};
pub use ops::dflash2_selector::{
    dispatch_dflash2_selector, dispatch_dflash2_verify_rows, DFlash2SelectorBuffers,
    DFlash2SelectorParams, DFlash2VerifyRowsParams, DFLASH2_CANDIDATES, DFLASH2_MAX_LANES,
    DFLASH2_MAX_POSITIONS, DFLASH2_SELECTOR_RANK, DFLASH2_SHARDS, DFLASH2_VERIFY_COSTS,
};
pub use ops::embedding_q2_k::{embedding_gather_q2_k, EmbeddingQ2KParams};
pub use ops::embedding_dense::{embedding_gather_dense, EmbeddingDenseParams};
pub use ops::embedding_q4_0::{embedding_gather_q4_0, EmbeddingQ4_0Params};
pub use ops::embedding_q5_0::{embedding_gather_q5_0, EmbeddingQ5_0Params};
pub use ops::embedding_q4_k::{embedding_gather_q4_k, EmbeddingQ4KParams};
pub use ops::embedding_kquant::{
    embedding_gather_block, embedding_gather_q5_k, embedding_gather_q6_k, EmbeddingBlockParams,
    EmbeddingQ5KParams, EmbeddingQ6KParams,
};
pub use ops::embedding_q8_0::{embedding_gather_q8_0, EmbeddingQ8_0Params};
pub use ops::q_gate_deinterleave::{dispatch_q_gate_deinterleave_f32, QGateDeinterleaveParams};
pub use ops::quantized_matmul::{quantized_matmul, quantized_matmul_simd, QuantizedMatmulParams};
pub use ops::quantized_matmul_ggml::{
    dispatch_mm_for_test, dispatch_mm_q4_0_tensor_64x32_for_test,
    dispatch_mm_q4_0_tensor_v2_for_test,
    quantized_matmul_ggml, quantized_matmul_ggml_batched_mm,
    quantized_matmul_ggml_column_invariant_mma,
    quantized_matmul_ggml_batched_mm_strided_input,
    quantized_matmul_ggml_batched_mm_strided_input_with_policy,
    quantized_matmul_ggml_batched_mm_with_policy, quantized_matmul_ggml_batched_mv,
    quantized_matmul_ggml_batched_mv_with_policy, quantized_matmul_ggml_broadcast_batched_mm,
    quantized_matmul_ggml_with_policy,
    quantized_matmul_ggml_with_policy_and_trace,
    quantized_matmul_mm_tensor_perm021,
    quantized_matmul_mm_tensor_perm021_broadcast_batched,
    quantized_matmul_mm_tensor_perm021_f16,
    GgmlBatchedQuantizedMatmulInputStrides, GgmlBatchedQuantizedMatmulParams,
    GgmlQuantizedMatmulParams,
    GgmlQuantizedMatmulPerm021Params, GgmlType, MM_ROUTING_THRESHOLD,
};
pub use ops::tensor_kernels::{
    tensor_kernel_family_available, tensor_kernel_family_unavailable_reason, TensorKernelFamily,
    TENSOR_API_UNAVAILABLE, TENSOR_KERNELS_DISABLED,
};
pub use ops::quantized_matmul_id::{
    quantized_matmul_id, quantized_matmul_id_into, QuantizedMatmulIdParams,
};
pub use ops::quantized_matmul_id_ggml::{
    dispatch_id_mm_for_test, grouped_m8_gathered_rows, moe_tiles_column_tile_exact,
    dispatch_prepared_id_mm_pooled_with_options_for_test,
    moe_tiles_down, moe_tiles_gate_up,
    moe_tiles_fused, moe_tiles_fused_admits, moe_tiles_fused_grouped_rows,
    moe_tiles_fused_output_rows, moe_tiles_fused_schedule_words,
    moe_tiles_gather, moe_tiles_grouped_rows, moe_tiles_schedule,
    prepare_quantized_matmul_id_ggml_grouped_m8,
    quantized_matmul_id_ggml, quantized_matmul_id_ggml_grouped_m8_epilogue,
    quantized_matmul_id_ggml_grouped_m8_epilogue_masked,
    quantized_matmul_id_ggml_grouped_m8_gate_up, quantized_matmul_id_ggml_pooled,
    quantized_matmul_id_ggml_grouped_m8_f16_tiles_probe_into,
    quantized_matmul_id_ggml_half, quantized_matmul_id_ggml_takes_half,
    quantized_matmul_id_ggml_pooled_pair, quantized_matmul_id_ggml_pooled_pair_with_policy,
    quantized_matmul_id_ggml_pooled_slotted,
    quantized_matmul_id_ggml_pooled_slotted_reusing_schedule,
    quantized_matmul_id_ggml_pooled_slotted_reusing_schedule_with_policy,
    quantized_matmul_id_ggml_pooled_slotted_with_policy,
    quantized_matmul_id_ggml_pooled_with_policy, quantized_matmul_id_ggml_with_policy,
    quantized_matmul_id_ggml_prepared,
    quantized_matmul_id_ggml_prepared_with_policy,
    quantized_matmul_id_ggml_prepared_pooled,
    quantized_matmul_id_ggml_prepared_pooled_with_policy,
    quantized_matmul_id_ggml_prepared_pooled_pair,
    quantized_matmul_id_ggml_prepared_pooled_pair_with_policy,
    quantized_matmul_id_ggml_prepared_pooled_slotted,
    quantized_matmul_id_ggml_prepared_pooled_slotted_with_policy,
    quantized_matmul_id_ggml_prepared_pooled_slotted_reusing_schedule,
    quantized_matmul_id_ggml_prepared_pooled_slotted_reusing_schedule_with_policy,
    quantized_matmul_id_ggml_prepared_mv,
    quantized_matmul_id_ggml_prepared_mv_with_policy,
    quantized_matmul_id_ggml_prepared_mv_masked,
    quantized_matmul_id_ggml_prepared_mv_masked_with_policy,
    quantized_matmul_id_ggml_prepared_mv_q4_k_nr2,
    quantized_matmul_id_ggml_prepared_mv_q4_k_nr2_masked,
    quantized_matmul_id_ggml_prepared_mv_grouped_geglu,
    quantized_matmul_id_ggml_prepared_fused_gate_up_silu_mm_q6_k,
    quantized_matmul_id_ggml_mv_grouped_geglu, quantized_matmul_id_ggml_mv_masked,
    quantized_matmul_id_ggml_mv_q4_k_nr2, quantized_matmul_id_ggml_mv_q4_k_nr2_masked,
    quantized_matmul_id_ggml_mv_with_policy, quantized_matmul_id_nvfp4,
    quantized_matmul_id_nvfp4_pooled, quantized_matmul_id_swiglu_q4_0,
    GgmlIdMmDispatchParams, GgmlQuantizedMatmulIdParams, GroupedM8Epilogue, GroupedM8Input,
    IdMmScratch, MoeTilesBuffers, MoeTilesFusedBuffers, MoeTilesFusedMask, MoeTilesFusedParams,
    MoeTilesFusedStage, MoeTilesFusedWeights, MoeTilesParams, PreparedGroupedM8Experts,
    CompletedGroupedM8Experts, GroupedM8ExpertPlanes, GroupedM8Preparation,
    prepare_quantized_matmul_id_ggml_grouped_m8_batch,
    MM_ID_ROUTING_THRESHOLD, MOE_TILES_FUSED_GRID_WORDS, MOE_TILES_FUSED_MAX_EXPERTS,
    MOE_TILES_FUSED_MAX_ROUTES, MOE_TILES_GRID_WORDS,
};

// Re-export weight loading utilities.
pub use weight::{
    load_quantized_weights, safetensors_to_metal_buffer, QuantizationConfig, QuantizedWeight,
    SafetensorsFile, TensorQuantConfig,
};

// Re-export metal types that appear in the public API.
pub use metal::MTLSize;
pub use metal;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    // ---- T10.7: compile-time Send + Sync assertions ----
    fn _assert_send<T: Send>() {}
    fn _assert_sync<T: Sync>() {}

    #[allow(dead_code)]
    fn assert_send_sync() {
        _assert_send::<MlxDevice>();
        _assert_sync::<MlxDevice>();
        _assert_send::<MlxBuffer>();
        _assert_sync::<MlxBuffer>();
        _assert_send::<MlxError>();
        _assert_sync::<MlxError>();
    }

    // ---- T10.1: device initialization ----
    #[test]
    fn test_device_init() {
        let device = MlxDevice::new().expect("MlxDevice::new() should succeed on Apple Silicon");
        let name = device.name();
        assert!(!name.is_empty(), "Device name should not be empty");
        println!("Metal device: {name}");
    }

    // ---- T10.2: buffer allocation ----
    #[test]
    fn test_buffer_alloc() {
        let device = MlxDevice::new().expect("device");
        let shape = vec![2, 3, 4];
        let byte_len = 2 * 3 * 4 * DType::F32.size_of(); // 96 bytes
        let buf = device
            .alloc_buffer(byte_len, DType::F32, shape.clone())
            .expect("alloc_buffer");

        assert_eq!(buf.dtype(), DType::F32);
        assert_eq!(buf.shape(), &shape);
        assert_eq!(buf.byte_len(), byte_len);
        assert_eq!(buf.element_count(), 24);
    }

    // ---- T10.3: buffer read/write round-trip ----
    #[test]
    fn test_buffer_readwrite() {
        let device = MlxDevice::new().expect("device");
        let n = 64;
        let byte_len = n * std::mem::size_of::<f32>();
        let mut buf = device
            .alloc_buffer(byte_len, DType::F32, vec![n])
            .expect("alloc_buffer");

        // Write known data.
        {
            let slice: &mut [f32] = buf.as_mut_slice().expect("as_mut_slice");
            assert_eq!(slice.len(), n);
            for (i, val) in slice.iter_mut().enumerate() {
                *val = i as f32 * 1.5;
            }
        }

        // Read back and verify.
        {
            let slice: &[f32] = buf.as_slice().expect("as_slice");
            for (i, &val) in slice.iter().enumerate() {
                let expected = i as f32 * 1.5;
                assert!(
                    (val - expected).abs() < f32::EPSILON,
                    "Mismatch at index {i}: got {val}, expected {expected}"
                );
            }
        }
    }

    // ---- T10.4: encoder lifecycle ----
    #[test]
    fn test_encoder_lifecycle() {
        let device = MlxDevice::new().expect("device");
        let mut enc = device.command_encoder().expect("command_encoder");
        // Commit an empty command buffer — should succeed (no-op on GPU).
        enc.commit_and_wait()
            .expect("commit_and_wait on empty encoder");
    }

    // ---- T10.5: buffer pool reuse ----
    #[test]
    fn test_buffer_pool_reuse() {
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();

        // Allocate a buffer.
        let buf1 = pool
            .alloc(&device, 1024, DType::F32, vec![256])
            .expect("pool alloc 1");
        let buf1_ptr = buf1.contents_ptr();
        let buf1_byte_len = buf1.byte_len();

        // Release it back to the pool.
        pool.release(buf1);
        assert_eq!(pool.free_count(), 1);

        // Allocate again — should reuse the same Metal buffer.
        let buf2 = pool
            .alloc(&device, 1024, DType::F32, vec![256])
            .expect("pool alloc 2");
        let buf2_ptr = buf2.contents_ptr();
        let buf2_byte_len = buf2.byte_len();

        assert_eq!(buf1_ptr, buf2_ptr, "Pool should reuse the same Metal buffer");
        assert_eq!(buf1_byte_len, buf2_byte_len, "Byte lengths should match");
        assert_eq!(pool.free_count(), 0, "Free list should be empty after reuse");
    }

    // ---- T10.6: kernel registry caching ----
    #[test]
    fn test_kernel_registry_caching() {
        let device = MlxDevice::new().expect("device");
        let mut registry = KernelRegistry::new();

        // Register a minimal test kernel.
        registry.register_source(
            "test_add",
            r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void test_add(
                device float *a [[buffer(0)]],
                device float *b [[buffer(1)]],
                device float *c [[buffer(2)]],
                uint id [[thread_position_in_grid]]
            ) {
                c[id] = a[id] + b[id];
            }
            "#,
        );

        // First call — compiles the shader.
        assert!(!registry.is_cached("test_add"));
        let p1 = registry
            .get_pipeline("test_add", device.metal_device())
            .expect("get_pipeline first call");
        let p1_ptr = p1 as *const _;
        assert!(registry.is_cached("test_add"));

        // Second call — returns cached pipeline.
        let p2 = registry
            .get_pipeline("test_add", device.metal_device())
            .expect("get_pipeline second call");
        let p2_ptr = p2 as *const _;

        assert_eq!(
            p1_ptr, p2_ptr,
            "Second get_pipeline call should return the same cached pipeline"
        );
    }

    // ---- Additional: test alloc_buffer with zero length returns error ----
    #[test]
    fn test_buffer_alloc_zero_len_error() {
        let device = MlxDevice::new().expect("device");
        let result = device.alloc_buffer(0, DType::F32, vec![]);
        assert!(result.is_err(), "Zero-length allocation should fail");
        match result {
            Err(MlxError::InvalidArgument(_)) => {}
            other => panic!("Expected InvalidArgument, got {:?}", other),
        }
    }

    #[test]
    fn test_overwrite_buffer_rejects_zero_length() {
        let device = MlxDevice::new().expect("Metal device");
        // SAFETY: the call fails before returning a buffer.
        let error = unsafe { device.alloc_buffer_for_overwrite(0, DType::U8, vec![]) }
            .expect_err("zero-length overwrite allocation must fail");
        assert!(matches!(error, MlxError::InvalidArgument(_)));
    }

    #[test]
    fn test_overwrite_buffer_is_not_residency_managed() {
        let device = MlxDevice::new().expect("Metal device");
        // SAFETY: the test never reads the allocation; it only inspects its
        // metadata and residency ownership before dropping it.
        let buffer = unsafe {
            device
                .alloc_buffer_for_overwrite(64 * 1024, DType::U8, vec![64 * 1024])
                .expect("overwrite allocation")
        };
        assert_eq!(buffer.byte_len(), 64 * 1024);
        assert!(
            buffer.residency_set().is_none(),
            "lazy overwrite buffers must not pin their entire virtual range"
        );
    }

    #[test]
    fn test_buffer_alloc_over_device_limit_is_a_typed_error() {
        let device = MlxDevice::new().expect("Metal device");
        let max = device.metal_device().max_buffer_length() as usize;
        let Some(oversized) = max.checked_add(1) else {
            return;
        };
        let error = device
            .alloc_buffer(oversized, DType::U8, vec![oversized])
            .expect_err("oversized Metal buffer must fail before allocation");
        assert!(matches!(
            error,
            MlxError::BufferAllocationError { bytes } if bytes == oversized
        ));
    }

    // ---- Additional: test kernel not found ----
    #[test]
    fn test_kernel_not_found() {
        let device = MlxDevice::new().expect("device");
        let mut registry = KernelRegistry::new();
        let result = registry.get_pipeline("nonexistent_kernel", device.metal_device());
        assert!(result.is_err());
        match result {
            Err(MlxError::KernelNotFound(name)) => {
                assert_eq!(name, "nonexistent_kernel");
            }
            other => panic!("Expected KernelNotFound, got {:?}", other),
        }
    }

    // ---- Additional: test DType properties ----
    #[test]
    fn test_dtype_sizes() {
        assert_eq!(DType::F32.size_of(), 4);
        assert_eq!(DType::F16.size_of(), 2);
        assert_eq!(DType::BF16.size_of(), 2);
        assert_eq!(DType::U8.size_of(), 1);
        assert_eq!(DType::U16.size_of(), 2);
        assert_eq!(DType::U32.size_of(), 4);
        assert_eq!(DType::I32.size_of(), 4);
    }

    // ---- Additional: test MlxBuffer Debug ----
    #[test]
    fn test_buffer_debug() {
        let device = MlxDevice::new().expect("device");
        let buf = device
            .alloc_buffer(64, DType::F16, vec![4, 8])
            .expect("alloc_buffer");
        let debug_str = format!("{:?}", buf);
        assert!(debug_str.contains("MlxBuffer"));
        assert!(debug_str.contains("F16"));
        assert!(debug_str.contains("[4, 8]"));
    }

    // ---- Additional: test MlxError Display ----
    #[test]
    fn test_error_display() {
        let e = MlxError::DeviceNotFound;
        assert!(format!("{e}").contains("Metal GPU device"));

        let e = MlxError::ShaderCompilationError {
            name: "foo".into(),
            message: "syntax error".into(),
        };
        assert!(format!("{e}").contains("foo"));
        assert!(format!("{e}").contains("syntax error"));
    }

    // ---- Additional: test buffer pool with different sizes ----
    #[test]
    fn test_buffer_pool_size_buckets() {
        let device = MlxDevice::new().expect("device");
        let mut pool = MlxBufferPool::new();

        // Allocate a 100-byte buffer (rounds to 128-byte bucket).
        let buf_100 = pool.alloc(&device, 100, DType::U8, vec![100]).expect("alloc 100");
        assert!(
            buf_100.byte_len() >= 100,
            "Buffer should be at least 100 bytes"
        );
        pool.release(buf_100);

        // Allocate a 128-byte buffer — should reuse the same Metal buffer.
        let buf_128 = pool.alloc(&device, 128, DType::U8, vec![128]).expect("alloc 128");
        assert!(buf_128.byte_len() >= 128);
        pool.release(buf_128);

        // Allocate a 200-byte buffer — different bucket (256), fresh allocation.
        let buf_200 = pool.alloc(&device, 200, DType::U8, vec![200]).expect("alloc 200");
        assert!(buf_200.byte_len() >= 200);
        pool.release(buf_200);

        assert_eq!(pool.free_count(), 2, "Two different bucket sizes in pool");
    }
}

mod root_authority;
pub use root_authority::{
    LiveRootLimits, LiveRootSnapshot, NativeRootAuthority, RootAuthorityHandle, RootCreationLimits,
    RootCreationSnapshot, RootOriginSnapshot,
};

/// Read-only backing metadata; no physical-residency or release certificate.
pub use buffer::{BufferBackingSnapshot, BufferProvenance, NoCopyBackingRange};

mod gpu_timestamps;
pub use gpu_timestamps::{CompletedGpuTimestamps, GpuTimestampClock, GpuTimestampUnknown};

mod page_observation;
pub use page_observation::{observe_readonly_mapping_pages,PageQueryRange,PageQueryLimits,PageObservation,PageObservationSource,PageObservationError,PageDispositionCounts,MAX_OBSERVATION_PAGES,MAX_OBSERVATION_ELAPSED_NS,KNOWN_PAGE_DISPOSITION_BITS};

/// TEST ONLY switch: which groups of tuned paths an M5 Max takes.
pub fn tuned_m5(name: &str, group: u8) -> bool {
    static ON: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    name == "Apple M5 Ultra"
        || (name == "Apple M5 Max"
            && ON
                .get_or_init(|| std::env::var("HF2Q_TEST_FAST").unwrap_or_default().into_bytes())
                .contains(&group))
}
