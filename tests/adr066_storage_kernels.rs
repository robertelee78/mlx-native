//! Reused IQ storage kernels must resolve without the embedded metallib.
//! A separate binary owns the environment switch before its first lookup.
use mlx_native::{KernelPipelineOrigin, KernelRegistry, MlxDevice, MlxError};
use sha2::{Digest, Sha256};

#[path = "support/expert_source_inputs.rs"]
mod expert_source_inputs;

#[test]
fn baseline_iq_kernels_resolve_from_registered_source() {
    std::env::set_var("MLX_PRECOMPILED_METALLIB", "0");
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let kernels = [
        (
            "kernel_mul_mv_iq4_xs_f32",
            include_str!("../src/shaders/quantized_matmul_ggml.metal"),
        ),
        (
            "kernel_mul_mv_id_iq4_xs_f32",
            expert_source_inputs::EXPERT_MV_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq4_xs_f32",
            expert_source_inputs::EXPERT_MM_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq4_xs_f32_c",
            expert_source_inputs::EXPERT_MM_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq4_xs_tensor_f32",
            expert_source_inputs::EXPERT_TENSOR_MM_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq4_xs_tensor_f32_c",
            expert_source_inputs::EXPERT_TENSOR_MM_SOURCE,
        ),
        (
            "kernel_mul_mv_id_iq2_xxs_f32",
            expert_source_inputs::EXPERT_MV_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq2_xxs_f32",
            expert_source_inputs::EXPERT_MM_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq2_xxs_f32_c",
            expert_source_inputs::EXPERT_MM_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq2_xxs_tensor_f32",
            expert_source_inputs::EXPERT_TENSOR_MM_SOURCE,
        ),
        (
            "kernel_mul_mm_id_iq2_xxs_tensor_f32_c",
            expert_source_inputs::EXPERT_TENSOR_MM_SOURCE,
        ),
    ];
    let mut tensor_unavailable = Vec::new();
    for (name, source) in kernels {
        let (pipeline, label) = if name == "kernel_mul_mv_iq4_xs_f32" {
            (
                registry.get_pipeline_with_constants(
                    name,
                    device.metal_device(),
                    &[],
                    &[(700, 1), (701, 1), (702, 1)],
                ),
                "kernel_mul_mv_iq4_xs_f32|700:i1|701:i1|702:i1",
            )
        } else {
            (registry.get_pipeline(name, device.metal_device()), name)
        };
        match pipeline {
            Ok(_) => {}
            // Match the established runtime-source capability exception:
            // old SDKs lack the optional header, not the portable IQ kernels.
            Err(MlxError::ShaderCompilationError { message, .. })
                if source.contains("#include <metal_tensor>")
                    && message.contains("fatal error: 'metal_tensor' file not found") =>
            {
                tensor_unavailable.push(name);
                continue;
            }
            Err(error) => panic!("{name} failed to resolve from source: {error}"),
        }
        let identity = registry.pipeline_identity(label).unwrap();
        assert_eq!(
            identity.origin,
            KernelPipelineOrigin::RuntimeSource,
            "{name}"
        );
        let digest = format!("{:x}", Sha256::digest(source.as_bytes()));
        assert_eq!(
            identity.runtime_source_sha256.as_deref(),
            Some(digest.as_str()),
            "{name}"
        );
        assert!(identity.embedded_metallib_sha256.is_none(), "{name}");
    }
    #[cfg(mlx_native_has_metal_tensor_artifact)]
    assert!(
        tensor_unavailable.is_empty(),
        "tensor artifact present but runtime compile refused: {tensor_unavailable:?}"
    );
    if !tensor_unavailable.is_empty() {
        eprintln!(
            "optional <metal_tensor> capability unavailable; source resolved but not compiled for: {}",
            tensor_unavailable.join(", ")
        );
    }
}
