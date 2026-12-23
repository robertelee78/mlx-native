use super::*;

fn dense_request(m: u32, workload: GgmlWorkloadClass) -> GgmlCapabilityRequest {
    GgmlCapabilityRequest {
        schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
        invocation: GgmlInvocation::DenseAuto {
            m,
            n: 5_120,
            k: 5_120,
        },
        ggml_type: GgmlType::Q4_K,
        workload,
        routing: GgmlRoutingPolicy::default(),
    }
}

fn expert_shape(n_tokens: u32) -> GgmlExpertShape {
    let matrix_bytes = ggml_matrix_bytes(GgmlType::Q4_K, 5_120, 5_120).unwrap();
    GgmlExpertShape {
        n_tokens,
        n: 5_120,
        k: 5_120,
        top_k: 6,
        n_experts: 256,
        expert_stride_bytes: matrix_bytes,
        ids_are_distinct_per_token: true,
        ids_within_expert_range: true,
    }
}

#[test]
fn dense_decode_reports_specialized_mv_and_exact_bytes() {
    let capability = ggml_capability(dense_request(1, GgmlWorkloadClass::DecodeSingle));
    assert!(capability.executable);
    assert!(capability.specialized_for_workload);
    assert!(!capability.correctness_fallback);
    assert_eq!(capability.route, Some(GgmlKernelRoute::DenseMv));
    assert_eq!(capability.block_values, 256);
    assert_eq!(capability.block_bytes, 144);
    assert_eq!(capability.weight_buffer_count, 1);
    assert_eq!(
        capability.minimum_total_weight_bytes,
        5_120 * (5_120 / 256) * 144
    );
    assert_eq!(capability.dispatches, 1);
    assert_eq!(capability.barriers, 0);
}

#[test]
fn dense_auto_routing_policy_is_explicit() {
    let mut request = dense_request(4, GgmlWorkloadClass::ContinuousWidth);
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ4kWidthMn)
    );

    request.ggml_type = GgmlType::Q5_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ5kCanonicalQ4x4),
        "qualified Q5 route is the production default"
    );
    request.routing.dense_q5k_canonical_q4x4 = false;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ5kWidthMn),
        "explicit opt-out restores exact mN"
    );
    request.routing.dense_decode_mv_ext = true;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ5kWidthMn),
        "exact mvN must take precedence when both width routes are enabled"
    );
    request.routing.dense_q5k_canonical_q4x4 = true;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ5kCanonicalQ4x4),
        "the qualified Q5-only route must take precedence over generic width routes"
    );
    request.routing.dense_q5k_canonical_q4x4 = false;
    request.routing.dense_decode_mv_ext = false;
    request.routing.dense_decode_mvn = false;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseMv)
    );

    request.routing.dense_decode_mvn = true;
    request.ggml_type = GgmlType::Q6_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ6kWidthMn)
    );

    request.routing.dense_decode_mvn = false;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseMvNr2)
    );

    request.routing.dense_decode_mv_ext = true;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseWidthMvExt)
    );
}

#[test]
fn q5k_canonical_route_is_codec_and_width_scoped() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.ggml_type = GgmlType::Q5_K;
    request.routing.dense_q5k_canonical_q4x4 = true;
    for m in 1..=MM_ROUTING_THRESHOLD {
        request.invocation = GgmlInvocation::DenseAuto {
            m,
            n: 5_120,
            k: 5_120,
        };
        request.workload = if m == 1 {
            GgmlWorkloadClass::DecodeSingle
        } else {
            GgmlWorkloadClass::ContinuousWidth
        };
        assert_eq!(
            ggml_capability(request).route,
            Some(GgmlKernelRoute::DenseQ5kCanonicalQ4x4),
            "Q5_K width {m} must use the dedicated route"
        );
    }

    request.invocation = GgmlInvocation::DenseAuto {
        m: 4,
        n: 5_120,
        k: 5_120,
    };
    request.workload = GgmlWorkloadClass::ContinuousWidth;
    request.ggml_type = GgmlType::Q4_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ4kWidthMn)
    );
    request.ggml_type = GgmlType::Q6_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ6kWidthMn)
    );

    request.ggml_type = GgmlType::Q5_K;
    request.invocation = GgmlInvocation::DenseAuto {
        m: 9,
        n: 5_120,
        k: 5_120,
    };
    request.workload = GgmlWorkloadClass::Prompt;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseMmDeviceSelected)
    );
}

#[test]
fn dense_scalar_storage_has_exact_decode_width_and_prompt_routes() {
    for (kind, mv_route, mm_route, bytes_per_value) in [
        (
            GgmlType::F32,
            GgmlKernelRoute::DenseF32Mv,
            GgmlKernelRoute::DenseF32Mm,
            4_u64,
        ),
        (
            GgmlType::F16,
            GgmlKernelRoute::DenseF16Mv,
            GgmlKernelRoute::DenseF16Mm,
            2_u64,
        ),
        (
            GgmlType::BF16,
            GgmlKernelRoute::DenseBF16Mv,
            GgmlKernelRoute::DenseBF16Mm,
            2_u64,
        ),
    ] {
        let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
        request.ggml_type = kind;
        let decode = ggml_capability(request);
        assert!(decode.executable, "{kind:?} decode: {}", decode.diagnostic);
        assert_eq!(decode.route, Some(mv_route));
        assert_eq!(
            decode.minimum_weight_buffer_bytes,
            5_120_u64 * 5_120 * bytes_per_value
        );

        for (m, workload) in [
            (8, GgmlWorkloadClass::ContinuousWidth),
            (16, GgmlWorkloadClass::Prompt),
        ] {
            request.invocation = GgmlInvocation::DenseAuto {
                m,
                n: 5_120,
                k: 5_120,
            };
            request.workload = workload;
            let width = ggml_capability(request);
            assert!(width.executable, "{kind:?} M={m}: {}", width.diagnostic);
            assert_eq!(width.route, Some(mm_route));
            assert_eq!(
                width.minimum_weight_buffer_bytes,
                5_120_u64 * 5_120 * bytes_per_value
            );
        }
    }
}

#[test]
fn mv_ext_widths_are_type_sensitive() {
    let mut request = dense_request(2, GgmlWorkloadClass::ContinuousWidth);
    request.routing.dense_decode_mvn = false;
    request.routing.dense_decode_mv_ext = true;

    for ggml_type in [GgmlType::Q4_K, GgmlType::Q6_K] {
        request.ggml_type = ggml_type;
        for width in 2..=3 {
            request.invocation = GgmlInvocation::DenseAuto {
                m: width,
                n: 5_120,
                k: 5_120,
            };
            assert_ne!(
                ggml_capability(request).route,
                Some(GgmlKernelRoute::DenseWidthMvExt),
                "{ggml_type:?} width {width} must stay off mul_mv_ext"
            );
        }
        request.invocation = GgmlInvocation::DenseAuto {
            m: 4,
            n: 5_120,
            k: 5_120,
        };
        assert_eq!(
            ggml_capability(request).route,
            Some(GgmlKernelRoute::DenseWidthMvExt),
            "{ggml_type:?} width 4 must use mul_mv_ext"
        );
    }

    request.ggml_type = GgmlType::Q5_K;
    request.invocation = GgmlInvocation::DenseAuto {
        m: 4,
        n: 5_120,
        k: 5_120,
    };
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseQ5kCanonicalQ4x4),
        "Q5_K uses the exact canonical route before the approximate mv_ext route"
    );
    request.routing.dense_q5k_canonical_q4x4 = false;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DenseWidthMvExt),
        "diagnostic Q5_K canonical opt-out may still select mul_mv_ext"
    );

    for ggml_type in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
        request.ggml_type = ggml_type;
        request.invocation = GgmlInvocation::DenseAuto {
            m: 2,
            n: 5_120,
            k: 5_120,
        };
        assert_eq!(
            ggml_capability(request).route,
            Some(GgmlKernelRoute::DenseWidthMvExt),
            "legacy {ggml_type:?} width 2 remains eligible for mul_mv_ext"
        );
    }
}

#[test]
fn prompt_device_selection_is_not_misreported_as_resolved() {
    let mut request = dense_request(2_048, GgmlWorkloadClass::Prompt);
    let capability = ggml_capability(request);
    assert_eq!(
        capability.route,
        Some(GgmlKernelRoute::DenseMmDeviceSelected)
    );
    assert!(capability.requires_device_probe);

    request.routing.dense_tensor_mm = GgmlTensorMmPreference::ForceSimd;
    let capability = ggml_capability(request);
    assert_eq!(capability.route, Some(GgmlKernelRoute::DenseMmSimdgroup));
    assert!(!capability.requires_device_probe);
}

#[test]
fn short_prompt_is_valid_but_reports_width_route_as_fallback() {
    let request = dense_request(4, GgmlWorkloadClass::Prompt);
    let capability = ggml_capability(request);
    assert!(capability.executable);
    assert_eq!(capability.route, Some(GgmlKernelRoute::DenseQ4kWidthMn));
    assert!(!capability.specialized_for_workload);
    assert!(capability.correctness_fallback);
}

#[test]
fn iq4_xs_prompt_exposes_matvec_fallback() {
    let mut request = dense_request(2_048, GgmlWorkloadClass::Prompt);
    request.ggml_type = GgmlType::IQ4_XS;
    let capability = ggml_capability(request);
    assert!(capability.executable);
    assert_eq!(capability.route, Some(GgmlKernelRoute::DenseMv));
    assert!(!capability.specialized_for_workload);
    assert!(capability.correctness_fallback);
}

#[test]
fn iq2_xxs_is_expert_only() {
    // Dense mv, dense mm, batched and fused dense routes have no kernel.
    for (m, workload) in [
        (1, GgmlWorkloadClass::DecodeSingle),
        (4, GgmlWorkloadClass::ContinuousWidth),
        (2_048, GgmlWorkloadClass::Prompt),
    ] {
        let mut request = dense_request(m, workload);
        request.ggml_type = GgmlType::IQ2_XXS;
        let capability = ggml_capability(request);
        assert!(!capability.executable, "dense m={m}");
        assert_eq!(
            capability.rejection_code,
            Some(GgmlRejectionCode::UnsupportedType)
        );
    }
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.ggml_type = GgmlType::IQ2_XXS;
    request.invocation = GgmlInvocation::DenseBatchedMv {
        batch: 2,
        m: 1,
        n: 2_048,
        k: 4_096,
    };
    assert!(!ggml_capability(request).executable);
    request.invocation = GgmlInvocation::DenseGateUpSiluPair {
        m: 1,
        n: 2_048,
        k: 4_096,
    };
    assert!(!ggml_capability(request).executable);
    request.workload = GgmlWorkloadClass::Prompt;
    request.invocation = GgmlInvocation::DenseBatchedMm {
        batch: 2,
        m: 64,
        n: 2_048,
        k: 4_096,
        input_layout: GgmlBatchedInputLayout::Contiguous,
    };
    assert!(!ggml_capability(request).executable);

    // DeepSeek-V4-Flash gate/up experts: mv_id, mm_id and the paired entry.
    let matrix_bytes = ggml_matrix_bytes(GgmlType::IQ2_XXS, 2_048, 4_096).unwrap();
    assert_eq!(matrix_bytes, 2_048 * 16 * 66);
    let shape = |n_tokens| GgmlExpertShape {
        n_tokens,
        n: 2_048,
        k: 4_096,
        top_k: 6,
        n_experts: 256,
        expert_stride_bytes: matrix_bytes,
        ids_are_distinct_per_token: true,
        ids_within_expert_range: true,
    };
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.ggml_type = GgmlType::IQ2_XXS;
    request.invocation = GgmlInvocation::ExpertForceMv { shape: shape(1) };
    let capability = ggml_capability(request);
    assert_eq!(capability.route, Some(GgmlKernelRoute::ExpertMv));
    assert_eq!(capability.minimum_total_weight_bytes, 256 * matrix_bytes);

    request.workload = GgmlWorkloadClass::Prompt;
    request.invocation = GgmlInvocation::ExpertAutoAllocated { shape: shape(512) };
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::ExpertMmDeviceSelected)
    );
    request.routing.expert_tensor_mm = GgmlTensorMmPreference::ForceSimd;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::ExpertMmSimdgroup)
    );
    request.invocation = GgmlInvocation::ExpertPooledPair { shape: shape(512) };
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::ExpertPooledPairMmSimdgroup)
    );
}

#[test]
fn iq_formats_admit_v41_experts_without_claiming_dense_kernels() {
    for ggml_type in [
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_S,
        GgmlType::IQ2_XS,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
        GgmlType::Q1_0,
        GgmlType::IQ3_S,
    ] {
        for (k, n) in [(5_120, 2_304), (2_304, 5_120)] {
            let matrix_bytes = ggml_matrix_bytes(ggml_type, n, k).unwrap();
            let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
            request.ggml_type = ggml_type;
            for tokens in [1, 64] {
                request.workload = if tokens == 1 {
                    GgmlWorkloadClass::DecodeSingle
                } else {
                    GgmlWorkloadClass::Prompt
                };
                request.invocation = GgmlInvocation::DenseAuto { m: tokens, n, k };
                assert_eq!(ggml_capability(request).rejection_code,
                    Some(GgmlRejectionCode::UnsupportedType));
                let shape = GgmlExpertShape {
                    n_tokens: tokens, n, k, top_k: 8, n_experts: 384,
                    expert_stride_bytes: matrix_bytes,
                    ids_are_distinct_per_token: true, ids_within_expert_range: true,
                };
                request.invocation = GgmlInvocation::ExpertAutoAllocated { shape };
                let capability = ggml_capability(request);
                assert!(capability.executable);
                assert_eq!(capability.minimum_total_weight_bytes, 384 * matrix_bytes);
                assert_eq!(capability.route, Some(if tokens == 1 {
                    GgmlKernelRoute::ExpertMv
                } else {
                    GgmlKernelRoute::ExpertMmDeviceSelected
                }));
            }
        }
    }
}

#[test]
fn fused_gate_up_is_a_two_weight_atomic_operation() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.invocation = GgmlInvocation::DenseGateUpSiluPair {
        m: 1,
        n: 17_408,
        k: 5_120,
    };
    request.ggml_type = GgmlType::Q4_K;
    let capability = ggml_capability(request);
    assert_eq!(capability.route, Some(GgmlKernelRoute::FusedGateUpSilu));
    assert_eq!(capability.weight_buffer_count, 2);
    assert_eq!(capability.dispatches, 1);
    assert_eq!(
        capability.minimum_total_weight_bytes,
        capability.minimum_weight_buffer_bytes * 2
    );

    request.ggml_type = GgmlType::Q5_K;
    assert!(!ggml_capability(request).executable);

    request.ggml_type = GgmlType::Q4_0;
    assert!(!ggml_capability(request).executable);
}

#[test]
fn perm021_support_and_head_layout_are_exact() {
    let mut request = dense_request(512, GgmlWorkloadClass::Prompt);
    request.invocation = GgmlInvocation::DensePerm021Bf16 {
        m: 512,
        n: 5_120,
        k: 6_144,
        head_dim: 128,
    };
    request.ggml_type = GgmlType::Q8_0;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::DensePerm021TensorMm)
    );

    request.ggml_type = GgmlType::Q5_K;
    assert!(!ggml_capability(request).executable);
}

#[test]
fn batched_entrypoints_are_not_conflated_with_dense_auto() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.invocation = GgmlInvocation::DenseBatchedMv {
        batch: 4,
        m: 1,
        n: 5_120,
        k: 5_120,
    };
    request.ggml_type = GgmlType::Q8_0;
    let capability = ggml_capability(request);
    assert_eq!(capability.route, Some(GgmlKernelRoute::DenseBatchedMvNr2));
    assert_eq!(capability.weight_buffer_count, 1);
    assert_eq!(
        capability.minimum_total_weight_bytes,
        ggml_batched_matrix_bytes(GgmlType::Q8_0, 4, 5_120, 5_120).unwrap()
    );

    request.invocation = GgmlInvocation::DenseBatchedMm {
        batch: 3,
        m: 2_048,
        n: 5_120,
        k: 5_120,
        input_layout: GgmlBatchedInputLayout::Strided {
            row_bytes: 20_480,
            batch_bytes: 41_943_040,
        },
    };
    request.workload = GgmlWorkloadClass::Prompt;
    let capability = ggml_capability(request);
    assert_eq!(
        capability.route,
        Some(GgmlKernelRoute::DenseBatchedMmDeviceSelected)
    );
    assert_eq!(capability.weight_buffer_count, 1);
    assert_eq!(
        capability.minimum_total_weight_bytes,
        ggml_batched_matrix_bytes(GgmlType::Q8_0, 3, 5_120, 5_120).unwrap()
    );
}

#[test]
fn batched_mv_accepts_width_eight_and_rejects_width_nine_or_prompt_contract() {
    let mut request = dense_request(8, GgmlWorkloadClass::ContinuousWidth);
    request.invocation = GgmlInvocation::DenseBatchedMv {
        batch: 2,
        m: 8,
        n: 5_120,
        k: 5_120,
    };
    request.ggml_type = GgmlType::Q8_0;
    assert!(ggml_capability(request).executable);

    request.invocation = GgmlInvocation::DenseBatchedMv {
        batch: 2,
        m: 9,
        n: 5_120,
        k: 5_120,
    };
    request.workload = GgmlWorkloadClass::Prompt;
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );

    request.invocation = GgmlInvocation::DenseBatchedMv {
        batch: 2,
        m: 8,
        n: 5_120,
        k: 5_120,
    };
    let capability = ggml_capability(request);
    assert!(capability.executable);
    assert!(capability.correctness_fallback);
}

#[test]
fn q4_q5_and_q6_width_dispatch_count_matches_runtime_tiling() {
    for (m, expected) in [(2, 1), (3, 1), (4, 1), (5, 1), (6, 2), (7, 2), (8, 2)] {
        for ggml_type in [GgmlType::Q4_K, GgmlType::Q6_K] {
            let mut request = dense_request(m, GgmlWorkloadClass::ContinuousWidth);
            request.ggml_type = ggml_type;
            let capability = ggml_capability(request);
            assert_eq!(capability.dispatches, expected, "{ggml_type:?} M={m}");
        }

        let mut request = dense_request(m, GgmlWorkloadClass::ContinuousWidth);
        request.ggml_type = GgmlType::Q5_K;
        let capability = ggml_capability(request);
        assert_eq!(capability.dispatches, 1, "Q5_K Q4x4 M={m}");
    }
}

#[test]
fn expert_entrypoint_stride_and_scratch_define_capability() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.invocation = GgmlInvocation::ExpertForceMv {
        shape: expert_shape(1),
    };
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::ExpertMv)
    );

    let shape = expert_shape(2_048);
    request.invocation = GgmlInvocation::ExpertPooledPair { shape };
    request.workload = GgmlWorkloadClass::Prompt;
    let capability = ggml_capability(request);
    assert_eq!(
        capability.route,
        Some(GgmlKernelRoute::ExpertPooledPairMmDeviceSelected)
    );
    assert_eq!(capability.weight_buffer_count, 2);
    assert_eq!(capability.dispatches, 3);
    assert_eq!(capability.barriers, 1);
    assert!(matches!(
        capability.scratch,
        GgmlScratchRequirement::ExpertMm {
            caller_owned: true,
            schedule_reused: true,
            ..
        }
    ));

    let mut bad_shape = shape;
    bad_shape.expert_stride_bytes -= 1;
    request.invocation = GgmlInvocation::ExpertPooledPair { shape: bad_shape };
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::UnsupportedLayout)
    );
}

#[test]
fn expert_mm_scratch_reports_the_selected_schedule() {
    let mut request = dense_request(1, GgmlWorkloadClass::Prompt);
    request.invocation = GgmlInvocation::ExpertPooled {
        shape: expert_shape(2_048),
        input_layout: GgmlExpertInputLayout::Slotted,
    };
    assert_eq!(
        GgmlRoutingPolicy::default().expert_mm_schedule,
        ExpertMmSchedule::CompactTiles
    );
    // 2048 tokens × top-6 = 12288 rows over 256 experts:
    // max_tiles = min(12288, 384 + 256 - 1) = 639.
    let compact = ggml_capability(request).scratch;
    assert_eq!(
        compact,
        GgmlScratchRequirement::ExpertMm {
            htpe_bytes: (1 + 3 * 639) * 4,
            hids_bytes: (12_288 + 256) * 4,
            caller_owned: true,
            schedule_reused: false,
        }
    );
    request.routing.expert_mm_schedule = ExpertMmSchedule::UniformGrid;
    assert_eq!(
        ggml_capability(request).scratch,
        GgmlScratchRequirement::ExpertMm {
            htpe_bytes: 256 * 4,
            hids_bytes: 256 * 2_048 * 4,
            caller_owned: true,
            schedule_reused: false,
        }
    );
}

#[test]
fn slotted_reusing_schedule_reports_one_dispatch_and_no_barrier() {
    let mut request = dense_request(1, GgmlWorkloadClass::Prompt);
    request.invocation = GgmlInvocation::ExpertPooledSlottedReusingSchedule {
        shape: expert_shape(2_048),
    };
    let capability = ggml_capability(request);
    assert_eq!(
        capability.route,
        Some(GgmlKernelRoute::ExpertPooledSlottedMmDeviceSelected)
    );
    assert_eq!(capability.dispatches, 1);
    assert_eq!(capability.barriers, 0);
    assert!(matches!(
        capability.scratch,
        GgmlScratchRequirement::ExpertMm {
            caller_owned: true,
            schedule_reused: true,
            ..
        }
    ));
    // Matrix-matrix only, like the self-scheduling slotted entry point.
    request.invocation = GgmlInvocation::ExpertPooledSlottedReusingSchedule {
        shape: expert_shape(32),
    };
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );
}

#[test]
fn schema2_routing_policy_json_deserializes_as_uniform_grid() {
    let mut value = serde_json::to_value(GgmlRoutingPolicy::default()).expect("policy json");
    value
        .as_object_mut()
        .expect("policy object")
        .remove("expert_mm_schedule");
    let policy: GgmlRoutingPolicy = serde_json::from_value(value).expect("schema-2 policy");
    assert_eq!(policy.expert_mm_schedule, ExpertMmSchedule::UniformGrid);
}

#[test]
fn compact_tile_bound_matches_its_cases() {
    // `rows` term: one row per expert.
    assert_eq!(compact_max_tiles(33, 128), 33);
    // `⌈rows/32⌉ + experts − 1` term.
    assert_eq!(compact_max_tiles(11_360, 128), 355 + 127);
    assert_eq!(compact_max_tiles(64, 2), 3);
    assert_eq!(compact_max_tiles(1, 128), 1);
    assert_eq!(compact_max_tiles(0, 128), 0);
}

#[test]
fn expert_mm_requires_distinct_ids() {
    let mut request = dense_request(2_048, GgmlWorkloadClass::Prompt);
    let mut shape = expert_shape(2_048);
    shape.ids_are_distinct_per_token = false;
    request.invocation = GgmlInvocation::ExpertAutoAllocated { shape };
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );
}

#[test]
fn expert_contract_rejects_out_of_range_ids_and_impossible_top_k() {
    let mut request = dense_request(2_048, GgmlWorkloadClass::Prompt);
    let mut shape = expert_shape(2_048);
    shape.ids_within_expert_range = false;
    request.invocation = GgmlInvocation::ExpertAutoAllocated { shape };
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );

    shape.ids_within_expert_range = true;
    shape.top_k = shape.n_experts + 1;
    request.invocation = GgmlInvocation::ExpertAutoAllocated { shape };
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );
}

#[test]
fn perm021_requires_a_device_probe_and_marks_non_prompt_as_fallback() {
    let mut request = dense_request(4, GgmlWorkloadClass::ContinuousWidth);
    request.invocation = GgmlInvocation::DensePerm021Bf16 {
        m: 4,
        n: 5_120,
        k: 6_144,
        head_dim: 128,
    };
    request.ggml_type = GgmlType::Q8_0;
    let capability = ggml_capability(request);
    assert!(capability.executable);
    assert!(capability.requires_device_probe);
    assert!(!capability.specialized_for_workload);
    assert!(capability.correctness_fallback);
}

#[test]
fn slotted_expert_path_rejects_matvec_shape() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.invocation = GgmlInvocation::ExpertPooled {
        shape: expert_shape(1),
        input_layout: GgmlExpertInputLayout::Slotted,
    };
    assert!(!ggml_capability(request).executable);
}

#[test]
fn expert_swiglu_q4_is_a_distinct_invocation() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.ggml_type = GgmlType::Q4_0;
    request.invocation = GgmlInvocation::ExpertSwiGluDownQ4 {
        shape: expert_shape(1),
    };
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::ExpertSwiGluDownQ4)
    );
    request.ggml_type = GgmlType::Q8_0;
    assert!(!ggml_capability(request).executable);
}

#[test]
fn embedding_contract_is_exact() {
    let mut request = dense_request(16, GgmlWorkloadClass::Embedding);
    request.invocation = GgmlInvocation::EmbeddingGather {
        n_tokens: 16,
        vocab_size: 151_936,
        embed_dim: 5_120,
    };
    request.ggml_type = GgmlType::Q2_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ2K)
    );
    request.ggml_type = GgmlType::Q4_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ4K)
    );
    request.ggml_type = GgmlType::Q4_0;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ4_0)
    );
    request.ggml_type = GgmlType::Q5_0;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ5_0)
    );
    request.ggml_type = GgmlType::Q5_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ5K)
    );
    request.ggml_type = GgmlType::Q6_K;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ6K)
    );
    request.ggml_type = GgmlType::Q8_0;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingQ8_0)
    );
    request.ggml_type = GgmlType::F32;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingF32)
    );
    request.ggml_type = GgmlType::F16;
    assert_eq!(
        ggml_capability(request).route,
        Some(GgmlKernelRoute::EmbeddingF16)
    );
    request.ggml_type = GgmlType::BF16;
    let bf16 = ggml_capability(request);
    assert_eq!(bf16.route, Some(GgmlKernelRoute::EmbeddingBF16));
    assert_eq!(bf16.minimum_weight_buffer_bytes, 151_936_u64 * 5_120 * 2);
    request.ggml_type = GgmlType::Q5_1;
    let unsupported = ggml_capability(request);
    assert!(!unsupported.executable);
    assert_eq!(
        unsupported.rejection_code,
        Some(GgmlRejectionCode::UnsupportedType)
    );
}

#[test]
fn workload_shape_mismatch_fails_closed() {
    let request = dense_request(1, GgmlWorkloadClass::ContinuousWidth);
    assert_eq!(
        ggml_capability(request).rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );
}

#[test]
fn checked_layout_helpers_use_padded_expert_stride() {
    let matrix = ggml_matrix_bytes(GgmlType::Q4_K, 5_120, 5_120).unwrap();
    let padded = matrix + 4_096;
    assert_eq!(
        ggml_expert_bytes(GgmlType::Q4_K, 3, 5_120, 5_120, padded).unwrap(),
        padded * 2 + matrix
    );
    assert!(ggml_packed_row_bytes(GgmlType::Q4_K, 5_121).is_err());
}

#[test]
fn total_weight_overflow_is_a_typed_rejection_not_a_panic() {
    let request = GgmlCapabilityRequest {
        schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
        invocation: GgmlInvocation::DenseGateUpSiluPair {
            m: 1,
            n: u32::MAX,
            k: u32::MAX - 255,
        },
        ggml_type: GgmlType::Q4_K,
        workload: GgmlWorkloadClass::DecodeSingle,
        routing: GgmlRoutingPolicy::default(),
    };
    let result = std::panic::catch_unwind(|| ggml_capability(request));
    let capability = result.expect("capability query must not panic");
    assert_eq!(
        capability.rejection_code,
        Some(GgmlRejectionCode::ArithmeticOverflow)
    );
}

#[test]
fn request_and_receipt_round_trip_as_json() {
    let request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    let request_json = serde_json::to_string(&request).expect("serialize request");
    let decoded_request: GgmlCapabilityRequest =
        serde_json::from_str(&request_json).expect("deserialize request");
    assert_eq!(decoded_request, request);

    let capability = ggml_capability(request);
    let json = serde_json::to_string(&capability).expect("serialize capability");
    let decoded: GgmlCapability = serde_json::from_str(&json).expect("deserialize capability");
    assert_eq!(decoded, capability);
}

#[test]
fn stale_request_schema_fails_closed() {
    let mut request = dense_request(1, GgmlWorkloadClass::DecodeSingle);
    request.schema_version = GGML_CAPABILITY_SCHEMA_VERSION - 1;
    let capability = ggml_capability(request);
    assert!(!capability.executable);
    assert_eq!(
        capability.rejection_code,
        Some(GgmlRejectionCode::InvalidOperationContract)
    );
}
