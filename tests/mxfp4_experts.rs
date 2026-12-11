//! N2 native primitive closure; fixed pre-Metal bounds and source identities are
//! in fixtures/mxfp4_expert_bounds.json. No model or full-forward qualification.
#[path = "support/mxfp4_expert.rs"]
mod support;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::quantized_matmul_id_ggml::{
    dispatch_id_mm_pooled_with_options_for_test, HalfTileSkip, IdMmScheduleOptions,
};
use mlx_native::{
    ggml_capability, ggml_matrix_bytes, quantized_matmul_id_ggml_mv_with_policy,
    quantized_matmul_id_ggml_pooled_pair_with_policy,
    quantized_matmul_id_ggml_pooled_slotted_reusing_schedule_with_policy,
    quantized_matmul_id_ggml_pooled_slotted_with_policy,
    quantized_matmul_id_ggml_pooled_with_policy, quantized_matmul_id_ggml_with_policy, DType,
    ExpertMmSchedule,
    GgmlCapabilityRequest, GgmlExpertInputLayout, GgmlExpertShape, GgmlInvocation, GgmlKernelRoute,
    GgmlRoutingPolicy, GgmlType, GgmlWorkloadClass, IdMmScratch, KernelRegistry, MlxDevice,
    GGML_CAPABILITY_SCHEMA_VERSION,
};
use support::*;

const MV_TOKENS: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 31, 32, 33, 64, 512, 4096];
const MM_TOKENS: [usize; 8] = [33, 47, 48, 49, 63, 64, 512, 4096];
const MV_KERNEL: &str = "kernel_mul_mv_id_mxfp4_f32";

#[test]
fn mxfp4_expert_capabilities_are_not_dense_support() {
    for profile in PROFILES {
        for down in [false, true] {
            let shape = Shape::new(profile, down);
            for tokens in [1, 8, 32, 33, 4096] {
                let s = GgmlExpertShape {
                    n_tokens: tokens,
                    n: shape.n() as u32,
                    k: shape.k() as u32,
                    top_k: shape.top_k() as u32,
                    n_experts: shape.experts() as u32,
                    expert_stride_bytes: shape.stride() as u64,
                    ids_are_distinct_per_token: true,
                    ids_within_expert_range: true,
                };
                for schedule in SCHEDULES {
                    let request = GgmlCapabilityRequest {
                        schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
                        invocation: GgmlInvocation::ExpertAutoAllocated { shape: s },
                        ggml_type: GgmlType::MXFP4,
                        workload: GgmlWorkloadClass::Prompt,
                        routing: policy(false, schedule),
                    };
                    let auto = ggml_capability(request);
                    assert!(auto.executable, "{shape:?} {tokens}: {}", auto.diagnostic);
                    assert_eq!(
                        auto.route,
                        Some(if tokens > 32 {
                            GgmlKernelRoute::ExpertMmSimdgroup
                        } else {
                            GgmlKernelRoute::ExpertMv
                        })
                    );
                    let matrix = ggml_matrix_bytes(GgmlType::MXFP4, s.n, s.k).unwrap();
                    assert_eq!(auto.minimum_total_weight_bytes, s.n_experts as u64 * matrix);
                    for invocation in [
                        GgmlInvocation::ExpertForceMv { shape: s },
                        GgmlInvocation::ExpertPooled {
                            shape: s,
                            input_layout: GgmlExpertInputLayout::SharedPerToken,
                        },
                        GgmlInvocation::ExpertPooled {
                            shape: s,
                            input_layout: GgmlExpertInputLayout::Slotted,
                        },
                        GgmlInvocation::ExpertPooledPair { shape: s },
                        GgmlInvocation::ExpertPooledSlottedReusingSchedule { shape: s },
                    ] {
                        let c = ggml_capability(GgmlCapabilityRequest {
                            invocation,
                            ..request
                        });
                        let mm_only = matches!(
                            invocation,
                            GgmlInvocation::ExpertPooledPair { .. }
                                | GgmlInvocation::ExpertPooledSlottedReusingSchedule { .. }
                                | GgmlInvocation::ExpertPooled {
                                    input_layout: GgmlExpertInputLayout::Slotted,
                                    ..
                                }
                        );
                        assert_eq!(
                            c.executable,
                            !mm_only || tokens > 32,
                            "{invocation:?}: {}",
                            c.diagnostic
                        );
                    }
                    for invocation in [
                        GgmlInvocation::DenseAuto {
                            m: tokens,
                            n: s.n,
                            k: s.k,
                        },
                        GgmlInvocation::DenseBatchedMv {
                            batch: 2,
                            m: tokens,
                            n: s.n,
                            k: s.k,
                        },
                        GgmlInvocation::DenseBatchedMm {
                            batch: 2,
                            m: tokens,
                            n: s.n,
                            k: s.k,
                            input_layout: mlx_native::GgmlBatchedInputLayout::Contiguous,
                        },
                        GgmlInvocation::DensePerm021Bf16 {
                            m: tokens,
                            n: s.n,
                            k: s.k,
                            head_dim: 32,
                        },
                        GgmlInvocation::DenseGateUpSiluPair {
                            m: tokens,
                            n: s.n,
                            k: s.k,
                        },
                        GgmlInvocation::ExpertSwiGluDownQ4 { shape: s },
                        GgmlInvocation::EmbeddingGather {
                            n_tokens: tokens,
                            vocab_size: s.n,
                            embed_dim: s.k,
                        },
                    ] {
                        let c = ggml_capability(GgmlCapabilityRequest {
                            invocation,
                            ..request
                        });
                        assert!(
                            !c.executable,
                            "unimplemented MXFP4 operation {invocation:?}"
                        );
                        assert_eq!(c.route, None);
                        assert_eq!(c.dispatches, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn mxfp4_mv_parity() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    for profile in PROFILES {
        for down in [false, true] {
            let shape = Shape::new(profile, down);
            let weight = weights(&device, shape, 0x0662);
            for tokens in MV_TOKENS {
                let input = inputs(tokens, shape.k(), 0x1000 + tokens as u64);
                let ids = routes(shape, tokens, shape.top_k(), tokens == 31);
                let x = f32_buffer(&device, &input);
                let ids_buffer = u32_buffer(&device, &ids);
                let elements = ids.len() * shape.n();
                let out = output(&device, elements);
                execute(
                    &device,
                    &mut registry,
                    &[MV_KERNEL.into()],
                    |encoder, registry| {
                        quantized_matmul_id_ggml_mv_with_policy(
                            encoder,
                            registry,
                            &device,
                            &x,
                            &weight,
                            &ids_buffer,
                            &out,
                            &shape.params(tokens, shape.top_k()),
                            &GgmlRoutingPolicy::default(),
                        )
                        .expect("forced MXFP4 MV");
                    },
                );
                oracle(
                    &format!("mv M={tokens}"),
                    shape,
                    &weight,
                    &input,
                    &ids,
                    false,
                    read_output(&out, elements),
                    MV_BOUND,
                );
            }
        }
    }
}

#[test]
fn mxfp4_mv_rows_are_bitwise_independent() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    for profile in PROFILES {
        for down in [false, true] {
            let shape = Shape::new(profile, down);
            let weight = weights(&device, shape, 0x0662);
            let input = inputs(8, shape.k(), 0x2255);
            let ids = routes(shape, 8, shape.top_k(), false);
            let x = f32_buffer(&device, &input);
            let id_buf = u32_buffer(&device, &ids);
            let all = output(&device, ids.len() * shape.n());
            execute(
                &device,
                &mut registry,
                &[MV_KERNEL.into()],
                |encoder, registry| {
                    quantized_matmul_id_ggml_mv_with_policy(
                        encoder,
                        registry,
                        &device,
                        &x,
                        &weight,
                        &id_buf,
                        &all,
                        &shape.params(8, shape.top_k()),
                        &GgmlRoutingPolicy::default(),
                    )
                    .expect("batched MV");
                },
            );
            for token in 0..8 {
                let x = f32_buffer(&device, &input[token * shape.k()..(token + 1) * shape.k()]);
                let id_buf = u32_buffer(
                    &device,
                    &ids[token * shape.top_k()..(token + 1) * shape.top_k()],
                );
                let single = output(&device, shape.top_k() * shape.n());
                execute(
                    &device,
                    &mut registry,
                    &[MV_KERNEL.into()],
                    |encoder, registry| {
                        quantized_matmul_id_ggml_mv_with_policy(
                            encoder,
                            registry,
                            &device,
                            &x,
                            &weight,
                            &id_buf,
                            &single,
                            &shape.params(1, shape.top_k()),
                            &GgmlRoutingPolicy::default(),
                        )
                        .expect("individual token MV");
                    },
                );
                let width = shape.top_k() * shape.n();
                assert_bitwise(
                    "MV row independence",
                    read_output(&single, width),
                    &read_output(&all, ids.len() * shape.n())[token * width..(token + 1) * width],
                );
            }
        }
    }
}

fn mm_parity(tensor: bool) {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    if tensor && !tensor_available(&mut registry, &device) {
        return;
    }
    for profile in PROFILES {
        for down in [false, true] {
            let shape = Shape::new(profile, down);
            let weight = weights(&device, shape, 0x0662);
            let mut scratch = IdMmScratch::alloc(&device, shape.experts() as u32, 4096).unwrap();
            for tokens in MM_TOKENS {
                let slotted = down;
                let input = inputs(
                    if slotted {
                        tokens * shape.top_k()
                    } else {
                        tokens
                    },
                    shape.k(),
                    0x3300 + tokens as u64,
                );
                let ids = routes(shape, tokens, shape.top_k(), tokens < 64);
                let x = f32_buffer(&device, &input);
                let ids_buffer = u32_buffer(&device, &ids);
                let elements = ids.len() * shape.n();
                let mut reference: Option<mlx_native::MlxBuffer> = None;
                for schedule in SCHEDULES {
                    let out = output(&device, elements);
                    let routing = policy(tensor, schedule);
                    execute(
                        &device,
                        &mut registry,
                        &[map_name(shape.top_k(), schedule), mm_name(tensor, schedule)],
                        |encoder, registry| {
                            if slotted {
                                quantized_matmul_id_ggml_pooled_slotted_with_policy(
                                    encoder,
                                    registry,
                                    &device,
                                    &x,
                                    &weight,
                                    &ids_buffer,
                                    &out,
                                    &mut scratch,
                                    &shape.params(tokens, shape.top_k()),
                                    &routing,
                                )
                            } else {
                                quantized_matmul_id_ggml_pooled_with_policy(
                                    encoder,
                                    registry,
                                    &device,
                                    &x,
                                    &weight,
                                    &ids_buffer,
                                    &out,
                                    &mut scratch,
                                    &shape.params(tokens, shape.top_k()),
                                    &routing,
                                )
                            }
                            .expect("MXFP4 pooled MM");
                        },
                    );
                    let got = read_output(&out, elements);
                    oracle(
                        &format!("mm tensor={tensor} {schedule:?} M={tokens}"),
                        shape,
                        &weight,
                        &input,
                        &ids,
                        slotted,
                        got,
                        MM_BOUND,
                    );
                    if let Some(previous) = &reference {
                        assert_bitwise("compact/uniform MM", got, read_output(previous, elements));
                    } else {
                        reference = Some(out);
                    }
                }
            }
        }
    }
}

#[test]
fn mxfp4_mm_simdgroup_parity() {
    mm_parity(false);
}
#[test]
fn mxfp4_mm_tensor_parity() {
    mm_parity(true);
}

fn pair_parity(tensor: bool) {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    if tensor && !tensor_available(&mut registry, &device) {
        return;
    }
    for profile in PROFILES {
        let shape = Shape::new(profile, false);
        let memory = |stage: &str, tokens: usize, schedule: Option<ExpertMmSchedule>| {
            let metal = device.metal_device();
            eprintln!(
                "MXFP4_MEMORY pid={} stage={stage} profile={profile:?} tokens={tokens} schedule={schedule:?} encoded_weight_bytes_each={} allocated_bytes={} recommended_working_set_bytes={} max_buffer_bytes={}",
                std::process::id(),
                shape.bytes(),
                metal.current_allocated_size(),
                metal.recommended_max_working_set_size(),
                metal.max_buffer_length(),
            );
        };
        memory("profile_begin", 0, None);
        let gate = weights(&device, shape, 0x0662);
        let up = weights(&device, shape, 0x0663);
        memory("weights_ready", 0, None);
        for tokens in [33, 512, 4096] {
            memory("token_begin", tokens, None);
            let input = inputs(tokens, shape.k(), 0x4400);
            let ids = routes(shape, tokens, shape.top_k(), tokens == 33);
            let x = f32_buffer(&device, &input);
            let ids_buffer = u32_buffer(&device, &ids);
            let elements = ids.len() * shape.n();
            let mut scratch =
                IdMmScratch::alloc(&device, shape.experts() as u32, tokens as u32).unwrap();
            for schedule in SCHEDULES {
                memory("schedule_begin", tokens, Some(schedule));
                let a = output(&device, elements);
                let b = output(&device, elements);
                let routing = policy(tensor, schedule);
                let mm = mm_name(tensor, schedule);
                memory("pair_before", tokens, Some(schedule));
                execute(
                    &device,
                    &mut registry,
                    &[map_name(shape.top_k(), schedule), mm.clone(), mm.clone()],
                    |encoder, registry| {
                        quantized_matmul_id_ggml_pooled_pair_with_policy(
                            encoder,
                            registry,
                            &device,
                            &x,
                            &gate,
                            &up,
                            &ids_buffer,
                            &a,
                            &b,
                            &mut scratch,
                            &shape.params(tokens, shape.top_k()),
                            &routing,
                        )
                        .expect("paired gate/up");
                    },
                );
                memory("pair_complete", tokens, Some(schedule));
                for (label, weight, paired) in [("gate", &gate, &a), ("up", &up, &b)] {
                    let solo = output(&device, elements);
                    memory(&format!("solo_{label}_before"), tokens, Some(schedule));
                    execute(
                        &device,
                        &mut registry,
                        &[map_name(shape.top_k(), schedule), mm.clone()],
                        |encoder, registry| {
                            quantized_matmul_id_ggml_pooled_with_policy(
                                encoder,
                                registry,
                                &device,
                                &x,
                                weight,
                                &ids_buffer,
                                &solo,
                                &mut scratch,
                                &shape.params(tokens, shape.top_k()),
                                &routing,
                            )
                            .expect("solo projection");
                        },
                    );
                    memory(&format!("solo_{label}_complete"), tokens, Some(schedule));
                    assert_bitwise(
                        "pair/solo",
                        read_output(paired, elements),
                        read_output(&solo, elements),
                    );
                    oracle(
                        "paired CPU parity",
                        shape,
                        weight,
                        &input,
                        &ids,
                        false,
                        read_output(paired, elements),
                        MM_BOUND,
                    );
                    memory(&format!("solo_{label}_oracle_complete"), tokens, Some(schedule));
                }
            }
            memory("token_end", tokens, None);
        }
        drop(gate);
        drop(up);
        memory("profile_end", 0, None);
    }
}

#[test]
fn mxfp4_pair_simdgroup_shared_map() {
    pair_parity(false);
}
#[test]
fn mxfp4_pair_tensor_shared_map() {
    pair_parity(true);
}

#[test]
fn mxfp4_padded_stride_zero_cancellation_and_poison() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let tensor_available = tensor_available(&mut registry, &device);
    for profile in [
        DeepSeek41Shape::SyntheticMain,
        DeepSeek41Shape::SyntheticDspark,
    ] {
        let mut shape = Shape::new(profile, false);
        shape.padding = 37; // Odd byte stride: MXFP4 blocks have byte alignment.
        let weight = weights(&device, shape, 0x0662);
        let mut cancellation = weights(&device, shape, 0x0664);
        let bytes = cancellation.as_mut_slice::<u8>().unwrap();
        for expert in 0..shape.experts() {
            let start = expert * shape.stride();
            for block in bytes[start..start + shape.matrix_bytes()].chunks_exact_mut(17) {
                for j in 0..16 {
                    block[j + 1] = (j as u8) * 17;
                }
            }
        }
        for tensor in [false, true]
            .into_iter()
            .filter(|&tensor| !tensor || tensor_available)
        {
            for schedule in SCHEDULES {
                let routing = policy(tensor, schedule);
                let tokens = 49;
                for case in ["zero", "cancel", "out_of_range", "duplicate"] {
                    let active_weight = if case == "cancel" {
                        &cancellation
                    } else {
                        &weight
                    };
                    let mut input = vec![0.0; tokens * shape.k()];
                    if case != "zero" {
                        for (i, x) in input.iter_mut().enumerate() {
                            *x = if i % 32 < 16 { 1.0 } else { -1.0 };
                        }
                    }
                    let mut ids = routes(shape, tokens, shape.top_k(), true);
                    if case == "out_of_range" {
                        *ids.last_mut().unwrap() = shape.experts() as u32;
                    }
                    if case == "duplicate" {
                        ids[1] = ids[0];
                    }
                    let x = f32_buffer(&device, &input);
                    let ids_buffer = u32_buffer(&device, &ids);
                    let elements = ids.len() * shape.n();
                    let out = output(&device, elements);
                    let mut scratch =
                        IdMmScratch::alloc(&device, shape.experts() as u32, tokens as u32).unwrap();
                    execute(
                        &device,
                        &mut registry,
                        &[map_name(shape.top_k(), schedule), mm_name(tensor, schedule)],
                        |encoder, registry| {
                            quantized_matmul_id_ggml_pooled_with_policy(
                                encoder,
                                registry,
                                &device,
                                &x,
                                active_weight,
                                &ids_buffer,
                                &out,
                                &mut scratch,
                                &shape.params(tokens, shape.top_k()),
                                &routing,
                            )
                            .expect("edge MM");
                        },
                    );
                    let got = read_output(&out, elements);
                    if matches!(case, "out_of_range" | "duplicate") {
                        assert!(
                            got.iter().all(|v| v.is_nan()),
                            "invalid route must poison every output"
                        );
                    } else {
                        oracle(
                            case,
                            shape,
                            active_weight,
                            &input,
                            &ids,
                            false,
                            got,
                            MM_BOUND,
                        );
                        assert!(got.iter().all(|&v| v == 0.0), "zero or exact cancellation");
                    }
                }
            }
        }
        for case in ["zero", "cancel", "out_of_range", "duplicate"] {
            let active_weight = if case == "cancel" {
                &cancellation
            } else {
                &weight
            };
            let mut ids = routes(shape, 8, shape.top_k(), false);
            if case == "out_of_range" {
                *ids.last_mut().unwrap() = shape.experts() as u32;
            }
            if case == "duplicate" {
                ids[1] = ids[0];
            }
            let input = if case == "zero" {
                vec![0.0; 8 * shape.k()]
            } else if case == "cancel" {
                (0..8 * shape.k())
                    .map(|i| if i % 32 < 16 { 1.0 } else { -1.0 })
                    .collect()
            } else {
                inputs(8, shape.k(), 0x5511)
            };
            let x = f32_buffer(&device, &input);
            let id_buf = u32_buffer(&device, &ids);
            let elements = ids.len() * shape.n();
            let out = output(&device, elements);
            execute(
                &device,
                &mut registry,
                &[MV_KERNEL.into()],
                |encoder, registry| {
                    quantized_matmul_id_ggml_mv_with_policy(
                        encoder,
                        registry,
                        &device,
                        &x,
                        active_weight,
                        &id_buf,
                        &out,
                        &shape.params(8, shape.top_k()),
                        &GgmlRoutingPolicy::default(),
                    )
                    .expect("MV edge case");
                },
            );
            let got = read_output(&out, elements);
            let valid_rows = ids.len() - usize::from(case == "out_of_range");
            oracle(
                case,
                shape,
                active_weight,
                &input,
                &ids[..valid_rows],
                false,
                &got[..valid_rows * shape.n()],
                MV_BOUND,
            );
            if case == "out_of_range" {
                assert!(got[valid_rows * shape.n()..].iter().all(|v| v.is_nan()));
            } else if matches!(case, "zero" | "cancel") {
                assert!(got.iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[test]
fn mxfp4_slotted_schedule_reuse_and_half_tiles() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let tensor_available = tensor_available(&mut registry, &device);
    for profile in [
        DeepSeek41Shape::SyntheticMain,
        DeepSeek41Shape::SyntheticDspark,
    ] {
        let gate_shape = Shape::new(profile, false);
        let down_shape = Shape::new(profile, true);
        let gate_weight = weights(&device, gate_shape, 0x6621);
        let down_weight = weights(&device, down_shape, 0x6622);
        for tensor in [false, true]
            .into_iter()
            .filter(|&tensor| !tensor || tensor_available)
        {
            for schedule in SCHEDULES {
                for tokens in [33, 47, 48, 49, 63, 64] {
                    let ids = routes(gate_shape, tokens, gate_shape.top_k(), true);
                    let id_buf = u32_buffer(&device, &ids);
                    let gate_input = f32_buffer(&device, &inputs(tokens, gate_shape.k(), 0x6623));
                    let down_input = inputs(ids.len(), down_shape.k(), 0x6624);
                    let down_buf = f32_buffer(&device, &down_input);
                    let gate_out = output(&device, ids.len() * gate_shape.n());
                    let elements = ids.len() * down_shape.n();
                    let reuse = output(&device, elements);
                    let fresh = output(&device, elements);
                    let flat = output(&device, elements);
                    let mut scratch =
                        IdMmScratch::alloc(&device, gate_shape.experts() as u32, ids.len() as u32)
                            .unwrap();
                    let routing = policy(tensor, schedule);
                    let mm = mm_name(tensor, schedule);
                    execute(
                        &device,
                        &mut registry,
                        &[
                            map_name(gate_shape.top_k(), schedule),
                            mm.clone(),
                            mm.clone(),
                        ],
                        |encoder, registry| {
                            quantized_matmul_id_ggml_pooled_with_policy(
                                encoder,
                                registry,
                                &device,
                                &gate_input,
                                &gate_weight,
                                &id_buf,
                                &gate_out,
                                &mut scratch,
                                &gate_shape.params(tokens, gate_shape.top_k()),
                                &routing,
                            )
                            .unwrap();
                            encoder.memory_barrier();
                            quantized_matmul_id_ggml_pooled_slotted_reusing_schedule_with_policy(
                                encoder,
                                registry,
                                &device,
                                &down_buf,
                                &down_weight,
                                &id_buf,
                                &reuse,
                                &mut scratch,
                                &down_shape.params(tokens, down_shape.top_k()),
                                &routing,
                            )
                            .expect("reuse routing across projection dimensions");
                        },
                    );
                    execute(
                        &device,
                        &mut registry,
                        &[map_name(down_shape.top_k(), schedule), mm.clone()],
                        |encoder, registry| {
                            quantized_matmul_id_ggml_pooled_slotted_with_policy(
                                encoder,
                                registry,
                                &device,
                                &down_buf,
                                &down_weight,
                                &id_buf,
                                &fresh,
                                &mut scratch,
                                &down_shape.params(tokens, down_shape.top_k()),
                                &routing,
                            )
                            .unwrap();
                        },
                    );
                    assert_bitwise(
                        "schedule reuse/fresh",
                        read_output(&reuse, elements),
                        read_output(&fresh, elements),
                    );
                    execute(
                        &device,
                        &mut registry,
                        &[map_name(1, schedule), mm.clone()],
                        |encoder, registry| {
                            quantized_matmul_id_ggml_pooled_with_policy(
                                encoder,
                                registry,
                                &device,
                                &down_buf,
                                &down_weight,
                                &id_buf,
                                &flat,
                                &mut scratch,
                                &down_shape.params(ids.len(), 1),
                                &routing,
                            )
                            .unwrap();
                        },
                    );
                    assert_bitwise(
                        "slotted/flattened",
                        read_output(&fresh, elements),
                        read_output(&flat, elements),
                    );
                    oracle(
                        "reused slotted down",
                        down_shape,
                        &down_weight,
                        &down_input,
                        &ids,
                        true,
                        read_output(&reuse, elements),
                        MM_BOUND,
                    );
                    for half_tile_skip in [HalfTileSkip::Disabled, HalfTileSkip::Forced] {
                        let out = output(&device, elements);
                        execute(
                            &device,
                            &mut registry,
                            &[map_name(down_shape.top_k(), schedule), mm.clone()],
                            |encoder, registry| {
                                dispatch_id_mm_pooled_with_options_for_test(
                                    encoder,
                                    registry,
                                    &device,
                                    &down_buf,
                                    &down_weight,
                                    &id_buf,
                                    &out,
                                    &mut scratch,
                                    &down_shape.params(tokens, down_shape.top_k()),
                                    true,
                                    false,
                                    &routing,
                                    IdMmScheduleOptions {
                                        schedule,
                                        half_tile_skip,
                                    },
                                )
                                .unwrap();
                            },
                        );
                        assert_bitwise(
                            "half tile/full body",
                            read_output(&fresh, elements),
                            read_output(&out, elements),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn mxfp4_rejects_wrong_native_dtypes_before_encoding() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let shape = Shape::new(DeepSeek41Shape::SyntheticDspark, false);
    let weight = weights(&device, shape, 0x6621);
    let input = device
        .alloc_buffer(33 * shape.k() * 4, DType::U8, vec![33 * shape.k() * 4])
        .unwrap();
    let ids = u32_buffer(&device, &routes(shape, 33, shape.top_k(), false));
    let out = output(&device, 33 * shape.top_k() * shape.n());
    let mut scratch = IdMmScratch::alloc(&device, shape.experts() as u32, 33).unwrap();
    let mut encoder = device.command_encoder().unwrap();
    encoder.start_capture();
    let params = shape.params(33, shape.top_k());
    let routing = GgmlRoutingPolicy::default();
    assert!(quantized_matmul_id_ggml_with_policy(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &weight,
        &ids,
        &out,
        &params,
        &routing
    )
    .is_err());
    assert!(quantized_matmul_id_ggml_mv_with_policy(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &weight,
        &ids,
        &out,
        &params,
        &routing
    )
    .is_err());
    assert!(quantized_matmul_id_ggml_pooled_with_policy(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &weight,
        &ids,
        &out,
        &mut scratch,
        &params,
        &routing
    )
    .is_err());
    assert!(quantized_matmul_id_ggml_pooled_slotted_with_policy(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &weight,
        &ids,
        &out,
        &mut scratch,
        &params,
        &routing
    )
    .is_err());
    let other = output(&device, 33 * shape.top_k() * shape.n());
    assert!(quantized_matmul_id_ggml_pooled_pair_with_policy(
        &mut encoder,
        &mut registry,
        &device,
        &input,
        &weight,
        &weight,
        &ids,
        &out,
        &other,
        &mut scratch,
        &params,
        &routing
    )
    .is_err());
    assert!(
        quantized_matmul_id_ggml_pooled_slotted_reusing_schedule_with_policy(
            &mut encoder,
            &mut registry,
            &device,
            &input,
            &weight,
            &ids,
            &out,
            &mut scratch,
            &params,
            &routing
        )
        .is_err()
    );
    assert!(
        encoder.take_capture().unwrap().is_empty(),
        "rejected calls encoded GPU work"
    );
}

#[test]
fn mxfp4_auto_matches_explicit_routes() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let tensor_available = tensor_available(&mut registry, &device);
    for profile in [
        DeepSeek41Shape::SyntheticMain,
        DeepSeek41Shape::SyntheticDspark,
    ] {
        let shape = Shape::new(profile, false);
        let weight = weights(&device, shape, 0x8801);
        let mut scratch = IdMmScratch::alloc(&device, shape.experts() as u32, 512).unwrap();
        for tokens in [1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33, 64, 512] {
            let input = f32_buffer(&device, &inputs(tokens, shape.k(), 0x8802));
            let ids = u32_buffer(&device, &routes(shape, tokens, shape.top_k(), false));
            let elements = tokens * shape.top_k() * shape.n();
            let params = shape.params(tokens, shape.top_k());
            for tensor in [false, true]
                .into_iter()
                .filter(|&tensor| !tensor || tensor_available)
            {
                for schedule in SCHEDULES {
                    let routing = policy(tensor, schedule);
                    let expected = if tokens > 32 {
                        vec![map_name(shape.top_k(), schedule), mm_name(tensor, schedule)]
                    } else {
                        vec![MV_KERNEL.into()]
                    };
                    let auto = output(&device, elements);
                    let explicit = output(&device, elements);
                    execute(&device, &mut registry, &expected, |encoder, registry| {
                        quantized_matmul_id_ggml_with_policy(
                            encoder, registry, &device, &input, &weight, &ids, &auto, &params,
                            &routing,
                        )
                        .unwrap();
                    });
                    execute(&device, &mut registry, &expected, |encoder, registry| {
                        if tokens > 32 {
                            quantized_matmul_id_ggml_pooled_with_policy(
                                encoder,
                                registry,
                                &device,
                                &input,
                                &weight,
                                &ids,
                                &explicit,
                                &mut scratch,
                                &params,
                                &routing,
                            )
                        } else {
                            quantized_matmul_id_ggml_mv_with_policy(
                                encoder, registry, &device, &input, &weight, &ids, &explicit,
                                &params, &routing,
                            )
                        }
                        .unwrap();
                    });
                    assert_bitwise(
                        "auto/explicit",
                        read_output(&auto, elements),
                        read_output(&explicit, elements),
                    );
                }
            }
        }
    }
}

#[test]
fn mxfp4_mv_flattened_down_parity() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    for profile in PROFILES {
        let shape = Shape::new(profile, true);
        let weight = weights(&device, shape, 0x9901);
        for tokens in 1..=8 {
            let rows = tokens * shape.top_k();
            let input = inputs(rows, shape.k(), 0x9902);
            let ids = routes(shape, tokens, shape.top_k(), false);
            let x = f32_buffer(&device, &input);
            let ids_buffer = u32_buffer(&device, &ids);
            let elements = rows * shape.n();
            let out = output(&device, elements);
            execute(
                &device,
                &mut registry,
                &[MV_KERNEL.into()],
                |encoder, registry| {
                    quantized_matmul_id_ggml_mv_with_policy(
                        encoder,
                        registry,
                        &device,
                        &x,
                        &weight,
                        &ids_buffer,
                        &out,
                        &shape.params(rows, 1),
                        &GgmlRoutingPolicy::default(),
                    )
                    .unwrap();
                },
            );
            oracle(
                "flattened MV down",
                shape,
                &weight,
                &input,
                &ids,
                true,
                read_output(&out, elements),
                MV_BOUND,
            );
        }
    }
}

#[test]
fn mxfp4_hosted_tensor_allowance_is_explicit() {
    const MODE: &str = "MLX_TEST_MXFP4_TENSOR_POLICY";
    if let Ok(mode) = std::env::var(MODE) {
        let device = MlxDevice::new().expect("Metal device");
        let mut registry = KernelRegistry::new();
        if mode == "broken" {
            registry.register_source(
                "kernel_mul_mm_id_q4_0_tensor_f32",
                "deliberately invalid Metal source",
            );
            let _ = tensor_available(&mut registry, &device);
            panic!("broken tensor probe was accepted");
        }
        registry
            .simulate_missing_tensor_header()
            .expect("missing-header fixture");
        assert!(!tensor_available(&mut registry, &device));
        assert_eq!(mode, "allowed", "missing tensor API did not require opt-in");

        // The allowance must retain real simdgroup work, not skip the whole
        // mixed-path test when only tensor pipelines are unavailable.
        let shape = Shape::new(DeepSeek41Shape::SyntheticDspark, false);
        let weight = weights(&device, shape, 0x0663);
        let values = inputs(33, shape.k(), 0x0664);
        let input = f32_buffer(&device, &values);
        let ids = routes(shape, 33, shape.top_k(), false);
        let id_buffer = u32_buffer(&device, &ids);
        let elements = ids.len() * shape.n();
        let out = output(&device, elements);
        let mut scratch = IdMmScratch::alloc(&device, shape.experts() as u32, 33).unwrap();
        execute(
            &device,
            &mut registry,
            &[
                map_name(shape.top_k(), mlx_native::ExpertMmSchedule::UniformGrid),
                mm_name(false, mlx_native::ExpertMmSchedule::UniformGrid),
            ],
            |encoder, registry| {
                quantized_matmul_id_ggml_pooled_with_policy(
                    encoder,
                    registry,
                    &device,
                    &input,
                    &weight,
                    &id_buffer,
                    &out,
                    &mut scratch,
                    &shape.params(33, shape.top_k()),
                    &policy(false, mlx_native::ExpertMmSchedule::UniformGrid),
                )
                .unwrap();
            },
        );
        oracle(
            "hosted simdgroup continuation",
            shape,
            &weight,
            &values,
            &ids,
            false,
            read_output(&out, elements),
            MM_BOUND,
        );
        return;
    }

    let run = |mode: &str, allow: bool| {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "mxfp4_hosted_tensor_allowance_is_explicit",
                "--nocapture",
            ])
            .env(MODE, mode)
            .env_remove("MLX_MM_ID_TEST_ALLOW_NO_TENSOR");
        if allow {
            child.env("MLX_MM_ID_TEST_ALLOW_NO_TENSOR", "1");
        }
        child.output().expect("isolated tensor-policy consumer")
    };
    let allowed = run("allowed", true);
    assert!(
        allowed.status.success(),
        "{}",
        String::from_utf8_lossy(&allowed.stderr)
    );
    assert!(String::from_utf8_lossy(&allowed.stderr).contains("RECORDED SKIP: MXFP4"));
    let denied = run("denied", false);
    assert!(!denied.status.success());
    assert!(
        String::from_utf8_lossy(&denied.stderr).contains("set MLX_MM_ID_TEST_ALLOW_NO_TENSOR=1")
    );
    let device = MlxDevice::new().expect("Metal device");
    if device
        .metal_device()
        .supports_family(metal::MTLGPUFamily::Metal4)
    {
        let broken = run("broken", true);
        assert!(!broken.status.success());
        assert!(
            String::from_utf8_lossy(&broken.stderr).contains("unexpected tensor probe failure:")
        );
        assert!(!String::from_utf8_lossy(&broken.stderr).contains("RECORDED SKIP: MXFP4"));
    } else {
        eprintln!(
            "RECORDED SKIP: arbitrary compiler-fault classification requires a Metal 4 device"
        );
    }
}
