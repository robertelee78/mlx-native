//! Parent-scheduled, model-free served-shape measurements. Run only explicitly:
//! cargo test --release --locked --test mxfp4_expert_microbench -- --ignored --nocapture --test-threads=1
#[path = "support/mxfp4_expert.rs"]
mod support;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::{
    quantized_matmul_id_ggml_mv_with_policy, quantized_matmul_id_ggml_pooled_pair_with_policy,
    quantized_matmul_id_ggml_pooled_slotted_with_policy, CommandEncoder, ExpertMmSchedule,
    GgmlRoutingPolicy, IdMmScratch, KernelRegistry, MlxDevice,
};
use serde_json::json;
use std::time::Instant;
use support::*;

fn measure(device: &MlxDevice, mut encode: impl FnMut(&mut CommandEncoder)) -> Vec<f64> {
    for _ in 0..5 {
        let mut encoder = device.command_encoder().unwrap();
        encode(&mut encoder);
        encoder.commit_and_wait().expect("completed warmup");
    }
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let mut encoder = device.command_encoder().unwrap();
        let started = Instant::now();
        for _ in 0..4 {
            encode(&mut encoder);
            encoder.memory_barrier();
        }
        encoder.commit_and_wait().expect("completed sample");
        samples.push(started.elapsed().as_secs_f64() * 1e6 / 4.0);
    }
    samples
}

fn report(
    device: &MlxDevice,
    registry: &KernelRegistry,
    shape: Shape,
    operation: &str,
    tokens: usize,
    tensor: bool,
    schedule: ExpertMmSchedule,
    mut samples: Vec<f64>,
) {
    samples.sort_by(f64::total_cmp);
    let kernel = if operation.starts_with("mv") {
        "kernel_mul_mv_id_mxfp4_f32".into()
    } else {
        mm_name(tensor, schedule)
    };
    println!(
        "MXFP4_MICROBENCH {}",
        json!({
            "schema":"adr066-n2-served-microbench-v1",
            "crate_version":env!("CARGO_PKG_VERSION"),
            "device":device.name(),"registry_id":device.registry_id(),
            "profile":format!("{:?}",shape.profile),"operation":operation,
            "n":shape.n(),"k":shape.k(),"experts":shape.experts(),"top_k":shape.top_k(),
            "tokens":tokens,"routed_rows":tokens*shape.top_k(),
            "tensor":tensor,"schedule":schedule,
            "warmups":5,"samples":5,"calls_per_sample":4,
            "kernel_dispatches_per_call":if operation.starts_with("mv") { 1 }
                else if operation == "mm_paired_gate_up" { 3 } else { 2 },
            "timing":"host wall microseconds per completed call (including encoding, barriers and amortized commit/wait)",
            "median_us":samples[2],"min_us":samples[0],"max_us":samples[4],"samples_us":samples,
            "kernel_identity":registry.pipeline_identity(&kernel).unwrap(),
            "map_identity":if operation.starts_with("mv") { None }
                else { Some(registry.pipeline_identity(&map_name(shape.top_k(),schedule)).unwrap()) }
        })
    );
}

#[test]
#[ignore = "Reserved parent hardware window; full served shapes, no model"]
fn mxfp4_served_shape_microbench() {
    let device = MlxDevice::new().expect("Metal device");
    let mut registry = KernelRegistry::new();
    let tensor_available = tensor_available(&mut registry, &device);
    for profile in [DeepSeek41Shape::Main, DeepSeek41Shape::Dspark] {
        {
            let shape = Shape::new(profile, false);
            let gate = weights(&device, shape, 0x7701);
            let up = weights(&device, shape, 0x7702);
            for tokens in [1, 2, 4] {
                let input = f32_buffer(&device, &inputs(tokens, shape.k(), 0x7703));
                let ids = u32_buffer(&device, &routes(shape, tokens, shape.top_k(), false));
                let out = output(&device, tokens * shape.top_k() * shape.n());
                let params = shape.params(tokens, shape.top_k());
                let routing = GgmlRoutingPolicy::default();
                execute(
                    &device,
                    &mut registry,
                    &["kernel_mul_mv_id_mxfp4_f32".into()],
                    |encoder, registry| {
                        quantized_matmul_id_ggml_mv_with_policy(
                            encoder, registry, &device, &input, &gate, &ids, &out, &params,
                            &routing,
                        )
                        .unwrap();
                    },
                );
                let samples = measure(&device, |encoder| {
                    quantized_matmul_id_ggml_mv_with_policy(
                        encoder,
                        &mut registry,
                        &device,
                        &input,
                        &gate,
                        &ids,
                        &out,
                        &params,
                        &routing,
                    )
                    .unwrap();
                });
                report(
                    &device,
                    &registry,
                    shape,
                    "mv_gate_or_up",
                    tokens,
                    false,
                    routing.expert_mm_schedule,
                    samples,
                );
                assert!(read_output(&out, tokens * shape.top_k() * shape.n())
                    .iter()
                    .all(|x| x.is_finite()));
            }
            for tokens in [512, 4096] {
                let input = f32_buffer(&device, &inputs(tokens, shape.k(), 0x7703));
                let ids = u32_buffer(&device, &routes(shape, tokens, shape.top_k(), false));
                let elements = tokens * shape.top_k() * shape.n();
                let gate_out = output(&device, elements);
                let up_out = output(&device, elements);
                let params = shape.params(tokens, shape.top_k());
                let mut scratch =
                    IdMmScratch::alloc(&device, shape.experts() as u32, tokens as u32).unwrap();
                for tensor in [false, true]
                    .into_iter()
                    .filter(|&tensor| !tensor || tensor_available)
                {
                    for schedule in SCHEDULES {
                        let routing = policy(tensor, schedule);
                        let mm = mm_name(tensor, schedule);
                        execute(
                            &device,
                            &mut registry,
                            &[map_name(shape.top_k(), schedule), mm.clone(), mm],
                            |encoder, registry| {
                                quantized_matmul_id_ggml_pooled_pair_with_policy(
                                    encoder,
                                    registry,
                                    &device,
                                    &input,
                                    &gate,
                                    &up,
                                    &ids,
                                    &gate_out,
                                    &up_out,
                                    &mut scratch,
                                    &params,
                                    &routing,
                                )
                                .unwrap();
                            },
                        );
                        let samples = measure(&device, |encoder| {
                            quantized_matmul_id_ggml_pooled_pair_with_policy(
                                encoder,
                                &mut registry,
                                &device,
                                &input,
                                &gate,
                                &up,
                                &ids,
                                &gate_out,
                                &up_out,
                                &mut scratch,
                                &params,
                                &routing,
                            )
                            .unwrap();
                        });
                        report(
                            &device,
                            &registry,
                            shape,
                            "mm_paired_gate_up",
                            tokens,
                            tensor,
                            schedule,
                            samples,
                        );
                        assert!(read_output(&gate_out, elements)
                            .iter()
                            .all(|x| x.is_finite()));
                        assert!(read_output(&up_out, elements).iter().all(|x| x.is_finite()));
                    }
                }
            }
        }
        let shape = Shape::new(profile, true);
        let weight = weights(&device, shape, 0x7704);
        for tokens in [1, 2, 4] {
            let rows = tokens * shape.top_k();
            let input = f32_buffer(&device, &inputs(rows, shape.k(), 0x7705));
            let ids = u32_buffer(&device, &routes(shape, tokens, shape.top_k(), false));
            let out = output(&device, rows * shape.n());
            let params = shape.params(rows, 1);
            let routing = GgmlRoutingPolicy::default();
            execute(
                &device,
                &mut registry,
                &["kernel_mul_mv_id_mxfp4_f32".into()],
                |encoder, registry| {
                    quantized_matmul_id_ggml_mv_with_policy(
                        encoder, registry, &device, &input, &weight, &ids, &out, &params, &routing,
                    )
                    .unwrap();
                },
            );
            let samples = measure(&device, |encoder| {
                quantized_matmul_id_ggml_mv_with_policy(
                    encoder,
                    &mut registry,
                    &device,
                    &input,
                    &weight,
                    &ids,
                    &out,
                    &params,
                    &routing,
                )
                .unwrap();
            });
            report(
                &device,
                &registry,
                shape,
                "mv_down_flattened",
                tokens,
                false,
                routing.expert_mm_schedule,
                samples,
            );
            assert!(read_output(&out, rows * shape.n())
                .iter()
                .all(|x| x.is_finite()));
        }
        for tokens in [512, 4096] {
            let rows = tokens * shape.top_k();
            let input = f32_buffer(&device, &inputs(rows, shape.k(), 0x7705));
            let ids = u32_buffer(&device, &routes(shape, tokens, shape.top_k(), false));
            let out = output(&device, rows * shape.n());
            let params = shape.params(tokens, shape.top_k());
            let mut scratch =
                IdMmScratch::alloc(&device, shape.experts() as u32, tokens as u32).unwrap();
            for tensor in [false, true]
                .into_iter()
                .filter(|&tensor| !tensor || tensor_available)
            {
                for schedule in SCHEDULES {
                    let routing = policy(tensor, schedule);
                    execute(
                        &device,
                        &mut registry,
                        &[map_name(shape.top_k(), schedule), mm_name(tensor, schedule)],
                        |encoder, registry| {
                            quantized_matmul_id_ggml_pooled_slotted_with_policy(
                                encoder,
                                registry,
                                &device,
                                &input,
                                &weight,
                                &ids,
                                &out,
                                &mut scratch,
                                &params,
                                &routing,
                            )
                            .unwrap();
                        },
                    );
                    let samples = measure(&device, |encoder| {
                        quantized_matmul_id_ggml_pooled_slotted_with_policy(
                            encoder,
                            &mut registry,
                            &device,
                            &input,
                            &weight,
                            &ids,
                            &out,
                            &mut scratch,
                            &params,
                            &routing,
                        )
                        .unwrap();
                    });
                    report(
                        &device,
                        &registry,
                        shape,
                        "mm_slotted_down",
                        tokens,
                        tensor,
                        schedule,
                        samples,
                    );
                    assert!(read_output(&out, rows * shape.n())
                        .iter()
                        .all(|x| x.is_finite()));
                }
            }
        }
    }
}
