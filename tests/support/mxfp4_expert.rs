#![allow(dead_code)]

#[path = "deepseek_expert.rs"]
mod existing;
#[path = "expert_source_inputs.rs"]
mod source_inputs;

pub use existing::{
    assert_bitwise, f32_buffer, inputs, sample_columns, sample_rows, u32_buffer, Rng,
};
use mlx_native::gguf::test_only_dequantize;
use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::{
    CapturedNode, CommandEncoder, ComputeGraph, DType, DispatchKind, ExpertMmSchedule,
    GgmlQuantizedMatmulIdParams, GgmlRoutingPolicy, GgmlTensorMmPreference, GgmlType,
    KernelPipelineOrigin, KernelRegistry, MlxBuffer, MlxDevice,
};
use sha2::{Digest, Sha256};

pub const MV_BOUND: f64 = 0.0003053;
pub const MM_BOUND: f64 = 0.002;
pub const PROFILES: [DeepSeek41Shape; 4] = [
    DeepSeek41Shape::Main,
    DeepSeek41Shape::Dspark,
    DeepSeek41Shape::SyntheticMain,
    DeepSeek41Shape::SyntheticDspark,
];
pub const SCHEDULES: [ExpertMmSchedule; 2] = [
    ExpertMmSchedule::UniformGrid,
    ExpertMmSchedule::CompactTiles,
];

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub profile: DeepSeek41Shape,
    pub down: bool,
    pub padding: usize,
}

impl Shape {
    pub fn new(profile: DeepSeek41Shape, down: bool) -> Self {
        Self {
            profile,
            down,
            padding: 0,
        }
    }
    pub fn n(self) -> usize {
        if self.down {
            self.profile.hidden_dim()
        } else {
            self.profile.intermediate_dim()
        }
    }
    pub fn k(self) -> usize {
        if self.down {
            self.profile.intermediate_dim()
        } else {
            self.profile.hidden_dim()
        }
    }
    pub fn experts(self) -> usize {
        self.profile.experts()
    }
    pub fn top_k(self) -> usize {
        self.profile.top_k()
    }
    pub fn row_bytes(self) -> usize {
        self.k() / 32 * 17
    }
    pub fn matrix_bytes(self) -> usize {
        self.n() * self.row_bytes()
    }
    pub fn stride(self) -> usize {
        self.matrix_bytes() + self.padding
    }
    pub fn bytes(self) -> usize {
        (self.experts() - 1) * self.stride() + self.matrix_bytes()
    }
    pub fn params(self, tokens: usize, top_k: usize) -> GgmlQuantizedMatmulIdParams {
        GgmlQuantizedMatmulIdParams {
            n_tokens: tokens as u32,
            top_k: top_k as u32,
            n: self.n() as u32,
            k: self.k() as u32,
            n_experts: self.experts() as u32,
            expert_stride: self.stride() as u64,
            ggml_type: GgmlType::MXFP4,
        }
    }
}

pub fn weights(device: &MlxDevice, shape: Shape, seed: u64) -> MlxBuffer {
    let mut buffer = device
        .alloc_buffer(shape.bytes(), DType::U8, vec![shape.bytes()])
        .expect("expert weight buffer");
    let bytes = buffer.as_mut_slice::<u8>().expect("weight bytes");
    let mut rng = Rng::new(seed);
    for expert in 0..shape.experts() {
        let start = expert * shape.stride();
        if expert > 0 {
            bytes[start - shape.padding..start].fill(0xa5);
        }
        for (index, block) in bytes[start..start + shape.matrix_bytes()]
            .chunks_exact_mut(17)
            .enumerate()
        {
            block[0] = 118 + (rng.next_u64() & 7) as u8;
            block[1..9].copy_from_slice(&rng.next_u64().to_le_bytes());
            block[9..17].copy_from_slice(&rng.next_u64().to_le_bytes());
            // Every output row exercises all codes and distinct low/high halves.
            if index % (shape.k() / 32) == 0 {
                for j in 0..16 {
                    block[j + 1] = j as u8 | ((15 - j) as u8) << 4;
                }
            }
        }
    }
    buffer
}

pub fn routes(shape: Shape, tokens: usize, top_k: usize, hot: bool) -> Vec<u32> {
    (0..tokens)
        .flat_map(|token| {
            (0..top_k).map(move |slot| {
                // Consecutive distinct experts wrap through zero and the final expert.
                let expert = if hot {
                    shape.experts() - 1 - slot
                } else {
                    (token * 37 + shape.experts() - 1 + slot) % shape.experts()
                };
                expert as u32
            })
        })
        .collect()
}

pub fn policy(tensor: bool, schedule: ExpertMmSchedule) -> GgmlRoutingPolicy {
    GgmlRoutingPolicy {
        expert_tensor_mm: if tensor {
            GgmlTensorMmPreference::AutoProbe
        } else {
            GgmlTensorMmPreference::ForceSimd
        },
        expert_mm_schedule: schedule,
        ..GgmlRoutingPolicy::default()
    }
}

pub fn output(device: &MlxDevice, elements: usize) -> MlxBuffer {
    let mut buffer = device
        .alloc_buffer((elements + 8) * 4, DType::F32, vec![elements + 8])
        .expect("guarded output");
    buffer
        .as_mut_slice::<f32>()
        .expect("output")
        .fill(f32::from_bits(0x7fc0_0662));
    buffer
}

pub fn read_output(buffer: &MlxBuffer, elements: usize) -> &[f32] {
    let values = buffer.as_slice::<f32>().expect("output readback");
    assert!(
        values[elements..]
            .iter()
            .all(|v| v.to_bits() == 0x7fc0_0662),
        "output guard overwritten"
    );
    &values[..elements]
}

pub fn map_name(top_k: usize, schedule: ExpertMmSchedule) -> String {
    format!(
        "kernel_mul_mm_id_map0{}_ne20_{top_k}",
        if schedule == ExpertMmSchedule::CompactTiles {
            "c"
        } else {
            ""
        }
    )
}

pub fn mm_name(tensor: bool, schedule: ExpertMmSchedule) -> String {
    format!(
        "kernel_mul_mm_id_mxfp4{}_{suffix}",
        if tensor { "_tensor" } else { "" },
        suffix = if schedule == ExpertMmSchedule::CompactTiles {
            "f32_c"
        } else {
            "f32"
        }
    )
}

pub fn tensor_available(registry: &mut KernelRegistry, device: &MlxDevice) -> bool {
    // Inspect the real auto-probed expert route. Only production-classified
    // unavailability permits its simdgroup fallback; compiler faults remain
    // errors instead of being hidden by get_pipeline(...).is_ok().
    let k = GgmlType::MXFP4.block_values() as usize;
    let weight_bytes = 64 * GgmlType::MXFP4.block_bytes() as usize;
    let input = f32_buffer(device, &vec![0.0; 33 * k]);
    let weight = device
        .alloc_buffer(weight_bytes, DType::U8, vec![weight_bytes])
        .unwrap();
    let ids = u32_buffer(device, &vec![0; 33]);
    let out = output(device, 33 * 64);
    let params = GgmlQuantizedMatmulIdParams {
        n_tokens: 33,
        top_k: 1,
        n: 64,
        k: k as u32,
        n_experts: 1,
        expert_stride: weight_bytes as u64,
        ggml_type: GgmlType::MXFP4,
    };
    let mut encoder = device.command_encoder().expect("tensor probe encoder");
    encoder.start_capture();
    let result = mlx_native::quantized_matmul_id_ggml_with_policy(
        &mut encoder,
        registry,
        device,
        &input,
        &weight,
        &ids,
        &out,
        &params,
        &policy(true, ExpertMmSchedule::UniformGrid),
    );
    let nodes = encoder.take_capture().expect("tensor probe capture");
    let available = match result {
        Ok(()) => {
            let has_kernel =
                |name: &str| {
                    nodes.iter().any(|node| matches!(
                node, CapturedNode::Dispatch { pipeline, .. } if pipeline.label() == name
            ))
                };
            let tensor = has_kernel("kernel_mul_mm_id_mxfp4_tensor_f32");
            assert!(
                tensor || has_kernel("kernel_mul_mm_id_mxfp4_f32"),
                "tensor probe did not select an expert MM route"
            );
            tensor
        }
        Err(mlx_native::MlxError::Unavailable { .. }) => false,
        Err(error) => panic!("unexpected tensor probe failure: {error}"),
    };
    if !available {
        assert!(
            std::env::var("MLX_MM_ID_TEST_ALLOW_NO_TENSOR").as_deref() == Ok("1"),
            "tensor mm_id unavailable on {}: set MLX_MM_ID_TEST_ALLOW_NO_TENSOR=1 to run the simdgroup path only",
            device.name(),
        );
        eprintln!("RECORDED SKIP: MXFP4 tensor mm_id unavailable; simdgroup and MV remain covered");
    }
    available
}

fn assert_origin(registry: &KernelRegistry, name: &str) {
    let identity = registry.pipeline_identity(name).expect("pipeline identity");
    let runtime = std::env::var("MLX_PRECOMPILED_METALLIB")
        .is_ok_and(|v| matches!(v.as_str(), "0" | "false" | "off"));
    assert_eq!(
        identity.origin,
        if runtime {
            KernelPipelineOrigin::RuntimeSource
        } else {
            KernelPipelineOrigin::PrecompiledMetallib
        },
        "{name} library origin"
    );
    if runtime {
        let source = if name.contains("_mv_id_") {
            source_inputs::EXPERT_MV_SOURCE
        } else if name.contains("_tensor_") {
            source_inputs::EXPERT_TENSOR_MM_SOURCE
        } else {
            source_inputs::EXPERT_MM_SOURCE
        };
        let digest = format!("{:x}", Sha256::digest(source.as_bytes()));
        assert_eq!(
            identity.runtime_source_sha256.as_deref(),
            Some(digest.as_str()),
            "{name} compiler input"
        );
    } else {
        assert!(
            identity.embedded_metallib_sha256.is_some(),
            "{name} embedded identity"
        );
    }
}

/// Inspect the exact production capture, then replay those same nodes and complete
/// the command buffer before any output is read. Capture alone is not execution.
pub fn execute(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    expected: &[String],
    encode: impl FnOnce(&mut CommandEncoder, &mut KernelRegistry),
) {
    let mut encoder = device.command_encoder().expect("encoder");
    encoder.start_capture();
    encode(&mut encoder, registry);
    let nodes = encoder.take_capture().expect("captured operation");
    let mut names = Vec::new();
    for node in &nodes {
        if let CapturedNode::Dispatch {
            pipeline,
            dispatch_kind,
            threads_per_threadgroup,
            threadgroup_memory,
            ..
        } = node
        {
            let name = pipeline.label();
            // Windows with many rows per expert run in tall tiles on the M5
            // family: an F16 copy of the input, then the tall kernel.
            if name == "kernel_mul_mm_id_rows_half" {
                continue;
            }
            assert_origin(registry, name);
            names.push(name.replace("_tensor_f32_tall", "_tensor_f32_c"));
            assert_eq!(*dispatch_kind, DispatchKind::ThreadGroups);
            let threads = [
                threads_per_threadgroup.width,
                threads_per_threadgroup.height,
                threads_per_threadgroup.depth,
            ];
            if name == "kernel_mul_mv_id_mxfp4_f32" {
                assert_eq!(threads, [8, 8, 1]);
                assert!(threadgroup_memory.is_empty());
            } else if name == "kernel_mul_mm_id_mxfp4_tensor_f32_tall" {
                assert_eq!(threads, [256, 1, 1]);
            } else if name.starts_with("kernel_mul_mm_id_mxfp4") {
                assert_eq!(threads, [128, 1, 1]);
                assert_eq!(threadgroup_memory.as_slice(), [(0, 8192)]);
            }
        }
    }
    assert_eq!(
        names.as_slice(),
        expected,
        "exact expert route and shared-map count"
    );
    ComputeGraph::from_nodes(nodes).encode_sequential(&mut encoder);
    encoder
        .commit_and_wait()
        .expect("completed captured expert operation");
}

pub fn oracle(
    label: &str,
    shape: Shape,
    weights: &MlxBuffer,
    input: &[f32],
    ids: &[u32],
    slotted: bool,
    got: &[f32],
    bound: f64,
) {
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{label}: non-finite or unwritten output"
    );
    let bytes = weights.as_slice::<u8>().expect("weight readback");
    let columns = sample_columns(shape.n(), 64);
    let rows = sample_rows(ids.len(), 24, 0x0662);
    let mut decoded = vec![0.0; shape.k()];
    let mut worst = 0.0f64;
    for routed in rows {
        let input_row = if slotted {
            routed
        } else {
            routed / shape.top_k()
        };
        let x = &input[input_row * shape.k()..(input_row + 1) * shape.k()];
        for &column in &columns {
            let start = ids[routed] as usize * shape.stride() + column * shape.row_bytes();
            test_only_dequantize(
                &bytes[start..start + shape.row_bytes()],
                GgmlType::MXFP4,
                &mut decoded,
            )
            .expect("C-fixture-proven CPU decoding");
            let mut want = 0.0f64;
            let mut magnitude = 0.0f64;
            for (&w, &x) in decoded.iter().zip(x) {
                let product = f64::from(w) * f64::from(x);
                want += product;
                magnitude += product.abs();
            }
            let error = (f64::from(got[routed * shape.n() + column]) - want).abs();
            assert!(error <= bound * magnitude,
                "{label} routed={routed} expert={} column={column}: error={error:e} > {bound} * {magnitude:e}", ids[routed]);
            if magnitude != 0.0 {
                worst = worst.max(error / magnitude);
            }
        }
    }
    eprintln!(
        "MXFP4_ORACLE {label} shape={shape:?} routed={} bound={bound:e} worst={worst:e}",
        ids.len()
    );
}
