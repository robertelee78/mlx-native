//! Baseline storage tests require neither a Metal device nor model weights.
use mlx_native::gguf::{
    test_only_compute_byte_len, test_only_dequantize, test_only_ggml_type_from_u32,
    GgufHeaderLimits, GgufTensorStorageInfo, GgufType43Rejection, ENGRAM_ENCODING_KEY,
};
use mlx_native::{
    ggml_capability, ggml_packed_row_bytes, GgmlBatchedInputLayout, GgmlCapabilityRequest,
    GgmlExpertInputLayout, GgmlExpertShape, GgmlInvocation, GgmlRejectionCode, GgmlRoutingPolicy,
    GgmlType, GgmlWorkloadClass, GgufFile, MlxError, GGML_CAPABILITY_SCHEMA_VERSION,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

fn bytes_from_hex(text: &str) -> Vec<u8> {
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn seeded_and_all_scale_edges_match_frozen_canonical_blocks() {
    // Generated independently by the pinned C bodies in support/storage_reference.c.
    // All finite values, infinities and signed zeros are bit exact. NaN class
    // is required, not a compiler-specific NaN payload/sign propagation rule.
    let mut contiguous = std::collections::HashMap::<GgmlType, (Vec<u8>, Vec<u32>)>::new();
    for (line, record) in include_str!("fixtures/adr066_storage.txt")
        .lines()
        .enumerate()
    {
        let mut fields = record.split_whitespace();
        let kind: GgmlType =
            serde_json::from_value(serde_json::Value::String(fields.next().unwrap().into()))
                .unwrap();
        let input = bytes_from_hex(fields.next().unwrap());
        let expected = fields.next().unwrap();
        let count = expected.len() / 8;
        let mut output = vec![12345.0; count + 2];
        test_only_dequantize(&input, kind, &mut output).unwrap();
        for (i, bits) in expected.as_bytes().chunks_exact(8).enumerate() {
            let bits = u32::from_str_radix(std::str::from_utf8(bits).unwrap(), 16).unwrap();
            if f32::from_bits(bits).is_nan() {
                assert!(output[i].is_nan(), "record {line}, value {i}");
            } else {
                assert_eq!(output[i].to_bits(), bits, "record {line}, value {i}");
            }
        }
        assert_eq!(&output[count..], &[12345.0, 12345.0]);
        let aggregate = contiguous.entry(kind).or_default();
        aggregate.0.extend_from_slice(&input);
        aggregate.1.extend(
            expected
                .as_bytes()
                .chunks_exact(8)
                .map(|bits| u32::from_str_radix(std::str::from_utf8(bits).unwrap(), 16).unwrap()),
        );
    }
    for (kind, (input, expected)) in contiguous {
        let mut output = vec![0.0; expected.len()];
        test_only_dequantize(&input, kind, &mut output).unwrap();
        for (actual, bits) in output.into_iter().zip(expected) {
            if f32::from_bits(bits).is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), bits, "{kind:?} contiguous blocks");
            }
        }
    }
}

#[test]
fn new_block_decoders_reject_partial_blocks_and_short_outputs_without_writing() {
    for kind in [GgmlType::MXFP4, GgmlType::MXFP8, GgmlType::F8_E4M3] {
        let bytes = kind.block_bytes() as usize;
        let values = kind.block_values() as usize;
        let mut output = vec![12345.0; values - 1];
        assert!(test_only_dequantize(&vec![0; bytes], kind, &mut output).is_err());
        assert!(output.iter().all(|&value| value == 12345.0));
        if bytes > 1 {
            let mut output = [12345.0; 64];
            assert!(test_only_dequantize(&vec![0; bytes + 1], kind, &mut output).is_err());
            assert_eq!(output, [12345.0; 64]);
        }
    }
}

#[test]
fn wire_id_geometry_and_serde_contracts_are_distinct() {
    for (kind, name, values, bytes) in [
        (GgmlType::MXFP4, "mxfp4", 32, 17),
        (GgmlType::NVFP4, "nvfp4", 64, 36),
        (GgmlType::MXFP8, "mxfp8", 32, 33),
        (GgmlType::F8_E4M3, "f8_e4m3", 1, 1),
        (GgmlType::IQ2_XS, "iq2_xs", 256, 74),
        (GgmlType::IQ1_S, "iq1_s", 256, 50),
        (GgmlType::IQ3_S, "iq3_s", 256, 110),
        (GgmlType::IQ1_M, "iq1_m", 256, 56),
        (GgmlType::Q1_0, "q1_0", 128, 18),
        (GgmlType::Q2_0, "q2_0", 64, 18),
    ] {
        assert_eq!(kind.block_values(), values);
        assert_eq!(kind.block_bytes(), bytes);
        assert_eq!(serde_json::to_value(kind).unwrap(), name);
        assert_eq!(
            serde_json::from_value::<GgmlType>(name.into()).unwrap(),
            kind
        );
        assert_eq!(
            ggml_packed_row_bytes(kind, 256).unwrap(),
            u64::from(256 / values * bytes)
        );
    }
    assert_eq!(test_only_ggml_type_from_u32(39).unwrap(), GgmlType::MXFP4);
    assert_eq!(test_only_ggml_type_from_u32(40).unwrap(), GgmlType::NVFP4);
    assert!(
        test_only_ggml_type_from_u32(43).is_err(),
        "wire 43 cannot be resolved without an extent"
    );
    assert_eq!(test_only_ggml_type_from_u32(25).unwrap(), GgmlType::I16);
    assert_eq!(test_only_ggml_type_from_u32(26).unwrap(), GgmlType::I32);
    assert_eq!(test_only_ggml_type_from_u32(29).unwrap(), GgmlType::IQ1_M);
    assert_eq!(test_only_ggml_type_from_u32(41).unwrap(), GgmlType::Q1_0);
    assert_eq!(test_only_ggml_type_from_u32(42).unwrap(), GgmlType::Q2_0);
    assert!(test_only_ggml_type_from_u32(44).is_err());
    assert_eq!(
        test_only_compute_byte_len(&[768_022_850, 256], GgmlType::MXFP8).unwrap(),
        202_758_032_400
    );
    assert!(test_only_compute_byte_len(&[2, 16], GgmlType::MXFP4).is_err());
    assert!(test_only_compute_byte_len(&[2, 16], GgmlType::MXFP8).is_err());
    assert_eq!(
        test_only_compute_byte_len(&[2, 16], GgmlType::F8_E4M3).unwrap(),
        32
    );
}

#[derive(Clone, Copy)]
enum Marker<'a> {
    Text(&'a str),
    Integer,
}
struct Tensor<'a> {
    name: &'a str,
    shape: &'a [u64],
    wire: u32,
    offset: u64,
}
fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}
fn fixture(
    tensors: &[Tensor<'_>],
    extent: usize,
    alignment: u32,
    marker: Option<Marker<'_>>,
) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend((2u64 + u64::from(marker.is_some())).to_le_bytes());
    string(&mut bytes, "general.alignment");
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(alignment.to_le_bytes());
    string(&mut bytes, "deepseek41.source.encoding");
    bytes.extend(8u32.to_le_bytes());
    string(&mut bytes, "source_metadata_is_not_storage");
    if let Some(marker) = marker {
        string(&mut bytes, ENGRAM_ENCODING_KEY);
        match marker {
            Marker::Text(text) => {
                bytes.extend(8u32.to_le_bytes());
                string(&mut bytes, text);
            }
            Marker::Integer => {
                bytes.extend(4u32.to_le_bytes());
                bytes.extend(43u32.to_le_bytes());
            }
        }
    }
    for tensor in tensors {
        string(&mut bytes, tensor.name);
        bytes.extend((tensor.shape.len() as u32).to_le_bytes());
        for dimension in tensor.shape.iter().rev() {
            bytes.extend(dimension.to_le_bytes());
        }
        bytes.extend(tensor.wire.to_le_bytes());
        bytes.extend(tensor.offset.to_le_bytes());
    }
    while bytes.len() % alignment as usize != 0 {
        bytes.push(0);
    }
    bytes.resize(bytes.len() + extent, 0);
    bytes
}
fn parse(bytes: &[u8], bounded: bool) -> Result<GgufFile, MlxError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "native-storage-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    file.write_all(bytes).unwrap();
    if bounded {
        GgufFile::from_file_with_limits(
            file,
            GgufHeaderLimits {
                max_read_bytes: 4096,
                max_declared_allocation_bytes: 16384,
                max_metadata_entries: 16,
                max_tensors: 16,
                max_string_bytes: 256,
                max_total_array_elements: 16,
                max_nesting_depth: 2,
            },
        )
    } else {
        GgufFile::from_file(file)
    }
}
fn one(
    shape: &[u64],
    extent: usize,
    alignment: u32,
    marker: Option<Marker<'_>>,
    bounded: bool,
) -> Result<GgufFile, MlxError> {
    parse(
        &fixture(
            &[Tensor {
                name: "table",
                shape,
                wire: 43,
                offset: 0,
            }],
            extent,
            alignment,
            marker,
        ),
        bounded,
    )
}
fn rejection(result: Result<GgufFile, MlxError>, expected: GgufType43Rejection) {
    match result {
        Err(MlxError::GgufType43Layout { reason, .. }) => assert_eq!(reason, expected),
        Err(error) => panic!("expected typed wire-43 rejection, got {error}"),
        Ok(_) => panic!("accepted corrupt or ambiguous wire-43 tensor"),
    }
}

#[test]
fn extent_marker_padding_and_corruption_matrix_matches_in_both_parsers() {
    use GgufType43Rejection::*;
    for bounded in [false, true] {
        for (kind, payload) in [(GgmlType::MXFP8, 2112), (GgmlType::F8_E4M3, 2048)] {
            for padding in [0, 1, 31, 32] {
                let parsed = one(&[8, 256], payload + padding, 32, None, bounded).unwrap();
                assert_eq!(parsed.tensor_info("table").unwrap().ggml_type, kind);
                assert_eq!(parsed.tensor_info("table").unwrap().byte_len, payload);
                assert_eq!(
                    parsed.tensor_storage_info("table").unwrap().unwrap(),
                    GgufTensorStorageInfo {
                        wire_type_id: 43,
                        extent_bytes: (payload + padding) as u64,
                        alignment: 32
                    }
                );
                assert_eq!(
                    parsed.read_tensor_bytes_host("table").unwrap().len(),
                    payload
                );
                assert_eq!(
                    parsed.metadata_string("deepseek41.source.encoding"),
                    Some("source_metadata_is_not_storage")
                );
                let values = parsed.read_tensor_f32_host("table").unwrap();
                assert_eq!(values, vec![0.0; 2048]);
            }
        }
        rejection(one(&[8, 256], 2047, 32, None, bounded), InvalidExtent);
        rejection(one(&[8, 256], 2081, 32, None, bounded), InvalidExtent);
        rejection(one(&[8, 256], 2145, 32, None, bounded), InvalidExtent);
        rejection(one(&[1, 32], 33, 32, None, bounded), AmbiguousExtent);
        for (marker, kind, payload) in [
            ("mxfp8", GgmlType::MXFP8, 33),
            ("f8_e4m3", GgmlType::F8_E4M3, 32),
        ] {
            let parsed = one(&[1, 32], 33, 32, Some(Marker::Text(marker)), bounded).unwrap();
            assert_eq!(parsed.tensor_info("table").unwrap().ggml_type, kind);
            assert_eq!(parsed.tensor_info("table").unwrap().byte_len, payload);
            assert_eq!(parsed.metadata_string(ENGRAM_ENCODING_KEY), Some(marker));
        }
        rejection(
            one(&[8, 256], 2048, 32, Some(Marker::Text("mxfp8")), bounded),
            EncodingExtentMismatch,
        );
        rejection(
            one(&[8, 256], 2112, 32, Some(Marker::Text("f8_e4m3")), bounded),
            EncodingExtentMismatch,
        );
        rejection(
            one(&[1, 32], 0, 32, Some(Marker::Text("mxfp8")), bounded),
            EncodingExtentMismatch,
        );
        rejection(
            one(&[8, 256], 2112, 32, Some(Marker::Text("MXFP8")), bounded),
            UnknownEncodingMarker,
        );
        rejection(
            one(&[8, 256], 2112, 32, Some(Marker::Integer), bounded),
            InvalidEncodingMarker,
        );
        let plain = one(&[7], 7, 32, None, bounded).unwrap();
        assert_eq!(
            plain.tensor_info("table").unwrap().ggml_type,
            GgmlType::F8_E4M3
        );
        rejection(
            one(&[7], 7, 32, Some(Marker::Text("mxfp8")), bounded),
            EncodingExtentMismatch,
        );
        // An explicit alignment changes tolerance, never the format itself.
        let aligned = one(
            &[8, 256],
            2112 + 64,
            64,
            Some(Marker::Text("mxfp8")),
            bounded,
        )
        .unwrap();
        assert_eq!(aligned.tensor_info("table").unwrap().byte_len, 2112);
        rejection(
            one(
                &[8, 256],
                2112 + 65,
                64,
                Some(Marker::Text("mxfp8")),
                bounded,
            ),
            EncodingExtentMismatch,
        );
    }
}

#[test]
fn next_physical_offset_not_directory_order_or_eof_defines_extent() {
    for bounded in [false, true] {
        let tensors = [
            Tensor {
                name: "control",
                shape: &[3],
                wire: 26,
                offset: 2112,
            },
            Tensor {
                name: "table",
                shape: &[8, 256],
                wire: 43,
                offset: 0,
            },
        ];
        let parsed = parse(&fixture(&tensors, 3000, 32, None), bounded).unwrap();
        assert_eq!(
            parsed.tensor_info("table").unwrap().ggml_type,
            GgmlType::MXFP8
        );
        assert_eq!(
            parsed
                .tensor_storage_info("table")
                .unwrap()
                .unwrap()
                .extent_bytes,
            2112
        );
        assert_eq!(
            parsed
                .tensor_storage_info("control")
                .unwrap()
                .unwrap()
                .wire_type_id,
            26
        );
        assert!(parsed.tensor_storage_info("absent").unwrap().is_none());
        for offset in [2048, 2047, 3104, u64::MAX] {
            let corrupt = [
                Tensor {
                    name: "table",
                    shape: &[8, 256],
                    wire: 43,
                    offset,
                },
                Tensor {
                    name: "control",
                    shape: &[1],
                    wire: 26,
                    offset: 2048,
                },
            ];
            rejection(
                parse(&fixture(&corrupt, 2080, 32, None), bounded),
                GgufType43Rejection::InvalidExtent,
            );
        }
    }
}

#[test]
fn native_scalars_controls_and_existing_iq_storage_remain_admitted() {
    for bounded in [false, true] {
        for (wire, kind, width, bytes) in [
            (0, GgmlType::F32, 4, 16),
            (30, GgmlType::BF16, 4, 8),
            (25, GgmlType::I16, 4, 8),
            (26, GgmlType::I32, 4, 16),
            (16, GgmlType::IQ2_XXS, 256, 66),
            (17, GgmlType::IQ2_XS, 256, 74),
            (18, GgmlType::IQ3_XXS, 256, 98),
            (19, GgmlType::IQ1_S, 256, 50),
            (21, GgmlType::IQ3_S, 256, 110),
            (22, GgmlType::IQ2_S, 256, 82),
            (23, GgmlType::IQ4_XS, 256, 136),
            (39, GgmlType::MXFP4, 32, 17),
        ] {
            let parsed = parse(
                &fixture(
                    &[Tensor {
                        name: "weight",
                        shape: &[width],
                        wire,
                        offset: 0,
                    }],
                    bytes,
                    32,
                    None,
                ),
                bounded,
            )
            .unwrap();
            assert_eq!(parsed.tensor_info("weight").unwrap().ggml_type, kind);
            assert_eq!(
                parsed
                    .tensor_storage_info("weight")
                    .unwrap()
                    .unwrap()
                    .wire_type_id,
                wire
            );
            assert_eq!(
                parsed.read_tensor_f32_host("weight").unwrap().len(),
                width as usize
            );
        }
        assert!(parse(
            &fixture(
                &[Tensor {
                    name: "not_i16",
                    shape: &[4],
                    wire: 17,
                    offset: 0
                }],
                8,
                32,
                None
            ),
            bounded
        )
        .is_err());
    }
}

#[test]
fn every_operation_refuses_storage_without_a_kernel() {
    for kind in [GgmlType::MXFP4, GgmlType::MXFP8, GgmlType::F8_E4M3, GgmlType::NVFP4, GgmlType::Q2_0] {
        let shape = GgmlExpertShape {
            n_tokens: 1,
            n: 32,
            k: 256,
            top_k: 1,
            n_experts: 2,
            expert_stride_bytes: ggml_packed_row_bytes(kind, 256).unwrap() * 32,
            ids_are_distinct_per_token: true,
            ids_within_expert_range: true,
        };
        for invocation in [
            GgmlInvocation::DenseAuto {
                m: 1,
                n: 32,
                k: 256,
            },
            GgmlInvocation::DenseBatchedMv {
                batch: 2,
                m: 1,
                n: 32,
                k: 256,
            },
            GgmlInvocation::DenseBatchedMm {
                batch: 2,
                m: 32,
                n: 32,
                k: 256,
                input_layout: GgmlBatchedInputLayout::Contiguous,
            },
            GgmlInvocation::DensePerm021Bf16 {
                m: 1,
                n: 32,
                k: 256,
                head_dim: 32,
            },
            GgmlInvocation::DenseGateUpSiluPair {
                m: 1,
                n: 32,
                k: 256,
            },
            GgmlInvocation::ExpertAutoAllocated { shape },
            GgmlInvocation::ExpertForceMv { shape },
            GgmlInvocation::ExpertPooled {
                shape,
                input_layout: GgmlExpertInputLayout::SharedPerToken,
            },
            GgmlInvocation::ExpertPooledPair { shape },
            GgmlInvocation::ExpertPooledSlottedReusingSchedule { shape },
            GgmlInvocation::ExpertSwiGluDownQ4 { shape },
            GgmlInvocation::EmbeddingGather {
                n_tokens: 1,
                vocab_size: 32,
                embed_dim: 256,
            },
        ] {
            // N2 admits only the ordinary expert entrypoints for MXFP4.
            if kind == GgmlType::MXFP4 && matches!(invocation,
                GgmlInvocation::ExpertAutoAllocated { .. }
                | GgmlInvocation::ExpertForceMv { .. }
                | GgmlInvocation::ExpertPooled { .. }
                | GgmlInvocation::ExpertPooledPair { .. }
                | GgmlInvocation::ExpertPooledSlottedReusingSchedule { .. }) {
                continue;
            }
            let decision = ggml_capability(GgmlCapabilityRequest {
                schema_version: GGML_CAPABILITY_SCHEMA_VERSION,
                invocation,
                ggml_type: kind,
                workload: GgmlWorkloadClass::DecodeSingle,
                routing: GgmlRoutingPolicy::default(),
            });
            assert!(!decision.executable);
            assert_eq!(
                decision.rejection_code,
                Some(GgmlRejectionCode::UnsupportedOperation)
            );
            assert_eq!(decision.route, None);
            assert_eq!(decision.dispatches, 0);
        }
    }
}
