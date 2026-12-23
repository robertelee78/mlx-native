//! ADR066:L1 consumer tests. Real metadata derivation is described by the
//! checked-in provenance JSON; body payloads are small, independent wire data.
use half::bf16;
use mlx_native::gguf::{
    GgufRowWorkspace, GgufShardError, GgufType43Rejection, MetadataValue, ENGRAM_ENCODING_KEY,
};
use mlx_native::{GgmlType, GgufFile, MlxError};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io,
    os::unix::fs::{FileExt, MetadataExt},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
const TABLE: &str = "per_layer_token_embd.weight";
const METADATA: &[u8] = include_bytes!("fixtures/adr066_shard_metadata.gguf");
const PROVENANCE: &str = include_str!("fixtures/adr066_shard_metadata.json");

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "mlx-adr066-shards-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn member(&self, entry: usize, count: usize) -> PathBuf {
        self.0
            .join(format!("fixture-{entry:05}-of-{count:05}.gguf"))
    }
    fn write(&self, entry: usize, count: usize, bytes: &[u8]) -> PathBuf {
        let path = self.member(entry, count);
        fs::write(&path, bytes).unwrap();
        path
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}
fn kv(out: &mut Vec<u8>, key: &str, value: u32) {
    string(out, key);
    out.extend(4u32.to_le_bytes());
    out.extend(value.to_le_bytes());
}
fn marker(out: &mut Vec<u8>, value: &str) {
    string(out, ENGRAM_ENCODING_KEY);
    out.extend(8u32.to_le_bytes());
    string(out, value);
}
fn real_metadata(count: usize, total: usize, encoding: Option<&str>) -> Vec<u8> {
    let manifest: serde_json::Value = serde_json::from_str(PROVENANCE).unwrap();
    let mut out = METADATA.to_vec();
    for (key, value) in [
        ("split.no", 0),
        ("split.count", count),
        ("split.tensors.count", total),
    ] {
        let record = &manifest["derived"]["records"][key];
        let start = record["value_start"].as_u64().unwrap() as usize;
        match record["wire_type"].as_u64().unwrap() {
            2 => out[start..start + 2].copy_from_slice(&(value as u16).to_le_bytes()),
            5 => out[start..start + 4].copy_from_slice(&(value as i32).to_le_bytes()),
            other => panic!("unexpected source split wire type {other}"),
        }
    }
    if let Some(encoding) = encoding {
        let records = u64::from_le_bytes(out[16..24].try_into().unwrap());
        out[16..24].copy_from_slice(&(records + 1).to_le_bytes());
        marker(&mut out, encoding);
    }
    out
}
#[derive(Clone, Copy)]
struct Tensor<'a> {
    name: &'a str,
    shape: &'a [u64],
    wire: u32,
    offset: u64,
}
fn body(
    no: u32,
    count: u32,
    total: u32,
    tensors: &[Tensor<'_>],
    payload: &[u8],
    encoding: Option<&str>,
) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((4u64 + u64::from(encoding.is_some())).to_le_bytes());
    kv(&mut out, "split.no", no);
    kv(&mut out, "split.count", count);
    kv(&mut out, "split.tensors.count", total);
    string(&mut out, "general.architecture");
    out.extend(8u32.to_le_bytes());
    string(&mut out, "body-metadata-must-not-win");
    if let Some(encoding) = encoding {
        marker(&mut out, encoding);
    }
    tensor_data(out, tensors, payload)
}
fn tensor_data(mut out: Vec<u8>, tensors: &[Tensor<'_>], payload: &[u8]) -> Vec<u8> {
    for tensor in tensors {
        string(&mut out, tensor.name);
        out.extend((tensor.shape.len() as u32).to_le_bytes());
        for dimension in tensor.shape.iter().rev() {
            out.extend(dimension.to_le_bytes());
        }
        out.extend(tensor.wire.to_le_bytes());
        out.extend(tensor.offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend(payload);
    out
}
fn body_tensor(name: &str) -> Tensor<'_> {
    Tensor {
        name,
        shape: &[2],
        wire: 0,
        offset: 0,
    }
}
fn table_tensor() -> Tensor<'static> {
    Tensor {
        name: TABLE,
        shape: &[8, 256],
        wire: 43,
        offset: 0,
    }
}
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn mxfp8_payload() -> Vec<u8> {
    // E8M0=127 => scale 1; E4M3 code 0x38 => exactly 1. Each row is 8 blocks.
    (0..64)
        .flat_map(|_| std::iter::once(127).chain(std::iter::repeat(0x38).take(32)))
        .collect()
}
fn set() -> Directory {
    let dir = Directory::new();
    dir.write(1, 5, &real_metadata(5, 3, None));
    dir.write(
        2,
        5,
        &body(
            1,
            5,
            3,
            &[body_tensor("head")],
            &f32_bytes(&[1.25, -2.5]),
            None,
        ),
    );
    dir.write(
        3,
        5,
        &body(2, 5, 3, &[table_tensor()], &mxfp8_payload(), None),
    );
    dir.write(4, 5, &body(3, 5, 3, &[], &[], None));
    dir.write(
        5,
        5,
        &body(
            4,
            5,
            3,
            &[body_tensor("tail")],
            &f32_bytes(&[7.0, 9.0]),
            None,
        ),
    );
    dir
}
fn failure(path: &Path) -> MlxError {
    match GgufFile::open(path) {
        Ok(_) => panic!("unexpected accepted shard set"),
        Err(e) => e,
    }
}
fn shard_failure(path: &Path) -> GgufShardError {
    match failure(path) {
        MlxError::GgufShardError(e) => e,
        other => panic!("expected typed shard failure, got {other}"),
    }
}
fn shared_page(dir: &Directory, after: bool, overlap: bool) -> PathBuf {
    let mut tensors = vec![
        Tensor {
            name: "body",
            shape: &[1],
            wire: 0,
            offset: 0,
        },
        Tensor {
            name: TABLE,
            shape: &[1, 256],
            wire: 30,
            offset: if overlap { 0 } else { 32 },
        },
    ];
    let mut payload = vec![0u8; 544];
    payload[..4].copy_from_slice(&3.5f32.to_le_bytes());
    if after {
        tensors.push(Tensor {
            name: "after",
            shape: &[1],
            wire: 0,
            offset: 544,
        });
        payload.extend(8.5f32.to_le_bytes());
    }
    let path = dir.0.join("single.gguf");
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(0u64.to_le_bytes());
    let out = tensor_data(out, &tensors, &payload);
    fs::write(&path, out).unwrap();
    path
}

#[test]
fn real_metadata_and_owning_shards_are_visible_through_existing_api() {
    let manifest: serde_json::Value = serde_json::from_str(PROVENANCE).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(METADATA)),
        manifest["derived"]["sha256"].as_str().unwrap()
    );
    assert_eq!(u64::from_le_bytes(METADATA[16..24].try_into().unwrap()), 89);
    let dir = set();
    let g = GgufFile::open(&dir.member(1, 5)).unwrap();
    assert_eq!(g.shard_count(), 5);
    assert_eq!(g.tensor_count(), 3);
    assert_eq!(g.metadata_count(), 89);
    assert_eq!(
        g.metadata_string("general.architecture"),
        Some("deepseek41")
    );
    for (key, count) in [
        ("deepseek41.ple.head_vocab_sizes", 48),
        ("deepseek41.ple.head_offsets", 48),
        ("deepseek41.ple.layer_multipliers", 8),
        ("deepseek41.engram.token_map", 129280),
    ] {
        match g.metadata(key).unwrap() {
            MetadataValue::Array(values) => assert_eq!(values.len(), count, "{key}"),
            other => panic!("unexpected real metadata {key}: {other:?}"),
        }
    }
    assert_eq!(g.tensor_info("head").unwrap().shard_index, 1);
    assert_eq!(g.tensor_info(TABLE).unwrap().shard_index, 2);
    assert_eq!(g.tensor_info("tail").unwrap().shard_index, 4);
    assert_eq!(g.read_tensor_f32_host("head").unwrap(), [1.25, -2.5]);
    assert_eq!(g.read_tensor_f32_host("tail").unwrap(), [7.0, 9.0]);
    assert_eq!(g.read_tensor_bytes_host(TABLE).unwrap(), mxfp8_payload());
    let storage = g.tensor_storage_info(TABLE).unwrap().unwrap();
    assert_eq!(storage.extent_bytes, 2112);
    assert_eq!(storage.wire_type_id, 43);
    let plan = g
        .mapped_tensor_storage_plan_with_limits(4096, 16384)
        .unwrap();
    assert_eq!(
        plan.segments()
            .iter()
            .map(|s| s.shard_index())
            .collect::<Vec<_>>(),
        [1, 2, 4]
    );
    assert_eq!(plan.storage_plan().physical_byte_len(), 3 * 4096);
    assert_eq!(plan.registered_file_page_union_bytes(), 3 * 4096);
    for view in plan.tensor_views() {
        let info = g.tensor_info(view.name()).unwrap();
        assert_eq!(view.shard_index(), info.shard_index);
        assert_eq!(
            view.file_start() as u64,
            g.shard_info(info.shard_index).unwrap().tensor_data_offset + info.offset
        );
        assert_eq!(
            plan.segments()[view.segment_index()].shard_index(),
            info.shard_index
        );
    }
}

#[test]
fn exclusion_removes_table_but_preserves_bounded_n6_reads_and_inode_identity() {
    let dir = set();
    let g = GgufFile::open(&dir.member(1, 5))
        .unwrap()
        .with_tensor_exclusions(&[TABLE, TABLE])
        .unwrap();
    let plan = g
        .mapped_tensor_storage_plan_with_limits(4096, 16384)
        .unwrap();
    assert_eq!(plan.storage_plan().excluded_tensor_count(), 1);
    assert_eq!(plan.storage_plan().excluded_byte_len(), 2112);
    assert_eq!(plan.storage_plan().physical_byte_len(), 8192);
    assert_eq!(plan.excluded_tensors()[0].name(), TABLE);
    assert_eq!(plan.excluded_tensors()[0].shard_index(), 2);
    assert!(plan.tensor_views().iter().all(|v| v.name() != TABLE));
    assert!(plan.segments().iter().all(|s| s.shard_index() != 2));
    let source = g.tensor_source(TABLE).unwrap();
    let range = source.range();
    let decoder = source.row_decoder().unwrap();
    let fd = source.try_clone_file().unwrap();
    let identity = fd.metadata().unwrap().ino();
    let replaced = dir.member(3, 5);
    fs::rename(&replaced, dir.0.join("original-table")).unwrap();
    fs::write(
        &replaced,
        body(2, 5, 3, &[table_tensor()], &vec![0; 2112], None),
    )
    .unwrap();
    assert_ne!(
        File::open(&replaced).unwrap().metadata().unwrap().ino(),
        identity
    );
    let mut output = vec![bf16::ZERO; 3 * 256];
    let mut workspace = GgufRowWorkspace::default();
    decoder
        .read_at_bf16(
            range.clone(),
            |offset, out| source.read_exact_at(offset, out),
            &[7, 0, 7],
            &mut output,
            &mut workspace,
        )
        .unwrap();
    assert!(output
        .iter()
        .all(|v| v.to_bits() == bf16::from_f32(1.0).to_bits()));
    let mut sentinel = [0xA5; 4];
    assert_eq!(
        source
            .read_exact_at(range.start - 1, &mut sentinel)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(sentinel, [0xA5; 4]);
    assert!(source.read_exact_at(range.end, &mut sentinel).is_err());
    assert!(source.read_exact_at(u64::MAX, &mut sentinel).is_err());
    drop(source);
    drop(plan);
    drop(g);
    decoder
        .read_at_bf16(
            range,
            |offset, out| fd.read_exact_at(out, offset),
            &[1],
            &mut output[..256],
            &mut workspace,
        )
        .unwrap();
    assert!(output[..256]
        .iter()
        .all(|v| v.to_bits() == bf16::from_f32(1.0).to_bits()));
}

#[test]
fn exclusions_split_logical_runs_without_claiming_shared_page_credit() {
    let dir = Directory::new();
    let path = shared_page(&dir, true, false);
    let g = GgufFile::open(&path)
        .unwrap()
        .with_tensor_exclusions(&[TABLE])
        .unwrap();
    let p = g
        .mapped_tensor_storage_plan_with_limits(4096, 16384)
        .unwrap();
    assert_eq!(p.tensor_views().len(), 2);
    assert_eq!(p.segments().len(), 2);
    assert_eq!(p.storage_plan().excluded_byte_len(), 512);
    assert_eq!(p.storage_plan().physical_byte_len(), 8192);
    assert_eq!(p.registered_file_page_union_bytes(), 4096);
    let excluded = &p.excluded_tensors()[0];
    assert_eq!(excluded.logical_bytes(), 512);
    for s in p.segments() {
        assert!(s.file_end() <= excluded.file_start() || s.file_start() >= excluded.file_end());
    }
    assert_eq!(g.read_tensor_f32_host("body").unwrap(), [3.5]);
    assert_eq!(g.read_tensor_f32_host("after").unwrap(), [8.5]);
    let all = g.with_tensor_exclusions(&["body", "after"]).unwrap();
    let p = all
        .mapped_tensor_storage_plan_with_limits(4096, 16384)
        .unwrap();
    assert!(p.segments().is_empty());
    assert!(p.tensor_views().is_empty());
    assert_eq!(p.storage_plan().physical_byte_len(), 0);
    assert_eq!(p.storage_plan().excluded_byte_len(), 520);
    assert!(GgufFile::open(&path)
        .unwrap()
        .with_tensor_exclusions(&["misspelled"])
        .is_err());
    let overlap = shared_page(&dir, false, true);
    let g = GgufFile::open(&overlap)
        .unwrap()
        .with_tensor_exclusions(&[TABLE])
        .unwrap();
    assert!(g
        .mapped_tensor_storage_plan_with_limits(4096, 16384)
        .is_err());
}

#[test]
fn split_protocol_failures_are_typed_and_no_extra_index_is_ignored() {
    let d = set();
    assert!(matches!(
        shard_failure(&d.member(2, 5)),
        GgufShardError::NonFirstEntry { entry: 2 }
    ));
    fs::remove_file(d.member(4, 5)).unwrap();
    assert!(matches!(
        shard_failure(&d.member(1, 5)),
        GgufShardError::MissingShard { shard: 3, .. }
    ));
    for (entry, count) in [(7, 5), (1, 6), (0, 5)] {
        let d = set();
        d.write(entry, count, b"not even a header");
        assert!(matches!(
            shard_failure(&d.member(1, 5)),
            GgufShardError::ExtraShard { .. }
        ));
    }
    for (no, count, total, key) in [
        (4, 5, 3, "split.no"),
        (1, 4, 3, "split.count"),
        (1, 5, 4, "split.tensors.count"),
    ] {
        let d = set();
        d.write(
            2,
            5,
            &body(no, count, total, &[body_tensor("head")], &[0; 8], None),
        );
        assert!(
            matches!(shard_failure(&d.member(1,5)),GgufShardError::InvalidSplit{shard:1,key:actual,..} if actual==key)
        );
    }
    let d = set();
    let mut first = real_metadata(5, 3, None);
    let m: serde_json::Value = serde_json::from_str(PROVENANCE).unwrap();
    let at = m["derived"]["records"]["split.no"]["value_start"]
        .as_u64()
        .unwrap() as usize;
    first[at..at + 2].copy_from_slice(&1u16.to_le_bytes());
    d.write(1, 5, &first);
    assert!(matches!(
        shard_failure(&d.member(1, 5)),
        GgufShardError::InvalidSplit {
            shard: 0,
            key: "split.no",
            ..
        }
    ));
    let d = set();
    d.write(1, 5, &real_metadata(4, 3, None));
    assert!(matches!(
        shard_failure(&d.member(1, 5)),
        GgufShardError::InvalidSplit {
            shard: 0,
            key: "split.count",
            ..
        }
    ));
    let d = set();
    d.write(5, 5, &body(4, 5, 3, &[body_tensor("head")], &[0; 8], None));
    assert!(
        matches!(shard_failure(&d.member(1,5)),GgufShardError::DuplicateTensor{name} if name=="head")
    );
    let d = set();
    d.write(5, 5, &body(4, 5, 3, &[], &[], None));
    assert_eq!(
        shard_failure(&d.member(1, 5)),
        GgufShardError::TensorCount {
            expected: 3,
            actual: 2
        }
    );
    let d = set();
    let wrong = d.0.join("model.gguf");
    fs::rename(d.member(1, 5), &wrong).unwrap();
    assert!(matches!(
        shard_failure(&wrong),
        GgufShardError::InvalidPath { .. }
    ));
}

#[test]
fn wire43_uses_only_owning_eof_padding_and_explicit_metadata_markers() {
    for padding in [0, 1, 31, 32] {
        let d = set();
        let mut payload = mxfp8_payload();
        payload.resize(2112 + padding, 0);
        d.write(3, 5, &body(2, 5, 3, &[table_tensor()], &payload, None));
        let g = GgufFile::open(&d.member(1, 5)).unwrap();
        assert_eq!(g.tensor_info(TABLE).unwrap().ggml_type, GgmlType::MXFP8);
        assert_eq!(
            g.tensor_storage_info(TABLE).unwrap().unwrap().extent_bytes,
            (2112 + padding) as u64
        );
    }
    let d = set();
    d.write(
        3,
        5,
        &body(
            2,
            5,
            3,
            &[Tensor {
                name: TABLE,
                shape: &[1, 32],
                wire: 43,
                offset: 0,
            }],
            &[0; 33],
            None,
        ),
    );
    assert!(matches!(
        failure(&d.member(1, 5)),
        MlxError::GgufType43Layout {
            reason: GgufType43Rejection::AmbiguousExtent,
            ..
        }
    ));
    for encoding in ["mxfp8", "mxfp8_e4m3_e8m0_32"] {
        d.write(1, 5, &real_metadata(5, 3, Some(encoding)));
        let g = GgufFile::open(&d.member(1, 5)).unwrap();
        assert_eq!(g.tensor_info(TABLE).unwrap().ggml_type, GgmlType::MXFP8);
        assert_eq!(g.read_tensor_bytes_host(TABLE).unwrap(), [0; 33]);
    }
    d.write(1, 5, &real_metadata(5, 3, Some("mxfp8")));
    d.write(
        3,
        5,
        &body(
            2,
            5,
            3,
            &[Tensor {
                name: TABLE,
                shape: &[1, 32],
                wire: 43,
                offset: 0,
            }],
            &[0; 33],
            Some("f8_e4m3"),
        ),
    );
    assert!(matches!(
        failure(&d.member(1, 5)),
        MlxError::GgufType43Layout {
            reason: GgufType43Rejection::EncodingExtentMismatch,
            ..
        }
    ));
    let d = set();
    d.write(1, 5, &real_metadata(5, 3, Some("f8_e4m3")));
    assert!(matches!(
        failure(&d.member(1, 5)),
        MlxError::GgufType43Layout {
            reason: GgufType43Rejection::EncodingExtentMismatch,
            ..
        }
    ));
}

#[test]
fn owning_source_bounds_refuse_overflow_truncation_and_short_reads() {
    let d = set();
    d.write(
        2,
        5,
        &body(
            1,
            5,
            3,
            &[Tensor {
                offset: u64::MAX,
                ..body_tensor("head")
            }],
            &[0; 8],
            None,
        ),
    );
    assert!(matches!(
        failure(&d.member(1, 5)),
        MlxError::GgufParseError(_)
    ));
    let d = set();
    let g = GgufFile::open(&d.member(1, 5)).unwrap();
    let source = g.tensor_source("head").unwrap();
    let length = source.range().end;
    fs::OpenOptions::new()
        .write(true)
        .open(d.member(2, 5))
        .unwrap()
        .set_len(length - 1)
        .unwrap();
    assert!(g.tensor_source("head").is_err());
    let mut bytes = [0; 8];
    assert_eq!(
        source
            .read_exact_at(source.range().start, &mut bytes)
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof
    );
}

#[test]
#[ignore = "parent-scheduled real Metal mapping/residency proof, tiny CPU fixture, no dispatch/model"]
fn excluded_shared_page_tensor_creates_no_view_allocation_or_residency_entry() {
    use mlx_native::{MlxBufferPool, MlxDevice, NativeRootAuthority, RootCreationLimits};
    let dir = Directory::new();
    let path = shared_page(&dir, false, false);
    let g = GgufFile::open(&path)
        .unwrap()
        .with_tensor_exclusions(&[TABLE])
        .unwrap();
    let authority = NativeRootAuthority::install_early(RootCreationLimits {
        max_attempted_requested_bytes: 65536,
        max_root_attempts: 4,
        max_raw_constructor_attempts: 4,
        max_registered_devices: 1,
        max_rope_cache_entries: 1,
    })
    .unwrap();
    let device = MlxDevice::new().unwrap();
    authority.register_device(&device).unwrap();
    assert!(
        device.residency_sets_enabled(),
        "scheduled proof requires actual residency support"
    );
    let mut pool = MlxBufferPool::new();
    let baseline = mlx_native::residency_allocation_count_for_test();
    let before = authority.snapshot().unwrap();
    assert!(g.load_tensor(TABLE, &device).is_err());
    assert!(g.load_tensor_f32(TABLE, &device).is_err());
    assert!(g.load_tensor_mapped(TABLE, &device).is_err());
    assert!(g.load_tensor_into_pool(TABLE, &device, &mut pool).is_err());
    assert_eq!(
        authority.snapshot().unwrap().root_attempts,
        before.root_attempts
    );
    assert_eq!(mlx_native::residency_allocation_count_for_test(), baseline);
    let pure = g.mapped_tensor_storage_plan(device.metal_device()).unwrap();
    let mapped = g.map_tensor_data(&device).unwrap();
    assert_eq!(mapped.storage_plan(), &pure);
    assert_eq!(mapped.segment_count(), 1);
    assert!(mapped.load_tensor(TABLE).is_err());
    let included = mapped.load_tensor("body").unwrap();
    assert!(included.is_file_backed());
    assert_eq!(included.as_logical_slice::<f32>().unwrap(), [3.5]);
    pool.register_existing(&device, &included).unwrap();
    assert_eq!(
        mlx_native::residency_allocation_count_for_test(),
        baseline + 1
    );
    let after = authority.snapshot().unwrap();
    assert_eq!(after.root_attempts, before.root_attempts + 1);
    assert_eq!(
        after.attempted_requested_bytes - before.attempted_requested_bytes,
        pure.physical_byte_len()
    );
    assert_eq!(g.read_tensor_bytes_host(TABLE).unwrap().len(), 512);
    drop(mapped);
    drop(g);
    fs::remove_file(&path).unwrap();
    assert_eq!(included.as_logical_slice::<f32>().unwrap(), [3.5]);
}

#[path = "common/adr066_shard_owners.rs"]
mod retained_shard_owners;

#[test]
fn a_table_in_its_own_file_joins_a_complete_set_and_padded_shapes_are_restated() {
    let dir = Directory::new();
    let padded = Tensor { name: "head", shape: &[1, 1, 2], wire: 0, offset: 0 };
    let first = dir.write(1, 2, &body(0, 2, 1, &[], &[], None));
    dir.write(2, 2, &body(1, 2, 1, &[padded], &f32_bytes(&[1.25, -2.5]), None));
    // Numbered as the third part of a set that has no such name.
    let table = dir.0.join("table.gguf");
    fs::write(&table, body(2, 3, 2, &[table_tensor()], &mxfp8_payload(), None)).unwrap();
    assert!(matches!(shard_failure(&table), GgufShardError::InvalidPath { .. }));

    let open = || GgufFile::open(&first).unwrap();
    for wrong in [&[1, 2, 1][..], &[2, 2], &[]] {
        assert!(open().with_tensor_shape("head", wrong).is_err(), "{wrong:?}");
    }
    let gguf = open().with_tensor_shape("head", &[2]).unwrap()
        .with_detached_tensor(&table, TABLE).unwrap();
    assert_eq!(gguf.shard_count(), 3);
    assert_eq!(gguf.tensor_info("head").unwrap().shape, [2]);
    assert_eq!(gguf.read_tensor_f32_host("head").unwrap(), [1.25, -2.5]);
    let source = gguf.tensor_source(TABLE).unwrap();
    assert_eq!((source.shard_index(), source.tensor_info().shape.as_slice()), (2, &[8, 256][..]));
    let mut row = [bf16::ZERO; 256];
    source.row_decoder().unwrap().read_at_bf16(
        source.range(), |offset, out| source.read_exact_at(offset, out),
        &[7], &mut row, &mut GgufRowWorkspace::default(),
    ).unwrap();
    assert!(row.iter().all(|v| *v == bf16::ONE));

    assert!(gguf.with_detached_tensor(&table, TABLE).is_err(), "already present");
    assert!(open().with_detached_tensor(&table, "head").is_err(), "another tensor");
    assert!(open().with_detached_tensor(&dir.member(2, 2), TABLE).is_err(), "no table inside");
    let short = fs::read(&table).unwrap();
    fs::write(&table, &short[..short.len() - 100]).unwrap();
    assert!(open().with_detached_tensor(&table, TABLE).is_err(), "truncated");

    // A merged file keeps a split count of zero under an ordinary name.
    let merged = dir.0.join("merged.gguf");
    fs::write(&merged, body(0, 0, 1, &[body_tensor("head")], &f32_bytes(&[1.0, 2.0]), None)).unwrap();
    assert_eq!(GgufFile::open(&merged).unwrap().shard_count(), 1);
    // A later part, or one that counts more tensors, is not a whole model.
    for (no, total) in [(1, 1), (0, 2)] {
        fs::write(&merged, body(no, 1, total, &[body_tensor("head")], &f32_bytes(&[1.0, 2.0]), None)).unwrap();
        assert!(matches!(shard_failure(&merged), GgufShardError::InvalidPath { .. }));
    }
}
