//! Whole-source consumers must fingerprint the same retained files as tensor I/O.
use super::*;

fn bytes(file: &File) -> Vec<u8> {
    let mut data = vec![0; file.metadata().unwrap().len() as usize];
    file.read_exact_at(&mut data, 0).unwrap();
    data
}

#[test]
fn source_clones_cover_metadata_empty_and_body_shards_after_replacement_and_unlink() {
    let directory = set();
    let gguf = GgufFile::open(&directory.member(1, 5)).unwrap();
    let mut retained = Vec::new();
    for index in 0..5 {
        let path = directory.member(index + 1, 5);
        let original = fs::read(&path).unwrap();
        let backup = directory.0.join(format!("original-{index}"));
        fs::rename(&path, &backup).unwrap();
        fs::write(&path, vec![0xa5; original.len()]).unwrap();
        // Clone AFTER the pathname was replaced, not before it.
        let clone = gguf.try_clone_shard_file(index).unwrap();
        assert_eq!(bytes(&clone), original, "physical member {index}");
        fs::remove_file(&backup).unwrap();
        assert_eq!(bytes(&gguf.try_clone_shard_file(index).unwrap()), original);
        retained.push((clone, original));
    }
    drop(gguf);
    for (clone, original) in retained {
        assert_eq!(bytes(&clone), original, "clone must outlive its parser");
    }
}

#[test]
fn descriptor_opened_single_file_needs_no_path_and_invalid_indices_are_typed() {
    let directory = Directory::new();
    let original = body(
        0,
        1,
        1,
        &[body_tensor("head")],
        &f32_bytes(&[1.25, -2.5]),
        None,
    );
    let path = directory.write(1, 1, &original);
    let gguf = GgufFile::from_file(File::open(&path).unwrap()).unwrap();
    fs::remove_file(&path).unwrap();
    assert_eq!(bytes(&gguf.try_clone_shard_file(0).unwrap()), original);
    for index in [1, usize::MAX] {
        assert!(matches!(
            gguf.try_clone_shard_file(index),
            Err(MlxError::InvalidArgument(_))
        ));
    }
}
