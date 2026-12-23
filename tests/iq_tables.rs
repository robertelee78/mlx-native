//! ADR-066: one Rust source for every IQ codebook table copy.
//!
//! Pins the sha256 of the little-endian table bytes to the values measured
//! from the frozen reference implementation, and asserts every generated
//! Metal block equals the rendering of `mlx_native::quant::iq_tables`.
//! Run with `MLX_BLESS_IQ_TABLES=1` to rewrite the shader blocks from the
//! Rust source.

use mlx_native::quant::iq_tables::{
    render_metal_iq_tables, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID,
    IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, METAL_IQ_TABLES_BEGIN, METAL_IQ_TABLES_END,
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const IQ2XXS_GRID_SHA256: &str = "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54";
const KSIGNS_IQ2XS_SHA256: &str =
    "a76742a603f8beca5212ecce0f1f02f11a4887fd2f7c8b15aca0ea3eb3380c31";
const KMASK_IQ2XS_SHA256: &str = "5ac9831b2e30eb285ef34f8501620f878432d5c04331ad1ae47f977a83ba41a5";

const IQ2XS_GRID_SHA256: &str =
    "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de";
const IQ2S_GRID_SHA256: &str =
    "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88";
const IQ3XXS_GRID_SHA256: &str =
    "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d";
const IQ3S_GRID_SHA256: &str =
    "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f";
const IQ1S_GRID_SHA256: &str =
    "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a";

/// Every shader that carries the IQ codebook tables.
const IQ_SHADERS: [&str; 4] = [
    "src/shaders/grid_block_readers.h",
    "src/shaders/quantized_matmul_id_ggml.metal",
    "src/shaders/quantized_matmul_id_mm.metal",
    "src/shaders/quantized_matmul_id_mm_tensor.metal",
];

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[test]
fn iq_tables_match_pinned_reference_digests() {
    fn grid_digest<const N: usize>(bytes: impl Iterator<Item = [u8; N]>) -> String {
        let mut digest = Sha256::new();
        for value in bytes {
            digest.update(value);
        }
        hex::encode(digest.finalize())
    }
    assert_eq!(
        grid_digest(IQ2XXS_GRID.iter().map(|v| v.to_le_bytes())),
        IQ2XXS_GRID_SHA256,
        "iq2xxs_grid"
    );
    assert_eq!(
        grid_digest(IQ2XS_GRID.iter().map(|v| v.to_le_bytes())),
        IQ2XS_GRID_SHA256,
        "iq2xs_grid"
    );
    assert_eq!(
        grid_digest(IQ2S_GRID.iter().map(|v| v.to_le_bytes())),
        IQ2S_GRID_SHA256,
        "iq2s_grid"
    );
    assert_eq!(
        grid_digest(IQ3XXS_GRID.iter().map(|v| v.to_le_bytes())),
        IQ3XXS_GRID_SHA256,
        "iq3xxs_grid"
    );
    assert_eq!(
        grid_digest(IQ3S_GRID.iter().map(|v| v.to_le_bytes())),
        IQ3S_GRID_SHA256,
        "iq3s_grid"
    );
    assert_eq!(
        grid_digest(IQ1S_GRID.iter().map(|v| v.to_le_bytes())),
        IQ1S_GRID_SHA256,
        "iq1s_grid"
    );
    assert_eq!(
        sha256_hex(&KSIGNS_IQ2XS),
        KSIGNS_IQ2XS_SHA256,
        "ksigns_iq2xs"
    );
    assert_eq!(sha256_hex(&KMASK_IQ2XS), KMASK_IQ2XS_SHA256, "kmask_iq2xs");
}

/// Byte range of the generated block (BEGIN line through the END line's
/// newline). Panics unless exactly one block exists.
fn generated_block_range(text: &str, path: &str) -> std::ops::Range<usize> {
    assert_eq!(
        text.matches(METAL_IQ_TABLES_BEGIN).count(),
        1,
        "{path}: exactly one {METAL_IQ_TABLES_BEGIN}"
    );
    assert_eq!(
        text.matches(METAL_IQ_TABLES_END).count(),
        1,
        "{path}: exactly one {METAL_IQ_TABLES_END}"
    );
    let start = text.find(METAL_IQ_TABLES_BEGIN).unwrap();
    let end_marker = text.find(METAL_IQ_TABLES_END).unwrap();
    assert!(start < end_marker, "{path}: markers out of order");
    let mut end = end_marker + METAL_IQ_TABLES_END.len();
    if text[end..].starts_with('\n') {
        end += 1;
    }
    start..end
}

#[test]
fn shader_iq_blocks_equal_the_rust_rendering() {
    let rendered = render_metal_iq_tables();
    let bless = std::env::var("MLX_BLESS_IQ_TABLES").as_deref() == Ok("1");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for relative in IQ_SHADERS {
        let path = root.join(relative);
        let text = std::fs::read_to_string(&path).expect("read shader");
        let range = generated_block_range(&text, relative);
        if bless {
            let mut updated = String::with_capacity(text.len());
            updated.push_str(&text[..range.start]);
            updated.push_str(&rendered);
            updated.push_str(&text[range.end..]);
            if updated != text {
                std::fs::write(&path, updated).expect("bless shader");
            }
        } else {
            assert!(
                text[range.clone()] == rendered,
                "{relative}: generated iq_tables block differs from src/quant/iq_tables.rs; \
                 rerun with MLX_BLESS_IQ_TABLES=1"
            );
        }
    }
}
