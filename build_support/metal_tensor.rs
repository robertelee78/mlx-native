use std::{fs, path::Path, process::Command};

pub const Q4_TENSOR_SHADER_STEM: &str = "quantized_matmul_mm_tensor";
const MISSING_METAL_TENSOR_DIAGNOSTIC: &str = "fatal error: 'metal_tensor' file not found";

/// The only compiler failure that represents an unavailable optional SDK
/// capability. Every other failure in a release-qualified tensor shader is
/// a source or toolchain regression and must remain fatal.
pub fn is_exact_missing_metal_tensor_capability(shader_stem: &str, stderr: &str) -> bool {
    if shader_stem != Q4_TENSOR_SHADER_STEM && !requires_flash41_artifact(shader_stem) {
        return false;
    }
    let mut error_lines = stderr.lines().filter(|line| line.contains("error:"));
    error_lines
        .next()
        .is_some_and(|line| line.contains(MISSING_METAL_TENSOR_DIAGNOSTIC))
        && error_lines.next().is_none()
}

pub fn requires_flash41_artifact(stem: &str) -> bool {
    matches!(
        stem,
        "deepseek41_served_dense"
            | "deepseek41_served_experts"
            | "deepseek41_served_index"
            | "deepseek41_decode"
            | "deepseek41_prefill"
            | "deepseek41_head"
            | "deepseek41_vision_served"
    )
}

pub fn verify_flash41_exports(shader_paths: &[&Path], metallib_path: &Path) {
    if shader_paths.is_empty() {
        return;
    }
    let symbols = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal-nm",
            "--defined-only",
            "--just-symbol-name",
        ])
        .arg(metallib_path)
        .output()
        .expect("mlx-native build.rs: cannot inspect required Flash-1214 Metal exports");
    assert!(
        symbols.status.success(),
        "mlx-native build.rs: cannot inspect required Flash-1214 Metal exports: {}",
        String::from_utf8_lossy(&symbols.stderr),
    );
    let names = String::from_utf8(symbols.stdout)
        .expect("mlx-native build.rs: Metal export names are not UTF-8");
    for path in shader_paths {
        let stem = path
            .file_stem()
            .and_then(|name| name.to_str())
            .expect("shader stem");
        let source = fs::read_to_string(path).expect("read required shader source");
        let plain_exports: &[&str] = match stem {
            "deepseek41_served_experts" => &[
                "deepseek41_served_dense_decode_shared_one",
                "deepseek41_served_dense_decode_down_mx_compact_expand",
            ],
            "deepseek41_served_index" => &[
                "deepseek41_served_index_decode",
                "deepseek41_served_index_gather",
                "deepseek41_served_index_prefill",
                "deepseek41_served_index_prefill_gather",
            ],
            "deepseek41_vision_served" => &[
                "deepseek41_vision_served_attention",
                "deepseek41_vision_served_linear",
            ],
            "deepseek41_decode" => &["deepseek41_decode_merge", "deepseek41_decode_dspark"],
            "deepseek41_head" => &["deepseek41_head_quantize", "deepseek41_head_fast"],
            _ => &[],
        };
        let mut checked = 0;
        for name in plain_exports {
            assert!(
                names.lines().any(|symbol| symbol == *name),
                "mlx-native build.rs: linked Metal artifact is missing required export {name} from {}",
                path.display(),
            );
            checked += 1;
        }
        for attribute in source.split("[[host_name(").skip(1) {
            let name = attribute
                .trim_start()
                .strip_prefix('"')
                .and_then(|text| text.split_once('"').map(|(name, _)| name))
                .expect("mlx-native build.rs: required shader host_name must be a literal");
            assert!(
                names.lines().any(|symbol| symbol == name),
                "mlx-native build.rs: linked Metal artifact is missing required export {name} from {}",
                path.display(),
            );
            checked += 1;
        }
        assert!(
            checked > 0,
            "mlx-native build.rs: no required exports defined for {stem}"
        );
    }
}
