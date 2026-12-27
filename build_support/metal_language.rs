//! The language that the prebuilt kernels are compiled in, for `build.rs` and
//! for the test that compiles every shader.

use std::process::Command;

/// Metal 4.0 for macOS 26.2, or nothing if this compiler does not know 4.0.
///
/// The target decides which matmul functions the tensor header uses. Below
/// 26.2 it takes those of the result for the operands too, and kernels that
/// fill the operands themselves return wrong numbers. See
/// `tensor_operands_have_places` in `src/kernel_registry.rs`.
///
/// The probe runs without `MACOSX_DEPLOYMENT_TARGET`, like the shader builds.
pub fn language_args() -> &'static [&'static str] {
    const ARGS: &[&str] = &["-std=metal4.0", "-mmacosx-version-min=26.2"];
    let output = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal"])
        .args(ARGS)
        .args(["-x", "metal", "-c", "/dev/null", "-o", "/dev/null"])
        .env_remove("MACOSX_DEPLOYMENT_TARGET")
        .output()
        .expect("xcrun metal");
    if output.status.success() {
        return ARGS;
    }
    // Any other failure must not end in a library that macOS 26 refuses.
    let reason = String::from_utf8_lossy(&output.stderr);
    assert!(
        reason.contains("invalid value 'metal4.0'"),
        "the Metal compiler failed on an empty file: {reason}"
    );
    &[]
}
