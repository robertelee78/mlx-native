#![cfg(target_vendor = "apple")]

use mlx_native::gguf::GgufFile;
use mlx_native::ops::deepseek41_vision::*;
use mlx_native::ops::ActivationPrecision;
use mlx_native::{DType, KernelRegistry, MlxDevice, MlxError};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn mapped_f32_is_valid_vision_input_but_never_a_writable_destination() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(b"x");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&9216u64.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes()); // F32 wire type
    bytes.extend_from_slice(&0u64.to_le_bytes());
    while bytes.len() % 32 != 0 {
        bytes.push(0);
    }
    bytes.resize(bytes.len() + 9216 * 4, 0);
    let path = std::env::temp_dir().join(format!(
        "deepseek41_vision_views_{}_{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&bytes).unwrap();
    drop(file);
    let device = MlxDevice::new().unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let mapped = gguf.load_tensor_mapped("x", &device).unwrap();
    std::fs::remove_file(&path).unwrap();
    let readonly = mapped.slice_view(0, 1024);
    assert!(!readonly.is_cpu_writable());
    let mut owned = device
        .alloc_buffer(1024 * 4, DType::F32, vec![1024])
        .unwrap();
    owned.as_mut_slice::<f32>().unwrap().fill(1.0);
    let params = DeepSeek41VisionRopeParams {
        grid_height: 1,
        grid_width: 1,
        heads: 16,
        head_dim: 64,
        patch_start: 0,
        patch_count: 1,
        theta: 10000.0,
    };
    let mut registry = KernelRegistry::new();
    let mut encoder = device.command_encoder().unwrap();
    let results = [
        dispatch_deepseek41_vision_rope(
            &mut encoder,
            &mut registry,
            device.metal_device(),
            &owned,
            &readonly,
            &params,
            ActivationPrecision::F32,
        ),
        dispatch_deepseek41_vision_unfold3x3(
            &mut encoder,
            &mut registry,
            device.metal_device(),
            &owned,
            &mapped,
            1,
            1,
            1024,
        ),
        dispatch_deepseek41_vision_gelu(
            &mut encoder,
            &mut registry,
            device.metal_device(),
            &owned,
            &readonly,
            ActivationPrecision::F32,
        ),
        dispatch_deepseek41_vision_swiglu_bf16(
            &mut encoder,
            &mut registry,
            device.metal_device(),
            &owned,
            &owned,
            &readonly,
        ),
    ];
    for result in results {
        assert!(matches!(result, Err(MlxError::InvalidArgument(_))));
    }
    dispatch_deepseek41_vision_gelu(
        &mut encoder,
        &mut registry,
        device.metal_device(),
        &readonly,
        &owned,
        ActivationPrecision::F32,
    )
    .unwrap();
    encoder.commit_and_wait().unwrap();
    assert!(owned
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .all(|value| value.to_bits() == 0));
    assert!(readonly
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .all(|value| value.to_bits() == 0));
}
