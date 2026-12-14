//! This binary alone owns its process-wide Metal counter.
#![cfg(target_vendor = "apple")]
use mlx_native::{barrier_count, DType, GraphExecutor, KernelRegistry, MlxDevice};

#[test]
fn native_fence_covers_only_an_adjacent_live_conflict() {
    let device = MlxDevice::new().unwrap();
    let executor = GraphExecutor::new(device.clone());
    let mut registry = KernelRegistry::new();
    let plane = || device.alloc_buffer(16, DType::F32, vec![4]).unwrap();
    let mut x = plane();
    x.as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&[1., 2., 3., 4.]);
    let y = plane();
    let z = plane();
    let out = plane();
    for capture in [true, false] {
        let mut s = if capture {
            executor.begin_recorded()
        } else {
            executor.begin()
        }
        .unwrap();
        let start = barrier_count();
        s.barrier_between(&[&x], &[&y]);
        s.elementwise_add(
            &mut registry,
            device.metal_device(),
            &x,
            &x,
            &y,
            4,
            DType::F32,
        )
        .unwrap();
        s.encoder_mut().memory_barrier();
        s.barrier_between(&[&x, &y], &[&z]);
        if !capture {
            assert_eq!(barrier_count() - start, 1);
        }
        // Access through the native encoder, not the tracked session wrapper.
        mlx_native::ops::elementwise::elementwise_add(
            s.encoder_mut(),
            &mut registry,
            device.metal_device(),
            &x,
            &y,
            &z,
            4,
            DType::F32,
        )
        .unwrap();
        s.barrier_between(&[&y, &z], &[&out]);
        s.elementwise_add(
            &mut registry,
            device.metal_device(),
            &z,
            &y,
            &out,
            4,
            DType::F32,
        )
        .unwrap();
        assert_eq!(s.barrier_count(), 2);
        s.finish().unwrap();
        assert_eq!(barrier_count() - start, if capture { 3 } else { 2 });
        assert_eq!(out.as_slice::<f32>().unwrap(), &[5., 10., 15., 20.]);
    }
}
