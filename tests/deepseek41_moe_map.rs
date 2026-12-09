//! Map0 parity for all V4.1 shapes, especially the new top-three specialization.
#![cfg(target_vendor = "apple")]

use mlx_native::ops::deepseek41::DeepSeek41Shape;
use mlx_native::ops::moe_mm_id_map0::{dispatch_moe_mm_id_map0, MoeMmIdMap0Params};
use mlx_native::{DType, KernelRegistry, MlxDevice};

#[test]
fn map_outputs_encode_token_and_slot_for_every_new_shape() {
    let device = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    for shape in [
        DeepSeek41Shape::Main,
        DeepSeek41Shape::Dspark,
        DeepSeek41Shape::SyntheticMain,
        DeepSeek41Shape::SyntheticDspark,
    ] {
        let (e, k) = (shape.experts(), shape.top_k());
        // Cross the cooperative load boundary, and exercise the final short tile.
        for tokens in [1, e + 5] {
            let stride = k + 2;
            let mut values = vec![-1; tokens * stride];
            let mut expected = vec![Vec::<i32>::new(); e];
            for token in 0..tokens {
                for slot in 0..k {
                    let expert = (token + slot) % e;
                    values[token * stride + slot] = expert as i32;
                    expected[expert].push((token * k + slot) as i32);
                }
            }
            let mut src = device
                .alloc_buffer(values.len() * 4, DType::I32, vec![tokens, stride])
                .unwrap();
            src.as_mut_slice::<i32>().unwrap().copy_from_slice(&values);
            let params = MoeMmIdMap0Params {
                ne02: e as i32,
                ne10: k as i32,
                ne11: k as i32,
                nb11: 0,
                nb12: 0,
                ne21: tokens as i32,
                ne20: k as i32,
                nb21: (stride * 4) as u64,
            };
            let bytes = std::mem::size_of::<MoeMmIdMap0Params>();
            let mut params_buf = device.alloc_buffer(bytes, DType::U8, vec![bytes]).unwrap();
            // Match the repr(C) dispatcher layout, including its alignment padding.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    &params as *const MoeMmIdMap0Params as *const u8,
                    params_buf.as_mut_slice::<u8>().unwrap().as_mut_ptr(),
                    bytes,
                );
            }
            let mut counts = device.alloc_buffer(e * 4, DType::U32, vec![e]).unwrap();
            let mut ids = device
                .alloc_buffer(e * tokens * 4, DType::I32, vec![e, tokens])
                .unwrap();
            let mut enc = device.command_encoder().unwrap();
            dispatch_moe_mm_id_map0(
                &mut enc,
                &mut registry,
                device.metal_device(),
                &src,
                &mut counts,
                &mut ids,
                &params_buf,
                e as u32,
                k as u32,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            let got_counts = counts.as_slice::<u32>().unwrap();
            let got_ids = ids.as_slice::<i32>().unwrap();
            for expert in 0..e {
                assert_eq!(
                    got_counts[expert] as usize,
                    expected[expert].len(),
                    "{shape:?} expert {expert}"
                );
                assert_eq!(
                    &got_ids[expert * tokens..expert * tokens + expected[expert].len()],
                    expected[expert],
                    "{shape:?} expert {expert}"
                );
            }
        }
    }
}
