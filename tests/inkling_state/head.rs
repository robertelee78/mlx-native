use super::*;

#[test]
fn mixed_classifier_restores_original_order_and_all_logit_bits() {
    let d = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    // Partial final strip, threadgroup, and both exponent boundaries.
    let n = 3077;
    let w = bf(&d, &[n, W], |i| {
        let row = i / W;
        let bits = if row % 5 == 0 && i % W == row % W {
            [0x35ff, 0x3e00, 0x8000, 0x0001][row % 4]
        } else {
            let v = (i as u32).wrapping_mul(0x9e3779b1);
            (0x3600 + ((v >> 16) as u16 & 0x7ff)) | (v as u16 & 0x8000)
        };
        bf16::from_bits(bits).to_f32()
    });
    let bank = PackedHead::load(&d, n, |row, dst| {
        dst.copy_from_slice(&w.as_slice::<u16>().unwrap()[row * W..row * W + dst.len()]);
        Ok(())
    })
    .unwrap();
    for rows in 1..=4 {
        let x = f(&d, &[rows, W], |i| ((i * 157 % 263) as f32 - 130.) / 71.);
        let reference = buf(&d, DType::F32, &[rows, n]);
        let actual = buf(&d, DType::F32, &[rows, n]);
        let mut e = d.command_encoder().unwrap();
        dispatch_ordered_projection(&mut e, &mut registry, &d, &x, &w, &reference).unwrap();
        bank.dispatch(&mut e, &mut registry, &d, &x, &actual)
            .unwrap();
        e.commit_and_wait().unwrap();
        origin(&registry, "inkling_state_head");
        origin(&registry, "inkling_state_packed_head");
        for (i, (a, b)) in fs(&actual).iter().zip(fs(&reference)).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{rows} rows, word {i}");
        }
    }
}

#[test]
fn classifier_rejects_extent_changes_and_second_pass_read_failure() {
    let d = MlxDevice::new().unwrap();
    for first in [0, 0x3600] {
        let mut value = first;
        let result = PackedHead::load(&d, 1, |_, dst| {
            dst.fill(value);
            value ^= 0x3600;
            Ok(())
        });
        assert!(result.err().unwrap().to_string().contains("changed"));
    }
    let mut pass = 0;
    let result = PackedHead::load(&d, 129, |row, dst| {
        pass += usize::from(row == 0);
        if pass == 2 && row == 128 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        dst.fill(0x3600);
        Ok(())
    });
    assert!(result.err().unwrap().to_string().contains("row 128"));
}

#[test]
fn attention_tiles_restore_literal_remainders_and_replay_tiny_operands() {
    let d = MlxDevice::new().unwrap();
    let mut registry = KernelRegistry::new();
    const N: usize = H * D;
    // Three literal rows, so the final encodable column must stay literal too.
    let w = bf(&d, &[N, W], |i| {
        let (col, k) = (i / W, i % W);
        match (col, k) {
            (11, 0) => bf16::from_bits(0x007f).to_f32(),
            (77, 1) => 65536.,
            (130, 2) => -0.,
            _ => {
                let v = (i as u32).wrapping_mul(0x9e3779b1);
                bf16::from_bits((0x3600 + ((v >> 16) as u16 & 0x7ff)) | (v as u16 & 0x8000))
                    .to_f32()
            }
        }
    });
    let bank = PackedInput::load(&d, |row, dst| {
        dst.copy_from_slice(&w.as_slice::<u16>().unwrap()[row * W..row * W + dst.len()]);
        Ok(())
    })
    .unwrap();
    for rows in [1, 2, 4, 5, 15, 16, 127, 128] {
        let values = |i: usize| match i / W % 4 {
            0 if i % W == 0 => 65536.,
            1 if i % W == 1 => f32::from_bits(0x00400001),
            0 | 1 => 0.,
            _ => ((i * 157 % 263) as f32 - 130.) / 71.,
        };
        let reference = buf(&d, DType::F32, &[rows, N]);
        let actual = buf(&d, DType::F32, &[rows, N]);
        for x in [bf(&d, &[rows, W], values), f(&d, &[rows, W], values)] {
            let mut e = d.command_encoder().unwrap();
            dispatch_ordered_projection(&mut e, &mut registry, &d, &x, &w, &reference).unwrap();
            bank.dispatch(&mut e, &mut registry, &d, &x, &actual)
                .unwrap();
            e.commit_and_wait().unwrap();
            assert!(fs(&actual)[11].is_normal());
            if rows > 1 {
                assert!(fs(&actual)[N + 77].is_normal());
            }
            for (i, (a, b)) in fs(&actual).iter().zip(fs(&reference)).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{:?} {rows} rows, word {i}",
                    x.dtype()
                );
            }
        }
    }
    for name in [
        "inkling_state_packed_input_bf",
        "inkling_state_packed_input",
        "inkling_state_packed_tile",
    ] {
        origin(&registry, name);
    }
    // A late dense output alias must not enqueue either packed write.
    let x = bf(&d, &[1, W], |i| if i == 0 { 1. } else { 0. });
    let y = buf(&d, DType::F32, &[1, H, D]);
    let z = buf(&d, DType::F32, &[1, N]);
    let mut e = d.command_encoder().unwrap();
    e.start_capture();
    assert!(PackedInput::dispatch_group(
        &mut e,
        &mut registry,
        &d,
        &x,
        [(&bank, &y), (&bank, &z)],
        &[(&x, &w, &z)]
    )
    .is_err());
    assert!(e.take_capture().unwrap().is_empty());
    let dense = buf(&d, DType::F32, &[1, N]);
    PackedInput::dispatch_group(
        &mut e,
        &mut registry,
        &d,
        &x,
        [(&bank, &y), (&bank, &z)],
        &[(&x, &w, &dense)],
    )
    .unwrap();
    e.commit_and_wait().unwrap();
    assert_eq!(fs(&y), fs(&dense));
    assert_eq!(fs(&z), fs(&dense));
}

#[test]
fn changing_one_row_inside_a_packed_tile_remainder_is_rejected() {
    let d = MlxDevice::new().unwrap();
    let mut pass = 0;
    let result = PackedInput::load(&d, |row, dst| {
        pass += usize::from(row == 0);
        dst.fill(0x3600);
        if row == 0 {
            dst[0] = 0;
            if pass == 2 {
                dst[W] = 0;
            }
        }
        Ok(())
    });
    assert!(result.err().unwrap().to_string().contains("changed"));
}
