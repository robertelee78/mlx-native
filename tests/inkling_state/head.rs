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
