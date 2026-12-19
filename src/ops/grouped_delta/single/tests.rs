use super::*;
use half::bf16;
use KernelArg::Buffer;

// The host accepts -inf masks, but rejects rows without finite mass. The
// device cannot raise that error: it must write a non-publishable witness.
#[test]
fn cutoff_masks_subnormals_and_nonfinite_routes() -> Result<()> {
    let dev = MlxDevice::new()?;
    let kernels = Kernels::new(&dev, &mut KernelRegistry::new())?;
    let mut row = dev.alloc_buffer(512, BF16, vec![1, 256])?;
    let ids = dev.alloc_buffer(32, I32, vec![8])?;
    let weights = dev.alloc_buffer(16, BF16, vec![8])?;
    let order = dev.alloc_buffer(32, I32, vec![8])?;
    let mut run = |x: [f32; 256], winners: Option<[i32; 8]>| -> Result<()> {
        let rounded = x.map(bf16::from_f32);
        row.as_logical_mut_slice::<bf16>()?
            .copy_from_slice(&rounded);
        let mut enc = dev.command_encoder()?;
        encode(
            &mut enc,
            &kernels.route,
            [Buffer(&row), Buffer(&ids), Buffer(&weights), Buffer(&order)],
            1,
            1,
            32,
        );
        enc.commit_and_wait()?;
        let actual = ids.as_logical_slice::<i32>()?;
        let scores = weights.as_logical_slice::<bf16>()?;
        let permutation = order.as_logical_slice::<i32>()?;
        let Some(winners) = winners else {
            assert!(scores.iter().all(|v| v.is_nan()));
            assert!(actual.iter().all(|v| (0..256).contains(v)));
            assert!(permutation.iter().all(|v| (0..8).contains(v)));
            return Ok(());
        };
        assert_eq!(actual, winners);
        let mut slots: [i32; 8] = std::array::from_fn(|i| i as i32);
        slots.sort_by_key(|&i| winners[i as usize]);
        assert_eq!(permutation, slots);
        let logits = rounded.map(bf16::to_f32);
        let peak = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let mass = logits.map(|l| (l - peak).exp());
        let inv = mass.iter().sum::<f32>().recip();
        let top = winners.map(|i| mass[i as usize] * inv);
        let selected = top.iter().sum::<f32>();
        assert_eq!(scores, top.map(|s| bf16::from_f32(s / selected)));
        Ok(())
    };
    for (delta, winner) in [(0., 7), (1e-9, 7), (1e-5, 255)] {
        let mut x = [0.; 256];
        x[..7].fill(2.);
        x[255] = delta;
        run(x, Some([0, 1, 2, 3, 4, 5, 6, winner]))?;
    }
    let mut x = [f32::NEG_INFINITY; 256];
    run(x, None)?;
    x[247] = 1.;
    run(x, Some([247, 0, 1, 2, 3, 4, 5, 6]))?;
    x[95] = bf16::from_bits(1).to_f32();
    x[63] = 0.;
    x[191] = -120.;
    run(x, Some([247, 63, 95, 0, 1, 2, 3, 4]))?;
    for bad in [f32::NAN, f32::INFINITY] {
        x[184] = bad;
        run(x, None)?;
    }
    Ok(())
}

#[test]
fn attention_uses_each_heads_interleaved_gate_and_rounded_sigmoid() -> Result<()> {
    let dev = MlxDevice::new()?;
    let kernels = Kernels::new(&dev, &mut KernelRegistry::new())?;
    let mut input = dev.alloc_buffer(8192, BF16, vec![1, 16, 256])?;
    let mut pair = dev.alloc_buffer(16384, BF16, vec![1, 8192])?;
    let mut table = dev.alloc_buffer(131072, BF16, vec![65536])?;
    let output = dev.alloc_buffer(8192, BF16, vec![1, 4096])?;
    for (i, v) in table.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
        *v = bf16::from_f32(1. / (1. + (-bf16::from_bits(i as u16).to_f32()).exp()));
    }
    let pairs = pair.as_logical_mut_slice::<bf16>()?;
    pairs.fill(bf16::NAN);
    let mut expected = Vec::new();
    for (i, v) in input.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
        let gate = bf16::from_f32(((i * 79 % 1019) as f32 - 510.) / 64.);
        pairs[(i / 256) * 512 + 256 + i % 256] = gate;
        *v = bf16::from_f32((i % 31) as f32 / 7. - 1.);
        let sigmoid = bf16::from_f32(1. / (1. + (-gate.to_f32()).exp()));
        expected.push(bf16::from_f32(v.to_f32() * sigmoid.to_f32()));
    }
    let mut enc = dev.command_encoder()?;
    let alias = input.with_shape(vec![1, 4096])?;
    assert!(kernels
        .attention_gate(&mut enc, &dev, &input, &pair, &table, &alias)
        .is_err());
    kernels.attention_gate(&mut enc, &dev, &input, &pair, &table, &output)?;
    enc.commit_and_wait()?;
    assert_eq!(output.as_logical_slice::<bf16>()?, expected);
    Ok(())
}

#[test]
fn prefill_last_tile_matches_serial_rounding_without_padding() -> Result<()> {
    let dev = MlxDevice::new()?;
    let kernels = Kernels::new(&dev, &mut KernelRegistry::new())?;
    let alloc = |m, n| dev.alloc_buffer(m * n * 2, BF16, vec![m, n]);
    let mut w = alloc(33, 2048)?;
    for (i, v) in w.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
        *v = bf16::from_f32(((i * 53 % 1291) as f32 - 645.) / 73.);
    }
    for rows in [2, 15, 16, 17, 120, 128, 255, 256, 257] {
        let mut input = alloc(rows, 2048)?;
        for (i, v) in input.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
            *v = bf16::from_f32(((i * 37 % 1259) as f32 - 629.) / 31.);
        }
        let out = alloc(rows, 33)?;
        let mut enc = dev.command_encoder()?;
        let product = kernels.project(&mut enc, &dev, &w, &input, &out);
        if rows > 256 {
            assert!(product.is_err());
            continue;
        }
        product?;
        let serial = (0..rows)
            .map(|r| {
                let row = input
                    .slice_view((r * 4096) as u64, 2048)
                    .with_shape(vec![1, 2048])?;
                let golden = alloc(1, 33)?;
                kernels.project(&mut enc, &dev, &w, &row, &golden)?;
                Ok(golden)
            })
            .collect::<Result<Vec<_>>>()?;
        enc.commit_and_wait()?;
        for (i, expected) in serial.iter().enumerate() {
            assert_eq!(
                &out.as_logical_slice::<bf16>()?[i * 33..(i + 1) * 33],
                expected.as_logical_slice::<bf16>()?,
                "row {i}/{rows}"
            );
        }
    }
    Ok(())
}

#[test]
fn ragged_shared_gate_rounds_before_adding_to_routed_rows() -> Result<()> {
    let dev = MlxDevice::new()?;
    let kernels = Kernels::new(&dev, &mut KernelRegistry::new())?;
    let rows = 17;
    let data = |n: usize, scale: f32| -> Result<B> {
        let mut b = dev.alloc_buffer(2 * rows * n, BF16, vec![rows, n])?;
        for (i, v) in b.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
            *v = bf16::from_f32(((i * 37 % 97) as f32 - 48.) / scale);
        }
        Ok(b)
    };
    let gate = data(512, 19.)?;
    let up = data(512, -27.)?;
    let shared = data(2048, 11.)?;
    let scale = data(1, 29.)?;
    let output = data(2048, -41.)?;
    let hidden = data(512, 1.)?;
    let mut silu = dev.alloc_buffer(131072, BF16, vec![65536])?;
    let mut sigmoid = dev.alloc_buffer(131072, BF16, vec![65536])?;
    for (i, (s, g)) in silu
        .as_logical_mut_slice::<bf16>()?
        .iter_mut()
        .zip(sigmoid.as_logical_mut_slice::<bf16>()?)
        .enumerate()
    {
        let v = bf16::from_bits(i as u16).to_f32();
        *s = bf16::from_f32(v / (1. + (-v).exp()));
        *g = bf16::from_f32(1. / (1. + (-v).exp()));
    }
    let mut expected = output.as_logical_slice::<bf16>()?.to_vec();
    let bf = bf16::from_f32;
    for (i, (v, &x)) in expected
        .iter_mut()
        .zip(shared.as_logical_slice::<bf16>()?)
        .enumerate()
    {
        let g = scale.as_logical_slice::<bf16>()?[i / 2048].to_f32();
        let prob = bf(1. / (1. + (-g).exp()));
        *v = bf(v.to_f32() + bf(x.to_f32() * prob.to_f32()).to_f32());
    }
    let mut enc = dev.command_encoder()?;
    assert!(kernels
        .add_shared(&mut enc, &dev, &shared, &scale, &sigmoid, &shared)
        .is_err());
    kernels.activate_shared(&mut enc, &dev, &gate, &up, &silu, &hidden)?;
    kernels.add_shared(&mut enc, &dev, &shared, &scale, &sigmoid, &output)?;
    enc.commit_and_wait()?;
    assert_eq!(output.as_logical_slice::<bf16>()?, expected);
    for ((v, g), u) in hidden
        .as_logical_slice::<bf16>()?
        .iter()
        .zip(gate.as_logical_slice::<bf16>()?)
        .zip(up.as_logical_slice::<bf16>()?)
    {
        let x = g.to_f32();
        assert_eq!(*v, bf(bf(x / (1. + (-x).exp())).to_f32() * u.to_f32()));
    }
    Ok(())
}

#[test]
fn panel_layout_preserves_partial_row_projection_and_validates_whole_tiles() -> Result<()> {
    let dev = MlxDevice::new()?;
    let ops = Kernels::new(&dev, &mut KernelRegistry::new())?;
    for (n, k) in [(80, 2048), (256, 512), (48, 4096)] {
        let shape = panel_shape(&[n, k])?;
        let mut w = dev.alloc_buffer(n * k * 2, BF16, vec![n, k])?;
        let tiled = dev.alloc_buffer(n * k * 2, BF16, shape)?;
        let src = w.as_logical_mut_slice::<bf16>()?;
        for (i, x) in src.iter_mut().enumerate() {
            *x = bf16::from_f32(((i * 619 + 113) % 1087) as f32 / 1024. - 0.5);
        }
        let mut enc = dev.command_encoder()?;
        let partial = w.slice_view(0, n * k - 1);
        assert!(ops
            .pack_panels(&mut enc, &dev, &partial, &tiled.slice_view(0, n * k - 1), k)
            .is_err());
        let tile = w.slice_view(0, 16 * k);
        assert!(ops
            .pack_panels(&mut enc, &dev, &tile, &tiled.slice_view(0, 16 * k - 1), k)
            .is_err());
        assert!(ops.pack_panels(&mut enc, &dev, &tile, &tile, k).is_err());
        assert!(ops
            .pack_panels(&mut enc, &dev, &tile, &tiled.slice_view(4, 16 * k), k)
            .is_err());
        for start in (0..n * k).step_by(32 * k) {
            let count = (n * k - start).min(32 * k);
            let offset = (start * 2) as u64;
            ops.pack_panels(
                &mut enc,
                &dev,
                &w.slice_view(offset, count),
                &tiled.slice_view(offset, count),
                k,
            )?;
        }
        enc.commit_and_wait()?;
        let packed = tiled.as_logical_slice::<u16>()?;
        let words = w.as_logical_slice::<u16>()?;
        for i in 0..n {
            for j in 0..k {
                assert_eq!(
                    packed[(i / 16) * 16 * k + (j / 64) * 1024 + (i % 16) * 64 + j % 64],
                    words[i * k + j]
                );
            }
        }
        for m in [1, 15, 16, 17, 120, 128] {
            let mut x = dev.alloc_buffer(m * k * 2, BF16, vec![m, k])?;
            for (i, v) in x.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
                *v = bf16::from_f32(((i * 91 + 21) % 1321) as f32 / 23. - 31.);
            }
            let base = dev.alloc_buffer(m * n * 2, BF16, vec![m, n])?;
            let target = dev.alloc_buffer(m * n * 2, BF16, vec![m, n])?;
            let mut enc = dev.command_encoder()?;
            ops.project(&mut enc, &dev, &w, &x, &base)?;
            ops.project(&mut enc, &dev, &tiled, &x, &target)?;
            enc.commit_and_wait()?;
            assert_eq!(
                base.as_logical_slice::<u16>()?,
                target.as_logical_slice::<u16>()?
            );
            for bank in [&w, &tiled] {
                for mode in [
                    Projection::Ahead,
                    Projection::BroadcastTwo,
                    Projection::BroadcastFour,
                ] {
                    let mut enc = dev.command_encoder()?;
                    let target = dev.alloc_buffer(m * n * 2, BF16, vec![m, n])?;
                    let res = ops.project_ordered(&mut enc, &dev, bank, &x, &target, mode);
                    if m != 1 || (mode == Projection::Ahead && bank.shape().len() == 2) {
                        assert!(res.is_err());
                        continue;
                    }
                    res?;
                    enc.commit_and_wait()?;
                    assert_eq!(
                        base.as_logical_slice::<u16>()?,
                        target.as_logical_slice::<u16>()?
                    );
                }
            }
        }
    }
    for (n, k) in [(17, 2048), (16, 128)] {
        let mut enc = dev.command_encoder()?;
        let w = dev.alloc_buffer(n * k * 2, BF16, vec![n, k])?;
        let x = dev.alloc_buffer(k * 2, BF16, vec![1, k])?;
        let out = dev.alloc_buffer(n * 2, BF16, vec![1, n])?;
        assert!(ops
            .project_ordered(&mut enc, &dev, &w, &x, &out, Projection::BroadcastFour)
            .is_err());
    }
    assert!(panel_shape(&[248321, 2048]).is_err());
    assert!(panel_shape(&[32, 96]).is_err());
    assert!(panel_shape(&[257, 2048, 512]).is_err());
    Ok(())
}

#[test]
fn panel_tail_preserves_other_experts_and_one_row_at_allocation_end() -> Result<()> {
    use KernelArg::Bytes;
    let dev = MlxDevice::new()?;
    let op = Kernels::new(&dev, &mut KernelRegistry::new())?;
    for (down, k, n) in [(0u8, 2048, 1024), (1, 512, 2048)] {
        let mut bank = dev.alloc_buffer(4 * k * n, BF16, vec![2, n, k])?;
        for (i, w) in bank.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
            *w = bf16::from_f32(((i * 43 + 19) % 1013) as f32 / 512. - 1.);
        }
        for rows in [16usize, 24, 32] {
            let mut x = dev.alloc_buffer(2 * k * rows, BF16, vec![rows, k])?;
            for (i, v) in x.as_logical_mut_slice::<bf16>()?.iter_mut().enumerate() {
                *v = bf16::from_f32(((i * 73 + 17) % 1031) as f32 / 512. - 1.);
            }
            let mut tiles = vec![];
            for start in (0..rows - 1).step_by(16) {
                tiles.push([
                    0u16,
                    start as u16,
                    (rows - 1 - start).min(16) as u16,
                    rows as u16,
                ]);
            }
            tiles.push([1, (rows - 1) as u16, 1, rows as u16]);
            let base = dev.alloc_buffer(2 * n * rows, BF16, vec![rows, n])?;
            let mut test = dev.alloc_buffer(2 * n * rows, BF16, vec![rows, n])?;
            test.as_logical_mut_slice::<u16>()?.fill(0x7fc1);
            let mut enc = dev.command_encoder()?;
            for (kernel, out) in [(&op.panel_rows, &base), (&op.panel_full, &test)] {
                encode(
                    &mut enc,
                    kernel,
                    [
                        Buffer(&bank),
                        Buffer(&x),
                        Bytes(bytemuck::cast_slice(&tiles)),
                        Buffer(out),
                        Bytes(&[down]),
                    ],
                    n / 16,
                    tiles.len(),
                    32,
                );
            }
            enc.commit_and_wait()?;
            assert_eq!(
                base.as_logical_slice::<u16>()?,
                test.as_logical_slice::<u16>()?
            );
        }
    }
    Ok(())
}
