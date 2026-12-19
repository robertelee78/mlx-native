use super::*;
use std::collections::HashMap;
use std::io::{Cursor, Read};

fn tape() -> HashMap<String, Vec<f32>> {
    let payload =
        std::process::Command::new(std::env::var("PYTHON").unwrap_or_else(|_| "python3".into()))
            .arg("-B")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/inkling_state/replay.py"
            ))
            .arg(std::env::var_os("ADR070_SCRIPTS").expect("B2 scripts directory"))
            .arg(std::env::var_os("ADR070_TAPE").expect("B2 control.npz"))
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("VECLIB_MAXIMUM_THREADS", "1")
            .output()
            .unwrap();
    assert!(
        payload.status.success(),
        "{}",
        String::from_utf8_lossy(&payload.stderr)
    );
    let mut data = HashMap::new();
    let mut reader = Cursor::new(payload.stdout.as_slice());
    while (reader.position() as usize) < payload.stdout.len() {
        let mut sizes = [0u32; 2];
        reader
            .read_exact(bytemuck::cast_slice_mut(&mut sizes))
            .unwrap();
        let mut name = vec![0; sizes[0] as usize];
        reader.read_exact(&mut name).unwrap();
        let mut values = vec![0f32; sizes[1] as usize];
        reader
            .read_exact(bytemuck::cast_slice_mut(&mut values))
            .unwrap();
        assert!(data
            .insert(String::from_utf8(name).unwrap(), values)
            .is_none());
    }
    data
}

#[test]
#[ignore = "requires the approved B2 --real tape and pinned oracle environment"]
fn real_layer_replay() {
    let data = tape();
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for physical in [11, 20] {
        let global = physical == 11;
        let s = if global { 3 } else { 1 };
        let m = if global { 2 } else { 4 };
        let cap = if global { 4 } else { 1024 };
        let mode = if global {
            Attention::Global { capacity: 4 }
        } else {
            Attention::Local
        };
        let batch = Batch::new(mode, 1, &[lane(3, 1)]).unwrap();
        let field = |k: &str| data[&format!("real{physical}/{k}")].as_slice();
        let check =
            |name: &str, x: &MlxBuffer| compare(&format!("real{physical}/{name}"), x, field(name));
        let fp = |name: &str, shape: &[usize]| {
            let values = field(name);
            assert_eq!(values.len(), shape.iter().product::<usize>());
            f(&d, shape, |i| values[i])
        };
        let narrow = |name: &str, shape: &[usize]| {
            let values = field(name);
            assert_eq!(values.len(), shape.iter().product::<usize>());
            bf(&d, shape, |i| values[i])
        };
        let dest = |shape: &[usize]| f(&d, shape, |_| f32::NAN);
        let live = fp("live", &[1, W]);
        let blocks = fp("completed", &[m, 1, W]);
        let attn_query = fp("attn_query", &[s, W]);
        let mlp_query = fp("mlp_query", &[1, W]);
        let depth = dest(&[s, 1, W]);
        let mixed = dest(&[1, 1, W]);
        let norm = narrow("norm", &[s, W]);
        let post = narrow("post_norm", &[1, W]);
        let inputs = dest(&[s, 1, W]);
        let mlp_input = dest(&[1, 1, W]);
        let mut e = d.command_encoder().unwrap();
        batch
            .dispatch_depth(
                &mut e,
                &mut r,
                &d,
                Some(&blocks),
                &live,
                &attn_query,
                &depth,
            )
            .unwrap();
        let message = dest(&[4, 1, W]);
        let make_gate = |start: usize, count: usize| {
            let down = field("down");
            let up = field("forget_gain");
            [
                message
                    .slice_view((start * W * 4) as u64, count * W)
                    .with_shape(vec![count, 1, W])
                    .unwrap(),
                bf(&d, &[count, 64, 2 * W], |i| down[start * 64 * 2 * W + i]),
                bf(&d, &[count, 2 * W, 64], |i| up[start * 64 * 2 * W + i]),
                dest(&[count, 1, 2 * W]),
                dest(&[count, 1, 64]),
            ]
        };
        let gates = global.then(|| [make_gate(0, 3), make_gate(3, 1)]);
        let gate = |i: usize| {
            gates.as_ref().map(|g| Messages {
                mixed: &g[i][0],
                down: &g[i][1],
                forget_gain: &g[i][2],
                pair: &g[i][3],
                mid: &g[i][4],
            })
        };
        let bank = global.then(|| {
            let v = field("bank");
            [
                f(&d, &[1, 1, W], |i| v[i]),
                f(&d, &[1, W], |i| v[W + i]),
                fp("message_query", &[4, W]),
            ]
        });
        if let Some([prior, partial, q]) = &bank {
            batch
                .dispatch_depth(&mut e, &mut r, &d, Some(prior), partial, q, &message)
                .unwrap();
        }
        batch
            .dispatch_inputs(&mut e, &mut r, &d, &depth, &norm, gate(0).as_ref(), &inputs)
            .unwrap();
        // The omitted dense and expert projections are fixed B2 inputs, not
        // inferred from candidate state. Check every native consumer boundary.
        let q = fp("raw_q", &[1, H, D]);
        let rel = fp("raw_rel", &[1, H, 16]);
        let qs = narrow("qs", &[H, D]);
        let rs = narrow("rs", &[H, 16]);
        let query = buf(&d, DType::BF16, &[1, H, D]);
        let relative = buf(&d, DType::BF16, &[1, H, 16]);
        let prior = |name: &str| {
            let src = field(name);
            bf(&d, &[1, cap, 8, D], |i| {
                src.get(i).copied().unwrap_or(f32::NAN)
            })
        };
        let old_k = prior("prior_k");
        let old_v = prior("prior_v");
        let past: [MlxBuffer; 4] = std::array::from_fn(|j| {
            let width = if j < 2 { K } else { W };
            let a = field(&format!("history/{j}"));
            bf(&d, &[1, 4, width], |i| {
                if i < 3 * width {
                    a[i]
                } else {
                    f32::NAN
                }
            })
        });
        let raw: [MlxBuffer; 4] = std::array::from_fn(|j| {
            let width = if j < 2 { K } else { W };
            let a = field(&format!("history/{j}"));
            f(&d, &[1, width], |i| a[3 * width + i])
        });
        let cache = VisitCache {
            keys: &old_k,
            values: &old_v,
            key_history: &past[0],
            value_history: &past[1],
            attention_history: &past[2],
            ffn_history: &past[3],
        };
        let kt = narrow("k_taps", &[4, K]);
        let vt = narrow("v_taps", &[4, K]);
        let dyns = global.then(|| [fp("k_dyn", &[1, 8, 4]), fp("v_dyn", &[1, 8, 4])]);
        let k = buf(&d, DType::BF16, &[1, 8, D]);
        let v = buf(&d, DType::BF16, &[1, 8, D]);
        let mut prepare = |enc: &mut CommandEncoder, rel_out: &MlxBuffer| {
            batch.dispatch_qkv(
                enc,
                &mut r,
                &d,
                &q,
                &rel,
                &qs,
                &rs,
                &query,
                rel_out,
                &cache,
                &raw[0],
                &raw[1],
                &kt,
                &vt,
                dyns.as_ref().map(|[x, y]| (x, y)),
                &k,
                &v,
            )
        };
        // An aliased relative output could corrupt the independent KV producer
        // or live history even though the individual operations are legal.
        let mut bad = d.command_encoder().unwrap();
        bad.start_capture();
        for owner in [&k, &past[2]] {
            let alias = owner
                .slice_view(0, H * 16)
                .with_shape(vec![1, H, 16])
                .unwrap();
            assert!(prepare(&mut bad, &alias).is_err());
        }
        assert!(bad.take_capture().unwrap().is_empty());
        prepare(&mut e, &relative).unwrap();
        let profiles = narrow("profiles", &[16, K]);
        let sink = fp("attention/sink", &[1, H]);
        let out_gate = fp("out_gate", &[1, H, D]);
        let gated = dest(&[1, H, D]);
        batch
            .dispatch_attention(
                &mut e, &mut r, &d, &query, &relative, &profiles, &sink, &out_gate, &old_k, &old_v,
                &k, &v, None, &gated,
            )
            .unwrap();
        let at = narrow("attn_conv", &[4, W]);
        let ft = narrow("mlp_conv", &[4, W]);
        let residual = dest(&[1, W]);
        let output = dest(&[1, W]);
        batch
            .dispatch_writer(
                &mut e,
                &mut r,
                &d,
                &cache,
                &raw[2],
                &at,
                &live,
                Finish::Attention,
                &residual,
            )
            .unwrap();
        batch
            .dispatch_depth(
                &mut e,
                &mut r,
                &d,
                Some(&blocks),
                &residual,
                &mlp_query,
                &mixed,
            )
            .unwrap();
        batch
            .dispatch_inputs(
                &mut e,
                &mut r,
                &d,
                &mixed,
                &post,
                gate(1).as_ref(),
                &mlp_input,
            )
            .unwrap();
        batch
            .dispatch_writer(
                &mut e,
                &mut r,
                &d,
                &cache,
                &raw[3],
                &ft,
                &residual,
                Finish::Ffn,
                &output,
            )
            .unwrap();
        // Basis values expose every normalized BF16 probability through the
        // public gated consumer. The missing mass belongs to the sink.
        let basis = bf(&d, &[1, cap, 8, D], |i| {
            if i / K >= 3 {
                f32::NAN
            } else if i / K == i % D {
                1.
            } else {
                0.
            }
        });
        let last = bf(&d, &[1, 8, D], |i| if i % D == 3 { 1. } else { 0. });
        let open = f(&d, &[1, H, D], |_| 100.);
        let probabilities = dest(&[1, H, D]);
        batch
            .dispatch_attention(
                &mut e,
                &mut r,
                &d,
                &query,
                &relative,
                &profiles,
                &sink,
                &open,
                &old_k,
                &basis,
                &k,
                &last,
                None,
                &probabilities,
            )
            .unwrap();
        let zero = buf(&d, DType::F32, &[1, W]);
        let writer = dest(&[1, W]);
        let ffn = dest(&[1, W]);
        batch
            .dispatch_writer(
                &mut e,
                &mut r,
                &d,
                &cache,
                &raw[2],
                &at,
                &zero,
                Finish::Attention,
                &writer,
            )
            .unwrap();
        batch
            .dispatch_writer(
                &mut e,
                &mut r,
                &d,
                &cache,
                &raw[3],
                &ft,
                &zero,
                Finish::Ffn,
                &ffn,
            )
            .unwrap();
        batch
            .dispatch_commit(
                &mut e,
                &mut r,
                &d,
                &cache,
                &k,
                &v,
                [&raw[0], &raw[1], &raw[2], &raw[3]],
                &[1],
            )
            .unwrap();
        e.commit_and_wait().unwrap();
        for name in [
            "queries",
            "kv",
            "attention_short",
            "depth",
            "norm",
            "writer",
            "commit",
        ] {
            origin(&r, &format!("inkling_state_{name}"))
        }
        if global {
            check("messages", &message);
            origin(&r, "hf2q_dense_gemv_bf16_f32_4");
            check("attention_inputs", &inputs)
        } else {
            for i in 0..3 {
                compare(
                    "shared local input",
                    &inputs,
                    &field("attention_inputs")[i * W..(i + 1) * W],
                )
            }
        }
        let expected = field("attention/probability");
        let mut basis_expected = vec![0.; H * D];
        for h in 0..H {
            basis_expected[h * D..h * D + 4].copy_from_slice(&expected[h * 4..h * 4 + 4]);
        }
        compare(
            &format!("real{physical}/attention/probability"),
            &probabilities,
            &basis_expected,
        );
        for (site, x) in [
            ("depth", &depth),
            ("attention/query", &query),
            ("attention/rel", &relative),
            ("attention/key", &k),
            ("attention/value", &v),
            ("attention/gated", &gated),
            ("writer", &writer),
            ("ffn", &ffn),
            ("residual", &residual),
            ("mlp_input", &mlp_input),
            ("output", &output),
        ] {
            check(site, x)
        }
        for (j, h) in past.iter().enumerate() {
            for (a, &y) in bs(h).iter().zip(field(&format!("history/{j}"))) {
                assert_eq!(a.to_f32().to_bits(), y.to_bits())
            }
        }
        for (cache, x) in [(&old_k, &k), (&old_v, &v)] {
            assert_eq!(&bs(cache)[3 * K..4 * K], bs(x))
        }
    }
}
