//! Replay the reviewed captures without importing a reference runtime. Only the
//! tiny synthetic fixture contains weights; real.safetensors contains the
//! trained branch and coefficient pairs (not any trained projection weights).
use super::*;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

fn fixture(name: &str, digest: &str) -> Vec<u8> {
    let dir = std::path::PathBuf::from(
        std::env::var_os("ADR069_B2").expect("set ADR069_B2 to the reviewed capture directory"),
    );
    let bytes = std::fs::read(dir.join(format!("{name}.safetensors"))).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&bytes)),
        digest,
        "unreviewed {name}"
    );
    bytes
}
fn values(src: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let tensor = src.tensor(name).unwrap();
    match tensor.dtype() {
        Dtype::BF16 => tensor
            .data()
            .chunks_exact(2)
            .map(|v| bf16::from_le_bytes(v.try_into().unwrap()).to_f32())
            .collect(),
        Dtype::F32 => tensor
            .data()
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
        other => panic!("unexpected {name} type {other:?}"),
    }
}

#[test]
#[ignore = "requires reviewed ADR069_B2 captures and Metal"]
fn b2_grouped_delta_and_real_writes() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let bytes = fixture(
        "controls",
        "b1d607b5eea65dfdc0757dcb619fb21e31966adda01ccf5b33b6b4f3e6334c0a",
    );
    let controls = SafeTensors::deserialize(&bytes).unwrap();
    let load = |name: &str, shape: &[usize]| {
        upload(
            &dev,
            F32,
            shape,
            &values(&controls, &format!("gdn.16x128.{name}")),
        )
    };
    let q = load("q", &[2, 16, D]);
    let k = load("k", &[2, 16, D]);
    let v = load("v", &[2, 32, D]);
    let log_decay = load("log_decay", &[2, 32]);
    let beta = load("beta", &[2, 32]);
    let initial = load("initial", &[32, D, D]);
    let state = empty(&dev, F32, &[32, D, D]);
    let output = empty(&dev, F32, &[2, 32, D]);
    let capture = empty(&dev, F32, &[2, 32, D, D]);
    let mut enc = dev.command_encoder().unwrap();
    dispatch_delta_scan(
        &mut enc,
        &mut reg,
        &dev,
        Rows::full(2),
        DeltaScan {
            qkv: Qkv::Split(&q, &k, &v),
            log_decay: &log_decay,
            beta: &beta,
            initial: &initial,
            state: &state,
            output: &output,
            capture: Some(&capture),
        },
    )
    .unwrap();
    let x = upload(&dev, BF16, &[3, D], &values(&controls, "gate.x"));
    let z = upload(&dev, BF16, &[3, D], &values(&controls, "gate.z"));
    let weight = upload(&dev, BF16, &[D], &values(&controls, "gate.weight"));
    let gated = empty(&dev, BF16, &[3, D]);
    dispatch_output_gate(&mut enc, &mut reg, &dev, &x, &z, &weight, &gated).unwrap();
    enc.commit_and_wait().unwrap();
    for (site, actual) in [
        ("serial", &output),
        ("chunk", &output),
        ("state", &state),
        ("chunk_state", &state),
    ] {
        compare(
            site,
            actual,
            &values(&controls, &format!("gdn.16x128.{site}")),
        );
    }
    assert_eq!(read(&gated), values(&controls, "gate.out"));
    let real = fixture(
        "real",
        "cba96094680a2dfa83f11ac7f1efb6358762151bd8151df41e9627c0fa1e682f",
    );
    let sites = SafeTensors::deserialize(&real).unwrap();
    for block in ["1", "3", "mtp"] {
        let get = |name: &str| values(&sites, &format!("{block}.{name}"));
        for (site, branch, dest) in [("attn", "branch", "ffn.input"), ("ffn", "writer", "post")] {
            let input = upload(&dev, BF16, &[1, C], &get(&format!("{site}.input")));
            let inject = upload(&dev, BF16, &[1, 4], &get(&format!("{site}.inject")));
            let writer = upload(&dev, BF16, &[1, H], &get(branch));
            let out = empty(&dev, BF16, &[1, C]);
            let mut enc = dev.command_encoder().unwrap();
            dispatch_residual_write(
                &mut enc,
                &mut reg,
                &dev,
                Rows::full(1),
                &input,
                &inject,
                &writer,
                &out,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert_eq!(read(&out), get(dest), "real {block}.{site} write");
        }
    }
    origin(&reg, F32, &["scan"]);
    origin(&reg, BF16, &["gate", "write"]);
}

fn tiny(
    dev: &MlxDevice,
    reg: &mut KernelRegistry,
    d: DType,
    weights: &SafeTensors<'_>,
    sites: &SafeTensors<'_>,
    schedule: &[usize],
) {
    let w = |name: &str| values(weights, &format!("model.language_model.{name}.weight"));
    let get = |name: &str| values(sites, name);
    let n = schedule.iter().sum::<usize>();
    let norm = empty(dev, d, &[n, 64]);
    let low = empty(dev, d, &[n, 4]);
    let mixed = empty(dev, d, &[n, 16]);
    let inject = empty(dev, d, &[n, 4]);
    for (prefix, input, output, coeff) in [
        (
            "layers.1.attn_hyper_connection",
            "1.attn.input",
            "1.attn.mixed",
            Some("1.attn.inject"),
        ),
        (
            "layers.1.mlp_hyper_connection",
            "1.ffn.input",
            "1.ffn.mixed",
            Some("1.ffn.inject"),
        ),
        ("hyper_connection_mixer", "3.post", "collapse", None),
    ] {
        let weight =
            |name: &str, shape: &[usize]| upload(dev, d, shape, &w(&format!("{prefix}.{name}")));
        let x = upload(dev, d, &[n, 64], &get(input));
        let rms = weight("hc_norm", &[64]);
        let down = weight("input_mix_weight_down", &[4, 64]);
        let up = weight("input_mix_weight_up", &[64, 4]);
        let c = coeff.map(|_| weight("block_inject_weight", &[4, 64]));
        let mut enc = dev.command_encoder().unwrap();
        let mut t = 0;
        for &len in schedule {
            let f = view(&inject, t, &[len, 4]);
            dispatch_residual_read(
                &mut enc,
                reg,
                dev,
                Rows::full(len as u32),
                ResidualRead {
                    input: &view(&x, t, &[len, 64]),
                    norm: &rms,
                    down: &down,
                    up: &up,
                    injection: c.as_ref().map(|w| (w, &f)),
                    normalized: &view(&norm, t, &[len, 64]),
                    low: &view(&low, t, &[len, 4]),
                    mixed: &view(&mixed, t, &[len, 16]),
                },
            )
            .unwrap();
            t += len;
        }
        enc.commit_and_wait().unwrap();
        compare(output, &mixed, &get(output));
        if let Some(key) = coeff {
            compare(key, &inject, &get(key));
        }
    }
    // Replay only the gate/FIR, feeding projections of the captured embedding.
    let emb = get("1.ngrams");
    let project = |name: &str, width| {
        let weights = w(&format!("layers.1.ple.{name}_proj"));
        let x = emb
            .chunks_exact(16)
            .flat_map(|row| linear(d, row, &weights))
            .collect::<Vec<_>>();
        upload(dev, d, &[n, width], &x)
    };
    let key = project("key", 64);
    let value = project("value", 16);
    let query = upload(dev, d, &[n, 64], &get("1.input"));
    let norm_weight = |name: &str| upload(dev, d, &[64], &w(&format!("layers.1.ple.norm_{name}")));
    let nk = norm_weight("key");
    let nq = norm_weight("query");
    let nc = norm_weight("conv");
    let gated = empty(dev, d, &[n, 64]);
    let out = empty(dev, d, &[n, 64]);
    let conv = upload(dev, d, &[64, 4], &w("layers.1.ple.conv1d"));
    let tails = [empty(dev, d, &[64, 9]), empty(dev, d, &[64, 9])];
    let mut enc = dev.command_encoder().unwrap();
    let mut t = 0;
    for (step, &len) in schedule.iter().enumerate() {
        let rows = Rows::full(len as u32);
        let y = view(&gated, t, &[len, 64]);
        let z = view(&norm, t, &[len, 64]);
        dispatch_ple_gate(
            &mut enc,
            reg,
            dev,
            rows,
            PleGate {
                key: &view(&key, t, &[len, 64]),
                query: &view(&query, t, &[len, 64]),
                value: &view(&value, t, &[len, 16]),
                norm_key: &nk,
                norm_query: &nq,
                norm_conv: &nc,
                gated: &y,
                normalized: &z,
            },
        )
        .unwrap();
        enc.memory_barrier();
        dispatch_causal_conv(
            &mut enc,
            reg,
            dev,
            rows,
            CausalConv {
                input: &z,
                weight: &conv,
                ple_gated: Some(&y),
                history: &tails[step % 2],
                next_history: &tails[1 - step % 2],
                output: &view(&out, t, &[len, 64]),
            },
        )
        .unwrap();
        enc.memory_barrier();
        t += len;
    }
    enc.commit_and_wait().unwrap();
    compare("1.ple", &out, &get("1.ple"));
    compare(
        "cache.17.1.conv1",
        &tails[schedule.len() % 2],
        &get("cache.17.1.conv1"),
    );
}

#[test]
#[ignore = "requires reviewed ADR069_B2 captures and Metal"]
fn b2_tiny_read_collapse_ple_and_history() {
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    let synthetic = fixture(
        "checkpoint/model",
        "476f4d9a9c532ec61590822cc17b42803b2157b937d6a7fb5adacc334141e2c9",
    );
    let weights = SafeTensors::deserialize(&synthetic).unwrap();
    let split = &[3, 1, 5, 2, 5, 1][..];
    let serial = &[1; 17][..];
    let prefill = &[17][..];
    for (name, d, schedule, sha) in [
        (
            "bf16.prefill",
            BF16,
            prefill,
            "87c0c2fca5560807b5e86d5f24cf1763fa34ca1974b14f43de6570badec1ea06",
        ),
        (
            "bf16.split",
            BF16,
            split,
            "4870a53e13edafd27ba66b714a0d0720927849b4b6ce380a68df1f3ac69d1f3d",
        ),
        (
            "bf16.serial",
            BF16,
            serial,
            "8fe9fd2548088e3c6a98f9a4e7b22a760e54c6396e5e845f3deb0d4549378416",
        ),
        (
            "f32.prefill",
            F32,
            prefill,
            "8857a6f0ef6d71ef3d28edbbffb0d1e30dba01773bc61313a589624ef876bd91",
        ),
        (
            "f32.split",
            F32,
            split,
            "4b85e7c96d9c6b59c1b9b0a480717b10df5e892b119bdd886ed7f57da0e4dd55",
        ),
        (
            "f32.serial",
            F32,
            serial,
            "80ad368c6451b2b49ba869daf80f6d199fbdeaf55e0e7085a71627b0898da6fc",
        ),
    ] {
        println!("{name} sha256={sha}");
        let data = fixture(name, sha);
        tiny(
            &dev,
            &mut reg,
            d,
            &weights,
            &SafeTensors::deserialize(&data).unwrap(),
            schedule,
        );
    }
}
