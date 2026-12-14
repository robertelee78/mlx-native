//! Warm primitive costs, not a model throughput or qualification claim. Run
//! alone with HF2Q_GPU_BUSY=1; command counters are process-global.
use super::*;
use mlx_native::{commit_count, dispatch_count, gpu_busy_ns, reset_counters, sync_count};
use std::time::Instant;

fn measure(
    dev: &MlxDevice,
    name: &str,
    rows: usize,
    owners: &[&MlxBuffer],
    dispatches: u64,
    mut encode: impl FnMut(&mut CommandEncoder),
) {
    let bytes: usize = owners.iter().map(|b| b.byte_len()).sum();
    assert!(bytes <= 64 * 1024 * 1024, "{name}: {bytes} bytes");
    let before = dev.metal_device().current_allocated_size();
    let mut timings = Vec::with_capacity(7);
    for iteration in 0..8 {
        reset_counters();
        let start = Instant::now();
        let mut enc = dev.command_encoder().unwrap();
        encode(&mut enc);
        enc.commit_and_wait().unwrap();
        let wall = start.elapsed().as_nanos() as u64;
        let gpu = gpu_busy_ns();
        assert!(gpu > 0 && wall > 0);
        assert_eq!(
            (dispatch_count(), commit_count(), sync_count()),
            (dispatches, 1, 1)
        );
        if iteration != 0 {
            timings.push((wall, gpu));
        }
    }
    let after = dev.metal_device().current_allocated_size();
    let mut wall: Vec<_> = timings.iter().map(|p| p.0).collect();
    let mut gpu: Vec<_> = timings.iter().map(|p| p.1).collect();
    wall.sort_unstable();
    gpu.sort_unstable();
    println!(
        "{}",
        serde_json::json!({"site":name,"rows":rows,"device":dev.name(),"bound_buffer_bytes":bytes,
        "device_allocated_before":before,"device_allocated_after":after,"dispatches":dispatches,"syncs":1,
        "raw_wall_gpu_ns":timings,"wall_ns_min_median_max":[wall[0],wall[3],wall[6]],"gpu_ns_min_median_max":[gpu[0],gpu[3],gpu[6]]})
    );
}

fn run(dev: &MlxDevice, reg: &mut KernelRegistry, n: usize) {
    let rows = Rows::full(n as u32);
    let input = |shape: &[usize], seed| {
        upload(
            dev,
            BF16,
            shape,
            &samples(shape.iter().product(), seed, 0.0625),
        )
    };
    let buf = |shape: &[usize]| empty(dev, BF16, shape);
    let x = input(&[n, C], 1);
    let w = input(&[C], 2);
    let normalized = buf(&[n, C]);
    let y = input(&[n, H], 3);
    {
        let down = input(&[R, C], 4);
        let up = input(&[C, R], 5);
        let weight = input(&[4, C], 6);
        let low = buf(&[n, R]);
        let mixed = buf(&[n, H]);
        let inject = buf(&[n, 4]);
        let written = buf(&[n, C]);
        let collapsed = buf(&[n, H]);
        let args = ResidualRead {
            input: &x,
            norm: &w,
            down: &down,
            up: &up,
            injection: Some((&weight, &inject)),
            normalized: &normalized,
            low: &low,
            mixed: &mixed,
        };
        assert_eq!(
            low.data_byte_len() + normalized.data_byte_len(),
            2 * n * (C + R)
        );
        measure(
            dev,
            "bf16.read-write-collapse",
            n,
            &[
                &x,
                &w,
                &normalized,
                &y,
                &down,
                &up,
                &weight,
                &low,
                &mixed,
                &inject,
                &written,
                &collapsed,
            ],
            7,
            |enc| {
                dispatch_residual_read(enc, reg, dev, rows, args).unwrap();
                enc.memory_barrier();
                dispatch_residual_write(enc, reg, dev, rows, &x, &inject, &y, &written).unwrap();
                enc.memory_barrier();
                dispatch_residual_read(
                    enc,
                    reg,
                    dev,
                    rows,
                    ResidualRead {
                        input: &written,
                        injection: None,
                        mixed: &collapsed,
                        ..args
                    },
                )
                .unwrap();
            },
        );
        assert!(read(&collapsed).iter().all(|v| v.is_finite()));
    }
    let conv = input(&[C, 4], 7);
    {
        let key = input(&[n, C], 8);
        let gated = buf(&[n, C]);
        let history = input(&[C, 9], 9);
        let next = buf(&[C, 9]);
        let out = buf(&[n, C]);
        measure(
            dev,
            "bf16.ple-gate-conv",
            n,
            &[
                &key,
                &x,
                &y,
                &w,
                &gated,
                &normalized,
                &conv,
                &history,
                &next,
                &out,
            ],
            2,
            |enc| {
                dispatch_ple_gate(
                    enc,
                    reg,
                    dev,
                    rows,
                    PleGate {
                        key: &key,
                        query: &x,
                        value: &y,
                        norm_key: &w,
                        norm_query: &w,
                        norm_conv: &w,
                        gated: &gated,
                        normalized: &normalized,
                    },
                )
                .unwrap();
                enc.memory_barrier();
                dispatch_causal_conv(
                    enc,
                    reg,
                    dev,
                    rows,
                    CausalConv {
                        input: &normalized,
                        weight: &conv,
                        ple_gated: Some(&gated),
                        history: &history,
                        next_history: &next,
                        output: &out,
                    },
                )
                .unwrap();
            },
        );
        assert!(read(&out).iter().all(|v| v.is_finite()));
    }
    let history = input(&[C, 4], 10);
    let next = buf(&[C, 4]);
    let qkv = buf(&[n, C]);
    let a = input(&[n, 32], 11);
    let b = input(&[n, 32], 12);
    let aw = input(&[32], 13);
    let bias = input(&[32], 14);
    let log_decay = empty(dev, F32, &[n, 32]);
    let beta = empty(dev, F32, &[n, 32]);
    let initial = upload(dev, F32, &[32, D, D], &samples(S, 15, 0.03125));
    let state = empty(dev, F32, &[32, D, D]);
    let raw = buf(&[n, 32, D]);
    let heads = raw.with_shape(vec![n * 32, D]).unwrap();
    let z = input(&[n * 32, D], 16);
    let weight = input(&[D], 17);
    let out = buf(&[n * 32, D]);
    let capture =
        (n > 1 && n <= MAX_CAPTURE_ROWS as usize).then(|| empty(dev, F32, &[n, 32, D, D]));
    let mut owners = vec![
        &x, &conv, &history, &next, &qkv, &a, &b, &aw, &bias, &log_decay, &beta, &initial, &state,
        &raw, &z, &weight, &out,
    ];
    if let Some(tape) = &capture {
        assert_eq!(tape.data_byte_len(), n * 2 * 1024 * 1024);
        owners.push(tape);
    }
    measure(
        dev,
        if capture.is_some() {
            "bf16.delta-verify"
        } else {
            "bf16.delta"
        },
        n,
        &owners,
        4,
        |enc| {
            dispatch_causal_conv(
                enc,
                reg,
                dev,
                rows,
                CausalConv {
                    input: &x,
                    weight: &conv,
                    ple_gated: None,
                    history: &history,
                    next_history: &next,
                    output: &qkv,
                },
            )
            .unwrap();
            dispatch_delta_gates(
                enc,
                reg,
                dev,
                rows,
                DeltaGates {
                    a: &a,
                    b: &b,
                    a_log: &aw,
                    dt_bias: &bias,
                    log_decay: &log_decay,
                    beta: &beta,
                },
            )
            .unwrap();
            enc.memory_barrier();
            dispatch_delta_scan(
                enc,
                reg,
                dev,
                rows,
                DeltaScan {
                    qkv: Qkv::Packed(&qkv),
                    log_decay: &log_decay,
                    beta: &beta,
                    initial: &initial,
                    state: &state,
                    output: &raw,
                    capture: capture.as_ref(),
                },
            )
            .unwrap();
            enc.memory_barrier();
            dispatch_output_gate(enc, reg, dev, &heads, &z, &weight, &out).unwrap();
        },
    );
    assert!(read(&out).iter().all(|v| v.is_finite()));
    if let Some(tape) = &capture {
        assert_eq!(&read(tape)[(n - 1) * S..], read(&state));
    }
}

#[test]
#[ignore = "exclusive timing run with HF2Q_GPU_BUSY=1"]
fn actual_shape_costs_and_footprint() {
    assert_eq!(std::env::var("HF2Q_GPU_BUSY").as_deref(), Ok("1"));
    assert!(std::env::var_os("MLX_PROFILE_CB").is_none());
    let dev = MlxDevice::new().unwrap();
    let mut reg = KernelRegistry::new();
    for n in [1, 8, MAX_CAPTURE_ROWS as usize, 65, MAX_ROWS as usize] {
        run(&dev, &mut reg, n);
    }
    let stages = [
        "norm", "down", "read", "write", "ple", "conv", "gates", "scan", "gate",
    ];
    origin(&reg, BF16, &stages);
    for stage in stages {
        let p = reg
            .get_pipeline(&format!("grouped_delta_{stage}_bf16"), dev.metal_device())
            .unwrap();
        let bytes = p.static_threadgroup_memory_length();
        println!(
            "stage={stage} static_tg_bytes={bytes} max_threads={}",
            p.max_total_threads_per_threadgroup()
        );
        assert!(bytes <= 1024);
    }
}
