//! Warm, one-layer isolated-site latency. No model or serving speed inference.
//! Use HF2Q_GPU_BUSY=1 and run this ignored test alone, with one test thread.
use super::*;
use mlx_native::{commit_count, dispatch_count, gpu_busy_ns, sync_count};
use std::time::Instant;

#[test]
#[ignore = "bounded measurements; use HF2Q_GPU_BUSY=1"]
fn bounded_decode_verify_prefill() {
    assert_eq!(std::env::var("HF2Q_GPU_BUSY").as_deref(), Ok("1"));
    let (d, kernels) = setup();
    for (label, prefix, n) in [
        ("decode", 32767usize, 1usize),
        ("verify", 2301, 8),
        ("prefill", 0, 128),
    ] {
        let capacity = prefix + n;
        let queries: Vec<_> = (prefix..capacity).map(pos).collect();
        let plan =
            QsaPlan::new(&d, capacity, capacity / 4, &[contiguous(prefix, &queries)]).unwrap();
        let x = data(&d, &[n, 2048], 1);
        let weights = data(&d, &[640, 2048], 2);
        let qn = data(&d, &[128], 3);
        let kn = data(&d, &[128], 4);
        let q = data(&d, &[n, 16, 256], 5);
        let k = data(&d, &[capacity, 2, 256], 6);
        let v = data(&d, &[capacity, 2, 256], 7);
        let qk = alloc(&d, DType::BF16, &[n, 640]);
        let iq = alloc(&d, DType::BF16, &[n, 4, 128]);
        let raw = data(&d, &[plan.raw_rows(), 256], 8);
        let pools = data(&d, &[capacity / 4, 128], 9);
        let scores = alloc(&d, DType::F32, &[n, plan.score_width()]);
        let indices = alloc(&d, DType::I32, &[n, 2051]);
        let probs = alloc(&d, DType::F32, &[n, 16, plan.probability_width()]);
        let out = alloc(&d, DType::BF16, &[n, 16, 256]);
        let scratch_buffers = [&qk, &iq, &raw, &scores, &indices, &probs];
        let inputs_and_output = [&x, &weights, &qn, &kn, &q, &k, &v, &pools, &out];
        let scratch = scratch_buffers.iter().map(|b| b.byte_len()).sum::<usize>();
        let total = inputs_and_output
            .iter()
            .map(|b| b.byte_len())
            .sum::<usize>()
            + scratch
            + plan.metadata_bytes();
        let allocated = inputs_and_output
            .iter()
            .chain(&scratch_buffers)
            .map(|b| b.backing_snapshot().unwrap().metal_allocated_bytes)
            .sum::<u64>()
            + plan.metadata_allocated_bytes();
        assert!(
            scratch < 4 * 1024 * 1024 && total < 72 * 1024 * 1024 && allocated < 80 * 1024 * 1024
        );
        let execute = || {
            let mut enc = d.command_encoder().unwrap();
            kernels.project(&mut enc, &plan, &x, &weights, &qk).unwrap();
            kernels
                .prepare(&mut enc, &plan, &qk, &qn, &kn, &iq, &raw, &pools)
                .unwrap();
            kernels
                .score(&mut enc, &plan, &iq, &pools, &scores)
                .unwrap();
            kernels
                .attention(&mut enc, &plan, &scores, &q, &k, &v, &indices, &probs, &out)
                .unwrap();
            enc.commit_and_wait().unwrap();
        };
        for _ in 0..2 {
            execute();
        }
        let mut wall = [0u64; 9];
        let mut gpu = [0u64; 9];
        let (dispatch, commits, syncs) = (dispatch_count(), commit_count(), sync_count());
        for i in 0..9 {
            let before = gpu_busy_ns();
            let start = Instant::now();
            execute();
            wall[i] = start.elapsed().as_nanos() as u64;
            gpu[i] = gpu_busy_ns() - before;
            assert!(gpu[i] > 0);
        }
        let counts = (
            dispatch_count() - dispatch,
            commit_count() - commits,
            sync_count() - syncs,
        );
        assert_eq!(counts, (9 * 7, 9, 9));
        assert!(values(&out).iter().all(|v| v.is_finite()));
        println!("{} {label} rows={n} prefix={prefix} bytes={total} metal_allocated={allocated} scratch_bytes={scratch} metadata_bytes={} dispatch_commit_wait={counts:?} wall_ns={wall:?} gpu_ns={gpu:?}",d.name(),plan.metadata_bytes());
        wall.sort_unstable();
        gpu.sort_unstable();
        println!(
            "{label} median_wall_ns={} iqr_wall_ns={} median_gpu_ns={} iqr_gpu_ns={}",
            wall[4],
            wall[6] - wall[2],
            gpu[4],
            gpu[6] - gpu[2]
        );
    }
}
