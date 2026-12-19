//! Ratio-four index only, preallocated buffers. Alternating orders include
//! the old committed→temporary copy in wall time, never in GPU service time.
use super::*;
use mlx_native::{commit_count, dispatch_count, gpu_busy_ns};
use std::time::Instant;

#[test]
#[ignore = "run alone, with and without HF2Q_GPU_BUSY=1"]
fn immutable_prefix_cost() {
    println!();
    let trace = std::env::var("HF2Q_GPU_BUSY").as_deref() == Ok("1");
    let (d, k) = setup();
    let qn = data(&d, &[128], 33);
    let kn = data(&d, &[128], 34);
    for (prefix, n) in [
        (28usize, 1usize),
        (219, 1),
        (16384, 1),
        (131071, 1),
        (524287, 1),
        (CONTEXT - 1, 1),
        (131064, 8),
        (131072 - 120, 120),
        (131072 - 128, 128),
    ] {
        let len = prefix + n;
        let queries: Vec<_> = (prefix..len).map(pos).collect();
        let plan = QsaPlan::new(&d, len, len / 4, &[contiguous(prefix, &queries)]).unwrap();
        let projected = data(&d, &[n, 640], 11);
        let raw = data(&d, &[plan.raw_rows(), 256], 19);
        let query = alloc(&d, DType::BF16, &[n, 4, 128]);
        let prior = data(&d, &[prefix.div_ceil(4), 128], 39);
        let mut combined = alloc(&d, DType::BF16, &[len / 4, 128]);
        let suffix = alloc(&d, DType::BF16, &[(len / 4 - prefix / 4).max(1), 128]);
        let scores = alloc(&d, DType::F32, &[n, len / 4]);
        let selected = alloc(&d, DType::I32, &[n, SELECTION_WIDTH]);
        let elements = prefix / 4 * 128;
        let mut reference = None;
        for pair in 0..10 {
            for leg in 0..2 {
                let append = (pair + leg) % 2 != 0;
                let before = (gpu_busy_ns(), dispatch_count(), commit_count());
                let start = Instant::now();
                let mut enc = d.command_encoder().unwrap();
                if append {
                    k.index_append(
                        &mut enc,
                        &plan,
                        &projected,
                        &qn,
                        &kn,
                        QsaPoolPrefix::new(&prior, prefix),
                        &query,
                        &raw,
                        &suffix,
                        &scores,
                    )
                    .unwrap();
                } else {
                    combined.as_logical_mut_slice::<bf16>().unwrap()[..elements]
                        .copy_from_slice(&prior.as_logical_slice::<bf16>().unwrap()[..elements]);
                    k.prepare(
                        &mut enc, &plan, &projected, &qn, &kn, &query, &raw, &combined,
                    )
                    .unwrap();
                    k.score(&mut enc, &plan, &query, &combined, &scores)
                        .unwrap();
                }
                let prep = start.elapsed().as_nanos();
                k.select(&mut enc, &plan, &scores, &selected).unwrap();
                enc.commit_and_wait().unwrap();
                let wall = start.elapsed().as_nanos();
                let gpu = gpu_busy_ns() - before.0;
                let launches = dispatch_count() - before.1;
                assert_eq!(commit_count() - before.2, 1);
                assert_eq!(gpu > 0, trace);
                let indices = selected.as_logical_slice::<i32>().unwrap();
                assert!(indices.iter().all(|&x| x >= -1 && x < len as i32));
                assert_eq!(
                    indices,
                    reference.get_or_insert_with(|| indices.to_vec()).as_slice()
                );
                if pair >= 2 {
                    let bytes = if append {
                        suffix.data_byte_len()
                    } else {
                        combined.data_byte_len()
                    };
                    println!("QSA_PREFIX,{trace},{prefix},{n},{pair},{leg},{append},{bytes},{launches},{prep},{wall},{gpu}");
                }
            }
        }
    }
}
