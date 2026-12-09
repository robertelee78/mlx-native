//! CPU row-decode microbenchmark; no Metal, model, or resident table.
//! Quick: cargo run --release --locked --example engram_rows_cpu -- 96 5 bytes
//! Required batch: cargo run --release --locked --example engram_rows_cpu -- 98304 5 bytes
//! Optional exact-read-at adapter: replace `bytes` with `read-at`.
//! This measures decoding synthetic selected rows, not storage-device throughput.
use half::bf16;
use mlx_native::gguf::{GgufRowDecoder, GgufRowWorkspace};
use mlx_native::{GgmlType, MlxError, Result};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};

const TABLE_ROWS: u64 = 4096;
const KINDS: [GgmlType; 7] = [
    GgmlType::MXFP8,
    GgmlType::F8_E4M3,
    GgmlType::Q8_0,
    GgmlType::Q6_K,
    GgmlType::Q5_K,
    GgmlType::IQ4_NL,
    GgmlType::BF16,
];
fn bad(message: impl Into<String>) -> MlxError {
    MlxError::InvalidArgument(message.into())
}
fn number(value: Option<String>, default: usize, name: &str) -> Result<usize> {
    match value {
        Some(value) => value
            .parse::<usize>()
            .map_err(|_| bad(format!("invalid {name}: {value}"))),
        None => Ok(default),
    }
}
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}
fn source(kind: GgmlType) -> Vec<u8> {
    let row_bytes = 256 / kind.block_values() as usize * kind.block_bytes() as usize;
    let mut state = 0x0661017;
    let mut bytes: Vec<u8> = (0..TABLE_ROWS as usize * row_bytes)
        .map(|_| next(&mut state) as u8)
        .collect();
    for row in bytes.chunks_exact_mut(row_bytes) {
        match kind {
            GgmlType::MXFP8 => {
                for block in row.chunks_exact_mut(33) {
                    block[0] = 127;
                    for code in &mut block[1..] {
                        if *code & 127 == 127 {
                            *code ^= 1;
                        }
                    }
                }
            }
            GgmlType::F8_E4M3 => {
                for code in row {
                    if *code & 127 == 127 {
                        *code ^= 1;
                    }
                }
            }
            GgmlType::Q8_0 | GgmlType::IQ4_NL => {
                for block in row.chunks_exact_mut(kind.block_bytes() as usize) {
                    block[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                }
            }
            GgmlType::Q5_K => {
                row[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                row[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
            GgmlType::Q6_K => row[208..210].copy_from_slice(&0x2c00u16.to_le_bytes()),
            GgmlType::BF16 => {
                for pair in row.chunks_exact_mut(2) {
                    let bits = 0x3f00 | u16::from(pair[0]);
                    pair.copy_from_slice(&bits.to_le_bytes());
                }
            }
            _ => unreachable!("benchmark enumerates only row-supported types"),
        }
    }
    bytes
}
fn decode(
    table: &GgufRowDecoder,
    bytes: &[u8],
    rows: &[u64],
    output: &mut [bf16],
    workspace: &mut GgufRowWorkspace,
    mode: &str,
) -> Result<()> {
    if mode == "bytes" {
        table.decode_bytes_bf16(bytes, 0, rows, output, workspace)
    } else {
        table.read_at_bf16(
            0..bytes.len() as u64,
            |at, out| {
                let at = at as usize;
                out.copy_from_slice(&bytes[at..at + out.len()]);
                Ok(())
            },
            rows,
            output,
            workspace,
        )
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let rows = number(args.next(), 96, "selected rows")?;
    let repetitions = number(args.next(), 5, "repetitions")?;
    let mode = args.next().unwrap_or_else(|| "bytes".into());
    if rows == 0
        || repetitions == 0
        || args.next().is_some()
        || !matches!(mode.as_str(), "bytes" | "read-at")
    {
        return Err(bad(
            "usage: engram_rows_cpu [positive_rows] [positive_repetitions] [bytes|read-at]",
        ));
    }
    let elements = rows
        .checked_mul(256)
        .ok_or_else(|| bad("output element count overflow"))?;
    let mut seed = 0x0661017;
    let selection: Vec<u64> = (0..rows).map(|_| next(&mut seed) % TABLE_ROWS).collect();
    let mut selection_digest = Sha256::new();
    for row in &selection {
        selection_digest.update(row.to_le_bytes());
    }
    let selection_digest = format!("{:x}", selection_digest.finalize());
    let mut output = vec![bf16::ZERO; elements];
    let mut workspace = GgufRowWorkspace::default();
    let warmup_rows = rows.min(2048);
    for kind in KINDS {
        let bytes = source(kind);
        let table = GgufRowDecoder::new(kind, TABLE_ROWS, 0, bytes.len() as u64)?;
        decode(
            &table,
            &bytes,
            &selection[..warmup_rows],
            &mut output,
            &mut workspace,
            &mode,
        )?;
        let mut seconds = Vec::with_capacity(repetitions);
        for _ in 0..repetitions {
            let start = Instant::now();
            decode(
                &table,
                black_box(&bytes),
                black_box(&selection),
                black_box(&mut output),
                &mut workspace,
                &mode,
            )?;
            seconds.push(start.elapsed().as_secs_f64());
            black_box(&output);
        }
        seconds.sort_by(f64::total_cmp);
        let median = if repetitions % 2 == 0 {
            (seconds[repetitions / 2 - 1] + seconds[repetitions / 2]) / 2.0
        } else {
            seconds[repetitions / 2]
        };
        let mut digest = Sha256::new();
        for value in &output {
            digest.update(value.to_le_bytes());
        }
        println!(
            "{}",
            serde_json::json!({
                "kind": kind, "mode": mode, "source": "seeded-finite-synthetic-table",
                "source_rows": TABLE_ROWS, "source_bytes": bytes.len(),
                "source_sha256": format!("{:x}", Sha256::digest(&bytes)),
                "selection_sha256": selection_digest, "selected_rows": rows,
                "values_per_row": 256, "output_bytes": elements * 2,
                "output_sha256": format!("{:x}", digest.finalize()),
                "warmup_rows": warmup_rows, "repetitions": repetitions,
                "seconds_sorted": seconds, "median_seconds": median,
                "rows_per_second": rows as f64 / median,
            })
        );
    }
    Ok(())
}
