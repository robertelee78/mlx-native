//! Short packed main attention. Keep the scalar projection and RMS reduction
//! orders of the separate kernels; only their intermediate storage changes.

use super::*;
use crate::encoder::MemRange;

/// Losslessly packed target projections and their F32 norm vectors.
pub struct QueryWeights<'a> {
    pub qa: &'a DeepSeek41DecodeWeights,
    pub kv: &'a DeepSeek41DecodeWeights,
    pub qb: &'a DeepSeek41DecodeWeights,
    pub qa_norm: &'a MlxBuffer,
    pub kv_norm: &'a MlxBuffer,
}

/// For 1..=6 rows of F32 input `[R,5120]`, produce normalized Q-A `[R,1280]`
/// (F32), rotated queries `[1,R,64,512]` and a rotated, FP8 fake-quantized
/// window `[1,R,512]` (both BF16). Phases `[R,64]` are F32 (cos, sin) pairs.
/// Scratch `[R,1792]` holds consecutive Q-A and KV planes, not interleaved
/// rows. All writes, including the sticky U32 fault flag, must be disjoint
/// from one another and from the inputs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weights: QueryWeights<'_>,
    phases: &MlxBuffer,
    epsilon: f32,
    scratch: &MlxBuffer,
    latent: &MlxBuffer,
    query: &MlxBuffer,
    window: &MlxBuffer,
    invalid: &MlxBuffer,
) -> Result<()> {
    dispatch_ordered(
        encoder, registry, device, input, weights, phases, epsilon, scratch, latent, query, window,
        invalid, false,
    )
}

/// Like [`dispatch`], but `deferred` leaves `query` untouched for all 1..=6 rows.
/// In that case call [`project_after_index`] with the same latent, phases, Q-B and output
/// before using the query. The normalized latent and window are ready as usual.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_ordered(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    input: &MlxBuffer,
    weights: QueryWeights<'_>,
    phases: &MlxBuffer,
    epsilon: f32,
    scratch: &MlxBuffer,
    latent: &MlxBuffer,
    query: &MlxBuffer,
    window: &MlxBuffer,
    invalid: &MlxBuffer,
    deferred: bool,
) -> Result<()> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(error("invalid query RMS epsilon"));
    }
    let &[rows @ 1..=6, 5120] = input.shape() else {
        return Err(error("expected one to six packed query rows"));
    };
    let qa = weights.qa.packed();
    let kv = weights.kv.packed();
    let qb = weights.qb.packed();
    let reads = [
        validate(input, DType::F32, &[rows, 5120], false)?,
        validate(qa, DType::U8, &[1280, 5120 / 32 * 33], false)?,
        validate(kv, DType::U8, &[512, 5120 / 32 * 33], false)?,
        validate(qb, DType::U8, &[32768, 1280 / 32 * 33], false)?,
        validate(weights.qa_norm, DType::F32, &[1280], false)?,
        validate(weights.kv_norm, DType::F32, &[512], false)?,
        validate(phases, DType::F32, &[rows, 64], false)?,
    ];
    let writes = [
        validate(scratch, DType::F32, &[rows, 1792], true)?,
        validate(latent, DType::F32, &[rows, 1280], true)?,
        validate(query, DType::BF16, &[1, rows, 64, 512], true)?,
        validate(window, DType::BF16, &[1, rows, 512], true)?,
        validate(invalid, DType::U32, &[1], true)?,
    ];
    for (i, &(start, end)) in writes.iter().enumerate() {
        if reads
            .iter()
            .chain(&writes[..i])
            .any(|&(a, b)| start < b && a < end)
        {
            return Err(error("query output overlaps another operand"));
        }
    }
    let metal = device.metal_device();
    let pair = PAIR[rows - 1];
    let early = deferred || rows > 1;
    let heads = if early { EARLY_LATENT } else { HEADS_ONE };
    let verify = (rows > 1 && !deferred).then(|| Rotated::new(rows));
    for (name, threads) in [(pair, 640), (heads, 256)]
        .into_iter()
        .chain(verify.as_ref().map(|p| (p.name, p.threads)))
    {
        let pass = registry.get_pipeline(name, metal)?;
        if pass.thread_execution_width() != 32 || pass.max_total_threads_per_threadgroup() < threads
        {
            return Err(error("unsupported query threadgroup geometry"));
        }
    }
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(reads[..3].to_vec(), vec![writes[0]]);
    }
    encoder.encode_threadgroups_with_args(
        registry.get_pipeline(pair, metal)?,
        &[
            (0, KernelArg::Buffer(input)),
            (1, KernelArg::Buffer(qa)),
            (2, KernelArg::Buffer(kv)),
            (3, KernelArg::Buffer(scratch)),
        ],
        MTLSize::new(1792, 1, 1),
        MTLSize::new(640, 1, 1),
    );
    encoder.memory_barrier();
    encoder.set_op_kind(CapturedOpKind::Other);
    if encoder.is_capturing() {
        encoder.set_pending_buffer_ranges(
            vec![writes[0], reads[3], reads[4], reads[5], reads[6], writes[4]],
            if early {
                vec![writes[1], writes[3], writes[4]]
            } else {
                writes[1..].to_vec()
            },
        );
    }
    let dims = [rows as u32, 512];
    // One KV group per row. Only a non-deferred singleton also computes
    // Q-B here; verification shares Q-B weights in the third pass.
    let groups = if early {
        2
    } else if crate::tuned_m5(&device.name(), b'D') {
        1 + 32768 / 16
    } else {
        1 + 256
    };
    encoder.encode_threadgroups_with_args(
        registry.get_pipeline(heads, metal)?,
        &[
            (0, KernelArg::Buffer(scratch)),
            (1, KernelArg::Buffer(weights.qa_norm)),
            (2, KernelArg::Buffer(weights.kv_norm)),
            (3, KernelArg::Buffer(phases)),
            (4, KernelArg::Buffer(qb)),
            (5, KernelArg::Buffer(latent)),
            (6, KernelArg::Buffer(query)),
            (7, KernelArg::Buffer(window)),
            (8, KernelArg::Buffer(invalid)),
            (9, KernelArg::Bytes(as_bytes(&dims))),
            (10, KernelArg::Bytes(as_bytes(&epsilon))),
        ],
        MTLSize::new(groups, rows as u64, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.memory_barrier();
    if let Some(p) = verify {
        p.encode(
            encoder,
            registry.get_pipeline(p.name, metal)?,
            [latent, phases, qb],
            query,
            [writes[1], reads[6], reads[3]],
            writes[2],
        );
    }
    Ok(())
}

/// Complete 1..=6 indexed rows after selection. The caller orders
/// latent and phases before the index pass; the query is a separate output.
pub fn project_after_index(
    encoder: &mut CommandEncoder,
    registry: &mut KernelRegistry,
    device: &MlxDevice,
    latent: &MlxBuffer,
    phases: &MlxBuffer,
    weights: &DeepSeek41DecodeWeights,
    query: &MlxBuffer,
) -> Result<()> {
    let &[rows @ 1..=6, 1280] = latent.shape() else {
        return Err(error("expected one to six delayed query rows"));
    };
    let bank = weights.packed();
    let reads = [
        validate(latent, DType::F32, &[rows, 1280], false)?,
        validate(phases, DType::F32, &[rows, 64], false)?,
        validate(bank, DType::U8, &[32768, 1280 / 32 * 33], false)?,
    ];
    let dst = validate(query, DType::BF16, &[1, rows, 64, 512], true)?;
    if reads.iter().any(|&(a, b)| a < dst.1 && dst.0 < b) {
        return Err(error("overlapping delayed query"));
    }
    let p = Rotated::new(rows);
    let pass = registry.get_pipeline(p.name, device.metal_device())?;
    if pass.thread_execution_width() != 32 || pass.max_total_threads_per_threadgroup() < p.threads {
        return Err(error("unsupported query threadgroup geometry"));
    }
    p.encode(encoder, pass, [latent, phases, bank], query, reads, dst);
    Ok(())
}

// The index pass changes when Q-B runs, never its row specialization or bindings.
struct Rotated {
    name: &'static str,
    groups: u64,
    threads: u64,
}

impl Rotated {
    fn new(rows: usize) -> Self {
        if rows == 1 {
            Self {
                name: ROTATED_QUERY,
                groups: 2048,
                threads: 256,
            }
        } else {
            let columns = if rows % 2 == 0 { 4 } else { 8 };
            Self {
                name: ROTATED_VERIFY[rows - 2],
                groups: 32768 / columns,
                threads: 128,
            }
        }
    }

    fn encode(
        &self,
        encoder: &mut CommandEncoder,
        pass: &metal::ComputePipelineState,
        [latent, phases, bank]: [&MlxBuffer; 3],
        query: &MlxBuffer,
        reads: [MemRange; 3],
        dst: MemRange,
    ) {
        encoder.set_op_kind(CapturedOpKind::Other);
        if encoder.is_capturing() {
            encoder.set_pending_buffer_ranges(reads.to_vec(), vec![dst]);
        }
        encoder.encode_threadgroups_with_args(
            pass,
            &[
                (0, KernelArg::Buffer(latent)),
                (1, KernelArg::Buffer(phases)),
                (2, KernelArg::Buffer(bank)),
                (3, KernelArg::Buffer(query)),
            ],
            MTLSize::new(self.groups, 1, 1),
            MTLSize::new(self.threads, 1, 1),
        );
        encoder.memory_barrier();
    }
}
