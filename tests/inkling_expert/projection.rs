use super::*;
use mlx_native::gguf::inkling::ExpertCodec;
use std::time::Instant;

const N: usize = 2304;
const BANK: [u32; 9] = [127, 9, 0, 91, 57, 19, 1, 6, 35];

// Host source rows are consecutive (even,odd), never read back from wire.
// Repeat a small set of row patterns so the oracle can check every output
// without a second copy of a production-size weight matrix.
struct Source {
    codes: Vec<u8>,
    scales: Vec<u8>,
    factor: f32,
}
fn e4(x: u8) -> f32 {
    let e = i32::from(x >> 3 & 15);
    let m = f32::from(x & 7);
    let sign = if x & 128 == 0 { 1. } else { -1. };
    sign * if e == 0 {
        m / 512.
    } else {
        (1. + m / 8.) * 2f32.powi(e - 7)
    }
}

// The ordered contract rounds twice at the edges of the normal range.
// Derive that range from the operand binades, not a rounded product.
pub(super) fn ordered_mac(x: f32, w: f32, acc: f32) -> f32 {
    let exponent = |v: f32| ((v.abs().to_bits() >> 23) as i32) - 127;
    let fused = x.mul_add(w, acc);
    if acc.is_subnormal()
        || (x != 0.
            && w != 0.
            && (x.is_subnormal() || w.is_subnormal() || exponent(x) + exponent(w) < -126))
        || (acc != 0. && fused.abs() < f32::MIN_POSITIVE)
    {
        x * w + acc
    } else {
        fused
    }
}

impl Source {
    fn new(nv: bool, k: usize, seed: usize, factor: f32) -> Self {
        let mut x = (seed as u32 + 1) * 71;
        let mut rand = || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        };
        let codes = (0..if nv { k / 2 } else { k })
            .map(|_| {
                let b = rand();
                if nv {
                    b
                } else {
                    (b & 128) | (25 + b % 47)
                }
            })
            .collect();
        let scales = (0..if nv { k / 16 } else { k / 32 })
            .map(|_| {
                if nv {
                    38 + rand() % 25
                } else {
                    122 + rand() % 6
                }
            })
            .collect();
        Self {
            codes,
            scales,
            factor,
        }
    }
    fn value(&self, nv: bool, j: usize) -> f32 {
        if nv {
            let c = (self.codes[j / 2] >> (4 * (j % 2))) & 15;
            let x = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][usize::from(c & 7)];
            (if c < 8 { x } else { -x }) * e4(self.scales[j / 16]) * self.factor
        } else {
            e4(self.codes[j]) * 2f32.powi(i32::from(self.scales[j / 32]) - 127)
        }
    }
    fn dot(&self, nv: bool, k: usize, x: &Self) -> bf16 {
        let mut partial = [0f32; 32];
        for j in 0..k {
            partial[j % 32] += self.value(nv, j) * x.value(nv, j);
        }
        for width in [16, 8, 4, 2, 1] {
            for i in 0..width {
                partial[i] += partial[i + width];
            }
        }
        bf16::from_f32(partial[0])
    }
    fn ordered_dot(&self, nv: bool, k: usize, x: &Self) -> bf16 {
        let mut sum = 0f32;
        for start in (0..k).step_by(2048) {
            let mut lanes = [0f32; 64];
            for j in start..k.min(start + 2048) {
                let acc = &mut lanes[(j - start) % 64];
                *acc = ordered_mac(x.value(nv, j), self.value(nv, j), *acc);
            }
            for width in [32, 16, 8, 4] {
                for i in 0..width {
                    lanes[i] += lanes[i + width];
                }
            }
            sum += ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
        }
        bf16::from_f32(sum)
    }
}

const PATTERNS: usize = 13;
struct Plane {
    data: MlxBuffer,
    factors: Option<MlxBuffer>,
    source: Vec<Source>,
}
impl Plane {
    fn new(d: &MlxDevice, nv: bool, k: usize, n: usize, up: bool) -> Self {
        let bytes = if nv { k / 64 * 36 } else { k / 32 * 33 };
        let factor = |i: usize| (3 + i + usize::from(up)) as f32 / 71.;
        let factors = nv.then(|| {
            let mut x = alloc(d, DType::F32, &[BANK.len()]);
            fill(&mut x, factor);
            x
        });
        let mut data = alloc(d, DType::U8, &[BANK.len(), n, bytes]);
        let mut source = Vec::new();
        let rows = data
            .as_mut_slice::<u8>()
            .unwrap()
            .chunks_exact_mut(n * bytes);
        for (expert, bank) in rows.enumerate() {
            let codec = if nv {
                ExpertCodec::nvfp4((3 + expert + usize::from(up)) as f32, 71.).unwrap()
            } else {
                ExpertCodec::MXFP8
            };
            for (j, row) in bank.chunks_exact_mut(bytes).take(PATTERNS).enumerate() {
                let x = Source::new(
                    nv,
                    k,
                    expert * PATTERNS + j + usize::from(up) * 500,
                    factor(expert),
                );
                codec.pack_row(&x.codes, &x.scales, row).unwrap();
                source.push(x);
            }
            let (prefix, rest) = bank.split_at_mut(PATTERNS * bytes);
            for chunk in rest.chunks_mut(prefix.len()) {
                chunk.copy_from_slice(&prefix[..chunk.len()]);
            }
        }
        Self {
            data,
            factors,
            source,
        }
    }
    fn packed(&self) -> Packed<'_> {
        if let Some(factors) = &self.factors {
            Packed::Nvfp4 {
                weights: &self.data,
                factors,
            }
        } else {
            Packed::Mxfp8(&self.data)
        }
    }
    fn bytes(&self) -> usize {
        self.data.data_byte_len() + self.factors.as_ref().map_or(0, MlxBuffer::data_byte_len)
    }
}

struct Case {
    nv: bool,
    k: usize,
    first: Plane,
    up: Option<Plane>,
    batch: Batch,
    live: Vec<bool>,
    slots: usize,
    codes: MlxBuffer,
    scales: MlxBuffer,
    outer: Option<MlxBuffer>,
    inputs: Vec<Source>,
    ids: MlxBuffer,
    out: MlxBuffer,
    status: MlxBuffer,
}
impl Case {
    fn new(
        d: &MlxDevice,
        nv: bool,
        k: usize,
        split: bool,
        stride: u32,
        valid: &[u32],
        slots: usize,
    ) -> Self {
        let batch = Batch::new(stride, valid).unwrap();
        let live: Vec<_> = valid
            .iter()
            .flat_map(|&v| (0..stride).map(move |x| x < v))
            .collect();
        let rows = live.len();
        let per = if k == N { 1 } else { slots };
        let a = rows * per;
        let mut codes = alloc(d, DType::U8, &[a, if nv { k / 2 } else { k }]);
        let mut scales = alloc(d, DType::U8, &[a, if nv { k / 16 } else { k / 32 }]);
        let inputs: Vec<_> = (0..a)
            .map(|i| Source::new(nv, k, i + 850, (260. + i as f32) * (1. / 1536.)))
            .collect();
        for (i, x) in inputs.iter().enumerate() {
            for (buf, src) in [(&mut codes, &x.codes), (&mut scales, &x.scales)] {
                let dst = &mut buf.as_mut_slice::<u8>().unwrap()[i * src.len()..][..src.len()];
                if live[i / per] {
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(255);
                }
            }
        }
        let outer = nv.then(|| {
            let mut x = alloc(d, DType::F32, &[a]);
            fill(&mut x, |i| {
                if live[i / per] {
                    inputs[i].factor
                } else {
                    f32::NAN
                }
            });
            x
        });
        let mut ids = alloc(d, DType::U32, &[rows, 8]);
        fill(&mut ids, |i| {
            if live[i / 8] {
                BANK[(i / 8 + (i % 8) * 5) % BANK.len()]
            } else {
                u32::MAX
            }
        });
        let first = Plane::new(d, nv, k, if split { N / 2 } else { N }, false);
        let up = split.then(|| Plane::new(d, nv, k, N / 2, true));
        let mut out = alloc(d, DType::BF16, &[rows * slots, N]);
        fill(&mut out, |_| bf16::NAN);
        let status = alloc(d, DType::U32, &[1]);
        Self {
            nv,
            k,
            first,
            up,
            batch,
            live,
            slots,
            codes,
            scales,
            outer,
            inputs,
            ids,
            out,
            status,
        }
    }
    // Transpose wire rows by logical output column, leaving the independent
    // Source oracle and the distinct gate/up factors in their original order.
    fn panelize(&mut self, d: &MlxDevice) {
        let bytes = if self.nv {
            self.k / 64 * 36
        } else {
            self.k / 32 * 33
        };
        let width = if self.up.is_some() { N / 2 } else { N };
        let pack = |start: usize| {
            let mut data = alloc(d, DType::U8, &[BANK.len(), width / 4, bytes, 4]);
            let first = self.first.data.as_slice::<u8>().unwrap();
            let up = self.up.as_ref().map(|p| p.data.as_slice::<u8>().unwrap());
            for (p, bank) in data
                .as_mut_slice::<u8>()
                .unwrap()
                .chunks_exact_mut(width * bytes)
                .enumerate()
            {
                // Advancing PATTERNS panels repeats all four source patterns.
                let (prefix, rest) = bank.split_at_mut(PATTERNS * bytes * 4);
                for (j, panel) in prefix.chunks_exact_mut(bytes * 4).enumerate() {
                    for c in 0..4 {
                        let col = start + 4 * j + c;
                        let (src, row) = match up {
                            Some(u) => (if col % 2 == 0 { first } else { u }, col / 2),
                            None => (first, col),
                        };
                        let at = (p * width + row) * bytes;
                        for (quad, &byte) in panel.chunks_exact_mut(4).zip(&src[at..at + bytes]) {
                            quad[c] = byte;
                        }
                    }
                    if !self.nv {
                        for block in panel.chunks_exact_mut(132) {
                            block.rotate_left(4);
                        }
                    }
                }
                for chunk in rest.chunks_mut(prefix.len()) {
                    chunk.copy_from_slice(&prefix[..chunk.len()]);
                }
            }
            data
        };
        let first = pack(0);
        let second = self.up.as_ref().map(|_| pack(width));
        self.first.data = first;
        if let (Some(up), Some(data)) = (&mut self.up, second) {
            up.data = data;
        }
    }
    fn encode(&self, d: &MlxDevice, e: &mut CommandEncoder, r: &mut KernelRegistry, ordered: bool) {
        let bank = self.first.packed();
        let projection = if let Some(up) = &self.up {
            Projection::W13Split {
                gate: bank,
                up: up.packed(),
            }
        } else if self.k == N {
            Projection::W13(bank)
        } else {
            Projection::W2(bank)
        };
        let route = if self.slots == 1 {
            Routing::Single(127)
        } else {
            Routing::Top8(&self.ids)
        };
        let dispatch = if ordered {
            Batch::dispatch_ordered_project
        } else {
            Batch::dispatch_project
        };
        dispatch(
            &self.batch,
            e,
            r,
            d,
            projection,
            &BANK,
            route,
            Activation {
                codes: &self.codes,
                scales: &self.scales,
                outer: self.outer.as_ref(),
            },
            &self.out,
            &self.status,
        )
        .unwrap();
    }
    fn check(&self, r: &KernelRegistry, ordered: bool) {
        let name = match (ordered, self.nv, self.live.len() == 1) {
            (false, true, true) => "inkling_expert_nvfp4_mv",
            (false, true, false) => "inkling_expert_nvfp4_mm",
            (false, false, true) => "inkling_expert_mxfp8_mv",
            (false, false, false) => "inkling_expert_mxfp8_mm",
            (true, true, true) if self.slots == 8 => "inkling_expert_nvfp4_row8",
            (true, true, true) => "inkling_expert_nvfp4_ordered_mv",
            (true, true, false) => "inkling_expert_nvfp4_ordered_mm",
            (true, false, _)
                if self.slots == 8
                    && (self.k != N || self.up.is_some())
                    && self.live.len() <= 4
                    && self.live.iter().all(|&v| v) =>
            {
                "inkling_expert_mxfp8_rows4"
            }
            (true, false, true) => "inkling_expert_mxfp8_ordered_mv",
            (true, false, false) => "inkling_expert_mxfp8_ordered_mm",
        };
        origin(r, name);
        self.check_values(name, ordered);
    }
    fn check_values(&self, name: &str, ordered: bool) {
        assert_eq!(u(&self.status), &[0], "{name}");
        let oracle = if ordered {
            Source::ordered_dot
        } else {
            Source::dot
        };
        for (row, &live) in self.live.iter().enumerate() {
            let mut order = [127; 8];
            if self.slots == 8 {
                order.copy_from_slice(&u(&self.ids)[row * 8..][..8]);
                order.sort_unstable();
            }
            for (s, &id) in order[..self.slots].iter().enumerate() {
                let slot = row * self.slots + s;
                let got = &b(&self.out)[slot * N..][..N];
                if !live {
                    assert!(got.iter().all(|v| v.to_bits() == 0));
                    continue;
                }
                let p = BANK.iter().position(|&x| x == id).unwrap();
                let input = &self.inputs[if self.k == N { row } else { slot }];
                let dot = |plane: &Plane| {
                    std::array::from_fn::<_, PATTERNS, _>(|j| {
                        oracle(&plane.source[p * PATTERNS + j], self.nv, self.k, input)
                    })
                };
                let first = dot(&self.first);
                let up = self.up.as_ref().map(dot);
                for (j, x) in got.iter().enumerate() {
                    let want = if let Some(up) = up {
                        if j % 2 == 0 {
                            first[j / 2 % PATTERNS]
                        } else {
                            up[j / 2 % PATTERNS]
                        }
                    } else {
                        first[j % PATTERNS]
                    };
                    assert_eq!(
                        x.to_bits(),
                        want.to_bits(),
                        "{name} K={} row {row} expert {id} column {j}",
                        self.k
                    );
                }
            }
        }
    }
}

#[test]
fn packed_matrices_decode_four_lane_verify_and_prefill() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for nv in [true, false] {
        for k in [N, N / 2] {
            for (stride, valid, slots, split) in [
                (1, &[1][..], 1, false),
                (1, &[1][..], 8, false),
                (1, &[1, 0, 1, 1][..], 8, k == N),
                (8, &[8][..], 1, false),
                (17, &[17][..], 1, k == N),
            ] {
                let case = Case::new(&d, nv, k, split, stride, valid, slots);
                let mut e = d.command_encoder().unwrap();
                case.encode(&d, &mut e, &mut r, false);
                e.commit_and_wait().unwrap();
                case.check(&r, false);
            }
        }
    }
}

#[test]
fn mx_rows_cover_finite_codes_and_reject_nan_at_the_split_tail() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut case = Case::new(&d, false, N, true, 1, &[1], 8);
    let row = &mut case.inputs[0];
    for (i, code) in row.codes.iter_mut().enumerate() {
        let x = i as u8;
        *code = if x & 127 == 127 { 0 } else { x };
    }
    case.codes
        .as_mut_slice::<u8>()
        .unwrap()
        .copy_from_slice(&row.codes);
    let mut e = d.command_encoder().unwrap();
    case.encode(&d, &mut e, &mut r, true);
    e.commit_and_wait().unwrap();
    case.check(&r, true);
    for code in [127, 255] {
        case.codes.as_mut_slice::<u8>().unwrap()[N - 1] = code;
        case.status.as_mut_slice::<u32>().unwrap()[0] = 0;
        let mut e = d.command_encoder().unwrap();
        case.encode(&d, &mut e, &mut r, true);
        e.commit_and_wait().unwrap();
        assert_ne!(u(&case.status)[0], 0, "accepted NaN code {code}");
    }
}

#[test]
fn grouped_hits_scatter_in_logical_order_and_preserve_exceptional_rows() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    const ROWS: usize = 10;
    let map = alloc(&d, DType::U32, &[GroupedScratch::MAP_WORDS]);
    let pairs = alloc(&d, DType::F32, &[ROWS * 8, N / 2]);
    for (nv, stage, k, split, panel) in [(true, true), (false, false), (false, true)]
        .into_iter()
        .flat_map(|(nv, stage)| {
            [
                (nv, stage, N, true),
                (nv, stage, N, false),
                (nv, stage, N / 2, false),
            ]
        })
        .map(|(nv, stage, k, split)| (nv, stage, k, split, false))
        .chain([false, true].into_iter().flat_map(|stage| {
            [
                (false, stage, N, true, true),
                (false, stage, N / 2, false, true),
            ]
        }))
    {
        let mut case = Case::new(&d, nv, k, split, 5, &[5, 5], 8);
        // Omit one of nine experts per row. Hit counts 9, 8, 7, 6 and 10
        // exercise every tail width, including a lone hit after two full tiles.
        let omitted = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        fill(&mut case.ids, |i| {
            BANK[(omitted[i / 8] + 1 + i % 8) % BANK.len()]
        });
        if let Some(outer) = &mut case.outer {
            for (i, factor) in [f32::from_bits(0x40000), 0.0, 2f32.powi(-25), 2f32.powi(-24)]
                .into_iter()
                .enumerate()
            {
                outer.as_mut_slice::<f32>().unwrap()[i] = factor;
                case.inputs[i].factor = factor;
            }
        } else {
            // Force the whole first row onto the gradual-underflow path.
            // Mixed and ordinary tiles must still scatter in logical order.
            let row = &mut case.inputs[0];
            for (i, s) in row.scales.iter_mut().enumerate() {
                *s = (i % 2) as u8;
            }
            case.scales.as_mut_slice::<u8>().unwrap()[..row.scales.len()]
                .copy_from_slice(&row.scales);
        }
        if !nv {
            // Exercise both inclusive fast-path endpoints, their neighbors,
            // and the highest finite scale in both broadcast and slotted data.
            for (i, scale) in [(1, 79), (2, 80), (3, 174), (4, 175), (5, 254)] {
                let row = &mut case.inputs[i];
                row.scales[0] = scale;
                row.codes[..32].fill(0x80);
                row.codes[0] = 1;
                case.scales.as_mut_slice::<u8>().unwrap()[i * (k / 32)] = scale;
                case.codes.as_mut_slice::<u8>().unwrap()[i * k..i * k + 32]
                    .copy_from_slice(&row.codes[..32]);
            }
        }
        // Row eight is in the two-hit tails for every ten-hit expert, but
        // not the six-hit expert's two-hit tail (rows four and five).
        let per = if k == N { 1 } else { 8 };
        for i in 8 * per..9 * per {
            if let Some(outer) = &mut case.outer {
                let tiny = 2f32.powi(-25);
                outer.as_mut_slice::<f32>().unwrap()[i] = tiny;
                case.inputs[i].factor = tiny;
            } else {
                case.inputs[i].scales.fill(1);
                let n = k / 32;
                case.scales.as_mut_slice::<u8>().unwrap()[i * n..(i + 1) * n].fill(1);
            }
        }
        if panel {
            case.panelize(&d);
        }
        let project = |c: &Case, batch: Batch, r: &mut KernelRegistry, e: &mut CommandEncoder| {
            let bank = c.first.packed();
            let projection = match &c.up {
                Some(up) => Projection::W13Split {
                    gate: bank,
                    up: up.packed(),
                },
                None if k == N => Projection::W13(bank),
                None => Projection::W2(bank),
            };
            batch.dispatch_grouped_project(
                e,
                r,
                &d,
                projection,
                &BANK,
                &c.ids,
                Activation {
                    codes: &c.codes,
                    scales: &c.scales,
                    outer: c.outer.as_ref(),
                },
                &c.out,
                &c.status,
                GroupedScratch {
                    map: &map,
                    pairs: stage.then_some(&pairs),
                },
            )
        };
        let mut e = d.command_encoder().unwrap();
        assert!(project(&case, Batch::new(5, &[4, 5]).unwrap(), &mut r, &mut e).is_err());
        let status = std::mem::replace(&mut case.status, map.slice_view(0, 1));
        let err = project(&case, case.batch, &mut r, &mut e).unwrap_err();
        assert!(err.to_string().contains("overlapping mutable ranges"));
        case.status = status;
        project(&case, case.batch, &mut r, &mut e).unwrap();
        e.commit_and_wait().unwrap();
        if nv {
            origin(&r, "inkling_expert_nvfp4_gather");
            origin(&r, "inkling_expert_nvfp4_grouped");
        } else if stage {
            origin(&r, "inkling_expert_mxfp8_stage");
            origin(
                &r,
                if panel {
                    "inkling_expert_mxfp8_panel_prepared"
                } else {
                    "inkling_expert_mxfp8_prepared"
                },
            );
        } else {
            origin(&r, "inkling_expert_mxfp8_gather");
            origin(
                &r,
                if panel {
                    "inkling_expert_mxfp8_panel_grouped"
                } else {
                    "inkling_expert_mxfp8_grouped"
                },
            );
        }
        case.check_values("grouped projection", true);
        if !nv {
            let prev = case.scales.as_slice::<u8>().unwrap()[0];
            case.scales.as_mut_slice::<u8>().unwrap()[0] = 255;
            let mut e = d.command_encoder().unwrap();
            project(&case, case.batch, &mut r, &mut e).unwrap();
            e.commit_and_wait().unwrap();
            assert_ne!(u(&case.status)[0], 0, "accepted invalid MX exponent");
            case.scales.as_mut_slice::<u8>().unwrap()[0] = prev;
            // A NaN in the last staged block must also take ordered replay.
            let last = case.codes.as_slice::<u8>().unwrap().len() - 1;
            let prev = case.codes.as_slice::<u8>().unwrap()[last];
            for code in [0x7f, 0xff] {
                case.codes.as_mut_slice::<u8>().unwrap()[last] = code;
                case.status.as_mut_slice::<u32>().unwrap()[0] = 0;
                let mut e = d.command_encoder().unwrap();
                project(&case, case.batch, &mut r, &mut e).unwrap();
                e.commit_and_wait().unwrap();
                assert_ne!(u(&case.status)[0], 0, "accepted invalid MX code");
            }
            case.codes.as_mut_slice::<u8>().unwrap()[last] = prev;
        }
        // A malformed expert cannot index the bank or produce a clean status.
        let original = u(&case.ids)[0];
        for id in [u(&case.ids)[1], 128, 82] {
            case.status.as_mut_slice::<u32>().unwrap()[0] = 0;
            case.ids.as_mut_slice::<u32>().unwrap()[0] = id;
            let mut e = d.command_encoder().unwrap();
            project(&case, case.batch, &mut r, &mut e).unwrap();
            e.commit_and_wait().unwrap();
            assert_ne!(u(&case.status)[0], 0, "accepted invalid route {id}");
        }
        if nv && (split || k == N / 2) {
            case.ids.as_mut_slice::<u32>().unwrap()[0] = original;
            case.status.as_mut_slice::<u32>().unwrap()[0] = 0;
            case.panelize(&d);
            fill(&mut case.out, |_| bf16::NAN);
            let mut e = d.command_encoder().unwrap();
            project(&case, case.batch, &mut r, &mut e).unwrap();
            e.commit_and_wait().unwrap();
            origin(&r, "inkling_expert_panel_packed");
            case.check_values("grouped NVFP4 panels", true);
        }
    }
}

fn tiny_first_factor(plane: &mut Plane) {
    let tiny = f32::from_bits(0x40000);
    plane
        .factors
        .as_mut()
        .unwrap()
        .as_mut_slice::<f32>()
        .unwrap()[0] = tiny;
    for row in &mut plane.source[..PATTERNS] {
        row.factor = tiny;
    }
}

// The estimate loses small terms beside 2688^2. Exercise cancellation
// both inside a chunk (just above a BF16 midpoint) and across the split.
fn cancellation(c: &mut Case, across_split: bool) {
    let k = c.k;
    // The last row selects expert 127, the largest ID in the top eight.
    let i = c.inputs.len() - 1;
    let x = &mut c.inputs[i];
    let w = &mut c.first.source[0];
    for v in [&mut *x, &mut *w] {
        v.codes.fill(0);
        v.scales.fill(56); // E4M3 one
        v.scales[0] = 126;
        v.codes[0] = 7;
        v.factor = 1.;
        if across_split {
            // Two quarter units disappear individually in the estimate
            // but add to a half in ordered lane 16 before cancellation.
            v.codes[8] = 1;
            v.codes[40] = 1;
            v.scales[128] = 126;
            v.codes[1024] = 7;
            v.codes[1040] = 2;
        } else {
            v.scales[4] = 126;
            v.scales[k / 16 - 1] = 1;
            v.codes[8] = 2;
            v.codes[32] = 7;
            v.codes[64] = 2;
            v.codes[k / 2 - 1] = 1 << 4;
        }
    }
    if across_split {
        w.codes[1024] |= 8;
        assert_eq!(w.ordered_dot(true, k, x).to_f32(), 1.5);
    } else {
        w.codes[32] |= 8;
        w.scales[1] = 2;
        assert_eq!(w.ordered_dot(true, k, x).to_bits(), 0x3f81);
    }
    c.codes.as_mut_slice::<u8>().unwrap()[i * k / 2..].copy_from_slice(&x.codes);
    c.scales.as_mut_slice::<u8>().unwrap()[i * k / 16..].copy_from_slice(&x.scales);
    c.outer.as_mut().unwrap().as_mut_slice::<f32>().unwrap()[i] = 1.;
    let codec = ExpertCodec::nvfp4(1., 1.).unwrap();
    let bytes = k / 64 * 36;
    let width = if c.up.is_some() { N / 2 } else { N };
    for row in c.first.data.as_mut_slice::<u8>().unwrap()[..width * bytes]
        .chunks_exact_mut(bytes)
        .step_by(PATTERNS)
    {
        codec.pack_row(&w.codes, &w.scales, row).unwrap();
    }
    c.first
        .factors
        .as_mut()
        .unwrap()
        .as_mut_slice::<f32>()
        .unwrap()[0] = 1.;
    for v in &mut c.first.source[..PATTERNS] {
        v.factor = 1.;
    }
}

#[test]
fn grouped_panel_filter_matches_ordered_boundaries() {
    let d = MlxDevice::new().unwrap();
    let map = alloc(&d, DType::U32, &[GroupedScratch::MAP_WORDS]);
    for rows in [96, 127, 128] {
        let pairs = alloc(&d, DType::F32, &[rows * 8, N / 2]);
        for k in [N, N / 2] {
            let mut c = Case::new(&d, true, k, k == N, rows as u32, &[rows as u32], 8);
            if rows == 127 || (rows == 128 && k == N) {
                cancellation(&mut c, rows == 128);
            }
            c.panelize(&d);
            // Force the up column alone through gradual underflow. The gate
            // must still use its normal fold on the same hit and stripe.
            if let Some(up) = &mut c.up {
                if rows == 128 {
                    // A shared read-only scale plane is legal. Keep the two
                    // independent packed weight planes and the CPU oracle.
                    up.factors = c.first.factors.clone();
                    for (row, gate) in up.source.iter_mut().zip(&c.first.source) {
                        row.factor = gate.factor;
                    }
                } else {
                    tiny_first_factor(up);
                }
            }
            let factors = c.outer.as_mut().unwrap().as_mut_slice::<f32>().unwrap();
            for (i, factor) in [
                0.,
                f32::from_bits(0x40000),
                2f32.powi(-25),
                2f32.powi(-24),
                2f32.powi(24),
                2f32.powi(25),
            ]
            .into_iter()
            .enumerate()
            {
                factors[i] = factor;
                c.inputs[i].factor = factor;
            }
            let run = |c: &Case, r: &mut KernelRegistry| {
                let mut e = d.command_encoder().unwrap();
                let gate = c.first.packed();
                let projection = match &c.up {
                    Some(up) => Projection::W13Split {
                        gate,
                        up: up.packed(),
                    },
                    None => Projection::W2(gate),
                };
                c.batch
                    .dispatch_grouped_project(
                        &mut e,
                        r,
                        &d,
                        projection,
                        &BANK,
                        &c.ids,
                        Activation {
                            codes: &c.codes,
                            scales: &c.scales,
                            outer: c.outer.as_ref(),
                        },
                        &c.out,
                        &c.status,
                        GroupedScratch {
                            map: &map,
                            pairs: Some(&pairs),
                        },
                    )
                    .unwrap();
                e.commit_and_wait().unwrap();
            };
            // A probed tensor pipeline can be cached even if the device
            // cannot run this grid. Only the selected gather is encoded.
            let mut r = KernelRegistry::new();
            run(&c, &mut r);
            if r.pipeline_identity("inkling_expert_tensor_gather").is_ok() {
                origin(&r, "inkling_expert_tensor_gather");
                origin(&r, "inkling_expert_tensor_dot");
            } else {
                origin(&r, "inkling_expert_nvfp4_gather");
                origin(&r, "inkling_expert_panel_packed");
            }
            c.check_values("grouped panel filter", true);
            if rows != 127 {
                // Cross the direct/half/full tile boundaries. Keep the two-hit
                // case last at 128 for the exceptional-factor check below.
                let counts: &[usize] = if rows == 96 { &[1, 3, 8, 9] } else { &[2] };
                for &rare in counts {
                    fill(&mut c.ids, |i| {
                        if i % 8 == 7 && i / 8 >= rows - rare {
                            BANK[8]
                        } else {
                            BANK[i % 8]
                        }
                    });
                    fill(&mut c.out, |_| bf16::NAN);
                    run(&c, &mut r);
                    c.check_values("ordered sparse and padded tiles", true);
                }
            }
            if rows == 128 {
                // One exceptional hit must not change its bounded neighbor.
                // Expert 35 sorts fifth in the modified row.
                let slot = if k == N { rows - 1 } else { (rows - 1) * 8 + 4 };
                let factor = 2f32.powi(-25);
                c.outer.as_mut().unwrap().as_mut_slice::<f32>().unwrap()[slot] = factor;
                c.inputs[slot].factor = factor;
                fill(&mut c.out, |_| bf16::NAN);
                run(&c, &mut r);
                c.check_values("mixed sparse factors", true);
            }
            if rows == 96 {
                let mut portable = KernelRegistry::new();
                portable.simulate_missing_tensor_header().unwrap();
                fill(&mut c.out, |_| bf16::NAN);
                run(&c, &mut portable);
                origin(&portable, "inkling_expert_panel_packed");
                c.check_values("portable panel fallback", true);
            }
            if rows == 127 {
                let last = rows * 8 - 1;
                let original = u(&c.ids)[last];
                for id in [u(&c.ids)[last - 1], 128, 82] {
                    c.ids.as_mut_slice::<u32>().unwrap()[last] = id;
                    run(&c, &mut r);
                    assert_ne!(u(&c.status)[0], 0, "accepted invalid tail route {id}");
                    c.status.as_mut_slice::<u32>().unwrap()[0] = 0;
                }
                c.ids.as_mut_slice::<u32>().unwrap()[last] = original;
            }
            let last = c.scales.as_mut_slice::<u8>().unwrap().last_mut().unwrap();
            *last = 127;
            run(&c, &mut r);
            assert_ne!(u(&c.status)[0], 0, "accepted invalid tail activation");
        }
    }
}

#[test]
fn ordered_mx_panels_mask_padding_and_validate_last_scale_lane() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for k in [N, N / 2] {
        for valid in [&[1][..], &[1, 1, 1, 1], &[1, 0, 1]] {
            let mut case = Case::new(&d, false, k, k == N, 1, valid, 8);
            case.panelize(&d);
            let mut e = d.command_encoder().unwrap();
            case.encode(&d, &mut e, &mut r, true);
            e.commit_and_wait().unwrap();
            origin(&r, "inkling_expert_mxfp8_panel_rows");
            case.check_values("MXFP8 panels", true);

            let bank = &mut case.up.as_mut().unwrap_or(&mut case.first).data;
            let stride = bank.data_byte_len() / BANK.len();
            bank.as_mut_slice::<u8>().unwrap()[6 * stride - 1] = 255;
            let mut e = d.command_encoder().unwrap();
            case.encode(&d, &mut e, &mut r, true);
            e.commit_and_wait().unwrap();
            assert_ne!(u(&case.status)[0], 0, "accepted invalid MX panel exponent");
        }
    }
}

#[test]
fn reconstructed_w13_keeps_order_with_subnormal_up_factor() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut c = Case::new(&d, true, N, true, 1, &[1], 8);
    c.panelize(&d);
    tiny_first_factor(c.up.as_mut().unwrap());
    c.codes = alloc(&d, DType::F32, &[1, N]);
    fill(&mut c.codes, |i| c.inputs[0].value(true, i));
    let mut e = d.command_encoder().unwrap();
    c.encode(&d, &mut e, &mut r, true);
    e.commit_and_wait().unwrap();
    origin(&r, "inkling_expert_reconstructed");
    c.check_values("direct W13", true);
    let stride = c.first.data.data_byte_len() / BANK.len();
    c.first.data.as_mut_slice::<u8>().unwrap()[5 * stride + 3] = 127;
    let mut e = d.command_encoder().unwrap();
    c.encode(&d, &mut e, &mut r, true);
    e.commit_and_wait().unwrap();
    assert_ne!(u(&c.status)[0], 0, "accepted invalid panel scale");
}

#[test]
fn ordered_panels_preserve_split_factors_and_masked_slots() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for k in [N, N / 2] {
        for (valid, name) in [
            (&[1][..], "inkling_expert_panel_row8"),
            (&[1, 1][..], "inkling_expert_panel_rows8"),
            (&[1, 1, 1][..], "inkling_expert_panel_rows8"),
            (&[1, 1, 1, 1][..], "inkling_expert_panel_rows8"),
            (&[1, 0, 1][..], "inkling_expert_panel_mixed"),
        ] {
            let mut case = Case::new(&d, true, k, k == N, 1, valid, 8);
            case.panelize(&d);
            // Physical bank zero is routed on the first row. Force gradual underflow
            // on only one projection while other experts exercise the LUT.
            let plane = case.up.as_mut().unwrap_or(&mut case.first);
            tiny_first_factor(plane);
            let mut e = d.command_encoder().unwrap();
            case.encode(&d, &mut e, &mut r, true);
            e.commit_and_wait().unwrap();
            origin(&r, name);
            case.check_values(name, true);

            // Invalid scale in the last byte lane of a bounded expert's panel.
            let bank = &mut case.first.data;
            let stride = bank.data_byte_len() / BANK.len();
            bank.as_mut_slice::<u8>().unwrap()[5 * stride + 3] = 127;
            let mut e = d.command_encoder().unwrap();
            case.encode(&d, &mut e, &mut r, true);
            e.commit_and_wait().unwrap();
            assert_ne!(u(&case.status)[0], 0, "{name} accepted invalid panel scale");
        }
    }
}

#[test]
fn split_panels_reject_mixed_layouts_bad_strides_and_wrong_routes() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut e = d.command_encoder().unwrap();
    let case = Case::new(&d, true, N, true, 1, &[1], 8);
    let bytes = N / 64 * 36;
    let shape = vec![BANK.len(), N / 8, bytes, 4];
    let panel = case.first.data.clone().with_shape(shape.clone()).unwrap();
    let len = panel.data_byte_len();
    let odd = d
        .alloc_buffer(len + 1, DType::U8, vec![len + 1])
        .unwrap()
        .slice_view(1, len)
        .with_shape(shape)
        .unwrap();
    let transposed = panel
        .clone()
        .with_shape(vec![BANK.len(), N / 8, 4, bytes])
        .unwrap();
    let factors = case.first.factors.as_ref().unwrap();
    let short = factors.slice_view(0, BANK.len() - 1);
    let mut reject =
        |gate: &MlxBuffer, up: &MlxBuffer, up_factors: &MlxBuffer, ordered: bool, single: bool| {
            let project = if ordered {
                Batch::dispatch_ordered_project
            } else {
                Batch::dispatch_project
            };
            let route = if single {
                Routing::Single(BANK[0])
            } else {
                Routing::Top8(&case.ids)
            };
            let out = if single {
                case.out.slice_view(0, N).with_shape(vec![1, N]).unwrap()
            } else {
                case.out.clone()
            };
            assert!(project(
                &case.batch,
                &mut e,
                &mut r,
                &d,
                Projection::W13Split {
                    gate: Packed::Nvfp4 {
                        weights: gate,
                        factors
                    },
                    up: Packed::Nvfp4 {
                        weights: up,
                        factors: up_factors
                    },
                },
                &BANK,
                route,
                Activation {
                    codes: &case.codes,
                    scales: &case.scales,
                    outer: case.outer.as_ref(),
                },
                &out,
                &case.status
            )
            .is_err());
        };
    for bad in [&case.first.data, &odd, &transposed] {
        reject(&panel, bad, factors, true, false);
        reject(bad, &panel, factors, true, false);
    }
    reject(&panel, &panel, &short, true, false);
    reject(&panel, &panel, factors, false, false);
    reject(&panel, &panel, factors, true, true);
}

#[test]
fn single_row_w2_keeps_exceptional_factors_in_sorted_slots() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    let mut case = Case::new(&d, true, N / 2, false, 1, &[1], 8);
    let factors = case.outer.as_mut().unwrap().as_mut_slice::<f32>().unwrap();
    for (i, factor) in [
        0.,
        f32::from_bits(0x40000),
        2f32.powi(-25),
        2f32.powi(-24),
        2f32.powi(24),
        2f32.powi(25),
    ]
    .into_iter()
    .enumerate()
    {
        factors[i] = factor;
        case.inputs[i].factor = factor;
    }
    let mut e = d.command_encoder().unwrap();
    case.encode(&d, &mut e, &mut r, true);
    e.commit_and_wait().unwrap();
    case.check(&r, true);
    let direct = alloc(&d, DType::F32, &[8, N / 2]);
    let packed = std::mem::replace(&mut case.codes, direct);
    fill(&mut case.codes, |i| {
        case.inputs[i / (N / 2)].value(true, i % (N / 2))
    });
    let mut e = d.command_encoder().unwrap();
    assert!(
        case.batch
            .dispatch_ordered_project(
                &mut e,
                &mut r,
                &d,
                Projection::W2(case.first.packed()),
                &BANK,
                Routing::Top8(&case.ids),
                Activation {
                    codes: &case.codes,
                    scales: &case.scales,
                    outer: case.outer.as_ref()
                },
                &case.out,
                &case.status,
            )
            .is_err(),
        "accepted reconstruction on a flat bank"
    );
    let flat = case.first.data.clone();
    case.panelize(&d);
    assert!(
        case.batch
            .dispatch_project(
                &mut e,
                &mut r,
                &d,
                Projection::W2(case.first.packed()),
                &BANK,
                Routing::Top8(&case.ids),
                Activation {
                    codes: &case.codes,
                    scales: &case.scales,
                    outer: case.outer.as_ref()
                },
                &case.out,
                &case.status,
            )
            .is_err(),
        "accepted unordered reconstruction"
    );
    fill(&mut case.out, |_| bf16::NAN);
    case.encode(&d, &mut e, &mut r, true);
    e.commit_and_wait().unwrap();
    origin(&r, "inkling_expert_reconstructed");
    case.check_values("direct W2", true);
    case.first.data = flat;
    case.codes = packed;
    for id in [u(&case.ids)[1], 128, 82] {
        case.status.as_mut_slice::<u32>().unwrap()[0] = 0;
        case.ids.as_mut_slice::<u32>().unwrap()[0] = id;
        let mut e = d.command_encoder().unwrap();
        case.encode(&d, &mut e, &mut r, true);
        e.commit_and_wait().unwrap();
        assert_ne!(u(&case.status)[0], 0, "accepted invalid route {id}");
    }
}

#[test]
fn ordered_packed_matrices_match_logical_rows_and_masked_tiles() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for nv in [true, false] {
        for k in [N, N / 2] {
            // Cross a lane boundary and mask the tail. A finite outer factor
            // on the first padded row must not expose its invalid scales.
            for (stride, valid, slots, split) in [
                (1, &[1][..], 1, false),
                (1, &[1][..], 8, k == N),
                (1, &[1, 1, 1, 1][..], 8, k == N),
                (3, &[1, 2][..], 1, k == N),
                (3, &[1, 2][..], 8, false),
            ] {
                let mut case = Case::new(&d, nv, k, split, stride, valid, slots);
                if stride == 3 {
                    if let Some(outer) = &mut case.outer {
                        let per = if k == N { 1 } else { slots };
                        outer.as_mut_slice::<f32>().unwrap()[per..2 * per].fill(1.0);
                    }
                }
                let mut e = d.command_encoder().unwrap();
                case.encode(&d, &mut e, &mut r, true);
                e.commit_and_wait().unwrap();
                case.check(&r, true);
            }
        }
    }
}

#[test]
#[ignore = "bounded packed-only execution evidence; use --test-threads=1 --nocapture"]
fn projection_cost() {
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for ordered in [false, true] {
        eprintln!("ordered={ordered}");
        measure_projection(&d, &mut r, ordered);
    }
}

fn measure_projection(d: &MlxDevice, r: &mut KernelRegistry, ordered: bool) {
    for nv in [true, false] {
        for k in [N, N / 2] {
            let begin = Instant::now();
            let case = Case::new(d, nv, k, false, 1, &[1], 8);
            let prep = begin.elapsed();
            let mut warm = d.command_encoder().unwrap();
            case.encode(d, &mut warm, r, ordered);
            warm.commit_and_wait().unwrap();
            case.check(r, ordered);
            let weights = case.first.bytes();
            let activations = case.codes.data_byte_len()
                + case.scales.data_byte_len()
                + case.outer.as_ref().map_or(0, MlxBuffer::data_byte_len);
            eprintln!("nv={nv} k={k} n={N} slots=8 bank_bytes={weights} selected_bytes={} activation_bytes={activations} output_bytes={} route_status_bytes={} fixture_preparation_us={}",weights/BANK.len()*8,case.out.data_byte_len(),case.ids.data_byte_len()+case.status.data_byte_len(),prep.as_micros());
            let mut wall = [0.; 7];
            let mut gpu = [0.; 7];
            for i in 0..wall.len() {
                let counts = (
                    mlx_native::dispatch_count(),
                    mlx_native::commit_count(),
                    mlx_native::sync_count(),
                );
                let start = Instant::now();
                let mut e = d.command_encoder().unwrap();
                case.encode(d, &mut e, r, ordered);
                let (a, b) = e.commit_wait_with_gpu_time().unwrap();
                wall[i] = start.elapsed().as_secs_f64() * 1e6;
                gpu[i] = (b - a) * 1e6;
                assert!(gpu[i] > 0.);
                assert_eq!(u(&case.status), &[0]);
                assert_eq!(
                    (
                        mlx_native::dispatch_count() - counts.0,
                        mlx_native::commit_count() - counts.1,
                        mlx_native::sync_count() - counts.2
                    ),
                    (1, 1, 1)
                );
            }
            for (name, mut samples) in [("wall", wall), ("gpu", gpu)] {
                samples.sort_by(f64::total_cmp);
                eprintln!(
                    "{name} us min/median/max={}/{}/{} dispatches=1 commits=1 waits=1",
                    samples[0], samples[3], samples[6]
                );
            }
        }
    }
}
