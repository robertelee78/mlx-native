use super::*;
use std::collections::HashMap;
use std::io::{Cursor, Read};

fn tape() -> HashMap<String, Vec<u32>> {
    let result =
        std::process::Command::new(std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into()))
            .arg("-B")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/inkling_activation/replay.py"
            ))
            .arg(std::env::var_os("ADR070_TAPE").expect("path to B2 control.npz"))
            .output()
            .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut reader = Cursor::new(&result.stdout);
    let mut data = HashMap::new();
    while reader.position() < result.stdout.len() as u64 {
        let mut header = [0u32; 2];
        reader
            .read_exact(bytemuck::cast_slice_mut(&mut header))
            .unwrap();
        let mut key = vec![0; header[0] as usize];
        let mut values = vec![0u32; header[1] as usize];
        reader.read_exact(&mut key).unwrap();
        reader
            .read_exact(bytemuck::cast_slice_mut(&mut values))
            .unwrap();
        assert!(data
            .insert(String::from_utf8(key).unwrap(), values)
            .is_none());
    }
    data
}

#[test]
#[ignore = "requires ADR070_TAPE pointing to the frozen B2 --real control.npz and Python with NumPy"]
fn frozen_activation_decisions() {
    let data = tape();
    let d = MlxDevice::new().unwrap();
    let mut r = KernelRegistry::new();
    for (root, source, nv, k, rows) in [
        ("nv", "nv/inputs", true, 16, 4),
        ("mx", "mx/inputs", false, 32, 4),
        ("real11/moe/w13", "real11/mlp_input", true, 2304, 1),
        ("real11/moe/w2", "real11/moe/w2/intermediate", true, 1152, 8),
        ("real20/moe/w13", "real20/mlp_input", false, 2304, 1),
        (
            "real20/moe/w2",
            "real20/moe/w2/intermediate",
            false,
            1152,
            8,
        ),
    ] {
        let x: Vec<_> = data[source].iter().copied().map(f32::from_bits).collect();
        assert_eq!(x.len(), k * rows);
        let field = |name: &str| data[&format!("{root}/{name}")].as_slice();
        let bytes = |name| {
            field(name)
                .iter()
                .map(|&x| u8::try_from(x).unwrap())
                .collect()
        };
        let mut expected = Reference {
            codes: bytes("codes"),
            scales: bytes("scales"),
            values: field("values").into(),
            ..Default::default()
        };
        let cpu = reference(&x, k, nv);
        exact("CPU codes", &cpu.codes, &expected.codes);
        exact("CPU scales", &cpu.scales, &expected.scales);
        exact("CPU reconstruction", &cpu.values, &expected.values);
        if nv {
            expected.outer = field("outer").into();
            exact("CPU outer", &cpu.outer, &expected.outer);
            // B2 seals the intermediate F32 decisions, but not both packed
            // alternatives. Check the latter against the independent control.
            expected.trace = cpu.trace;
            for (i, block) in expected.trace.chunks_exact_mut(26).enumerate() {
                for (j, key) in [
                    "amax", "encoder", "decoder", "inverse6", "error6", "inverse4", "error4",
                    "choose4",
                ]
                .iter()
                .enumerate()
                {
                    let index = if j < 3 { i / (k / 16) } else { i };
                    let frozen = field(key)[index];
                    assert_eq!(block[j], frozen, "CPU {root}/{key}[{index}]");
                    block[j] = frozen;
                }
            }
        }
        control(&d, &mut r, &x, k, nv, &expected);
        if k == 2304 || k == 1152 {
            let c = Case::new(&d, &x, k, nv, false);
            c.run(&d, &mut r, Batch::new(1, &[1]).unwrap());
            c.check(&expected);
        }
        eprintln!("{root}: {rows}x{k} exact");
    }
}
