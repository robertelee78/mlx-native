use mlx_native::ops::deepseek41_served_hc::{dispatch_served_hc_post, ServedHcExpand};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice, Result};

/// Compare the new producer with the actual unfused projection and HC kernel.
pub fn check(
    device: &MlxDevice,
    registry: &mut KernelRegistry,
    expected: &MlxBuffer,
    mut project: impl FnMut(
        &mut CommandEncoder,
        &mut KernelRegistry,
        &MlxBuffer,
        ServedHcExpand<'_>,
    ) -> Result<()>,
) {
    let (rows, h) = (expected.shape()[0], expected.shape()[1]);
    let tensor = |shape: &[usize], values: &[f32]| {
        let mut buf = device
            .alloc_buffer(shape.iter().product::<usize>() * 4, DType::F32, shape.to_vec())
            .unwrap();
        for (i, x) in buf.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *x = values[i % values.len()];
        }
        buf
    };
    // Every row gets its own coefficients: the patterns do not divide a row.
    let residual = tensor(&[rows, 4, h], &[1., -0., -1.00390625, 0.25, 0.0078125, -3., 0.5]);
    let post = tensor(&[rows, 4], &[-0., 0.5, -1., 1.00390625, 0.75]);
    let comb = tensor(&[rows, 4, 4], &[1., -0.5, 0.25, 0.125, 1.0078125]);
    let stream = tensor(&[rows, 4, h], &[f32::NAN]);
    let control = tensor(&[rows, 4, h], &[0.]);
    let raw = tensor(&[rows, h], &[f32::NAN]);
    let hc = ServedHcExpand {
        residual: &residual,
        post: &post,
        comb: &comb,
        stream: &stream,
    };
    let mut enc = device.command_encoder().unwrap();
    dispatch_served_hc_post(
        &mut enc, registry, device, expected, &residual, &post, &comb, &control, rows as u32,
        h as u32,
    )
    .unwrap();
    project(&mut enc, registry, &raw, hc).unwrap();
    enc.commit_and_wait().unwrap();
    for (a, b) in [(&raw, expected), (&stream, &control)] {
        assert_eq!(
            a.as_logical_slice::<u32>().unwrap(),
            b.as_logical_slice::<u32>().unwrap()
        );
    }
    let mut enc = device.command_encoder().unwrap();
    let alias = ServedHcExpand { stream: &residual, ..hc };
    assert!(project(&mut enc, registry, &raw, alias).is_err());
    let narrow = device
        .alloc_buffer(rows * 8 * h, DType::BF16, vec![rows, 4, h])
        .unwrap();
    let wrong = ServedHcExpand { stream: &narrow, ..hc };
    assert!(project(&mut enc, registry, &raw, wrong).is_err());
}
