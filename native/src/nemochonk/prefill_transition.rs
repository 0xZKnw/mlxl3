// SPDX-License-Identifier: GPL-3.0-or-later
struct NanoTransition {
    streams: Array,
    input: Array,
    shortcut: Option<Array>,
}

// Update all three residual streams and prepare the next block's one or
// two readers without storing their intermediate three-term mixtures.
fn nano_write_read(
    streams: &Array,
    y: &Array,
    extra: Option<&Array>,
    keep: &Array,
    write: &Array,
    reader: (&Array, &Array),
    second: Option<(&Array, &Array)>,
) -> Result<NanoTransition> {
    let &[rows, 3, 3072] = streams.shape() else {
        anyhow::bail!("invalid Nano transition streams");
    };
    let grid = nano_write_grid(rows).context("invalid Nano transition length")?;
    let branch = |a: &Array| a.shape() == [rows, 3072] && a.dtype() == Float32;
    ensure!(
        streams.dtype() == Float32
            && branch(y)
            && extra.is_none_or(branch)
            && [keep, write]
                .iter()
                .all(|v| v.shape() == [3, 1] && v.dtype() == Float32),
        "invalid Nano transition writer"
    );
    let coefficients = |(logits, norm): (&Array, &Array)| -> Result<Array> {
        ensure!(
            logits.dtype() == Float32 && norm.shape() == [3072] && norm.dtype() == Float32,
            "invalid Nano transition reader"
        );
        logits.reshape(&[3])?.sigmoid()
    };
    let first = coefficients(reader)?;
    let next = second.map(coefficients).transpose()?;

    let mut names = vec!["streams", "branch", "keep", "write", "coeff", "norm"];
    let mut inputs = vec![streams, y, keep, write, &first, reader.1];
    let mut outputs = vec!["updated", "normalized"];
    let mut shapes = vec![streams.shape().to_vec(), vec![rows, 3072]];
    if let Some(extra) = extra {
        names.push("extra");
        inputs.push(extra);
    }
    if let (Some(next), Some((_, norm))) = (&next, second) {
        names.extend(["coeff2", "norm2"]);
        inputs.extend([next, norm]);
        outputs.push("shortcut");
        shapes.push(vec![rows, 3072]);
    }
    let add = u8::from(extra.is_some());
    let dual = u8::from(second.is_some());
    let mut results = array::metal_kernel(
        &format!("mlxl3_rs_nano_transition_{add}_{dual}"),
        &names,
        &outputs,
        &format!("#define ADD_EXTRA {add}\n#define DUAL {dual}\n"),
        include_str!("transition.metal"),
        &inputs,
        &shapes,
        &[Float32; 3][..outputs.len()],
        grid,
        [grid[0], 1, 1],
    )?
    .into_iter();
    Ok(NanoTransition {
        streams: results.next().context("missing Nano transition streams")?,
        input: results.next().context("missing Nano transition input")?,
        shortcut: results.next(),
    })
}
