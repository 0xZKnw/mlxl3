// Keep the serial router's tie breaking and unbiased mixture weights. The
// Metal expert kernel expects ten consecutive (id, weight) slots per token.
fn prefill_route_rows(
    rows: usize,
    probabilities: &[f32],
    bias: &[f32],
) -> Result<(Vec<u32>, Vec<f32>)> {
    ensure!(
        (1..=128).contains(&rows) && probabilities.len() == rows * EXPERTS && bias.len() == EXPERTS,
        "invalid prefill router dimensions"
    );
    let mut ids = Vec::with_capacity(rows * TOP);
    let mut scores = Vec::with_capacity(rows * TOP);
    for (i, row) in probabilities.as_chunks::<EXPERTS>().0.iter().enumerate() {
        let (selected, weights) =
            route(row, bias).with_context(|| format!("routing prefill row {i}"))?;
        ids.extend_from_slice(&selected);
        scores.extend_from_slice(&weights);
    }
    Ok((ids, scores))
}

// The shortcut depends only on the previous layer. Submit both branches before
// building the attention graph and request the exact dtype read by nano_experts.
struct PrefillRoute {
    probabilities: Array,
    latent: Array,
}

fn prepare_route(w: &Weights, p: &str, shortcut: &Array) -> Result<PrefillRoute> {
    let [rows @ 1..=128, width] = *shortcut.shape() else {
        anyhow::bail!("expected a prefill shortcut with 1..=128 rows at {p}");
    };
    ensure!(
        width == HIDDEN as i32 && shortcut.dtype() == Float32,
        "invalid prefill shortcut at {p}"
    );
    let probabilities = w.dense(&format!("{p}.gate.weight"), shortcut)?.sigmoid()?;
    ensure!(
        probabilities.shape() == [rows, EXPERTS as i32],
        "invalid router score shape at {p}"
    );
    let latent = w.project(&format!("{p}.routed_expert_down_proj"), shortcut)?;
    ensure!(
        latent.shape() == [rows, LATENT as i32] && latent.dtype() == Float32,
        "invalid routed expert input at {p}"
    );
    let latent = latent.astype(crate::array::Dtype::Float16)?;
    Array::async_eval_all(&[&probabilities, &latent])?;
    Ok(PrefillRoute {
        probabilities,
        latent,
    })
}

fn prefill_routed(
    w: &Weights,
    p: &str,
    prepared: Vec<PrefillRoute>,
    layer: usize,
) -> Result<Array> {
    ensure!(
        (1..=16).contains(&prepared.len()),
        "invalid Nano block count"
    );
    let last = prepared.len() - 1;
    let bias = w.tensor(&format!("{p}.router_biases"))?.to_f32()?;
    let mut ids = Vec::new();
    let mut scores = Vec::new();
    let mut inputs = Vec::new();
    for (index, route) in prepared.into_iter().enumerate() {
        let n = route.probabilities.shape()[0] as usize;
        let (selected, weights) = prefill_route_rows(n, &route.probabilities.to_f32()?, &bias)
            .with_context(|| format!("prefill router at {p}"))?;
        ensure!(
            valid_nano_batch(n, selected.len(), weights.len()) && (index == last || n == 128),
            "invalid Nano projection boundary"
        );
        ids.extend(selected);
        scores.extend(weights);
        inputs.extend(route.latent.to_f16_bits()?);
    }
    let mixed = nano_experts(w, layer, &inputs, &ids, &scores)?;
    ensure!(
        mixed.shape() == [(ids.len() / TOP) as i32, LATENT as i32] && mixed.dtype() == Float32,
        "invalid routed expert output at {p}"
    );
    Ok(mixed)
}

#[test]
fn prefill_router_preserves_row_order_and_validates_every_row() -> Result<()> {
    let bias = [0.; EXPERTS];
    let mut values = vec![0.25; 128 * EXPERTS];
    values[EXPERTS - 1] = 0.75;
    values[127 * EXPERTS + 256] = 0.75;
    let (ids, weights) = prefill_route_rows(128, &values, &bias)?;
    assert_eq!((ids.len(), weights.len()), (128 * TOP, 128 * TOP));
    assert_eq!(&ids[..TOP], &[511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(&ids[TOP..2 * TOP], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(ids[127 * TOP], 256);
    assert_eq!(weights[0], 0.25 * 3.16);
    assert_eq!(weights[127 * TOP], weights[0]);
    assert!(prefill_route_rows(0, &[], &bias).is_err());
    assert!(prefill_route_rows(129, &vec![0.25; 129 * EXPERTS], &bias).is_err());
    assert!(prefill_route_rows(1, &values[..EXPERTS - 1], &bias).is_err());
    assert!(prefill_route_rows(1, &values[..EXPERTS], &bias[1..]).is_err());
    values[128 * EXPERTS - 1] = f32::NAN;
    assert!(prefill_route_rows(128, &values, &bias).is_err());
    Ok(())
}
