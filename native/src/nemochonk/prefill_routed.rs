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
    collect_nano_routes(probabilities, |row| route(row, bias))
}

fn exact_route_rows(
    rows: usize,
    probabilities: &[f32],
    bias: &[f32],
) -> Result<(Vec<u32>, Vec<f32>)> {
    ensure!(
        valid_nano_exact_rows(rows)
            && probabilities.len() == rows * EXPERTS
            && bias.len() == EXPERTS,
        "invalid Nano router dimensions"
    );
    collect_nano_routes(probabilities, |row| {
        // Keep only ten sorted keys while scanning the 512 experts once.
        let mut ranked = [(f32::NEG_INFINITY, 0u32); TOP];
        for (i, &score) in row.iter().enumerate() {
            let key = score + bias[i];
            ensure!(
                (0.0..=1.0).contains(&score) && key.is_finite(),
                "invalid router score"
            );
            nano_insert_route(&mut ranked, key, i as u32);
        }
        let ids = ranked.map(|x| x.1);
        // Preserve the decoder's unbiased FP32 sum and division order.
        let values = ids.map(|id| row[id as usize]);
        let sum = values.iter().sum::<f32>();
        ensure!(sum > 0., "zero routing mass");
        Ok((ids, values.map(|v| v / sum * 3.16)))
    })
}

fn collect_nano_routes(
    probabilities: &[f32],
    select: impl Fn(&[f32; EXPERTS]) -> Result<([u32; TOP], [f32; TOP])>,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let (rows, rest) = probabilities.as_chunks::<EXPERTS>();
    ensure!(
        rest.is_empty() && valid_nano_exact_rows(rows.len()),
        "invalid Nano router rows"
    );
    let mut ids = Vec::with_capacity(rows.len() * TOP);
    let mut scores = Vec::with_capacity(rows.len() * TOP);
    for (i, row) in rows.iter().enumerate() {
        let (selected, weights) =
            select(row).with_context(|| format!("routing prefill row {i}"))?;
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

#[test]
fn exact_router_keeps_scalar_ties_and_unbiased_weights() -> Result<()> {
    let mut seed = 0x7d84_6f31u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 27) as f32 / 32.
    };
    let mut bias = [-1.; EXPERTS];
    let mut data = (0..128 * EXPERTS).map(|_| sample()).collect::<Vec<_>>();
    // Make the last spot a tie between two opposite signed zeros.
    bias[..TOP - 1].fill(0.);
    bias[TOP - 1] = -0.;
    bias[TOP] = 0.;
    data[..TOP - 1].fill(1.);
    data[TOP - 1] = -0.;
    data[TOP] = 0.;
    for biased in [false, true] {
        if biased {
            bias = [(); EXPERTS].map(|_| sample() - 0.5);
        }
        let (ids, weights) = exact_route_rows(128, &data, &bias)?;
        assert_eq!((ids.len(), weights.len()), (128 * TOP, 128 * TOP));
        for (i, row) in data.as_chunks::<EXPERTS>().0.iter().enumerate() {
            let (expected, scores) = route(row, &bias)?;
            let chunk = i * TOP..(i + 1) * TOP;
            assert_eq!(ids[chunk.clone()], expected);
            for (&a, b) in weights[chunk].iter().zip(scores) {
                assert!(a.is_finite() && b.is_finite());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        if !biased {
            assert_eq!(ids[TOP - 1], (TOP - 1) as u32);
            assert_eq!(weights[TOP - 1].to_bits(), (-0.0f32).to_bits());
        }
    }
    assert!(exact_route_rows(1, &[0.; EXPERTS], &bias).is_err());
    assert!(exact_route_rows(128, &data, &bias[1..]).is_err());
    bias[EXPERTS - 1] = f32::INFINITY;
    assert!(exact_route_rows(128, &data, &bias).is_err());
    bias[EXPERTS - 1] = 0.;
    *data.last_mut().unwrap() = -0.5;
    assert!(exact_route_rows(128, &data, &bias).is_err());
    Ok(())
}
