impl Mixer {
    fn block_rows(x: &Array) -> Result<i32> {
        ensure!(
            matches!(x.shape(), [1..=128, 3072]),
            "expected a NemoChonk block of 1..128 rows"
        );
        Ok(x.shape()[0])
    }

    fn prefill_gdp(&mut self, w: &Weights, p: &str, x: &Array) -> Result<Array> {
        let t = Self::block_rows(x)?;
        if t == 1 {
            return self.gdp(w, p, x, false);
        }

        // Gather each causal four-tap window in the scalar convolution's order.
        // Keep only three rows for the following block, including short tails.
        let indices: Vec<i32> = (0..t).flat_map(|i| i..i + 4).collect();
        let windows = Array::from_i32(&indices, &[4 * t])?;
        let tail = Array::from_i32(&[t, t + 1, t + 2], &[3])?;
        let mut filtered = |i: usize, name: &str| -> Result<Array> {
            let a = w.project(&format!("{p}.w{name}"), x)?;
            let channels = a.shape()[1];
            let previous = match self.history[i].take() {
                Some(prev) => prev,
                None => Array::zeros_dtype(&[3, channels], Float32)?,
            };
            let rows = Array::concatenate(&[&previous, &a], 0)?;
            self.history[i] = Some(rows.take(&tail, 0)?);
            let weight = w.tensor(&format!("{p}.{name}_conv1d.weight"))?;
            rows.take(&windows, 0)?
                .reshape(&[t, 4, channels])?
                .mul(&weight.transpose(&[1, 0])?)?
                .sum(1, false)?
                .silu()
        };
        let q = unit(&filtered(0, "q")?.reshape(&[t, 24, 1, 128])?)?;
        let k = unit(&filtered(1, "k")?.reshape(&[t, 24, 3, 128])?)?;
        let v = filtered(2, "v")?.reshape(&[t, 24, 3, 64])?;
        let beta = w
            .dense(&format!("{p}.w_beta.weight"), x)?
            .sigmoid()?
            .reshape(&[t, 24, 3, 1])?;
        let d = w
            .dense(&format!("{p}.w_decay.weight"), x)?
            .add(w.tensor(&format!("{p}.decay.dt_bias"))?)?;
        let positive = d.maximum(&Array::from_f32(&[0.], &[1])?)?;
        let dt = positive.add(&d.minimum(&d.negative()?)?.exp()?.scalar_add(1.)?.log()?)?;
        let decay = w
            .tensor(&format!("{p}.decay.A_log"))?
            .exp()?
            .mul(&dt)?
            .negative()?
            .exp()?
            .reshape(&[t, 24, 1, 1])?;

        let y = if use_nano_gdp() {
            let (next, y) = gdp_block(self.state.as_ref(), &q, &k, &v, &beta, &decay)?;
            self.state = Some(next);
            y
        } else {
            let mut outputs = Vec::with_capacity(t as usize);
            for i in 0..t {
                let row = |a: &Array| a.slice(0, i, i + 1)?.reshape(&a.shape()[1..]);
                let state = match self.state.take() {
                    Some(s) => s.mul(&row(&decay)?)?,
                    None => Array::zeros_dtype(&[24, 128, 64], Float32)?,
                };
                let (next, y) = delta(state, &row(&q)?, &row(&k)?, &row(&v)?, &row(&beta)?)?;
                self.state = Some(next);
                outputs.push(y);
            }
            Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?
        };
        let gate = w.project(&format!("{p}.wo_gate"), x)?.silu()?;
        let gated = y
            .reshape(&[t, 1536])?
            .mul(&gate)?
            .reshape(&[t * 24, 64])?
            .rms_norm_without_weight(1e-5)?
            .reshape(&[t, 1536])?
            .mul(w.tensor(&format!("{p}.o_norm.weight"))?)?;
        let output = w.project(&format!("{p}.wo"), &gated)?;
        let mut pending = self.history.iter().flatten().collect::<Vec<_>>();
        pending.push(&output);
        Array::async_eval_all(&pending)?;
        Ok(output)
    }

    fn prefill_mqa(&mut self, w: &Weights, p: &str, x: &Array) -> Result<Array> {
        let t = Self::block_rows(x)?;
        if t == 1 {
            return self.mqa(w, p, x);
        }
        let q = w.project(&format!("{p}.wq"), x)?.reshape(&[t * 16, 256])?;
        let mut k = w.project(&format!("{p}.wk"), x)?;
        let mut v = w.project(&format!("{p}.wv"), x)?;
        if let Some(y) = self.long_attention(w, p, x, &q, &k, &v)? {
            return w.project(&format!("{p}.wo"), &y);
        }
        if let Some((old_k, old_v)) = self.kv.take() {
            k = Array::concatenate(&[&old_k, &k], 0)?;
            v = Array::concatenate(&[&old_v, &v], 0)?;
        }
        let total = k.shape()[0];
        ensure!((t..=2048).contains(&total), "invalid NemoChonk KV length");
        // A single KV head serves all 16 queries. Row i sees the old prefix
        // and the first i+1 keys of this block. Broadcast over query heads.
        let mut mask = vec![0f32; (t * total) as usize];
        for (i, row) in mask.chunks_exact_mut(total as usize).enumerate() {
            row[(total - t) as usize + i + 1..].fill(f32::NEG_INFINITY);
        }
        let a = q
            .matmul(&k.transpose(&[1, 0])?)?
            .scalar_mul(1. / 16.)?
            .reshape(&[t, 16, total])?
            .add(&Array::from_f32(&mask, &[t, 1, total])?)?
            .reshape(&[t * 16, total])?
            .softmax_precise()?;
        let y = a.matmul(&v)?.reshape(&[t, 4096])?;
        self.kv = Some((k, v));
        w.project(&format!("{p}.wo"), &y)
    }
}

include!("prefill_gdp.rs");
