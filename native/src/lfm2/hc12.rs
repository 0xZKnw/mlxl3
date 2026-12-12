use super::*;

const READER: &str = include_str!("../../shaders/hc12_quad.h");
const GEMV: &str = include_str!("../../shaders/flash_hc_gemv_rows.metal");

pub(super) struct Weights {
    pub(super) payload: Array,
    pub(super) meta: Array,
    input: i32,
    output: i32,
}

fn is_trunk_hc(prefix: &str, input: i32, output: i32) -> bool {
    let Some((site, part)) = prefix.rsplit_once('.') else {
        return false;
    };
    prefix.starts_with("model.language_model.")
        && (site.ends_with(".attn_hyper_connection")
            || site.ends_with(".mlp_hyper_connection")
            || site == "model.language_model.hyper_connection_mixer")
        && matches!(
            (part, input, output),
            ("input_mix_weight_down", 8192, 256) | ("input_mix_weight_up", 256, 8192)
        )
}

impl Weights {
    pub(super) fn load(
        cp: &Checkpoint,
        prefix: &str,
        input: i32,
        output: i32,
        bias: bool,
    ) -> Result<Option<Self>> {
        if bias
            || cp.model_type != "qwen4_moe"
            || !is_trunk_hc(prefix, input, output)
            || std::env::var("TRELLIS_MIA_HC12").as_deref() != Ok("1")
            || std::env::var("MLXL3_MIA_V2_HC").as_deref() == Ok("1")
            || !cp.tensors.contains_key("lm_head.mul1")
            || !array::is_m5_gpu()?
        {
            return Ok(None);
        }
        let tensor = cp
            .tensors
            .get(&format!("{prefix}.weight"))
            .context("missing HC weight")?;
        if tensor.dtype != "F16" {
            return Ok(None);
        }
        ensure!(
            tensor.shape == [output as usize, input as usize],
            "invalid HC shape for {prefix}"
        );
        let bytes = tensor.read_bytes()?;
        ensure!(
            bytes.len() == (input * output) as usize * 2,
            "invalid HC weight length"
        );
        let Some((payload, meta)) = crate::compact_hc::pack(&bytes) else {
            return Ok(None);
        };
        let payload = Array::from_u16(&payload, &[i32::try_from(payload.len())?])?;
        let meta = Array::from_u32(&meta, &[i32::try_from(meta.len())?])?;
        Ok(Some(Self {
            payload,
            meta,
            input,
            output,
        }))
    }

    fn dense(&self) -> Result<Array> {
        let quads = (self.input * self.output) / 4;
        Ok(array::metal_kernel("trellis_hc12_dense", &["payload", "meta"], &["out"], READER,
            "uint q = thread_position_in_grid.x; reinterpret_cast<device half4*>(out)[q] = hc12_quad(payload, meta, q * 4u);",
            &[&self.payload, &self.meta], &[vec![self.output, self.input]], &[Dtype::Float16],
            [quads, 1, 1], [256, 1, 1])?.remove(0))
    }

    fn gemv(&self, x: &Array, rows: i32) -> Result<Array> {
        let (bm, bn) = if self.input == 8192 { (1, 8) } else { (4, 1) };
        let group = bm * bn * 32;
        let header = format!(
            "#define ROWS {rows}\n#define K {}\n#define N {}\n#define BM {bm}\n#define BN {bn}\n#define HC12 1\n{READER}",
            self.input, self.output
        );
        Ok(array::metal_kernel(
            &format!("trellis_hc12_rows{rows}_{}_{}", self.input, self.output),
            &["x", "payload", "meta"],
            &["out"],
            &header,
            GEMV,
            &[x, &self.payload, &self.meta],
            &[vec![rows, self.output]],
            &[Dtype::Float32],
            [self.output / (4 * bm) * group, 1, 1],
            [group, 1, 1],
        )?
        .remove(0))
    }

    pub(super) fn forward(&self, x: &Array) -> Result<Array> {
        if x.dtype() == Dtype::Float32
            && MIXED_GEMV.with(std::cell::Cell::get)
            && x.shape()
                .split_last()
                .is_some_and(|(_, batch)| batch.iter().all(|&d| d == 1))
        {
            let mut shape = x.shape().to_vec();
            *shape.last_mut().context("missing HC dimension")? = self.output;
            return self.gemv(x, 1)?.reshape(&shape);
        }
        x.matmul(&self.dense()?.transpose(&[1, 0])?)
    }

    pub(super) fn verify(&self, x: &Array, rows: i32) -> Result<Array> {
        if rows == 2 {
            return self.gemv(x, rows);
        }
        let (bm, bn) =
            mixed_gemv_table(self.input, self.output).context("invalid HC dimensions")?;
        mixed_gemv_rows(x, &self.dense()?, self.input, self.output, bm, bn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hc12_scope_is_limited_to_the_measured_trunk_matrices() {
        let up = "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up";
        assert!(is_trunk_hc(up, 256, 8192));
        assert!(is_trunk_hc(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down",
            8192,
            256
        ));
        assert!(!is_trunk_hc(up, 8192, 256));
        assert!(!is_trunk_hc(
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
            256,
            8192
        ));
        assert!(!is_trunk_hc(
            "model.language_model.layers.0.self_attn.input_mix_weight_up",
            256,
            8192
        ));
    }

    #[test]
    #[ignore = "requires TRELLIS_MIA_HC12=1, MLXL3_QWEN4_TEST_MODEL=Mia v2, M5"]
    fn hc12_real_rows_and_prefill_equal_dense() -> Result<()> {
        let cp = checkpoint::inspect(Path::new(&std::env::var("MLXL3_QWEN4_TEST_MODEL")?))?;
        for (dir, k, n) in [("down", 8192, 256), ("up", 256, 8192)] {
            let name = format!(
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_{dir}"
            );
            let candidate = Projection::load(&cp, &name, k, n, false)?;
            let ProjectionWeights::Hc12(w) = &candidate.weights else {
                anyhow::bail!("missing HC12 dispatch")
            };
            let dense = half_weight(&cp, &format!("{name}.weight"), Some(&[n, k]))?;
            ensure!(
                dense.to_bytes()? == w.dense()?.to_bytes()?,
                "weight roundtrip {dir}"
            );
            let reference = Projection::tied(&name, dense)?;
            for count in [1, 2, 3, 7] {
                let values = (0..count * k)
                    .map(|i| (((i * 331) % 521) as f32 - 260.) / 512.)
                    .collect::<Vec<_>>();
                let x = Array::from_f32(&values, &[count, k])?;
                let run = |p: &Projection| {
                    with_mixed_gemv(|| -> Result<Array> {
                        if count == 2 || count == 3 {
                            let rows = (0..count)
                                .map(|i| x.slice(0, i, i + 1))
                                .collect::<Result<Vec<_>>>()?;
                            let outputs = p.forward_rows(&rows)?;
                            Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)
                        } else {
                            p.forward(&x)
                        }
                    })
                };
                let y = run(&candidate)?;
                let expected = run(&reference)?;
                ensure!(y.shape() == [count, n] && y.dtype() == Dtype::Float32);
                let floats = y.to_f32()?;
                ensure!(
                    floats.len() == (count * n) as usize
                        && floats.iter().all(|v| v.is_finite())
                        && floats.iter().any(|&v| v != 0.)
                );
                ensure!(y.to_bytes()? == expected.to_bytes()?, "{dir}, {count} rows");
            }
        }
        Ok(())
    }
}
