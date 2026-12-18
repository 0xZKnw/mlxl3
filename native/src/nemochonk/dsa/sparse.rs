//! Long-context, single-sequence MQA. KV is addressed directly through a
//! fixed set of 16 Metal buffers. Only scores, never KV history, are joined.
use super::*;
use crate::nemochonk::TEXT_CONTEXT;

const STRIDE: u32 = 8192;
const TOP_K: i32 = 2048;
const UNPACK: &str = include_str!("../../../shaders/nemo_dsa_fp8.h");

impl DsaCache {
    pub(in crate::nemochonk) fn long() -> Self {
        Self {
            context: TEXT_CONTEXT as u32,
            used: 0,
            stride: STRIDE,
            pages: Vec::with_capacity(16),
        }
    }

    pub(in crate::nemochonk) fn snapshot(&self) -> Result<Self> {
        Ok(Self {
            context: self.context,
            used: self.used,
            stride: self.stride,
            pages: self
                .pages
                .iter()
                .map(|p| p.map(Array::try_clone))
                .collect::<Result<_>>()?,
        })
    }

    pub(in crate::nemochonk) fn submit_tail(&self) -> Result<()> {
        let p = self.pages.last().context("missing DSA tail")?;
        Array::async_eval_all(&[&p.kv, &p.keys, &p.scales])
    }

    // Same four independently scaled E4M3FN groups as K/V. The fifth
    // group is padding and never participates in the index score.
    fn index_query(q: &Array) -> Result<Array> {
        let n = q.shape()[0];
        let packed = Array::concatenate(&[q, &Array::zeros(&[n, 128])?], 1)?;
        Page::encode(&packed.astype(Dtype::Float16)?, n)?.decode()
    }

    fn select(&self, query: &Array, weights: &Array, first: u32) -> Result<Array> {
        let n = query.shape()[0];
        let mut scores = Vec::with_capacity(self.pages.len());
        let end = (first + n as u32).max(TOP_K as u32);
        for (i, page) in self.pages.iter().enumerate() {
            let base = i as u32 * STRIDE;
            if base >= end {
                break;
            }
            let width = (end - base).min(STRIDE) as i32;
            let offset = Array::from_i32(&[first as i32 - base as i32], &[1])?;
            let costs = array::metal_kernel(
                "nemo_dsa_index",
                &["query", "weights", "keys", "scales", "offset"],
                &["costs"],
                UNPACK,
                include_str!("../../../shaders/nemo_dsa_index.metal"),
                &[
                    query,
                    weights,
                    &page.keys.slice(0, 0, width)?,
                    &page.scales,
                    &offset,
                ],
                &[vec![n, width]],
                &[Dtype::Float32],
                [width * 32, n, 1],
                [32, 1, 1],
            )?
            .pop()
            .context("missing DSA scores")?;
            scores.push(costs);
        }
        let costs = Array::concatenate(&scores.iter().collect::<Vec<_>>(), 1)?;
        costs.argsort()?.slice(1, 0, TOP_K)
    }

    fn attend(&self, q: &Array, selected: &Array, first: u32) -> Result<Array> {
        let n = selected.shape()[0];
        ensure!(
            selected.shape() == [n, TOP_K]
                && selected.dtype() == Dtype::UInt32
                && q.shape() == [n * 16, 256]
                && q.dtype() == Dtype::Float32,
            "invalid sparse attention inputs"
        );
        let offset = Array::from_u32(&[first], &[1])?;
        let mut inputs = vec![q, selected, &offset];
        for i in 0..16 {
            // Unused bindings cannot be addressed by any valid position.
            inputs.push(&self.pages.get(i).unwrap_or(&self.pages[0]).kv);
        }
        let parts = array::metal_kernel(
            "nemo_dsa_attention",
            &[
                "q", "selected", "first", "kv0", "kv1", "kv2", "kv3", "kv4", "kv5", "kv6", "kv7",
                "kv8", "kv9", "kv10", "kv11", "kv12", "kv13", "kv14", "kv15",
            ],
            &["parts"],
            UNPACK,
            include_str!("../../../shaders/nemo_dsa_attention.metal"),
            &inputs,
            &[vec![n * 16, 32, 258]],
            &[Dtype::Float32],
            [1024, n * 16, 1],
            [32, 1, 1],
        )?
        .pop()
        .context("missing DSA partial sums")?;
        array::metal_kernel(
            "nemo_dsa_reduce",
            &["parts"],
            &["result"],
            "",
            include_str!("../../../shaders/nemo_dsa_reduce.metal"),
            &[&parts],
            &[vec![n, 4096]],
            &[Dtype::Float32],
            [n * 16 * 32, 1, 1],
            [32, 1, 1],
        )?
        .pop()
        .context("missing DSA result")
    }

    pub(in crate::nemochonk) fn sparse(
        &self,
        q: &Array,
        index: &Array,
        weights: &Array,
    ) -> Result<Array> {
        let [n, 512] = *index.shape() else {
            anyhow::bail!("invalid DSA query")
        };
        ensure!(
            self.stride == STRIDE
                && self.used > TOP_K as u32
                && (1..=128).contains(&n)
                && weights.shape() == [n, 4]
                && index.dtype() == Dtype::Float32
                && weights.dtype() == Dtype::Float32
                && q.shape() == [16 * n, 256],
            "invalid DSA window"
        );
        let query = Self::index_query(index)?;
        let mut out = Vec::new();
        // Limit the largest score array to 16 MiB. For a block that crosses
        // top-k, include enough columns to pad early rows with masked entries.
        for start in (0..n).step_by(32) {
            let stop = n.min(start + 32);
            let first = self.used - (n - start) as u32;
            let chosen = self.select(
                &query.slice(0, start, stop)?,
                &weights.slice(0, start, stop)?,
                first,
            )?;
            let y = self.attend(&q.slice(0, 16 * start, 16 * stop)?, &chosen, first)?;
            if n > 32 {
                y.eval()?;
            }
            out.push(y);
        }
        if out.len() == 1 {
            Ok(out.remove(0))
        } else {
            Array::concatenate(&out.iter().collect::<Vec<_>>(), 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    #[ignore = "requires physical Apple GPU"]
    fn sparse_causal_oracle_at_128k() -> Result<()> {
        // Exactly 2048 winners across sixteen pages. The last winner must
        // displace token zero only on the last row of the query block.
        let mut cache = DsaCache::long();
        for start in (0..131072).step_by(4096) {
            let mut rows = vec![0u16; 4096 * 640];
            for (i, line) in rows.as_chunks_mut::<640>().0.iter_mut().enumerate() {
                let id = start + i;
                let rank = if id % 64 == 63 {
                    2.
                } else if id == 0 {
                    1.
                } else {
                    -1.
                };
                line[512] = f16::from_f32(rank).to_bits();
                line[513] = f16::from_f32(if rank < 0. { 3. } else { 0. }).to_bits();
                line[514] = f16::from_f32(1.).to_bits();
                line[515] = f16::from_f32(-8.).to_bits();
                line[0] = f16::from_f32((id / 8192) as f32).to_bits();
                line[255] = f16::from_f32(0.5).to_bits();
                let val = if id == 131071 {
                    256.
                } else if id == 0 {
                    -16.
                } else {
                    (id / 64 % 8) as f32
                };
                line[256..384].fill(f16::from_f32(val).to_bits());
                line[384..512].fill(f16::from_f32(-val * 0.25).to_bits());
            }
            cache.append(&Array::from_f16_bits(&rows, &[4096, 640])?)?;
            cache.pages.last().unwrap().eval()?;
        }
        let query = |n: usize| -> Result<_> {
            let mut query = vec![0.; n * 512];
            for x in query.as_chunks_mut::<512>().0 {
                x[0] = 1.;
                x[129] = 1.;
                x[258] = 1.;
                x[387] = 1.;
            }
            let mut q = vec![0.; n * 4096];
            for (i, h) in q.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                h[0] = (i % 16) as f32;
                h[255] = 2.;
            }
            Ok((
                Array::from_f32(&q, &[n as i32 * 16, 256])?,
                Array::from_f32(&query, &[n as i32, 512])?,
                Array::from_f32(&[1., -2., 1., -1.].repeat(n), &[n as i32, 4])?,
            ))
        };
        for n in [1, 33] {
            let (q, index, weights) = query(n)?;
            let chosen =
                cache.select(&DsaCache::index_query(&index)?, &weights, 131072 - n as u32)?;
            let ids = chosen.to_u32()?;
            assert_eq!(ids.len(), n * 2048);
            let actual = cache.sparse(&q, &index, &weights)?.to_f32()?;
            assert_eq!(actual.len(), n * 4096);
            for row in 0..n {
                let mut expected: Vec<u32> = (0..2048).map(|k| k * 64 + 63).collect();
                if row + 1 < n {
                    expected.pop();
                    expected.insert(0, 0);
                }
                let mut got = ids[row * 2048..][..2048].to_vec();
                got.sort_unstable();
                assert!(
                    got == expected,
                    "incorrect causal top-k at row {row}: {:?}",
                    &got[..6]
                );
                for head in 0..16 {
                    let mut sum = 0.;
                    let mut den = 0.;
                    for &id in &expected {
                        let value = match id {
                            131071 => 256.,
                            0 => -16.,
                            _ => (id / 64 % 8) as f64,
                        };
                        let weight = (((id / 8192) as f64 * head as f64 + 1.) / 16.).exp();
                        sum += value * weight;
                        den += weight;
                    }
                    for (j, &v) in actual[row * 4096 + head * 256..][..256].iter().enumerate() {
                        let y = sum / den * if j < 128 { 1. } else { -0.25 };
                        assert!(
                            v.is_finite() && (v as f64 - y).abs() < 2e-5,
                            "row {row} head {head} lane {j}: {v} vs {y}"
                        );
                    }
                }
            }
        }
        assert!(
            cache
                .append(&Array::zeros_dtype(&[1, 640], Dtype::Float16)?)
                .is_err()
        );
        Ok(())
    }
}
