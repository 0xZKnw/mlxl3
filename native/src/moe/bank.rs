//! Keep EXL3 on the mapped path. Other codecs use their own projection
//! implementations, with one batch per selected expert when stored separately.
use super::{Array, Checkpoint, Dtype, Exl3SwitchGlu, GluActivation};
use crate::{affine::AffineLinear, lfm2::Projection};
use anyhow::{Context, Result, ensure};

pub(crate) enum ExpertBank {
    Exl3(Box<Exl3SwitchGlu>),
    Other(Box<OtherBank>),
}

pub(crate) struct OtherBank {
    input: i32,
    top: i32,
    activation: GluActivation,
    weights: Weights,
}
enum Weights {
    Separate(Vec<(Projection, Option<Projection>, Projection)>),
    Stacked(Box<[AffineLinear; 3]>),
}

impl ExpertBank {
    pub(crate) fn load(
        cp: &Checkpoint,
        prefix: &str,
        [count, top, input, inner]: [i32; 4],
        activation: GluActivation,
    ) -> Result<Self> {
        ensure!(
            count > 0 && top > 0 && top <= count && input > 0 && inner > 0,
            "invalid expert geometry"
        );
        if let GluActivation::SoftcapSilu { gate_cap, up_cap } = activation {
            ensure!(
                gate_cap.is_finite() && gate_cap > 0. && up_cap.is_finite() && up_cap > 0.,
                "invalid expert softcaps"
            );
        }
        let names = if cp.model_type == "lfm2_moe" {
            ["w1", "w3", "w2"]
        } else {
            ["gate_proj", "up_proj", "down_proj"]
        };
        let [gate, up, down] = names;
        let weights = if cp.tensors.contains_key(&format!("{prefix}.{gate}.scales")) {
            let load = |name: &str, i, o| {
                AffineLinear::load(cp, &format!("{prefix}.{name}"), i, o, Some(count))
            };
            Weights::Stacked(Box::new([
                load(gate, input, inner)?,
                load(up, input, inner)?,
                load(down, inner, input)?,
            ]))
        } else {
            ensure!(
                count as usize <= cp.tensors.len() / 3,
                "incomplete expert bank"
            );
            let exl3 = (0..count).all(|e| {
                names.iter().all(|role| {
                    let p = format!("{prefix}.{e}.{role}");
                    cp.tensors
                        .get(&format!("{p}.trellis"))
                        .is_some_and(|t| t.packed.is_none())
                })
            });
            if exl3 {
                let logical = matches!(activation, GluActivation::Gelu).then_some(inner);
                return Ok(Self::Exl3(Box::new(Exl3SwitchGlu::from_checkpoint_names(
                    cp, prefix, count, top, names, activation, logical,
                )?)));
            }
            let mut experts = Vec::with_capacity(count as usize);
            for e in 0..count {
                let load = |name: &str, i, o| {
                    Projection::load(cp, &format!("{prefix}.{e}.{name}"), i, o, false)
                };
                if cp.fitq(&format!("{prefix}.{e}.gate_up")).is_some() {
                    let wide = inner.checked_mul(2).context("expert gate width overflow")?;
                    experts.push((
                        load("gate_up", input, wide)?,
                        None,
                        load("down", inner, input)?,
                    ));
                } else {
                    experts.push((
                        load(gate, input, inner)?,
                        Some(load(up, input, inner)?),
                        load(down, inner, input)?,
                    ));
                }
            }
            Weights::Separate(experts)
        };
        Ok(Self::Other(Box::new(OtherBank {
            input,
            top,
            activation,
            weights,
        })))
    }
    pub(crate) fn forward(&self, x: &Array, ids: &Array, scores: &Array) -> Result<Array> {
        match self {
            Self::Exl3(b) => b.forward(x, ids, scores),
            Self::Other(b) => b.forward(x, ids, scores),
        }
    }
}

impl OtherBank {
    fn activate(&self, g: Array, u: Array) -> Result<Array> {
        let g = g.astype(Dtype::Float32)?;
        let u = u.astype(Dtype::Float32)?;
        let h = match self.activation {
            GluActivation::Gelu => g.geglu(&u)?,
            GluActivation::Silu => g.mul(&g.sigmoid()?)?.mul(&u)?,
            GluActivation::SoftcapSilu { gate_cap, up_cap } => {
                let cap = |v: &Array, c: f32| v.scalar_mul(1. / c)?.tanh()?.scalar_mul(c);
                cap(&g, gate_cap)?
                    .mul(&g.sigmoid()?)?
                    .mul(&cap(&u, up_cap)?)?
            }
        };
        h.astype(Dtype::Float16)
    }
    pub(crate) fn forward(&self, x: &Array, ids: &Array, scores: &Array) -> Result<Array> {
        let rows = *x.shape().first().context("missing expert rows")?;
        let slots = rows.checked_mul(self.top).context("expert slot overflow")?;
        let float =
            |a: &Array| matches!(a.dtype(), Dtype::Float16 | Dtype::Float32 | Dtype::BFloat16);
        ensure!(
            rows > 0
                && x.shape() == [rows, self.input]
                && ids.shape() == [rows, self.top]
                && scores.shape() == ids.shape()
                && matches!(ids.dtype(), Dtype::UInt32 | Dtype::Int32)
                && float(x)
                && float(scores),
            "invalid routed inputs"
        );
        let ids = ids.view(Dtype::UInt32)?;
        let x = x.astype(Dtype::Float16)?;
        let out = match &self.weights {
            Weights::Stacked(bank) => {
                let [gate, up, down] = bank.as_ref();
                let x = x.reshape(&[rows, 1, 1, self.input])?;
                let h = self.activate(gate.gather(&x, &ids)?, up.gather(&x, &ids)?)?;
                down.gather(&h, &ids)?
            }
            Weights::Separate(bank) => {
                // Read only route IDs. The permutation restores the original
                // token and top-k order, including repeated expert IDs.
                let mut groups = vec![Vec::new(); bank.len()];
                for (slot, id) in ids.to_u32()?.into_iter().enumerate() {
                    groups
                        .get_mut(id as usize)
                        .context("expert outside bank")?
                        .push(slot);
                }
                let mut inverse = vec![0u32; slots as usize];
                let mut outputs = Vec::new();
                let mut next = 0u32;
                for ((gate, up, down), group) in bank.iter().zip(groups) {
                    if group.is_empty() {
                        continue;
                    }
                    let tokens: Vec<_> = group
                        .iter()
                        .map(|&slot| {
                            inverse[slot] = next;
                            next += 1;
                            slot as u32 / self.top as u32
                        })
                        .collect();
                    let batch = x.take(&Array::from_u32(&tokens, &[tokens.len() as i32])?, 0)?;
                    let g = gate.forward(&batch)?;
                    let hidden = if let Some(up) = up {
                        self.activate(g, up.forward(&batch)?)?
                    } else {
                        let half = g.shape()[1] / 2;
                        self.activate(g.slice(1, 0, half)?, g.slice(1, half, 2 * half)?)?
                    };
                    outputs.push(down.forward(&hidden)?);
                }
                Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?
                    .take(&Array::from_u32(&inverse, &[slots])?, 0)?
            }
        };
        out.reshape(&[rows, self.top, self.input])?
            .astype(Dtype::Float32)?
            .mul(
                &scores
                    .astype(Dtype::Float32)?
                    .reshape(&[rows, self.top, 1])?,
            )?
            .sum(1, false)?
            .astype(Dtype::Float16)
    }
}
