//! Routed source experts used by calibration and teacher logits. The original
//! compressed banks stay on disk. A product is evaluated before its projection
//! is released, so a sequence never materializes the entire decoded checkpoint.
use crate::{
    array::{Array, Dtype},
    checkpoint::Checkpoint,
    convert_inkling::{ExpertBank, ExpertProjection},
};
use anyhow::{Context, Result, ensure};

pub(super) struct SourceExperts {
    bank: ExpertBank,
    layer: usize,
    experts: usize,
    hidden: i32,
    intermediate: i32,
    gate_cap: f32,
    up_cap: f32,
}

impl SourceExperts {
    pub(super) fn load(
        checkpoint: &Checkpoint,
        layer: usize,
        config: &super::TextConfig,
    ) -> Result<Self> {
        let experts = usize::try_from(config.n_routed_experts)?;
        ensure!(
            config.num_experts_per_tok > 0
                && config.num_experts_per_tok <= experts
                && config.mlp_gate_softcap.is_finite()
                && config.mlp_gate_softcap > 0.
                && config.mlp_up_softcap.is_finite()
                && config.mlp_up_softcap > 0.,
            "invalid source expert routing or activation"
        );
        let bank = ExpertBank::from_tensors(
            &checkpoint.tensors,
            layer,
            experts,
            usize::try_from(config.hidden_size)?,
            usize::try_from(config.intermediate_size)?,
        )?;
        Ok(Self {
            bank,
            layer,
            experts,
            hidden: config.hidden_size,
            intermediate: config.intermediate_size,
            gate_cap: config.mlp_gate_softcap,
            up_cap: config.mlp_up_softcap,
        })
    }

    fn project(
        &self,
        x: &Array,
        expert: usize,
        projection: ExpertProjection,
        output: i32,
    ) -> Result<Array> {
        let weight = self.bank.read(expert, projection)?;
        let w = Array::from_f32(&weight, &[output, x.shape()[1]])?;
        let y = x.matmul(&w.transpose(&[1, 0])?)?;
        y.eval()?;
        Ok(y)
    }

    pub(super) fn forward(&self, x: &Array, selected: &Array, scores: &Array) -> Result<Array> {
        let &[rows, top_k] = selected.shape() else {
            anyhow::bail!("expected a matrix of expert IDs")
        };
        ensure!(
            rows > 0
                && top_k > 0
                && x.shape() == [rows, self.hidden]
                && scores.shape() == [rows, top_k]
                && selected.dtype() == Dtype::UInt32,
            "source Inkling route shape or dtype mismatch"
        );
        let ids = selected.to_u32()?;
        let mut routes = vec![Vec::new(); self.experts];
        for (slot, &id) in ids.iter().enumerate() {
            routes
                .get_mut(id as usize)
                .context("out-of-range routed expert")?
                .push(slot);
        }
        let mut restore = vec![0u32; ids.len()];
        let mut grouped = Vec::new();
        let mut next = 0usize;
        for (expert, slots) in routes.into_iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            let mut tokens = Vec::with_capacity(slots.len());
            for slot in slots {
                restore[slot] = u32::try_from(next)?;
                next += 1;
                tokens.push(u32::try_from(slot / top_k as usize)?);
            }
            let indices = Array::from_u32(&tokens, &[i32::try_from(tokens.len())?])?;
            let inputs = x.take(&indices, 0)?.astype(Dtype::Float32)?;
            let gate = self.project(&inputs, expert, ExpertProjection::Gate, self.intermediate)?;
            let up = self.project(&inputs, expert, ExpertProjection::Up, self.intermediate)?;
            // Soft-capped SwiGLU. The sigmoid sees the original gate (before the cap).
            let softcap = |a: &Array, cap: f32| a.scalar_mul(1. / cap)?.tanh()?.scalar_mul(cap);
            let down_inputs = softcap(&gate, self.gate_cap)?
                .mul(&gate.sigmoid()?)?
                .mul(&softcap(&up, self.up_cap)?)?;
            crate::calibration_capture::observe_expert(self.layer, expert, &inputs, &down_inputs)?;
            grouped.push(self.project(
                &down_inputs,
                expert,
                ExpertProjection::Down,
                self.hidden,
            )?);
        }
        ensure!(
            next == ids.len() && !grouped.is_empty(),
            "incomplete source routing"
        );
        let by_expert = Array::concatenate(&grouped.iter().collect::<Vec<_>>(), 0)?;
        let order = Array::from_u32(&restore, &[i32::try_from(next)?])?;
        by_expert
            .take(&order, 0)?
            .reshape(&[rows, top_k, self.hidden])?
            .mul(&scores.reshape(&[rows, top_k, 1])?)?
            .sum(1, false)?
            .astype(Dtype::Float16)
    }
}
