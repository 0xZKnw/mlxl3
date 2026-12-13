//! Native Qwen3.5 dense/MoE inference, validated against MLXL3 layerwise.
use crate::{
    array::{Array, Dtype, GraphReplay},
    checkpoint::Checkpoint,
    gated_delta,
    lfm2::{Projection, half_weight},
    linear::{Exl3Group, Exl3Linear, checkpoint_array},
    moe::Exl3SwitchGlu,
    router,
};
use anyhow::{Context, Result, ensure};
use half::f16;
use serde::Deserialize;
use std::{fs::File, path::Path};

fn dense_mlp_batch_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = DENSE_MLP_BATCH_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("MLXL3_EXPERIMENTAL_DENSE_MLP_BATCH").is_none_or(|value| value == "1")
    })
}

#[cfg(test)]
thread_local! {
    static DENSE_MLP_BATCH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn with_dense_mlp_batch<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DENSE_MLP_BATCH_OVERRIDE.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(DENSE_MLP_BATCH_OVERRIDE.with(|flag| flag.replace(Some(enabled))));
    run()
}

fn post_attention_norm(
    x: &Array,
    attention: &Array,
    weight: &Array,
    eps: f32,
) -> Result<(Array, Array)> {
    static FUSED_NORM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fused =
        *FUSED_NORM.get_or_init(|| std::env::var("MLXL3_QWEN_FUSED_NORM").as_deref() == Ok("1"));
    if fused && x.shape().last() == Some(&5120) {
        x.add_rms_norm(attention, weight, eps)
    } else {
        let hidden = x.add(attention)?;
        let normalized = hidden.rms_norm(weight, eps)?;
        Ok((hidden, normalized))
    }
}

pub(crate) enum ProjectionBundle {
    Grouped(Box<Exl3Group>),
    Separate(Vec<Projection>),
}

impl ProjectionBundle {
    pub(crate) fn load(
        checkpoint: &Checkpoint,
        input: i32,
        outputs: Vec<(String, i32)>,
    ) -> Result<Self> {
        if outputs.iter().all(|(prefix, _)| {
            checkpoint
                .tensors
                .contains_key(&format!("{prefix}.trellis"))
                && checkpoint.packed(prefix).is_none()
                && checkpoint.fitq(prefix).is_none()
                && !checkpoint.tensors.contains_key(&format!("{prefix}.q8"))
        }) {
            let linears = outputs
                .iter()
                .map(|(prefix, _)| Exl3Linear::from_checkpoint(checkpoint, prefix))
                .collect::<Result<Vec<_>>>()?;
            if Exl3Group::compatible(&linears.iter().collect::<Vec<_>>()) {
                return Ok(Self::Grouped(Box::new(Exl3Group::new(linears)?)));
            }
        }
        Ok(Self::Separate(
            outputs
                .into_iter()
                .map(|(prefix, output)| Projection::load(checkpoint, &prefix, input, output, false))
                .collect::<Result<Vec<_>>>()?,
        ))
    }

    pub(crate) fn forward(&self, x: &Array) -> Result<Vec<Array>> {
        match self {
            Self::Grouped(group) => group.forward(x),
            Self::Separate(projections) => {
                if let [a, b] = projections.as_slice()
                    && let Some(outputs) = a.fitq_pair(b, x)?
                {
                    return Ok(outputs);
                }
                projections.iter().map(|p| p.forward(x)).collect()
            }
        }
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: [`Self::forward`] of the rows `[1, inputs]` stacked as
    /// `[rows, outputs]`, each row with single-row arithmetic ([`Projection::forward_rows`]).
    pub(crate) fn forward_rows(&self, rows: &[Array]) -> Result<Vec<Array>> {
        match self {
            Self::Grouped(group) => {
                group.forward(&Array::concatenate(&rows.iter().collect::<Vec<_>>(), 0)?)
            }
            Self::Separate(projections) => projections
                .iter()
                .map(|p| {
                    let outputs = p.forward_rows(rows)?;
                    Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)
                })
                .collect(),
        }
    }
}

fn sanitized_norm(checkpoint: &Checkpoint, name: &str, expected: &[i32]) -> Result<Array> {
    let weight = checkpoint_array(checkpoint, name)?;
    ensure!(
        weight.shape() == expected
            && matches!(
                weight.dtype(),
                Dtype::Float16 | Dtype::BFloat16 | Dtype::Float32
            ),
        "{name}: invalid Qwen norm weight"
    );
    let weight = if checkpoint.model_type == "qwen3_5_mtp" {
        // The supported MLX sidecar already contains absolute-convention gains.
        weight.astype(Dtype::Float16)?
    } else {
        let one = Array::from_f16_bits(&[f16::ONE.to_bits()], &[])?.astype(weight.dtype())?;
        weight.add(&one)?.astype(Dtype::Float16)?
    };
    weight.eval()?;
    Ok(weight)
}

enum RoutedExperts {
    Exl3(Box<Exl3SwitchGlu>),
    Other(Box<crate::moe::OtherBank>),
    Fitq(Box<crate::trellis::fitq::Experts>),
    Exlr8(Box<crate::trellis::exlr8::Experts>),
}

impl RoutedExperts {
    fn load(
        c: &Checkpoint,
        prefix: &str,
        hidden: i32,
        inner: i32,
        count: i32,
        k: usize,
    ) -> Result<Self> {
        let fitq = c.fitq(&format!("{prefix}.0.gate_up")).is_some();
        let exlr8 = c
            .tensors
            .contains_key(&format!("{prefix}.trellis.gate.codes"));
        let q4 = c.model_type == "qwen4_moe" && (hidden, inner, count, k) == (2048, 512, 256, 8);
        if exlr8 {
            ensure!(q4 && !fitq, "unsupported Qwen4 expert bank");
            return Ok(Self::Exlr8(Box::new(crate::trellis::exlr8::Experts::load(
                c, prefix,
            )?)));
        }
        if fitq && q4 && crate::trellis::fitq::Experts::compatible(c, prefix) {
            return Ok(Self::Fitq(Box::new(crate::trellis::fitq::Experts::load(
                c, prefix,
            )?)));
        }
        use crate::moe::{ExpertBank, GluActivation};
        Ok(
            match ExpertBank::load(
                c,
                prefix,
                [count, i32::try_from(k)?, hidden, inner],
                GluActivation::Silu,
            )? {
                ExpertBank::Exl3(bank) => Self::Exl3(bank),
                ExpertBank::Other(bank) => Self::Other(bank),
            },
        )
    }

    fn forward(&self, x: &Array, ids: &Array, scores: &Array) -> Result<Array> {
        match self {
            Self::Exl3(bank) => bank.forward(x, ids, scores),
            Self::Fitq(bank) => bank.forward(x, ids, scores),
            Self::Other(bank) => bank.forward(x, ids, scores),
            Self::Exlr8(bank) => bank.forward(x, ids, scores),
        }
    }

    fn forward_plus(
        &self,
        x: &Array,
        ids: &Array,
        scores: &Array,
        shared: &Array,
    ) -> Result<Array> {
        match self {
            Self::Exl3(bank) => bank.forward_plus(x, ids, scores, shared),
            _ => self.forward(x, ids, scores)?.add(shared),
        }
    }

    fn q36_final_row_bank(&self) -> bool {
        matches!(self, Self::Exl3(bank) if bank.q36_final_row_bank())
    }

    fn forward_segmented_last(&self, x: &Array, ids: &Array, scores: &Array) -> Result<Array> {
        let Self::Exl3(bank) = self else {
            anyhow::bail!("segmented last row requires an EXL3 bank")
        };
        bank.forward_segmented_last(x, ids, scores)
    }
}

pub struct Moe {
    gate: Projection,
    experts: RoutedExperts,
    shared_inputs: ProjectionBundle,
    shared_down: Projection,
    shared_multiplier: Projection,
    hidden: i32,
    top_k: usize,
}

impl Moe {
    pub(crate) fn mia_prefill_bank(&self) -> bool {
        matches!(&self.experts, RoutedExperts::Exl3(bank) if bank.mia_prefill_bank())
    }

    pub fn load(
        checkpoint: &Checkpoint,
        prefix: &str,
        hidden: i32,
        expert_hidden: i32,
        num_experts: i32,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            top_k > 0 && top_k <= num_experts as usize,
            "invalid MoE top-k"
        );
        Ok(Self {
            gate: Projection::load(
                checkpoint,
                &format!("{prefix}.gate"),
                hidden,
                num_experts,
                false,
            )?,
            experts: RoutedExperts::load(
                checkpoint,
                &format!("{prefix}.experts"),
                hidden,
                expert_hidden,
                num_experts,
                top_k,
            )?,
            shared_inputs: ProjectionBundle::load(
                checkpoint,
                hidden,
                vec![
                    (format!("{prefix}.shared_expert.gate_proj"), expert_hidden),
                    (format!("{prefix}.shared_expert.up_proj"), expert_hidden),
                ],
            )?,
            shared_down: Projection::load(
                checkpoint,
                &format!("{prefix}.shared_expert.down_proj"),
                expert_hidden,
                hidden,
                false,
            )?,
            shared_multiplier: Projection::load(
                checkpoint,
                &format!("{prefix}.shared_expert_gate"),
                hidden,
                1,
                false,
            )?,
            hidden,
            top_k,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.shape().len() == 2 && x.shape()[0] > 0 && x.shape()[1] == self.hidden,
            "invalid Qwen MoE input"
        );
        self.routed(x)?.add(&self.shared(x)?)
    }

    /// [`Self::forward`] for rows made of whole `width` slices.
    ///
    /// The router projection runs per slice: its matmul rounds differently
    /// from 1024 rows on (measured on layer 0 of the 35B), while softmax,
    /// top-k, the segmented experts and the shared expert are row-invariant.
    pub(crate) fn forward_slices(&self, x: &Array, width: i32) -> Result<Array> {
        let rows = *x.shape().first().unwrap_or(&0);
        ensure!(
            x.shape() == [rows, self.hidden] && width > 0 && rows > 0,
            "invalid grouped Qwen MoE input"
        );
        // A trailing partial slice keeps its own router width, as in its own call.
        let logits = (0..rows)
            .step_by(usize::try_from(width)?)
            .map(|start| {
                self.gate
                    .forward(&x.slice(0, start, (start + width).min(rows))?)
            })
            .collect::<Result<Vec<_>>>()?;
        let logits = Array::concatenate(&logits.iter().collect::<Vec<_>>(), 0)?;
        #[cfg(test)]
        crate::moe::diag_stage("router projection", &[&logits])?;
        let (selected, scores) = router::topk(&logits.softmax_precise()?, self.top_k, true)?;
        #[cfg(test)]
        crate::moe::diag_stage("softmax + top-k", &[&selected, &scores])?;
        // The 2048 -> 1 shared-expert gate is the same kind of row-count
        // sensitive matmul (one tail row flipped when batched), so it too
        // keeps the slice widths; the EXL3 shared projections do not need to.
        let multiplier = (0..rows)
            .step_by(usize::try_from(width)?)
            .map(|start| {
                self.shared_multiplier
                    .forward(&x.slice(0, start, (start + width).min(rows))?)
            })
            .collect::<Result<Vec<_>>>()?;
        let multiplier = Array::concatenate(&multiplier.iter().collect::<Vec<_>>(), 0)?;
        #[cfg(test)]
        crate::moe::diag_stage("shared gate projection", &[&multiplier])?;
        let shared_inputs = self.shared_inputs.forward(x)?;
        #[cfg(test)]
        crate::moe::diag_stage("shared gate/up", &[&shared_inputs[0], &shared_inputs[1]])?;
        let shared = self
            .shared_down
            .forward(&shared_inputs[0].swiglu(&shared_inputs[1])?)?
            .mul(&multiplier.sigmoid()?)?;
        #[cfg(test)]
        crate::moe::diag_stage("shared GLU + down", &[&shared])?;
        let out = self.experts.forward_plus(x, &selected, &scores, &shared)?;
        #[cfg(test)]
        crate::moe::diag_stage("sum", &[&out])?;
        Ok(out)
    }

    /// ENGINE-2026-12-04-QWEN4-MTP: [`Self::forward`] of 1 to 8 verification rows `[1, hidden]`,
    /// one output per row. The router and the shared-expert gate keep single-row arithmetic
    /// (softmax and top-k run per row); the expert and shared-expert weights are read once
    /// for all rows.
    pub(crate) fn forward_verification_rows(&self, rows: &[Array]) -> Result<Vec<Array>> {
        ensure!(
            !rows.is_empty()
                && rows.len() <= 8
                && rows.iter().all(|row| row.shape() == [1, self.hidden]),
            "invalid Qwen MoE verification rows"
        );
        if rows.len() == 1 {
            return Ok(vec![self.forward(&rows[0])?]);
        }
        let count = i32::try_from(rows.len())?;
        let join = |parts: &[Array]| Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0);
        let split = |batch: &Array| -> Result<Vec<Array>> {
            (0..count).map(|row| batch.slice(0, row, row + 1)).collect()
        };
        let mut selected = Vec::with_capacity(rows.len());
        let mut scores = Vec::with_capacity(rows.len());
        for logits in self.gate.forward_rows(rows)? {
            let (ids, weights) = router::topk(&logits.softmax_precise()?, self.top_k, true)?;
            selected.push(ids);
            scores.push(weights);
        }
        let batch = join(rows)?;
        let routed = self
            .experts
            .forward(&batch, &join(&selected)?, &join(&scores)?)?;
        let shared_inputs = self.shared_inputs.forward_rows(rows)?;
        let inner = shared_inputs[0].swiglu(&shared_inputs[1])?;
        let shared = join(&self.shared_down.forward_rows(&split(&inner)?)?)?;
        let multiplier = join(&self.shared_multiplier.forward_rows(rows)?)?;
        split(&routed.add(&shared.mul(&multiplier.sigmoid()?)?)?)
    }

    fn routed(&self, x: &Array) -> Result<Array> {
        let (selected, scores) = self.routes(x)?;
        self.experts.forward(x, &selected, &scores)
    }

    fn routes(&self, x: &Array) -> Result<(Array, Array)> {
        let probabilities = self.gate.forward(x)?.softmax_precise()?;
        router::topk(&probabilities, self.top_k, true)
    }

    fn shared(&self, x: &Array) -> Result<Array> {
        let shared_inputs = self.shared_inputs.forward(x)?;
        let shared = self
            .shared_down
            .forward(&shared_inputs[0].swiglu(&shared_inputs[1])?)?;
        shared.mul(&self.shared_multiplier.forward(x)?.sigmoid()?)
    }

    /// MEASURE-2026-12-05-QWEN4-MOE-PARTS (test only): the graph of one part of
    /// [`Self::forward`] on `x`, built from the same calls. `experts` takes fixed routes.
    #[cfg(test)]
    pub(crate) fn profile_part(
        &self,
        part: &str,
        x: &Array,
        routes: Option<&(Array, Array)>,
    ) -> Result<Vec<Array>> {
        Ok(match part {
            "full" => vec![self.forward(x)?],
            "router_proj" => vec![self.gate.forward(x)?],
            "router" => {
                let (selected, scores) = self.routes(x)?;
                vec![selected, scores]
            }
            "experts" => {
                let (selected, scores) = routes.ok_or_else(|| anyhow::anyhow!("routes"))?;
                vec![self.experts.forward(x, selected, scores)?]
            }
            "routed" => vec![self.routed(x)?],
            "shared" => vec![self.shared(x)?],
            "shared_proj" => {
                let inputs = self.shared_inputs.forward(x)?;
                vec![self.shared_down.forward(&inputs[0].swiglu(&inputs[1])?)?]
            }
            "shared_gate" => vec![self.shared_multiplier.forward(x)?.sigmoid()?],
            other => anyhow::bail!("unknown MoE part {other}"),
        })
    }

    #[cfg(test)]
    pub(crate) fn profile_routes(&self, x: &Array) -> Result<(Array, Array)> {
        self.routes(x)
    }

    #[cfg(test)]
    pub(crate) fn swap_mia_input_for_profile(&mut self, saved: &mut Option<Array>) {
        let RoutedExperts::Exl3(bank) = &mut self.experts else {
            panic!("EXL3 profiling requires EXL3")
        };
        bank.swap_mia_input_for_profile(saved);
    }

    #[cfg(test)]
    pub(crate) fn profile_experts(&self) -> &Exl3SwitchGlu {
        let RoutedExperts::Exl3(bank) = &self.experts else {
            panic!("EXL3 profiling requires EXL3")
        };
        bank
    }
}

struct DenseMlp {
    inputs: ProjectionBundle,
    down: Projection,
}

enum Mlp {
    Dense(Box<DenseMlp>),
    Moe(Box<Moe>),
}

impl Mlp {
    fn load(
        checkpoint: &Checkpoint,
        prefix: &str,
        hidden: i32,
        intermediate: i32,
        experts: i32,
        top_k: usize,
    ) -> Result<Self> {
        if experts > 0 {
            return Ok(Self::Moe(Box::new(Moe::load(
                checkpoint,
                prefix,
                hidden,
                intermediate,
                experts,
                top_k,
            )?)));
        }
        ensure!(top_k == 0, "dense Qwen MLP cannot route experts");
        Ok(Self::Dense(Box::new(DenseMlp {
            inputs: ProjectionBundle::load(
                checkpoint,
                hidden,
                vec![
                    (format!("{prefix}.gate_proj"), intermediate),
                    (format!("{prefix}.up_proj"), intermediate),
                ],
            )?,
            down: Projection::load(
                checkpoint,
                &format!("{prefix}.down_proj"),
                intermediate,
                hidden,
                false,
            )?,
        })))
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense(mlp) => {
                let inputs = mlp.inputs.forward(x)?;
                mlp.down.forward(&inputs[0].swiglu(&inputs[1])?)
            }
            Self::Moe(mlp) => mlp.forward(x),
        }
    }

    fn forward_verification(&self, values: &[Array], hidden: i32) -> Result<Vec<Array>> {
        ensure!(
            !values.is_empty()
                && values.len() <= 8
                && values.iter().all(|value| value.shape() == [1, 1, hidden]),
            "invalid Qwen verification MLP input"
        );
        let Self::Moe(mlp) = self else {
            if let Self::Dense(mlp) = self
                && (crate::contracts::dense_mlp_batch(
                    values.len(),
                    hidden,
                    matches!(mlp.inputs, ProjectionBundle::Grouped(_)),
                    mlp.down.is_exl3(),
                    dense_mlp_batch_enabled() && crate::array::is_m5_gpu()?,
                    dense_mlp_batch_enabled(),
                ) || crate::contracts::dense_mlp_shared_batch(
                    values.len(),
                    hidden,
                    matches!(&mlp.inputs, ProjectionBundle::Grouped(group) if group.shared_rows_ready())
                        && mlp.down.shared_rows_ready(),
                    dense_mlp_batch_enabled() && crate::linear::dense_shared_enabled(),
                ))
            {
                let rows = i32::try_from(values.len())?;
                let batch = Array::concatenate(&values.iter().collect::<Vec<_>>(), 1)?
                    .reshape(&[rows, hidden])?;
                let output = self.forward(&batch)?;
                return (0..rows)
                    .map(|row| output.slice(0, row, row + 1)?.reshape(&[1, 1, hidden]))
                    .collect();
            }
            return values
                .iter()
                .map(|value| {
                    self.forward(&value.reshape(&[1, hidden])?)?
                        .reshape(&[1, 1, hidden])
                })
                .collect();
        };
        let rows = i32::try_from(values.len())?;
        let batch =
            Array::concatenate(&values.iter().collect::<Vec<_>>(), 1)?.reshape(&[rows, hidden])?;
        let gates = if rows == 1 {
            mlp.gate.forward(&batch)?
        } else {
            mlp.gate.forward_dense_rows_exact(&batch)?
        };
        let probabilities = gates.softmax_precise()?;
        let (selected, scores) = router::topk(&probabilities, mlp.top_k, true)?;
        let routed = mlp.experts.forward(&batch, &selected, &scores)?;
        let shared = mlp.shared(&batch)?;
        let output = routed.add(&shared)?;
        (0..rows)
            .map(|row| output.slice(0, row, row + 1)?.reshape(&[1, 1, hidden]))
            .collect()
    }
}

/// Q27D-37: what every layer of one tree verification shares.
pub(crate) struct TreePlan {
    rows: i32,
    base: i32,
    /// `(depth, first row, end row)` for each depth, rows being in depth order.
    depth_spans: Vec<(i32, i32, i32)>,
    /// Row indices of each root-to-leaf path.
    path_indices: Vec<Array>,
    /// Position of each row in the concatenation of the path outputs.
    gather: Array,
    /// Q27D-44: longest path; paths padded to it (last row repeated) form one GDN batch.
    padded: i32,
    /// Row of each padded path position, flattened `[paths * padded]`.
    padded_indices: Array,
    /// Position of each row in the flattened padded batch output.
    gather_padded: Array,
    /// Q27D-44: run the GDN of every path in one batched call.
    batched_gdn: bool,
    /// Additive attention mask `[1, 1, rows, base + rows]`: the cache and the row's ancestors.
    mask: Array,
}

/// Q27D-44: one batched GDN call for all tree paths (`MLXL3_DFLASH_TREE_BATCHED_GDN=1`).
fn tree_batched_gdn_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TREE_BATCHED_GDN_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLXL3_DFLASH_TREE_BATCHED_GDN").as_deref() == Ok("1"))
}

#[cfg(test)]
thread_local! {
    static TREE_BATCHED_GDN_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Test-only override of `tree_batched_gdn_enabled`, read when a tree plan is built.
#[cfg(test)]
pub(crate) fn with_tree_batched_gdn<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TREE_BATCHED_GDN_OVERRIDE.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(TREE_BATCHED_GDN_OVERRIDE.with(|flag| flag.replace(Some(enabled))));
    run()
}

impl TreePlan {
    fn new(tree: &crate::speculative::DraftTree, base: i32) -> Result<Self> {
        let rows = tree.rows();
        ensure!(
            tree.is_valid() && (2..=16).contains(&rows),
            "invalid verification tree"
        );
        let mut depth_spans: Vec<(i32, i32, i32)> = Vec::new();
        for (row, &depth) in tree.depths.iter().enumerate() {
            let (depth, row) = (i32::try_from(depth)?, i32::try_from(row)?);
            match depth_spans.last_mut() {
                Some(span) if span.0 == depth => span.2 = row + 1,
                _ => depth_spans.push((depth, row, row + 1)),
            }
        }
        let paths = tree.paths();
        let padded = paths.iter().map(Vec::len).max().unwrap_or(1);
        let mut padded_indices = Vec::with_capacity(paths.len() * padded);
        let mut gather_padded = vec![-1i32; rows];
        for (index, path) in paths.iter().enumerate() {
            for position in 0..padded {
                let row = path[position.min(path.len() - 1)];
                padded_indices.push(i32::try_from(row)?);
                if position < path.len() && gather_padded[row] < 0 {
                    gather_padded[row] = i32::try_from(index * padded + position)?;
                }
            }
        }
        let mut gather = vec![-1i32; rows];
        let mut cursor = 0i32;
        let mut path_indices = Vec::with_capacity(paths.len());
        for path in &paths {
            ensure!(
                path.len() <= 8,
                "tree path longer than the GDN verification kernels"
            );
            for &row in path {
                if gather[row] < 0 {
                    gather[row] = cursor;
                }
                cursor += 1;
            }
            let indices = path
                .iter()
                .map(|&row| i32::try_from(row))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            path_indices.push(Array::from_i32(&indices, &[i32::try_from(path.len())?])?);
        }
        ensure!(
            gather.iter().all(|&index| index >= 0),
            "tree rows not covered by paths"
        );
        let width = usize::try_from(base)? + rows;
        let mut mask = vec![f32::NEG_INFINITY; rows * width];
        for row in 0..rows {
            let line = &mut mask[row * width..(row + 1) * width];
            line[..usize::try_from(base)?].fill(0.0);
            for column in 0..rows {
                if tree.is_ancestor(column, row) {
                    line[usize::try_from(base)? + column] = 0.0;
                }
            }
        }
        let rows = i32::try_from(rows)?;
        let flat = i32::try_from(padded_indices.len())?;
        Ok(Self {
            rows,
            base,
            depth_spans,
            path_indices,
            gather: Array::from_i32(&gather, &[rows])?,
            padded: i32::try_from(padded)?,
            padded_indices: Array::from_i32(&padded_indices, &[flat])?,
            gather_padded: Array::from_i32(&gather_padded, &[rows])?,
            batched_gdn: tree_batched_gdn_enabled(),
            mask: Array::from_f32(&mask, &[1, 1, rows, i32::try_from(width)?])?
                .astype(Dtype::Float16)?,
        })
    }
}

pub struct GatedDelta {
    inputs: ProjectionBundle,
    b: Projection,
    a: Projection,
    output: Projection,
    conv_weight: Array,
    norm: Array,
    a_log: Array,
    dt_bias: Array,
    conv_state: Option<Array>,
    recurrent_state: Option<Array>,
    verification_conv_input: Option<Array>,
    verification_recurrent_tape: Option<gated_delta::RecurrentTape>,
    /// Q27D-37: per root-to-leaf path of a pending tree verification, the convolution input
    /// (committed history followed by the path rows) and the recurrent tape.
    verification_tree: Option<Vec<(Array, gated_delta::RecurrentTape)>>,
    hidden: i32,
    key_heads: i32,
    value_heads: i32,
    key_dim: i32,
    value_dim: i32,
    conv_length: i32,
    eps: f32,
    /// Qwen4 (`output_gate_type: sigmoid`): the normalized output is gated by `sigmoid(z)`
    /// instead of `silu(z)`.
    sigmoid_output_gate: bool,
    /// SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE: rows of a whole prompt chunk whose
    /// convolution, SiLU, Q/K norms and output gate run fused (Qwen4); `None` keeps the MLX
    /// chains.
    prompt_glue: Option<i32>,
    mia_group_prefill: bool,
    mia_tail_prefill: bool,
    #[cfg(test)]
    mia_prefill_qualified: bool,
}

#[cfg(test)]
thread_local! {
    pub(crate) static MIA_GDN_HITS: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

pub struct LinearLayer {
    input_norm: Array,
    post_norm: Array,
    attention: GatedDelta,
    mlp: Mlp,
    hidden: i32,
    eps: f32,
    replay: Option<GraphReplay>,
    replay_enabled: bool,
}

pub struct Attention {
    qkv: ProjectionBundle,
    output: Projection,
    q_norm: Array,
    k_norm: Array,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    rope_dims: i32,
    theta: f32,
    eps: f32,
    keys: Option<Array>,
    values: Option<Array>,
    verification_base: Option<i32>,
    /// Q27D-11: capacity K/V buffers; `keys`/`values` are then their `[0, len)` views.
    kv_buffer: Option<(Array, Array)>,
    kv_inplace: bool,
}

/// Q27D-11 rollback switch: absent or `1` keeps the dense K/V in place, anything else concatenates.
fn kv_inplace_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = KV_INPLACE_OVERRIDE.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::contracts::qwen_kv_inplace_enabled(
            std::env::var_os("MLXL3_QWEN_KV_INPLACE")
                .as_deref()
                .map(|value| value.to_str().unwrap_or("")),
        )
    })
}

#[cfg(test)]
thread_local! {
    static KV_INPLACE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Test-only override, read at each append (the per-layer eligibility stays fixed at load).
#[cfg(test)]
pub(crate) fn with_kv_inplace<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            KV_INPLACE_OVERRIDE.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(KV_INPLACE_OVERRIDE.with(|flag| flag.replace(Some(enabled))));
    run()
}

impl Attention {
    /// Appends `[1, kv_heads, t, head_dim]` keys/values after the cached prefix.
    fn kv_append(&mut self, k: Array, v: Array) -> Result<()> {
        let len = self.keys.as_ref().map_or(0, |keys| keys.shape()[2]);
        let time = k.shape()[2];
        if !(self.kv_inplace && kv_inplace_enabled()) {
            self.kv_buffer = None;
            let keys = match &self.keys {
                Some(previous) => Array::concatenate(&[previous, &k], 2)?,
                None => k,
            };
            let values = match &self.values {
                Some(previous) => Array::concatenate(&[previous, &v], 2)?,
                None => v,
            };
            self.keys = Some(keys);
            self.values = Some(values);
            return Ok(());
        }
        let end = crate::contracts::qwen_kv_end(len, time).context("attention cache overflow")?;
        if self
            .kv_buffer
            .as_ref()
            .is_none_or(|(buffer, _)| buffer.shape()[2] < end)
        {
            let capacity =
                crate::contracts::qwen_kv_capacity(end).context("attention cache overflow")?;
            let shape = [1, self.kv_heads, capacity, self.head_dim];
            let (mut keys, mut values) = (
                Array::zeros_dtype(&shape, k.dtype())?,
                Array::zeros_dtype(&shape, v.dtype())?,
            );
            // One growth copy of the cached prefix; the previous buffer is released.
            if let (Some(prefix_keys), Some(prefix_values)) = (self.keys.take(), self.values.take())
            {
                keys = keys.slice_update(&prefix_keys, &[0, 0, 0, 0])?;
                values = values.slice_update(&prefix_values, &[0, 0, 0, 0])?;
            }
            self.kv_buffer = Some((keys, values));
        }
        // Drop the prefix views first so MLX can update the buffers in place.
        self.keys = None;
        self.values = None;
        let (buffer_keys, buffer_values) =
            self.kv_buffer.take().context("missing attention buffer")?;
        let keys = buffer_keys.slice_update(&k, &[0, 0, len, 0])?;
        drop(buffer_keys);
        let values = buffer_values.slice_update(&v, &[0, 0, len, 0])?;
        drop(buffer_values);
        self.keys = Some(keys.slice(2, 0, end)?);
        self.values = Some(values.slice(2, 0, end)?);
        self.kv_buffer = Some((keys, values));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        checkpoint: &Checkpoint,
        prefix: &str,
        hidden: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        rope_dims: i32,
        theta: f32,
        eps: f32,
    ) -> Result<Self> {
        let [query_width, kv_width, output_width] =
            crate::qwen35_config::attention_widths(heads, kv_heads, head_dim)
                .context("invalid or overflowing Qwen attention projection widths")?;
        ensure!(
            hidden > 0
                && rope_dims > 0
                && rope_dims <= head_dim
                && rope_dims % 2 == 0
                && theta.is_finite()
                && theta > 0.
                && eps.is_finite()
                && eps > 0.,
            "invalid Qwen attention dimensions"
        );
        Ok(Self {
            qkv: ProjectionBundle::load(
                checkpoint,
                hidden,
                vec![
                    (format!("{prefix}.q_proj"), query_width),
                    (format!("{prefix}.k_proj"), kv_width),
                    (format!("{prefix}.v_proj"), kv_width),
                ],
            )?,
            output: Projection::load(
                checkpoint,
                &format!("{prefix}.o_proj"),
                output_width,
                hidden,
                false,
            )?,
            q_norm: sanitized_norm(checkpoint, &format!("{prefix}.q_norm.weight"), &[head_dim])?,
            k_norm: sanitized_norm(checkpoint, &format!("{prefix}.k_norm.weight"), &[head_dim])?,
            heads,
            kv_heads,
            head_dim,
            rope_dims,
            theta,
            eps,
            keys: None,
            values: None,
            verification_base: None,
            kv_buffer: None,
            kv_inplace: false,
        })
    }

    pub fn set_state(&mut self, keys: Option<Array>, values: Option<Array>) -> Result<()> {
        ensure!(
            keys.as_ref().is_none_or(|x| {
                x.shape().len() == 4
                    && x.shape()[0] == 1
                    && x.shape()[1] == self.kv_heads
                    && x.shape()[3] == self.head_dim
                    && x.dtype() == Dtype::Float16
            }) && values.as_ref().is_none_or(|x| {
                x.shape().len() == 4
                    && x.shape()[0] == 1
                    && x.shape()[1] == self.kv_heads
                    && x.shape()[3] == self.head_dim
                    && x.dtype() == Dtype::Float16
            }) && keys.as_ref().map(Array::shape) == values.as_ref().map(Array::shape),
            "invalid Qwen attention cache"
        );
        self.keys = keys;
        self.values = values;
        self.verification_base = None;
        self.kv_buffer = None;
        Ok(())
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        self.verification_base = None;
        let time = *x
            .shape()
            .get(1)
            .context("Qwen attention input must have time")?;
        ensure!(
            x.shape().len() == 3 && x.shape()[0] == 1 && time > 0,
            "invalid Qwen attention input"
        );
        let qkv = self.qkv.forward(x)?;
        let q_gate = qkv[0].reshape(&[1, time, self.heads, self.head_dim * 2])?;
        let q = q_gate
            .slice(3, 0, self.head_dim)?
            .rms_norm(&self.q_norm, self.eps)?
            .transpose(&[0, 2, 1, 3])?;
        let gate = q_gate
            .slice(3, self.head_dim, self.head_dim * 2)?
            .reshape(&[1, time, self.heads * self.head_dim])?;
        let k = qkv[1]
            .reshape(&[1, time, self.kv_heads, self.head_dim])?
            .rms_norm(&self.k_norm, self.eps)?
            .transpose(&[0, 2, 1, 3])?;
        let v = qkv[2]
            .reshape(&[1, time, self.kv_heads, self.head_dim])?
            .transpose(&[0, 2, 1, 3])?;
        let offset = self.keys.as_ref().map_or(0, |keys| keys.shape()[2]);
        let q = q.rope(self.rope_dims, self.theta, offset)?;
        let k = k.rope(self.rope_dims, self.theta, offset)?;
        self.kv_append(k, v)?;
        let attended = Array::sdpa(
            &q,
            self.keys.as_ref().context("missing attention keys")?,
            self.values.as_ref().context("missing attention values")?,
            (self.head_dim as f32).powf(-0.5),
            time > 1,
        )?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[1, time, self.heads * self.head_dim])?
        .mul(&gate.sigmoid()?)?;
        self.output.forward(&attended)
    }

    /// Populate the same K/V cache when the attention output is unused.
    pub(crate) fn append_kv(&mut self, x: &Array) -> Result<()> {
        let time = *x
            .shape()
            .get(1)
            .context("Qwen cache input must have time")?;
        ensure!(
            x.shape().len() == 3 && x.shape()[0] == 1 && time > 0,
            "invalid Qwen cache input"
        );
        let offset = self.keys.as_ref().map_or(0, |keys| keys.shape()[2]);
        crate::contracts::mtp_cache_end(offset, time).context("MTP cache position overflow")?;
        let (k, v) = match &self.qkv {
            ProjectionBundle::Separate(projections) => {
                (projections[1].forward(x)?, projections[2].forward(x)?)
            }
            ProjectionBundle::Grouped(group) => {
                let qkv = group.forward(x)?;
                (qkv[1].try_clone()?, qkv[2].try_clone()?)
            }
        };
        let k = k
            .reshape(&[1, time, self.kv_heads, self.head_dim])?
            .rms_norm(&self.k_norm, self.eps)?
            .transpose(&[0, 2, 1, 3])?
            .rope(self.rope_dims, self.theta, offset)?;
        let v = v
            .reshape(&[1, time, self.kv_heads, self.head_dim])?
            .transpose(&[0, 2, 1, 3])?;
        self.kv_append(k, v)?;
        self.verification_base = None;
        Ok(())
    }

    fn forward_verification(&mut self, x: &Array) -> Result<Array> {
        self.forward_verification_impl(x, false)
    }

    fn forward_verification_dflash(&mut self, x: &Array) -> Result<Array> {
        self.forward_verification_impl(x, true)
    }

    fn forward_verification_impl(&mut self, x: &Array, retain_history: bool) -> Result<Array> {
        let time = *x
            .shape()
            .get(1)
            .context("Qwen attention input must have time")?;
        ensure!(
            x.shape().len() == 3 && x.shape()[0] == 1 && (1..=8).contains(&time),
            "invalid Qwen verification attention input"
        );
        self.verification_base =
            retain_history.then(|| self.keys.as_ref().map_or(0, |keys| keys.shape()[2]));
        // Q27D-18 (not bit-exact, TensorOps mode only): one causal attention call for the block
        // reads the cached K/V once instead of once per verified row.
        if self.kv_inplace
            && kv_inplace_enabled()
            && crate::linear::dense_tensor_rows_threshold()?.is_some_and(|first| time >= first)
        {
            let base = self.verification_base;
            let output = self.forward(x)?;
            self.verification_base = base;
            return Ok(output);
        }
        let qkv = self.qkv.forward(x)?;
        if self.kv_inplace && kv_inplace_enabled() {
            return self.forward_verification_inplace(&qkv, time);
        }
        let mut attended = Vec::with_capacity(time as usize);
        for row in 0..time {
            let q_gate =
                qkv[0]
                    .slice(1, row, row + 1)?
                    .reshape(&[1, 1, self.heads, self.head_dim * 2])?;
            let q = q_gate
                .slice(3, 0, self.head_dim)?
                .rms_norm(&self.q_norm, self.eps)?
                .transpose(&[0, 2, 1, 3])?;
            let gate = q_gate
                .slice(3, self.head_dim, self.head_dim * 2)?
                .reshape(&[1, 1, self.heads * self.head_dim])?;
            let k = qkv[1]
                .slice(1, row, row + 1)?
                .reshape(&[1, 1, self.kv_heads, self.head_dim])?
                .rms_norm(&self.k_norm, self.eps)?
                .transpose(&[0, 2, 1, 3])?;
            let v = qkv[2]
                .slice(1, row, row + 1)?
                .reshape(&[1, 1, self.kv_heads, self.head_dim])?
                .transpose(&[0, 2, 1, 3])?;
            let offset = self.keys.as_ref().map_or(0, |keys| keys.shape()[2]);
            let q = q.rope(self.rope_dims, self.theta, offset)?;
            let k = k.rope(self.rope_dims, self.theta, offset)?;
            let keys = match &self.keys {
                Some(previous) => Array::concatenate(&[previous, &k], 2)?,
                None => k,
            };
            let values = match &self.values {
                Some(previous) => Array::concatenate(&[previous, &v], 2)?,
                None => v,
            };
            attended.push(
                Array::sdpa(&q, &keys, &values, (self.head_dim as f32).powf(-0.5), false)?
                    .transpose(&[0, 2, 1, 3])?
                    .reshape(&[1, 1, self.heads * self.head_dim])?
                    .mul(&gate.sigmoid()?)?,
            );
            self.keys = Some(keys);
            self.values = Some(values);
        }
        self.output.forward(&Array::concatenate(
            &attended.iter().collect::<Vec<_>>(),
            1,
        )?)
    }

    /// Q27D-11 / D15: every row keeps single-row Q/K arithmetic, the block's K/V are
    /// written once, and row `r` attends to the causal prefix view `[0, base + r + 1)`.
    fn forward_verification_inplace(&mut self, qkv: &[Array], time: i32) -> Result<Array> {
        let base = self.keys.as_ref().map_or(0, |keys| keys.shape()[2]);
        let mut queries = Vec::with_capacity(time as usize);
        let mut gates = Vec::with_capacity(time as usize);
        let mut keys = Vec::with_capacity(time as usize);
        let mut values = Vec::with_capacity(time as usize);
        for row in 0..time {
            let q_gate =
                qkv[0]
                    .slice(1, row, row + 1)?
                    .reshape(&[1, 1, self.heads, self.head_dim * 2])?;
            let q = q_gate
                .slice(3, 0, self.head_dim)?
                .rms_norm(&self.q_norm, self.eps)?
                .transpose(&[0, 2, 1, 3])?;
            gates.push(
                q_gate
                    .slice(3, self.head_dim, self.head_dim * 2)?
                    .reshape(&[1, 1, self.heads * self.head_dim])?,
            );
            let k = qkv[1]
                .slice(1, row, row + 1)?
                .reshape(&[1, 1, self.kv_heads, self.head_dim])?
                .rms_norm(&self.k_norm, self.eps)?
                .transpose(&[0, 2, 1, 3])?;
            values.push(
                qkv[2]
                    .slice(1, row, row + 1)?
                    .reshape(&[1, 1, self.kv_heads, self.head_dim])?
                    .transpose(&[0, 2, 1, 3])?,
            );
            queries.push(q.rope(self.rope_dims, self.theta, base + row)?);
            keys.push(k.rope(self.rope_dims, self.theta, base + row)?);
        }
        let block_keys = Array::concatenate(&keys.iter().collect::<Vec<_>>(), 2)?;
        let block_values = Array::concatenate(&values.iter().collect::<Vec<_>>(), 2)?;
        drop((keys, values));
        self.kv_append(block_keys, block_values)?;
        let (cached_keys, cached_values) = self.states()?;
        let mut attended = Vec::with_capacity(time as usize);
        for (row, (q, gate)) in queries.iter().zip(&gates).enumerate() {
            let end = base + row as i32 + 1;
            attended.push(
                Array::sdpa(
                    q,
                    &cached_keys.slice(2, 0, end)?,
                    &cached_values.slice(2, 0, end)?,
                    (self.head_dim as f32).powf(-0.5),
                    false,
                )?
                .transpose(&[0, 2, 1, 3])?
                .reshape(&[1, 1, self.heads * self.head_dim])?
                .mul(&gate.sigmoid()?)?,
            );
        }
        self.output.forward(&Array::concatenate(
            &attended.iter().collect::<Vec<_>>(),
            1,
        )?)
    }

    /// Q27D-37: attention of a verification tree. Each row keeps the projections of the block
    /// path, takes RoPE at the position of its depth, and attends to the whole cache plus its
    /// ancestors in the tree (additive mask). The K/V of every row are written in place after
    /// the cache; the commit compacts the accepted path.
    fn forward_verification_tree(&mut self, x: &Array, plan: &TreePlan) -> Result<Array> {
        let rows = plan.rows;
        ensure!(
            x.shape() == [1, rows, x.shape()[2]] && self.kv_inplace && kv_inplace_enabled(),
            "tree verification requires the in-place dense attention"
        );
        let base = self.keys.as_ref().map_or(0, |keys| keys.shape()[2]);
        ensure!(
            base == plan.base,
            "attention cache does not match the tree plan"
        );
        let qkv = self.qkv.forward(x)?;
        let q_gate = qkv[0].reshape(&[1, rows, self.heads, self.head_dim * 2])?;
        let q = q_gate
            .slice(3, 0, self.head_dim)?
            .rms_norm(&self.q_norm, self.eps)?
            .transpose(&[0, 2, 1, 3])?;
        let gate = q_gate
            .slice(3, self.head_dim, self.head_dim * 2)?
            .reshape(&[1, rows, self.heads * self.head_dim])?;
        let k = qkv[1]
            .reshape(&[1, rows, self.kv_heads, self.head_dim])?
            .rms_norm(&self.k_norm, self.eps)?
            .transpose(&[0, 2, 1, 3])?;
        let v = qkv[2]
            .reshape(&[1, rows, self.kv_heads, self.head_dim])?
            .transpose(&[0, 2, 1, 3])?;
        // Rows are in depth order: one RoPE call per depth, rows as a batch of one position.
        let rope_by_depth = |value: &Array| -> Result<Array> {
            let parts = plan
                .depth_spans
                .iter()
                .map(|&(depth, start, end)| {
                    value
                        .slice(2, start, end)?
                        .transpose(&[2, 1, 0, 3])?
                        .rope(self.rope_dims, self.theta, base + depth)?
                        .transpose(&[2, 1, 0, 3])
                })
                .collect::<Result<Vec<_>>>()?;
            Array::concatenate(&parts.iter().collect::<Vec<_>>(), 2)
        };
        let q = rope_by_depth(&q)?;
        let k = rope_by_depth(&k)?;
        self.kv_append(k, v)?;
        self.verification_base = Some(base);
        let attended = Array::sdpa_mask(
            &q,
            self.keys.as_ref().context("missing attention keys")?,
            self.values.as_ref().context("missing attention values")?,
            (self.head_dim as f32).powf(-0.5),
            &plan.mask,
        )?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[1, rows, self.heads * self.head_dim])?
        .mul(&gate.sigmoid()?)?;
        self.output.forward(&attended)
    }

    /// Q27D-37, first half of the commit: the accepted rows' K/V gathered from the block
    /// (`None` when the accepted rows already form the block prefix).
    fn tree_commit_gather(&mut self, accepted: &[usize]) -> Result<Option<(Array, Array)>> {
        let base = *self
            .verification_base
            .as_ref()
            .context("attention has no pending tree verification")?;
        ensure!(
            !accepted.is_empty() && accepted[0] == 0,
            "invalid attention tree commit"
        );
        if accepted
            .iter()
            .enumerate()
            .all(|(index, &row)| index == row)
        {
            return Ok(None);
        }
        let indices = accepted
            .iter()
            .map(|&row| i32::try_from(row).map(|row| base + row))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let indices = Array::from_i32(&indices, &[i32::try_from(accepted.len())?])?;
        let (keys, values) = self.states()?;
        Ok(Some((keys.take(&indices, 2)?, values.take(&indices, 2)?)))
    }

    /// Q27D-37, second half: keep the accepted rows at `base..base + rows`; `kept` must be
    /// evaluated so the buffer can be updated in place.
    fn tree_commit_finish(&mut self, rows: i32, kept: Option<(Array, Array)>) -> Result<()> {
        let base = self
            .verification_base
            .take()
            .context("attention has no pending tree verification")?;
        let end = base + rows;
        let (keys, values) = (
            self.keys
                .take()
                .context("missing verified attention keys")?,
            self.values
                .take()
                .context("missing verified attention values")?,
        );
        let Some((kept_keys, kept_values)) = kept else {
            self.keys = Some(keys.slice(2, 0, end)?);
            self.values = Some(values.slice(2, 0, end)?);
            return Ok(());
        };
        drop((keys, values));
        let (buffer_keys, buffer_values) = self
            .kv_buffer
            .take()
            .context("tree verification requires the in-place attention buffer")?;
        let buffer_keys = buffer_keys.slice_update(&kept_keys, &[0, 0, base, 0])?;
        let buffer_values = buffer_values.slice_update(&kept_values, &[0, 0, base, 0])?;
        self.keys = Some(buffer_keys.slice(2, 0, end)?);
        self.values = Some(buffer_values.slice(2, 0, end)?);
        self.kv_buffer = Some((buffer_keys, buffer_values));
        Ok(())
    }

    fn commit_verification_prefix(&mut self, retained: i32, total: i32) -> Result<()> {
        let base = self
            .verification_base
            .take()
            .context("attention has no pending DFlash verification")?;
        ensure!(
            retained > 0 && retained <= total && total <= 8,
            "invalid attention verification commit"
        );
        if retained < total {
            let end = base + retained;
            self.keys = Some(
                self.keys
                    .as_ref()
                    .context("missing verified attention keys")?
                    .slice(2, 0, end)?,
            );
            self.values = Some(
                self.values
                    .as_ref()
                    .context("missing verified attention values")?
                    .slice(2, 0, end)?,
            );
        }
        Ok(())
    }

    pub fn states(&self) -> Result<(&Array, &Array)> {
        Ok((
            self.keys.as_ref().context("missing attention keys")?,
            self.values.as_ref().context("missing attention values")?,
        ))
    }

    fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.verification_base = None;
        self.kv_buffer = None;
    }
}

pub struct AttentionLayer {
    input_norm: Array,
    post_norm: Array,
    attention: Attention,
    mlp: Mlp,
    hidden: i32,
    eps: f32,
}

impl AttentionLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        checkpoint: &Checkpoint,
        index: usize,
        hidden: i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        rope_dims: i32,
        theta: f32,
        expert_hidden: i32,
        num_experts: i32,
        top_k: usize,
        eps: f32,
    ) -> Result<Self> {
        let prefix = format!("model.language_model.layers.{index}");
        Ok(Self {
            input_norm: sanitized_norm(
                checkpoint,
                &format!("{prefix}.input_layernorm.weight"),
                &[hidden],
            )?,
            post_norm: sanitized_norm(
                checkpoint,
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[hidden],
            )?,
            attention: Attention::load(
                checkpoint,
                &format!("{prefix}.self_attn"),
                hidden,
                heads,
                kv_heads,
                head_dim,
                rope_dims,
                theta,
                eps,
            )?,
            mlp: Mlp::load(
                checkpoint,
                &format!("{prefix}.mlp"),
                hidden,
                expert_hidden,
                num_experts,
                top_k,
            )?,
            hidden,
            eps,
        })
    }

    pub fn set_state(&mut self, keys: Option<Array>, values: Option<Array>) -> Result<()> {
        self.attention.set_state(keys, values)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        self.forward_rows(x, false)
    }

    fn forward_rows(&mut self, x: &Array, final_row: bool) -> Result<Array> {
        let (hidden, post) = self.mix(x)?;
        self.finish(&hidden, &post, final_row)
    }

    /// Input norm, attention and post-attention norm: everything that reads
    /// or writes the K/V cache, at the caller's slice shape.
    fn mix(&mut self, x: &Array) -> Result<(Array, Array)> {
        let time = *x
            .shape()
            .get(1)
            .context("Qwen layer input must have time")?;
        ensure!(
            x.shape() == [1, time, self.hidden] && time > 0,
            "invalid Qwen layer input"
        );
        let attention = self
            .attention
            .forward(&x.rms_norm(&self.input_norm, self.eps)?)?;
        post_attention_norm(x, &attention, &self.post_norm, self.eps)
    }

    /// Row-wise MLP half of the layer, from the outputs of [`Self::mix`].
    fn finish(&self, hidden: &Array, post: &Array, final_row: bool) -> Result<Array> {
        let time = *hidden
            .shape()
            .get(1)
            .context("Qwen layer residual must have time")?;
        let post = post.reshape(&[time, self.hidden])?;
        if final_row && let Mlp::Moe(mlp) = &self.mlp {
            // Keep routing and shared projections at prefill width to preserve their rounding.
            let (routes, scores) = mlp.routes(&post)?;
            let row = |value: &Array| value.slice(0, time - 1, time);
            let routed =
                mlp.experts
                    .forward_segmented_last(&row(&post)?, &row(&routes)?, &row(&scores)?)?;
            let mlp = routed.add(&row(&mlp.shared(&post)?)?)?;
            return hidden
                .slice(1, time - 1, time)?
                .add(&mlp.reshape(&[1, 1, self.hidden])?);
        }
        let mlp = self.mlp.forward(&post)?;
        hidden.add(&mlp.reshape(&[1, time, self.hidden])?)
    }

    fn forward_verification(&mut self, values: &mut [Array]) -> Result<()> {
        self.forward_verification_impl(values, false)
    }

    fn forward_verification_dflash(&mut self, values: &mut [Array]) -> Result<()> {
        self.forward_verification_impl(values, true)
    }

    fn forward_verification_impl(
        &mut self,
        values: &mut [Array],
        retain_history: bool,
    ) -> Result<()> {
        let normalized = values
            .iter()
            .map(|value| value.rms_norm(&self.input_norm, self.eps))
            .collect::<Result<Vec<_>>>()?;
        let normalized = Array::concatenate(&normalized.iter().collect::<Vec<_>>(), 1)?;
        let attention = if retain_history {
            self.attention.forward_verification_dflash(&normalized)?
        } else {
            self.attention.forward_verification(&normalized)?
        };
        let mut residuals = Vec::with_capacity(values.len());
        let mut posts = Vec::with_capacity(values.len());
        for (time, value) in values.iter_mut().enumerate() {
            let (hidden, post) = post_attention_norm(
                value,
                &attention.slice(1, time as i32, time as i32 + 1)?,
                &self.post_norm,
                self.eps,
            )?;
            posts.push(post);
            residuals.push(hidden);
        }
        let mlp = self.mlp.forward_verification(&posts, self.hidden)?;
        for ((value, hidden), output) in values.iter_mut().zip(residuals).zip(mlp) {
            *value = hidden.add(&output)?;
        }
        Ok(())
    }

    fn commit_verification_prefix(&mut self, retained: i32, total: i32) -> Result<()> {
        self.attention.commit_verification_prefix(retained, total)
    }

    pub fn states(&self) -> Result<(&Array, &Array)> {
        self.attention.states()
    }

    fn reset(&mut self) {
        self.attention.reset();
    }
}

#[derive(Deserialize)]
struct RootConfig {
    model_type: String,
    text_config: Config,
}

#[derive(Deserialize)]
struct Config {
    hidden_size: i32,
    num_hidden_layers: usize,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    linear_num_value_heads: i32,
    linear_num_key_heads: i32,
    linear_key_head_dim: i32,
    linear_value_head_dim: i32,
    linear_conv_kernel_dim: i32,
    intermediate_size: Option<i32>,
    #[serde(default)]
    num_experts: i32,
    #[serde(default)]
    num_experts_per_tok: usize,
    #[serde(default)]
    shared_expert_intermediate_size: i32,
    #[serde(default)]
    moe_intermediate_size: i32,
    vocab_size: i32,
    max_position_embeddings: i32,
    rms_norm_eps: f32,
    partial_rotary_factor: f32,
    rope_parameters: Rope,
    layer_types: Vec<String>,
    tie_word_embeddings: bool,
}

/// Newer Qwen3.5 configs (transformers 5.x, the 0.8B/2B releases) keep
/// `partial_rotary_factor` only inside `text_config.rope_parameters`; older ones repeat
/// it at the `text_config` level. Copies it up when only the nested value exists.
pub(crate) fn normalize_text_config(config: &mut serde_json::Value) {
    let Some(text) = config
        .get_mut("text_config")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return;
    };
    if text.contains_key("partial_rotary_factor") {
        return;
    }
    if let Some(factor) = text
        .get("rope_parameters")
        .and_then(|rope| rope.get("partial_rotary_factor"))
        .filter(|value| value.is_number())
        .cloned()
    {
        text.insert("partial_rotary_factor".to_owned(), factor);
    }
}

#[derive(Deserialize)]
struct Rope {
    rope_theta: f32,
}

enum Layer {
    Linear(Box<LinearLayer>),
    Attention(Box<AttentionLayer>),
}

#[derive(Clone)]
enum LayerSnapshot {
    Linear {
        conv: Option<Array>,
        recurrent: Option<Array>,
    },
    Attention {
        keys: Option<Array>,
        values: Option<Array>,
    },
}

/// Opaque, cheap checkpoint of the mutable Qwen decode state.
///
/// Arrays are immutable MLX graph handles, so taking a snapshot retains the
/// current state without copying its GPU storage.
#[derive(Clone)]
pub struct QwenSnapshot {
    offset: i32,
    layers: Vec<LayerSnapshot>,
    last_hidden: Option<Array>,
}

impl QwenSnapshot {
    /// Token position this state was taken at.
    pub fn offset(&self) -> i32 {
        self.offset
    }

    /// Logical payload, excluding shared weights and MLX allocator capacity.
    pub fn byte_len(&self) -> Result<usize> {
        self.payload_bytes(false)
    }
    /// Conservative sum of full backing allocations; aliases can count twice.
    pub fn retained_bytes(&self) -> Result<usize> {
        self.payload_bytes(true)
    }
    pub fn compact_for_cache(mut self) -> Result<Self> {
        for layer in &mut self.layers {
            let arrays = match layer {
                LayerSnapshot::Linear { conv, recurrent } => [conv, recurrent],
                LayerSnapshot::Attention { keys, values } => [keys, values],
            };
            for a in arrays {
                *a = a.as_ref().map(Array::compact_for_cache).transpose()?;
            }
        }
        self.last_hidden = self
            .last_hidden
            .as_ref()
            .map(Array::compact_for_cache)
            .transpose()?;
        Ok(self)
    }
    fn payload_bytes(&self, retained: bool) -> Result<usize> {
        let bytes = |a: &Array| {
            if retained {
                a.retained_bytes()
            } else {
                a.byte_len()
            }
        };
        self.layers
            .iter()
            .flat_map(|layer| match layer {
                LayerSnapshot::Linear { conv, recurrent } => [conv.as_ref(), recurrent.as_ref()],
                LayerSnapshot::Attention { keys, values } => [keys.as_ref(), values.as_ref()],
            })
            .flatten()
            .try_fold(
                self.last_hidden
                    .as_ref()
                    .map(bytes)
                    .transpose()?
                    .unwrap_or(0),
                |total, a| {
                    total
                        .checked_add(bytes(a)?)
                        .context("snapshot size overflow")
                },
            )
    }
}

impl Layer {
    fn forward(&mut self, x: &Array) -> Result<Array> {
        match self {
            Self::Linear(layer) => layer.forward(x),
            Self::Attention(layer) => layer.forward(x),
        }
    }

    fn mix(&mut self, x: &Array) -> Result<(Array, Array)> {
        match self {
            Self::Linear(layer) => layer.mix(x),
            Self::Attention(layer) => layer.mix(x),
        }
    }

    fn finish(&self, hidden: &Array, post: &Array, final_row: bool) -> Result<Array> {
        match self {
            Self::Linear(layer) => layer.finish(hidden, post),
            Self::Attention(layer) => layer.finish(hidden, post, final_row),
        }
    }

    fn mlp(&self) -> &Mlp {
        match self {
            Self::Linear(layer) => &layer.mlp,
            Self::Attention(layer) => &layer.mlp,
        }
    }

    fn hidden(&self) -> i32 {
        match self {
            Self::Linear(layer) => layer.hidden,
            Self::Attention(layer) => layer.hidden,
        }
    }

    fn forward_verification(&mut self, values: &mut [Array]) -> Result<()> {
        match self {
            Self::Linear(layer) => layer.forward_verification(values),
            Self::Attention(layer) => layer.forward_verification(values),
        }
    }

    fn forward_verification_dflash(&mut self, values: &mut [Array]) -> Result<()> {
        match self {
            Self::Linear(layer) => layer.forward_verification_dflash(values),
            Self::Attention(layer) => layer.forward_verification_dflash(values),
        }
    }

    /// Q27D-21 (TensorOps mode only, not bit-exact): one `[1, M, H]` activation for the
    /// whole verification block instead of one array per row.
    fn forward_verification_block(&mut self, x: &Array, retain_history: bool) -> Result<Array> {
        let time = *x.shape().get(1).context("Qwen block must have time")?;
        let (input_norm, post_norm, eps, hidden) = match self {
            Self::Linear(layer) => (&layer.input_norm, &layer.post_norm, layer.eps, layer.hidden),
            Self::Attention(layer) => {
                (&layer.input_norm, &layer.post_norm, layer.eps, layer.hidden)
            }
        };
        ensure!(x.shape() == [1, time, hidden], "invalid Qwen block input");
        let normalized = x.rms_norm(input_norm, eps)?;
        let post_norm = post_norm.try_clone()?;
        let attention = match self {
            Self::Linear(layer) if retain_history => {
                layer.attention.forward_verification_dflash(&normalized)?
            }
            Self::Linear(layer) => layer.attention.forward_verification(&normalized)?,
            Self::Attention(layer) if retain_history => {
                layer.attention.forward_verification_dflash(&normalized)?
            }
            Self::Attention(layer) => layer.attention.forward_verification(&normalized)?,
        };
        let (residual, post) = post_attention_norm(x, &attention, &post_norm, eps)?;
        let mlp = self.mlp().forward(&post.reshape(&[time, hidden])?)?;
        residual.add(&mlp.reshape(&[1, time, hidden])?)
    }

    fn commit_verification_prefix(&mut self, retained: i32, total: i32) -> Result<()> {
        match self {
            Self::Linear(layer) => layer.commit_verification_prefix(retained, total),
            Self::Attention(layer) => layer.commit_verification_prefix(retained, total),
        }
    }

    /// Q27D-37: one layer of a tree verification (rows are tree nodes).
    fn forward_verification_tree(&mut self, x: &Array, plan: &TreePlan) -> Result<Array> {
        let rows = plan.rows;
        let (input_norm, post_norm, eps, hidden) = match self {
            Self::Linear(layer) => (&layer.input_norm, &layer.post_norm, layer.eps, layer.hidden),
            Self::Attention(layer) => {
                (&layer.input_norm, &layer.post_norm, layer.eps, layer.hidden)
            }
        };
        ensure!(x.shape() == [1, rows, hidden], "invalid Qwen tree input");
        let normalized = x.rms_norm(input_norm, eps)?;
        let post_norm = post_norm.try_clone()?;
        let attention = match self {
            Self::Linear(layer) => layer
                .attention
                .forward_verification_tree(&normalized, plan)?,
            Self::Attention(layer) => layer
                .attention
                .forward_verification_tree(&normalized, plan)?,
        };
        let (residual, post) = post_attention_norm(x, &attention, &post_norm, eps)?;
        let mlp = self.mlp().forward(&post.reshape(&[rows, hidden])?)?;
        residual.add(&mlp.reshape(&[1, rows, hidden])?)
    }

    fn reset(&mut self) {
        match self {
            Self::Linear(layer) => layer.reset(),
            Self::Attention(layer) => layer.reset(),
        }
    }

    fn snapshot(&self) -> Result<LayerSnapshot> {
        Ok(match self {
            Self::Linear(layer) => LayerSnapshot::Linear {
                conv: layer
                    .attention
                    .conv_state
                    .as_ref()
                    .map(Array::try_clone)
                    .transpose()?,
                recurrent: layer
                    .attention
                    .recurrent_state
                    .as_ref()
                    .map(Array::try_clone)
                    .transpose()?,
            },
            Self::Attention(layer) => LayerSnapshot::Attention {
                keys: layer
                    .attention
                    .keys
                    .as_ref()
                    .map(Array::try_clone)
                    .transpose()?,
                values: layer
                    .attention
                    .values
                    .as_ref()
                    .map(Array::try_clone)
                    .transpose()?,
            },
        })
    }

    fn restore(&mut self, snapshot: LayerSnapshot) -> Result<()> {
        match (self, snapshot) {
            (Self::Linear(layer), LayerSnapshot::Linear { conv, recurrent }) => {
                layer.set_state(conv, recurrent)
            }
            (Self::Attention(layer), LayerSnapshot::Attention { keys, values }) => {
                layer.set_state(keys, values)
            }
            _ => anyhow::bail!("Qwen snapshot layer types do not match the model"),
        }
    }
}

pub struct Qwen35Moe {
    final_moe_row: bool,
    /// Q27D-21: dense 27B verification blocks may run as one activation in TensorOps mode.
    dense_block: bool,
    embeddings: crate::embedding::Embedding,
    norm: Array,
    head: Projection,
    layers: Vec<Layer>,
    vocab: i32,
    context_limit: i32,
    eps: f32,
    offset: i32,
    last_hidden: Option<Array>,
    mtp_layout: crate::mtp::Layout,
    mtp_projection_source: Option<Box<Checkpoint>>,
    pipeline: bool,
    mtp_pipeline: bool,
    pipeline_stride: usize,
}

impl Qwen35Moe {
    pub fn load(path: &Path) -> Result<Self> {
        let checkpoint = crate::checkpoint::inspect(path)?;
        Self::from_checkpoint(&checkpoint)
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self> {
        if checkpoint.model_type == "qwen3_5_moe" {
            crate::array::set_default_cache_limit(512 << 20)?;
        }
        let path = &checkpoint.path;
        let mut json: serde_json::Value =
            serde_json::from_reader(File::open(path.join("config.json"))?)?;
        normalize_text_config(&mut json);
        let root: RootConfig = serde_json::from_value(json.clone())?;
        let mtp_layout: crate::mtp::Layout = serde_json::from_value(json["text_config"].clone())?;
        let config = root.text_config;
        ensure!(
            root.model_type == "qwen3_5" || root.model_type == "qwen3_5_moe",
            "expected qwen3_5 or qwen3_5_moe"
        );
        ensure!(
            config.hidden_size > 0
                && config.vocab_size > 0
                && config.max_position_embeddings > 0
                && config.num_hidden_layers > 0
                && config.layer_types.len() == config.num_hidden_layers
                && config.head_dim > 0
                && config.partial_rotary_factor > 0.
                && config.partial_rotary_factor <= 1.
                && config.num_experts >= 0,
            "unsupported Qwen3.5 configuration"
        );
        ensure!(
            config.rms_norm_eps.is_finite()
                && config.rms_norm_eps > 0.
                && config.rope_parameters.rope_theta.is_finite()
                && config.rope_parameters.rope_theta > 0.,
            "invalid Qwen3.5 numerical configuration"
        );
        let rope_dims = (config.head_dim as f32 * config.partial_rotary_factor) as i32;
        // Validate every layer before materializing resident weights. Public layer
        // constructors below repeat these guards for their direct/FFI callers.
        for kind in &config.layer_types {
            match kind.as_str() {
                "linear_attention" => ensure!(
                    config.linear_conv_kernel_dim > 0
                        && crate::qwen35_config::gated_delta_widths(
                            config.linear_num_key_heads,
                            config.linear_num_value_heads,
                            config.linear_key_head_dim,
                            config.linear_value_head_dim,
                        )
                        .is_some(),
                    "invalid or overflowing Qwen Gated DeltaNet dimensions"
                ),
                "full_attention" => ensure!(
                    rope_dims > 0
                        && rope_dims <= config.head_dim
                        && rope_dims % 2 == 0
                        && crate::qwen35_config::attention_widths(
                            config.num_attention_heads,
                            config.num_key_value_heads,
                            config.head_dim,
                        )
                        .is_some(),
                    "invalid or overflowing Qwen attention dimensions"
                ),
                other => anyhow::bail!("unsupported Qwen layer type {other}"),
            }
        }
        let mlp_hidden = if config.num_experts > 0 {
            ensure!(
                config.num_experts_per_tok > 0
                    && config.num_experts_per_tok <= config.num_experts as usize
                    && config.moe_intermediate_size > 0
                    && config.moe_intermediate_size == config.shared_expert_intermediate_size,
                "unsupported Qwen3.5 MoE configuration"
            );
            config.moe_intermediate_size
        } else {
            ensure!(
                config.num_experts_per_tok == 0,
                "invalid dense Qwen routing"
            );
            config
                .intermediate_size
                .filter(|&size| size > 0)
                .context("missing dense Qwen intermediate size")?
        };
        let hidden = config.hidden_size;
        let stored_head = checkpoint.tensors.contains_key("lm_head.weight")
            || checkpoint.tensors.contains_key("lm_head.trellis")
            || checkpoint.modules.iter().any(|name| name == "lm_head");
        let (embeddings, tied_head) = if let Some(table) = crate::embedding::Embedding::fitq(
            checkpoint,
            "model.language_model.embed_tokens",
            [config.vocab_size, hidden],
            Dtype::Float16,
        )? {
            ensure!(
                stored_head,
                "FITQ table embeddings require an explicit output head"
            );
            (table, None)
        } else {
            let weights = half_weight(
                checkpoint,
                "model.language_model.embed_tokens.weight",
                Some(&[config.vocab_size, hidden]),
            )?;
            let tied = (config.tie_word_embeddings && !stored_head)
                .then(|| weights.try_clone())
                .transpose()?;
            (
                crate::embedding::Embedding::new(
                    weights,
                    std::env::var("MLXL3_EMBEDDINGS_PACKED").as_deref() == Ok("1"),
                )?,
                tied,
            )
        };
        let norm = sanitized_norm(checkpoint, "model.language_model.norm.weight", &[hidden])?;
        let head = match tied_head {
            Some(weight) => Projection::tied("lm_head", weight)?,
            None => Projection::load(checkpoint, "lm_head", hidden, config.vocab_size, false)?,
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (index, kind) in config.layer_types.iter().enumerate() {
            layers.push(match kind.as_str() {
                "linear_attention" => Layer::Linear(Box::new(LinearLayer::load(
                    checkpoint,
                    index,
                    hidden,
                    config.linear_num_key_heads,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                    config.linear_conv_kernel_dim,
                    mlp_hidden,
                    config.num_experts,
                    config.num_experts_per_tok,
                    config.rms_norm_eps,
                )?)),
                "full_attention" => Layer::Attention(Box::new(AttentionLayer::load(
                    checkpoint,
                    index,
                    hidden,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                    rope_dims,
                    config.rope_parameters.rope_theta,
                    mlp_hidden,
                    config.num_experts,
                    config.num_experts_per_tok,
                    config.rms_norm_eps,
                )?)),
                other => anyhow::bail!("unsupported Qwen layer type {other}"),
            });
        }
        let policy = crate::contracts::qwen_pipeline(
            std::env::var("MLXL3_QWEN_PIPELINE").ok().as_deref(),
            match std::env::var("MLXL3_QWEN_PIPELINE_STRIDE") {
                Ok(value) => Some(value),
                Err(std::env::VarError::NotPresent) => None,
                Err(std::env::VarError::NotUnicode(_)) => Some(String::new()),
            }
            .as_deref(),
        )
        .context("MLXL3_QWEN_PIPELINE_STRIDE must be a decimal integer in 1..=64")?;
        let pipeline = policy.enabled;
        let mtp_pipeline = policy.enabled;
        let pipeline_stride = policy.stride;
        let replay_enabled = crate::qwen35_config::replay_enabled(
            mtp_layout.managed_head(layers.len()) == Some(crate::mtp::ManagedHead::Qwen36Moe),
            option_env!("MLXL3_MLX_VERSION") == Some("0.32.2") && crate::array::is_m5_gpu()?,
            std::env::var("MLXL3_Q36_AR_REPLAY")
                .ok()
                .map(|value| value == "1"),
        );
        // Q27D-11: only the dense 27B was measured and qualified with in-place K/V.
        let kv_inplace =
            mtp_layout.managed_head(layers.len()) == Some(crate::mtp::ManagedHead::Qwen38Dense);
        for layer in &mut layers {
            match layer {
                Layer::Linear(layer) => layer.replay_enabled = replay_enabled,
                Layer::Attention(layer) => layer.attention.kv_inplace = kv_inplace,
            }
        }
        let mtp_projection_source =
            if mtp_layout.managed_head(layers.len()) == Some(crate::mtp::ManagedHead::Qwen36Moe) {
                crate::mtp_projection::source(checkpoint).map(Box::new)
            } else {
                None
            };
        let final_moe_row = mtp_layout.managed_head(layers.len())
            == Some(crate::mtp::ManagedHead::Qwen36Moe)
            && checkpoint.bits == Some(2.49)
            && matches!(layers.last(), Some(Layer::Attention(layer)) if matches!(&layer.mlp, Mlp::Moe(m) if m.experts.q36_final_row_bank()))
            && crate::array::supports_exl3_tensor_ops()?;
        Ok(Self {
            final_moe_row,
            dense_block: kv_inplace,
            embeddings,
            norm,
            head,
            layers,
            vocab: config.vocab_size,
            context_limit: config.max_position_embeddings,
            eps: config.rms_norm_eps,
            offset: 0,
            last_hidden: None,
            mtp_layout,
            mtp_projection_source,
            pipeline,
            mtp_pipeline,
            pipeline_stride,
        })
    }

    pub fn forward(&mut self, token: u32) -> Result<Array> {
        match self.run(token, false) {
            Ok((logits, _)) => Ok(logits),
            Err(error) => {
                self.reset();
                Err(error.context("Qwen forward failed; its cache was reset"))
            }
        }
    }

    pub fn prefill_serial(&mut self, tokens: &[u32]) -> Result<Array> {
        let result = (|| {
            let (&last, prefix) = tokens.split_last().context("empty Qwen prefill")?;
            for &token in prefix {
                let (hidden, _) = self.run_hidden_tokens(&[token], false)?;
                hidden.eval()?;
                self.offset += 1;
            }
            self.forward(last)
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }

    pub fn prefill_serial_with_dflash_capture(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        let result = (|| {
            let (&last, prefix) = tokens.split_last().context("empty Qwen prefill")?;
            let mut captured = Vec::with_capacity(tokens.len());
            for &token in prefix {
                let (hidden, capture) = self.run_hidden_tokens_with_dflash_capture(&[token])?;
                hidden.eval()?;
                capture.eval()?;
                self.offset += 1;
                captured.push(capture);
            }
            let (logits, capture) = self.forward_tokens_with_dflash_capture(&[last])?;
            captured.push(capture);
            let capture = Array::concatenate(&captured.iter().collect::<Vec<_>>(), 0)?;
            Ok((logits, capture))
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }

    pub fn trace(&mut self, token: u32) -> Result<(Array, Vec<Vec<u16>>)> {
        self.run(token, true)
    }

    /// Complete production cache export for independent backend migration checks.
    pub fn state_trace(&self) -> Result<Vec<(String, Array)>> {
        let mut out = Vec::with_capacity(self.layers.len() * 2);
        for (i, layer) in self.layers.iter().enumerate() {
            let (names, states) = match layer {
                Layer::Linear(l) => (["conv", "recurrent"], l.states()?),
                Layer::Attention(l) => (["keys", "values"], l.states()?),
            };
            for (name, value) in names.into_iter().zip([states.0, states.1]) {
                out.push((format!("layer.{i}.{name}"), value.try_clone()?));
            }
        }
        Ok(out)
    }

    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Array> {
        match self.run_tokens(tokens, false, true) {
            Ok((logits, _)) => Ok(logits),
            Err(error) => {
                self.reset();
                Err(error.context("Qwen batched forward failed; its cache was reset"))
            }
        }
    }

    /// True when every layer has a routed MoE, the only MLP the grouped
    /// prefill batches.
    pub fn supports_moe_grouping(&self) -> bool {
        self.layers
            .iter()
            .all(|layer| matches!(layer.mlp(), Mlp::Moe(_)))
    }

    /// Prefills whole [`crate::QWEN_PREFILL_SLICE`] slices, optionally followed
    /// by a tail of at least [`crate::Q36_MOE_TAIL_MIN`] tokens, with one MoE
    /// call per layer for all of them.
    ///
    /// Attention, GDN and their norms still run slice by slice in order, so
    /// every cache update keeps the shapes of `forward_tokens` per slice; only
    /// row-wise MLP work is batched. The final layer computes its MLP for the
    /// last slice alone, exactly as the last `forward_tokens` call would.
    pub fn forward_tokens_grouped(&mut self, tokens: &[u32]) -> Result<Array> {
        Ok(self.forward_tokens_grouped_checkpoint(tokens, false)?.0)
    }

    /// [`Self::forward_tokens_grouped`] that can also return the snapshot and
    /// logits a per-slice prefill would have had after its last whole slice,
    /// when a tail follows it.
    pub fn forward_tokens_grouped_checkpoint(
        &mut self,
        tokens: &[u32],
        checkpoint: bool,
    ) -> Result<(Array, Option<(QwenSnapshot, Array)>)> {
        let result: Result<_> = (|| {
            let slice = crate::QWEN_PREFILL_SLICE;
            let (full, tail) = (tokens.len() / slice, tokens.len() % slice);
            ensure!(
                (1..=crate::Q36_MOE_GROUP_MAX).contains(&full)
                    && (tail == 0 || tail >= crate::Q36_MOE_TAIL_MIN),
                "grouped Qwen prefill needs one to {} whole slices and an optional tail of {} or more",
                crate::Q36_MOE_GROUP_MAX,
                crate::Q36_MOE_TAIL_MIN
            );
            let (normalized, saved, _) =
                self.run_hidden_tokens_grouped(tokens, slice, checkpoint && tail > 0, false)?;
            let logits = self.head.forward(&normalized)?;
            logits.eval()?;
            let saved = saved
                .map(|(snapshot, normalized)| -> Result<_> {
                    let logits = self.head.forward(&normalized)?;
                    logits.eval()?;
                    Ok((snapshot, logits))
                })
                .transpose()?;
            self.offset += i32::try_from(tokens.len())?;
            Ok((logits, saved))
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("Qwen grouped prefill failed; its cache was reset")
    }

    /// Grouped MTP prefill: the trunk of `forward_mtp` over whole 256-token
    /// slices (plus an optional merged tail), returning the last-row logits,
    /// every pre-final-norm residual row and, with `checkpoint`, the state and
    /// logits after the last whole slice. Bit-identical to `forward_mtp` per
    /// slice; the MTP head is then extended per slice by the caller.
    #[allow(clippy::type_complexity)]
    pub fn forward_mtp_grouped(
        &mut self,
        tokens: &[u32],
        checkpoint: bool,
    ) -> Result<(Array, Array, Option<(QwenSnapshot, Array)>)> {
        let result: Result<_> = (|| {
            let slice = crate::QWEN_PREFILL_SLICE;
            let (full, tail) = (tokens.len() / slice, tokens.len() % slice);
            ensure!(
                (1..=crate::Q36_MOE_GROUP_MAX).contains(&full)
                    && (tail == 0 || tail >= crate::Q36_MOE_TAIL_MIN),
                "grouped MTP prefill needs one to {} whole slices and an optional tail of {} or more",
                crate::Q36_MOE_GROUP_MAX,
                crate::Q36_MOE_TAIL_MIN
            );
            let (normalized, saved, raw) =
                self.run_hidden_tokens_grouped(tokens, slice, checkpoint && tail > 0, true)?;
            let raw = raw.context("grouped MTP prefill lost its residual rows")?;
            let logits = self.head.forward(&normalized)?;
            logits.eval()?;
            let saved = saved
                .map(|(snapshot, normalized)| -> Result<_> {
                    let logits = self.head.forward(&normalized)?;
                    logits.eval()?;
                    Ok((snapshot, logits))
                })
                .transpose()?;
            self.offset += i32::try_from(tokens.len())?;
            Ok((logits, raw, saved))
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("Qwen grouped MTP prefill failed; its cache was reset")
    }

    /// With `all_rows`, every layer (the last included) runs its full MLP on
    /// every row, as `forward_mtp` does, and all residual rows are returned.
    #[allow(clippy::type_complexity)]
    fn run_hidden_tokens_grouped(
        &mut self,
        tokens: &[u32],
        slice: usize,
        checkpoint: bool,
        all_rows: bool,
    ) -> Result<(Array, Option<(QwenSnapshot, Array)>, Option<Array>)> {
        ensure!(
            tokens.iter().all(|&token| token < self.vocab as u32),
            "Qwen token batch is outside vocabulary"
        );
        let time = i32::try_from(tokens.len())?;
        let width = i32::try_from(slice)?;
        ensure!(
            self.offset + time <= self.context_limit,
            "Qwen context is full"
        );
        let mut hidden = tokens
            .chunks(slice)
            .map(|chunk| {
                let ids = chunk.iter().map(|&token| token as i32).collect::<Vec<_>>();
                self.embeddings.take(
                    &Array::from_i32(&ids, &[1, i32::try_from(chunk.len())?])?,
                    0,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut saved_layers = Vec::new();
        let mut saved_hidden = None;
        let layer_count = self.layers.len();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            let mut mixed = Vec::with_capacity(hidden.len());
            for (position, x) in hidden.iter().enumerate() {
                if checkpoint && position + 1 == hidden.len() {
                    // State a per-slice prefill would hold before the tail.
                    saved_layers.push(layer.snapshot()?);
                }
                mixed.push(layer.mix(x)?);
            }
            let final_row = |layer: &Layer, rows: i32| {
                matches!(layer, Layer::Attention(_))
                    && crate::qwen35_config::final_moe_row(
                        index,
                        layer_count,
                        rows,
                        false,
                        self.final_moe_row,
                    )
            };
            hidden = if index + 1 == layer_count && !all_rows {
                // Only the last slice's final row is observable after the trunk.
                let (residual, post) = mixed.pop().context("empty grouped prefill")?;
                if checkpoint {
                    let (residual, post) = mixed.last().context("missing checkpoint slice")?;
                    saved_hidden = Some(layer.finish(residual, post, final_row(layer, width))?);
                }
                let rows = residual.shape()[1];
                vec![layer.finish(&residual, &post, final_row(layer, rows))?]
            } else if mixed.len() == 1 {
                let (residual, post) = &mixed[0];
                vec![layer.finish(residual, post, false)?]
            } else {
                let size = layer.hidden();
                let posts = mixed.iter().map(|(_, post)| post).collect::<Vec<_>>();
                let post = Array::concatenate(&posts, 1)?.reshape(&[time, size])?;
                let Mlp::Moe(moe) = layer.mlp() else {
                    anyhow::bail!("grouped Qwen prefill requires MoE layers");
                };
                let mlp = moe.forward_slices(&post, width)?;
                let mut start = 0;
                mixed
                    .iter()
                    .map(|(residual, _)| {
                        let rows = residual.shape()[1];
                        let part = mlp.slice(0, start, start + rows)?;
                        start += rows;
                        residual.add(&part.reshape(&[1, rows, size])?)
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            if crate::contracts::pipeline_layer(
                index,
                layer_count,
                if all_rows {
                    self.mtp_pipeline
                } else {
                    self.pipeline
                },
                self.pipeline_stride,
            ) {
                Array::async_eval_all(&hidden.iter().collect::<Vec<_>>())?;
            }
        }
        if all_rows && checkpoint {
            let slice = hidden
                .len()
                .checked_sub(2)
                .context("grouped MTP checkpoint needs a whole slice before the tail")?;
            saved_hidden = Some(hidden[slice].try_clone()?);
        }
        let raw = if all_rows {
            Some(Array::concatenate(&hidden.iter().collect::<Vec<_>>(), 1)?)
        } else {
            None
        };
        let last_row = |hidden: &Array| -> Result<Array> {
            let end = hidden.shape()[1];
            hidden.slice(1, end - 1, end)
        };
        let saved = saved_hidden
            .map(|value| -> Result<_> {
                let last = last_row(&value)?;
                let normalized = last.rms_norm(&self.norm, self.eps)?;
                let full = i32::try_from(tokens.len() / slice * slice)?;
                let snapshot = QwenSnapshot {
                    offset: self.offset + full,
                    layers: std::mem::take(&mut saved_layers),
                    last_hidden: Some(last),
                };
                Ok((snapshot, normalized))
            })
            .transpose()?;
        let hidden = hidden.pop().context("empty grouped prefill")?;
        let last = last_row(&hidden)?;
        let normalized = last.rms_norm(&self.norm, self.eps)?;
        self.last_hidden = Some(last);
        Ok((normalized, saved, raw))
    }

    pub fn forward_tokens_with_dflash_capture(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        let result: Result<(Array, Array)> = (|| {
            let (hidden, captured) = self.run_hidden_tokens_with_dflash_capture(tokens)?;
            let logits = self.head.forward(&hidden)?;
            logits.eval()?;
            captured.eval()?;
            self.offset += i32::try_from(tokens.len())?;
            Ok((logits, captured))
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("Qwen captured prefill failed; its cache was reset")
    }

    /// Runs target verification in the exact autoregressive order, then
    /// synchronizes the resulting Metal graph once.
    pub fn verify_tokens_exact(&mut self, tokens: &[u32]) -> Result<Array> {
        let result: Result<Array> = (|| {
            ensure!(
                !tokens.is_empty() && tokens.len() <= 8,
                "target verification requires 1 to 8 tokens"
            );
            let hidden = self.run_hidden_tokens_layer_major(tokens)?;
            let output = self.head.forward(&hidden)?;
            output.eval()?;
            self.offset += i32::try_from(tokens.len())?;
            Ok(output)
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("Qwen target verification failed; its cache was reset")
    }

    pub fn verify_tokens_exact_with_dflash_capture(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Array, Array)> {
        let result: Result<(Array, Array)> = (|| {
            ensure!(
                !tokens.is_empty() && tokens.len() <= 8,
                "target verification requires 1 to 8 tokens"
            );
            let (hidden, captured) = self.run_hidden_tokens_layer_major_captured(tokens)?;
            let output = self.head.forward(&hidden)?;
            output.eval()?;
            captured.eval()?;
            self.offset += i32::try_from(tokens.len())?;
            Ok((output, captured))
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("Qwen captured verification failed; its cache was reset")
    }

    pub fn dflash_input(&self, anchor: u32, mask: u32) -> Result<Array> {
        ensure!(
            anchor < self.vocab as u32 && mask < self.vocab as u32,
            "DFlash input token is outside vocabulary"
        );
        self.dflash_input_rows(anchor, mask, 8)
    }

    /// Q27D-34: anchor followed by `rows - 1` mask tokens (8 in production, 16 in the depth
    /// experiment).
    pub fn dflash_input_rows(&self, anchor: u32, mask: u32, rows: usize) -> Result<Array> {
        ensure!(
            anchor < self.vocab as u32 && mask < self.vocab as u32 && matches!(rows, 8 | 16),
            "DFlash input token is outside vocabulary"
        );
        let mut tokens = vec![mask as i32; rows];
        tokens[0] = anchor as i32;
        let rows = i32::try_from(rows)?;
        self.embeddings
            .take(&Array::from_i32(&tokens, &[1, rows])?, 0)?
            .reshape(&[rows, self.embeddings.shape()[1]])?
            .astype(Dtype::BFloat16)
    }

    pub fn dflash_logits(&self, hidden: &Array, positions: usize) -> Result<Array> {
        ensure!(
            hidden.shape().len() == 2
                && matches!(hidden.shape()[0], 8 | 16)
                && hidden.shape()[1] == self.embeddings.shape()[1]
                && positions >= 1
                && positions < hidden.shape()[0] as usize,
            "DFlash head expects eight or sixteen hidden rows"
        );
        let end = i32::try_from(positions)? + 1;
        self.head
            .forward(&hidden.slice(0, 1, end)?.astype(Dtype::Float16)?)
    }

    fn run(&mut self, token: u32, trace: bool) -> Result<(Array, Vec<Vec<u16>>)> {
        self.run_tokens(&[token], trace, true)
    }

    fn run_tokens(
        &mut self,
        tokens: &[u32],
        trace: bool,
        evaluate: bool,
    ) -> Result<(Array, Vec<Vec<u16>>)> {
        let (normalized, layers) = self.run_hidden_tokens(tokens, trace)?;
        let logits = self.head.forward(&normalized)?;
        if evaluate {
            logits.eval()?;
        }
        self.offset += i32::try_from(tokens.len())?;
        Ok((logits, layers))
    }

    fn run_hidden_tokens(&mut self, tokens: &[u32], trace: bool) -> Result<(Array, Vec<Vec<u16>>)> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&token| token < self.vocab as u32),
            "Qwen token batch is empty or outside vocabulary"
        );
        let time = i32::try_from(tokens.len())?;
        ensure!(
            self.offset + time <= self.context_limit,
            "Qwen context is full"
        );
        let ids = tokens.iter().map(|&token| token as i32).collect::<Vec<_>>();
        let id = Array::from_i32(&ids, &[1, time])?;
        let mut hidden = self.embeddings.take(&id, 0)?;
        let mut layers = Vec::with_capacity(if trace { self.layers.len() + 2 } else { 0 });
        if trace {
            layers.push(hidden.to_f16_bits()?);
        }
        let layer_count = self.layers.len();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            hidden = match layer {
                Layer::Attention(last)
                    if crate::qwen35_config::final_moe_row(
                        index,
                        layer_count,
                        time,
                        trace,
                        self.final_moe_row,
                    ) =>
                {
                    last.forward_rows(&hidden, true)?
                }
                _ => layer.forward(&hidden)?,
            };
            if crate::contracts::pipeline_layer(
                index,
                layer_count,
                self.pipeline,
                self.pipeline_stride,
            ) {
                Array::async_eval_all(&[&hidden])?;
            }
            if trace {
                layers.push(hidden.to_f16_bits()?);
            }
        }
        let end = hidden.shape()[1];
        self.last_hidden = Some(hidden.slice(1, end - 1, end)?);
        let normalized = hidden
            .slice(1, end - 1, end)?
            .rms_norm(&self.norm, self.eps)?;
        if trace {
            layers.push(normalized.to_f16_bits()?);
        }
        Ok((normalized, layers))
    }

    /// The final-norm hidden states `[1, T, hidden]` of every position of `tokens`, from
    /// an empty cache, in slices of at most `slice` tokens (CONVERT-QWEN calibration capture
    /// and teacher logits). Every layer runs its full rows; the cache is reset afterwards.
    pub(crate) fn calibration_hidden(&mut self, tokens: &[u32], slice: usize) -> Result<Array> {
        ensure!(slice > 0, "calibration slice must be positive");
        self.reset();
        let result = (|| {
            let mut parts = Vec::with_capacity(tokens.len().div_ceil(slice));
            for chunk in tokens.chunks(slice) {
                ensure!(
                    chunk.iter().all(|&token| token < self.vocab as u32),
                    "Qwen token batch is outside vocabulary"
                );
                let time = i32::try_from(chunk.len())?;
                ensure!(
                    self.offset + time <= self.context_limit,
                    "Qwen context is full"
                );
                let ids = chunk.iter().map(|&token| token as i32).collect::<Vec<_>>();
                let mut hidden = self
                    .embeddings
                    .take(&Array::from_i32(&ids, &[1, time])?, 0)?;
                for layer in &mut self.layers {
                    hidden = layer.forward(&hidden)?;
                }
                let normalized = hidden.rms_norm(&self.norm, self.eps)?;
                normalized.eval()?;
                self.offset += time;
                parts.push(normalized);
            }
            ensure!(!parts.is_empty(), "empty Qwen calibration sequence");
            Array::concatenate(&parts.iter().collect::<Vec<_>>(), 1)
        })();
        self.reset();
        result
    }

    /// Logits of `rows` `[N, hidden]` final-norm hidden states through the output head.
    pub(crate) fn project_rows(&self, rows: &Array) -> Result<Array> {
        self.head.forward(rows)
    }

    fn run_hidden_tokens_with_dflash_capture(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&token| token < self.vocab as u32),
            "Qwen token batch is empty or outside vocabulary"
        );
        let time = i32::try_from(tokens.len())?;
        ensure!(
            self.offset + time <= self.context_limit,
            "Qwen context is full"
        );
        let ids = tokens.iter().map(|&token| token as i32).collect::<Vec<_>>();
        let id = Array::from_i32(&ids, &[1, time])?;
        let mut hidden = self.embeddings.take(&id, 0)?;
        let family = self.dflash_family().context("unsupported DFlash target")?;
        let capture_layers = family.captures();
        let mut captured = Vec::with_capacity(capture_layers.len());
        let layer_count = self.layers.len();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            hidden = layer.forward(&hidden)?;
            if crate::contracts::pipeline_layer(
                index,
                layer_count,
                self.pipeline,
                self.pipeline_stride,
            ) {
                Array::async_eval_all(&[&hidden])?;
            }
            if capture_layers.contains(&index) {
                captured.push(hidden.try_clone()?);
            }
        }
        ensure!(
            captured.len() == capture_layers.len(),
            "Qwen model is missing DFlash capture layers"
        );
        let capture = Array::concatenate(&captured.iter().collect::<Vec<_>>(), 2)?
            .reshape(&[time, family.target_hidden() as i32])?
            .astype(Dtype::BFloat16)?;
        let normalized = hidden
            .slice(1, time - 1, time)?
            .rms_norm(&self.norm, self.eps)?;
        Ok((normalized, capture))
    }

    /// Q27D-21: TensorOps mode (not bit-exact) runs verification blocks as one activation.
    fn block_verification(&self, rows: usize) -> Result<bool> {
        Ok(self.dense_block
            && crate::linear::dense_tensor_block_enabled()
            && rows >= 2
            && crate::linear::dense_tensor_rows_threshold()?
                .is_some_and(|first| rows as i32 >= first))
    }

    /// Returns the last-layer hidden `[1, M, H]` and the captured layer outputs.
    fn run_hidden_block(
        &mut self,
        hidden: Array,
        retain_history: bool,
        capture: &[usize],
    ) -> Result<(Array, Vec<Array>)> {
        let mut hidden = hidden;
        let mut captured = Vec::with_capacity(capture.len());
        let layer_count = self.layers.len();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            hidden = layer.forward_verification_block(&hidden, retain_history)?;
            if crate::contracts::pipeline_layer(
                index,
                layer_count,
                self.pipeline,
                self.pipeline_stride,
            ) {
                Array::async_eval_all(&[&hidden])?;
            }
            if capture.contains(&index) {
                captured.push(hidden.try_clone()?);
            }
        }
        Ok((hidden, captured))
    }

    fn block_embeddings(&self, tokens: &[u32]) -> Result<Array> {
        let ids = tokens.iter().map(|&token| token as i32).collect::<Vec<_>>();
        self.embeddings
            .take(&Array::from_i32(&ids, &[1, i32::try_from(ids.len())?])?, 0)
    }

    fn run_hidden_tokens_layer_major(&mut self, tokens: &[u32]) -> Result<Array> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&token| token < self.vocab as u32),
            "Qwen token batch is empty or outside vocabulary"
        );
        let time = i32::try_from(tokens.len())?;
        ensure!(
            self.offset + time <= self.context_limit,
            "Qwen context is full"
        );
        if self.block_verification(tokens.len())? {
            let embedded = self.block_embeddings(tokens)?;
            let (hidden, _) = self.run_hidden_block(embedded, false, &[])?;
            return hidden.rms_norm(&self.norm, self.eps);
        }
        let mut hidden = tokens
            .iter()
            .map(|&token| {
                let id = Array::from_i32(&[token as i32], &[1, 1])?;
                self.embeddings.take(&id, 0)
            })
            .collect::<Result<Vec<_>>>()?;
        let layer_count = self.layers.len();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            layer.forward_verification(&mut hidden)?;
            if crate::contracts::pipeline_layer(
                index,
                layer_count,
                self.pipeline,
                self.pipeline_stride,
            ) {
                Array::async_eval_all(&hidden.iter().collect::<Vec<_>>())?;
            }
        }
        let normalized = hidden
            .into_iter()
            .map(|value| value.rms_norm(&self.norm, self.eps))
            .collect::<Result<Vec<_>>>()?;
        Array::concatenate(&normalized.iter().collect::<Vec<_>>(), 1)
    }

    fn run_hidden_tokens_layer_major_captured(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&token| token < self.vocab as u32),
            "Qwen token batch is empty or outside vocabulary"
        );
        let time = i32::try_from(tokens.len())?;
        ensure!(
            self.offset + time <= self.context_limit,
            "Qwen context is full"
        );
        if self.block_verification(tokens.len())? {
            let family = self.dflash_family().context("unsupported DFlash target")?;
            let embedded = self.block_embeddings(tokens)?;
            let (hidden, captured) = self.run_hidden_block(embedded, true, family.captures())?;
            ensure!(
                captured.len() == family.captures().len(),
                "Qwen model is missing DFlash capture layers"
            );
            let capture = Array::concatenate(&captured.iter().collect::<Vec<_>>(), 2)?
                .reshape(&[time, family.target_hidden() as i32])?
                .astype(Dtype::BFloat16)?;
            return Ok((hidden.rms_norm(&self.norm, self.eps)?, capture));
        }
        let mut hidden = tokens
            .iter()
            .map(|&token| {
                let id = Array::from_i32(&[token as i32], &[1, 1])?;
                self.embeddings.take(&id, 0)
            })
            .collect::<Result<Vec<_>>>()?;
        let family = self.dflash_family().context("unsupported DFlash target")?;
        let capture_layers = family.captures();
        let mut captured = Vec::with_capacity(capture_layers.len());
        let layer_count = self.layers.len();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            layer.forward_verification_dflash(&mut hidden)?;
            if crate::contracts::pipeline_layer(
                index,
                layer_count,
                self.pipeline,
                self.pipeline_stride,
            ) {
                Array::async_eval_all(&hidden.iter().collect::<Vec<_>>())?;
            }
            if capture_layers.contains(&index) {
                captured.push(Array::concatenate(&hidden.iter().collect::<Vec<_>>(), 1)?);
            }
        }
        ensure!(
            captured.len() == capture_layers.len(),
            "Qwen model is missing DFlash capture layers"
        );
        let capture = Array::concatenate(&captured.iter().collect::<Vec<_>>(), 2)?
            .reshape(&[time, family.target_hidden() as i32])?
            .astype(Dtype::BFloat16)?;
        let normalized = hidden
            .into_iter()
            .map(|value| value.rms_norm(&self.norm, self.eps))
            .collect::<Result<Vec<_>>>()?;
        Ok((
            Array::concatenate(&normalized.iter().collect::<Vec<_>>(), 1)?,
            capture,
        ))
    }

    pub fn context_limit(&self) -> i32 {
        self.context_limit
    }

    /// F16 upper bound: GDN is fixed, full-attention KV grows with tokens.
    pub fn context_memory_profile(&self) -> Result<serde_json::Value> {
        let tensor = |shape: &[i32], item| {
            crate::contracts::array_bytes(shape, item).context("context profile size overflow")
        };
        let mut fixed = tensor(&[self.mtp_layout.hidden_size], 2)?;
        let mut per_token = 0usize;
        for layer in &self.layers {
            match layer {
                Layer::Linear(layer) => {
                    let a = &layer.attention;
                    let conv_dims = i32::try_from(
                        tensor(&[a.key_heads, a.key_dim], 2)?
                            .checked_add(tensor(&[a.value_heads, a.value_dim], 1)?)
                            .context("conv dimensions overflow")?,
                    )?;
                    let recurrent = tensor(&[a.value_heads, a.value_dim, a.key_dim], 4)?;
                    let conv = tensor(&[a.conv_length - 1, conv_dims], 2)?;
                    fixed = fixed
                        .checked_add(recurrent)
                        .and_then(|n| n.checked_add(conv))
                        .context("fixed cache size overflow")?;
                }
                Layer::Attention(layer) => {
                    let a = &layer.attention;
                    per_token = per_token
                        .checked_add(tensor(&[a.kv_heads, a.head_dim], 4)?)
                        .context("KV context size overflow")?;
                }
            }
        }
        let draft_per_token = self
            .mtp_layout
            .managed_head(self.layers.len())
            .map(|_| {
                tensor(
                    &[
                        self.mtp_layout.num_key_value_heads,
                        self.mtp_layout.head_dim,
                    ],
                    4,
                )
            })
            .transpose()?;
        Ok(
            serde_json::json!({"fixed_bytes":fixed,"draft_bytes_per_token":draft_per_token,
                "layers":[{"bytes_per_token":per_token,"step":1,"max_tokens":null}]}),
        )
    }

    pub(crate) fn mtp_projection_path(
        &self,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<Option<std::path::PathBuf>> {
        self.mtp_projection_source
            .as_ref()
            .map(|source| crate::mtp_projection::prepare(source, cancelled))
            .transpose()
    }

    pub fn mtp_layout(&self) -> &crate::mtp::Layout {
        &self.mtp_layout
    }
    pub fn mtp_hidden(&self) -> Result<&Array> {
        self.last_hidden
            .as_ref()
            .context("MTP target hidden is unavailable")
    }
    pub fn set_mtp_hidden(&mut self, hidden: Array) -> Result<()> {
        ensure!(
            hidden.shape() == [1, 1, self.mtp_layout.hidden_size],
            "invalid MTP target hidden"
        );
        self.last_hidden = Some(hidden);
        Ok(())
    }
    pub fn mtp_embeddings(&self, tokens: &[u32]) -> Result<Array> {
        ensure!(
            !tokens.is_empty() && tokens.iter().all(|&id| id < self.vocab as u32),
            "invalid MTP token IDs"
        );
        let ids = tokens.iter().map(|&id| id as i32).collect::<Vec<_>>();
        self.embeddings
            .take(&Array::from_i32(&ids, &[1, i32::try_from(ids.len())?])?, 0)
    }
    /// The trunk's final norm applied to an MTP seed (post-norm wiring, the default).
    pub(crate) fn mtp_final_norm(&self, hidden: &Array) -> Result<Array> {
        hidden.rms_norm(&self.norm, self.eps)
    }
    pub fn mtp_logits(&self, normalized: &Array) -> Result<Array> {
        self.head.forward(normalized)
    }

    /// Internal draft IDs come from an argmax over this target's vocabulary.
    /// Keeping them on device avoids one CPU synchronization per draft depth.
    pub(crate) fn mtp_embedding_ids(&self, ids: &Array) -> Result<Array> {
        ensure!(ids.shape() == [1, 1], "invalid MTP device token shape");
        self.embeddings.take(ids, 0)
    }

    /// Return pre-final-norm residuals without re-running the trunk. Used to
    /// prefill the MTP cache with real target positions, including long prompts.
    pub fn forward_mtp(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        let result = (|| {
            ensure!(
                !tokens.is_empty() && tokens.iter().all(|&t| t < self.vocab as u32),
                "invalid MTP prefill tokens"
            );
            let time = i32::try_from(tokens.len())?;
            ensure!(
                time <= self.context_limit - self.offset,
                "MTP target context is full"
            );
            // Match the ordinary bridge's short-prefill execution shapes.
            // A different batch shape can otherwise change floating rounding.
            if time < 24 {
                let (&last, prefix) = tokens.split_last().unwrap();
                let mut raw = Vec::with_capacity(tokens.len());
                for &token in prefix {
                    self.run_hidden_tokens(&[token], false)?.0.eval()?;
                    self.offset += 1;
                    raw.push(self.mtp_hidden()?.try_clone()?);
                }
                let output = self.forward(last)?;
                raw.push(self.mtp_hidden()?.try_clone()?);
                let raw = Array::concatenate(&raw.iter().collect::<Vec<_>>(), 1)?;
                return Ok((output, raw));
            }
            let mut raw = self.mtp_embeddings(tokens)?;
            let layer_count = self.layers.len();
            for (index, layer) in self.layers.iter_mut().enumerate() {
                raw = layer.forward(&raw)?;
                if crate::contracts::pipeline_layer(
                    index,
                    layer_count,
                    self.mtp_pipeline,
                    self.pipeline_stride,
                ) {
                    Array::async_eval_all(&[&raw])?;
                }
            }
            let last = raw.slice(1, time - 1, time)?;
            let logits = self.head.forward(&last.rms_norm(&self.norm, self.eps)?)?;
            logits.eval()?;
            self.last_hidden = Some(last);
            self.offset += time;
            Ok((logits, raw))
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }

    pub fn verify_mtp(&mut self, tokens: &[u32]) -> Result<(Array, Array)> {
        let result = (|| {
            ensure!(
                (1..=8).contains(&tokens.len()) && tokens.iter().all(|&t| t < self.vocab as u32),
                "invalid MTP verification tokens"
            );
            let time = i32::try_from(tokens.len())?;
            ensure!(
                time <= self.context_limit - self.offset,
                "MTP verification exceeds context"
            );
            if self.block_verification(tokens.len())? {
                let embedded = self.mtp_embeddings(tokens)?;
                let (raw, _) = self.run_hidden_block(embedded, true, &[])?;
                let logits = self.head.forward(&raw.rms_norm(&self.norm, self.eps)?)?;
                logits.eval()?;
                self.offset += time;
                return Ok((logits, raw));
            }
            let mut values = tokens
                .iter()
                .map(|&t| self.mtp_embeddings(&[t]))
                .collect::<Result<Vec<_>>>()?;
            let layer_count = self.layers.len();
            for (index, layer) in self.layers.iter_mut().enumerate() {
                layer.forward_verification_dflash(&mut values)?;
                if crate::contracts::pipeline_layer(
                    index,
                    layer_count,
                    self.mtp_pipeline,
                    self.pipeline_stride,
                ) {
                    Array::async_eval_all(&values.iter().collect::<Vec<_>>())?;
                }
            }
            let raw = Array::concatenate(&values.iter().collect::<Vec<_>>(), 1)?;
            let normalized = values
                .iter()
                .map(|value| value.rms_norm(&self.norm, self.eps))
                .collect::<Result<Vec<_>>>()?;
            let logits = self.head.forward(&Array::concatenate(
                &normalized.iter().collect::<Vec<_>>(),
                1,
            )?)?;
            #[cfg(test)]
            crate::mtp::cycle_trace::mark("verify_graph");
            logits.eval()?;
            self.offset += time;
            Ok((logits, raw))
        })();
        if result.is_err() {
            self.reset();
        }
        result
    }

    pub fn offset(&self) -> i32 {
        self.offset
    }

    pub fn dflash_family(&self) -> Option<crate::dflash::Family> {
        let family = crate::dflash::Family::from_target(&self.mtp_layout, self.layers.len())?;
        (self.embeddings.shape() == [248_320, family.hidden() as i32]
            && self
                .layers
                .iter()
                .enumerate()
                .all(|(index, layer)| matches!(layer, Layer::Attention(_)) == (index % 4 == 3)))
        .then_some(family)
    }

    pub fn commit_dflash_verification(&mut self, retained: usize, total: usize) -> Result<()> {
        ensure!(
            retained > 0 && retained <= total && total <= 8,
            "invalid DFlash verification commit"
        );
        let retained = i32::try_from(retained)?;
        let total = i32::try_from(total)?;
        if let Err(error) = self
            .layers
            .iter_mut()
            .try_for_each(|layer| layer.commit_verification_prefix(retained, total))
        {
            self.reset();
            return Err(error.context("DFlash selective commit failed; model state was reset"));
        }
        self.offset -= total - retained;
        Ok(())
    }

    /// Q27D-37: whether tree verification is available (dense 27B in TensorOps block mode).
    pub fn supports_tree_verification(&self) -> Result<bool> {
        Ok(self.dense_block && kv_inplace_enabled() && self.block_verification(8)?)
    }

    /// Q27D-37: verify a DFlash2 tree; returns the logits of every row and the captured
    /// target features of every row. The committed state is untouched until
    /// [`Self::commit_dflash_tree`].
    pub fn verify_tree_with_dflash_capture(
        &mut self,
        tree: &crate::speculative::DraftTree,
    ) -> Result<(Array, Array)> {
        let result: Result<(Array, Array)> = (|| {
            ensure!(
                self.supports_tree_verification()?,
                "tree verification is unavailable"
            );
            ensure!(
                tree.tokens.iter().all(|&token| token < self.vocab as u32),
                "tree token outside vocabulary"
            );
            let rows = i32::try_from(tree.rows())?;
            ensure!(
                self.offset + rows <= self.context_limit,
                "Qwen context is full"
            );
            let plan = TreePlan::new(tree, self.offset)?;
            let family = self.dflash_family().context("unsupported DFlash target")?;
            let capture_layers = family.captures();
            let mut hidden = self.block_embeddings(&tree.tokens)?;
            let mut captured = Vec::with_capacity(capture_layers.len());
            let layer_count = self.layers.len();
            for (index, layer) in self.layers.iter_mut().enumerate() {
                hidden = layer.forward_verification_tree(&hidden, &plan)?;
                if crate::contracts::pipeline_layer(
                    index,
                    layer_count,
                    self.pipeline,
                    self.pipeline_stride,
                ) {
                    Array::async_eval_all(&[&hidden])?;
                }
                if capture_layers.contains(&index) {
                    captured.push(hidden.try_clone()?);
                }
            }
            ensure!(
                captured.len() == capture_layers.len(),
                "Qwen model is missing DFlash capture layers"
            );
            let capture = Array::concatenate(&captured.iter().collect::<Vec<_>>(), 2)?
                .reshape(&[rows, family.target_hidden() as i32])?
                .astype(Dtype::BFloat16)?;
            let output = self.head.forward(&hidden.rms_norm(&self.norm, self.eps)?)?;
            output.eval()?;
            capture.eval()?;
            self.offset += rows;
            Ok((output, capture))
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("Qwen tree verification failed; its cache was reset")
    }

    /// Q27D-46 (tests): build the lazy tree-verification graph without evaluating it.
    #[cfg(test)]
    pub(crate) fn build_tree_graph_for_test(
        &mut self,
        tree: &crate::speculative::DraftTree,
    ) -> Result<Array> {
        let plan = TreePlan::new(tree, self.offset)?;
        let mut hidden = self.block_embeddings(&tree.tokens)?;
        for layer in &mut self.layers {
            hidden = layer.forward_verification_tree(&hidden, &plan)?;
        }
        self.head.forward(&hidden.rms_norm(&self.norm, self.eps)?)
    }

    /// Q27D-37: keep the accepted root path `accepted` (rows, root first) of the pending tree.
    pub fn commit_dflash_tree(
        &mut self,
        tree: &crate::speculative::DraftTree,
        accepted: &[usize],
    ) -> Result<()> {
        let result: Result<()> = (|| {
            let paths = tree.paths();
            let path = paths
                .iter()
                .position(|path| path.starts_with(accepted))
                .context("accepted rows are not a root path of the tree")?;
            let retained = i32::try_from(accepted.len())?;
            let rows = i32::try_from(tree.rows())?;
            ensure!(retained >= 1 && retained <= rows, "invalid tree commit");
            let mut gathered = Vec::new();
            for layer in &mut self.layers {
                if let Layer::Attention(layer) = layer {
                    gathered.push(layer.attention.tree_commit_gather(accepted)?);
                }
            }
            let pending = gathered
                .iter()
                .flatten()
                .flat_map(|(keys, values)| [keys, values])
                .collect::<Vec<_>>();
            if !pending.is_empty() {
                Array::async_eval_all(&pending)?;
                for value in &pending {
                    value.eval()?;
                }
            }
            let mut gathered = gathered.into_iter();
            for layer in &mut self.layers {
                match layer {
                    Layer::Attention(layer) => layer.attention.tree_commit_finish(
                        retained,
                        gathered.next().context("missing gathered attention rows")?,
                    )?,
                    Layer::Linear(layer) => {
                        layer.attention.commit_verification_tree(path, retained)?
                    }
                }
            }
            self.offset -= rows - retained;
            Ok(())
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("DFlash tree commit failed; model state was reset")
    }

    pub fn snapshot(&self) -> Result<QwenSnapshot> {
        Ok(QwenSnapshot {
            offset: self.offset,
            last_hidden: self.last_hidden.clone(),
            layers: self
                .layers
                .iter()
                .map(Layer::snapshot)
                .collect::<Result<_>>()?,
        })
    }

    pub fn restore(&mut self, snapshot: QwenSnapshot) -> Result<()> {
        ensure!(
            snapshot.offset >= 0
                && snapshot.offset <= self.context_limit
                && snapshot.layers.len() == self.layers.len(),
            "Qwen snapshot does not match the model"
        );
        ensure!(
            self.layers
                .iter()
                .zip(&snapshot.layers)
                .all(|(layer, state)| matches!(
                    (layer, state),
                    (Layer::Linear(_), LayerSnapshot::Linear { .. })
                        | (Layer::Attention(_), LayerSnapshot::Attention { .. })
                )),
            "Qwen snapshot layer types do not match the model"
        );
        if let Err(error) = self
            .layers
            .iter_mut()
            .zip(snapshot.layers)
            .try_for_each(|(layer, state)| layer.restore(state))
        {
            self.reset();
            return Err(error.context("invalid Qwen snapshot; model state was reset"));
        }
        self.offset = snapshot.offset;
        self.last_hidden = snapshot.last_hidden;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.last_hidden = None;
        for layer in &mut self.layers {
            layer.reset();
        }
    }
}

impl LinearLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        checkpoint: &Checkpoint,
        index: usize,
        hidden: i32,
        key_heads: i32,
        value_heads: i32,
        key_dim: i32,
        value_dim: i32,
        conv_length: i32,
        expert_hidden: i32,
        num_experts: i32,
        top_k: usize,
        eps: f32,
    ) -> Result<Self> {
        let prefix = format!("model.language_model.layers.{index}");
        Ok(Self {
            replay: None,
            replay_enabled: false,
            input_norm: sanitized_norm(
                checkpoint,
                &format!("{prefix}.input_layernorm.weight"),
                &[hidden],
            )?,
            post_norm: sanitized_norm(
                checkpoint,
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[hidden],
            )?,
            attention: GatedDelta::load(
                checkpoint,
                &format!("{prefix}.linear_attn"),
                hidden,
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                conv_length,
                eps,
            )?,
            mlp: Mlp::load(
                checkpoint,
                &format!("{prefix}.mlp"),
                hidden,
                expert_hidden,
                num_experts,
                top_k,
            )?,
            hidden,
            eps,
        })
    }

    pub fn set_state(&mut self, conv: Option<Array>, recurrent: Option<Array>) -> Result<()> {
        self.attention.set_state(conv, recurrent)
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let g = &self.attention;
        let shape = [
            *x.shape().get(1).unwrap_or(&0),
            self.hidden,
            g.key_heads,
            g.value_heads,
            g.key_dim,
            g.value_dim,
        ];
        if x.shape() == [1, 1, self.hidden]
            && crate::qwen35_config::replay_gdn_shape(
                shape,
                matches!(self.mlp, Mlp::Moe(_)),
                self.replay_enabled,
            )
            && let (Some(conv), Some(state)) = (&g.conv_state, &g.recurrent_state)
        {
            let conv = conv.try_clone()?;
            let state = state.try_clone()?;
            if let Some(plan) = &self.replay {
                let mut outputs = plan.apply(&[x, &conv, &state])?;
                let recurrent = outputs.pop().context("missing replay state")?;
                let conv = outputs.pop().context("missing replay convolution")?;
                let output = outputs.pop().context("missing replay hidden")?;
                ensure!(outputs.is_empty(), "unexpected replay outputs");
                self.attention.set_state(Some(conv), Some(recurrent))?;
                return Ok(output);
            }
            let output = self.run(x, false)?.0;
            let (next_conv, next_state) = self.attention.states()?;
            self.replay = Some(GraphReplay::capture(
                &[x, &conv, &state],
                &[&output, next_conv, next_state],
            )?);
            return Ok(output);
        }
        Ok(self.run(x, false)?.0)
    }

    fn forward_verification(&mut self, values: &mut [Array]) -> Result<()> {
        self.forward_verification_impl(values, false)
    }

    fn forward_verification_dflash(&mut self, values: &mut [Array]) -> Result<()> {
        self.forward_verification_impl(values, true)
    }

    fn forward_verification_impl(
        &mut self,
        values: &mut [Array],
        retain_history: bool,
    ) -> Result<()> {
        let normalized = values
            .iter()
            .map(|value| value.rms_norm(&self.input_norm, self.eps))
            .collect::<Result<Vec<_>>>()?;
        let normalized = Array::concatenate(&normalized.iter().collect::<Vec<_>>(), 1)?;
        let attention = if retain_history {
            self.attention.forward_verification_dflash(&normalized)?
        } else {
            self.attention.forward_verification(&normalized)?
        };
        let mut residuals = Vec::with_capacity(values.len());
        let mut posts = Vec::with_capacity(values.len());
        for (time, value) in values.iter_mut().enumerate() {
            let (hidden, post) = post_attention_norm(
                value,
                &attention.slice(1, time as i32, time as i32 + 1)?,
                &self.post_norm,
                self.eps,
            )?;
            posts.push(post);
            residuals.push(hidden);
        }
        let mlp = self.mlp.forward_verification(&posts, self.hidden)?;
        for ((value, hidden), output) in values.iter_mut().zip(residuals).zip(mlp) {
            *value = hidden.add(&output)?;
        }
        Ok(())
    }

    fn commit_verification_prefix(&mut self, retained: i32, total: i32) -> Result<()> {
        self.attention.commit_verification_prefix(retained, total)
    }

    pub fn trace(&mut self, x: &Array) -> Result<(Array, Vec<Array>)> {
        self.run(x, true)
    }

    fn run(&mut self, x: &Array, trace: bool) -> Result<(Array, Vec<Array>)> {
        let time = *x
            .shape()
            .get(1)
            .context("Qwen layer input must have time")?;
        ensure!(
            x.shape() == [1, time, self.hidden] && time > 0,
            "invalid Qwen layer input"
        );
        let normalized = x.rms_norm(&self.input_norm, self.eps)?;
        let (attention, inner) = if trace {
            self.attention.trace(&normalized)?
        } else {
            (self.attention.forward(&normalized)?, Vec::new())
        };
        let (hidden, post) = post_attention_norm(x, &attention, &self.post_norm, self.eps)?;
        let mlp = self.mlp.forward(&post.reshape(&[time, self.hidden])?)?;
        let mlp = mlp.reshape(&[1, time, self.hidden])?;
        let output = hidden.add(&mlp)?;
        let values = if trace {
            let mut values = vec![normalized];
            values.extend(inner);
            values.extend([hidden, post, mlp, output.try_clone()?]);
            values
        } else {
            Vec::new()
        };
        Ok((output, values))
    }

    pub fn states(&self) -> Result<(&Array, &Array)> {
        self.attention.states()
    }

    /// Non-trace mixer half of [`Self::run`]: input norm, GDN and post norm.
    fn mix(&mut self, x: &Array) -> Result<(Array, Array)> {
        let time = *x
            .shape()
            .get(1)
            .context("Qwen layer input must have time")?;
        ensure!(
            x.shape() == [1, time, self.hidden] && time > 0,
            "invalid Qwen layer input"
        );
        let normalized = x.rms_norm(&self.input_norm, self.eps)?;
        let attention = self.attention.forward(&normalized)?;
        post_attention_norm(x, &attention, &self.post_norm, self.eps)
    }

    /// Row-wise MLP half of [`Self::run`].
    fn finish(&self, hidden: &Array, post: &Array) -> Result<Array> {
        let time = *hidden
            .shape()
            .get(1)
            .context("Qwen layer residual must have time")?;
        let mlp = self.mlp.forward(&post.reshape(&[time, self.hidden])?)?;
        hidden.add(&mlp.reshape(&[1, time, self.hidden])?)
    }

    fn reset(&mut self) {
        self.replay = None;
        self.attention.reset();
    }
}

impl GatedDelta {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        checkpoint: &Checkpoint,
        prefix: &str,
        hidden: i32,
        key_heads: i32,
        value_heads: i32,
        key_dim: i32,
        value_dim: i32,
        conv_length: i32,
        eps: f32,
    ) -> Result<Self> {
        let [_keys, values, conv_dims] =
            crate::qwen35_config::gated_delta_widths(key_heads, value_heads, key_dim, value_dim)
                .context("invalid or overflowing Qwen Gated DeltaNet projection widths")?;
        ensure!(
            hidden > 0 && conv_length > 0 && eps.is_finite() && eps > 0.,
            "invalid Qwen Gated DeltaNet dimensions"
        );
        let weight = half_weight(
            checkpoint,
            &format!("{prefix}.conv1d.weight"),
            Some(&[conv_dims, 1, conv_length]),
        )?
        .transpose(&[0, 2, 1])?;
        weight.eval()?;
        let a_log =
            checkpoint_array(checkpoint, &format!("{prefix}.A_log"))?.astype(Dtype::Float32)?;
        let dt_bias = half_weight(
            checkpoint,
            &format!("{prefix}.dt_bias"),
            Some(&[value_heads]),
        )?;
        a_log.eval()?;
        let inputs = ProjectionBundle::load(
            checkpoint,
            hidden,
            vec![
                (format!("{prefix}.in_proj_qkv"), conv_dims),
                (format!("{prefix}.in_proj_z"), values),
            ],
        )?;
        let mia = checkpoint.model_type == "qwen4_moe"
            && prefix.starts_with("model.language_model.layers.")
            && prefix.ends_with(".linear_attn")
            && checkpoint.tensors.contains_key("lm_head.mul1")
            && matches!(&inputs, ProjectionBundle::Grouped(g) if g.mia_gdn_geometry())
            && crate::array::is_m5_gpu()?;
        Ok(Self {
            inputs,
            mia_group_prefill: mia
                && std::env::var("TRELLIS_MIA_PREFILL_GDN").as_deref() == Ok("1"),
            mia_tail_prefill: mia
                && std::env::var("TRELLIS_MIA_PREFILL_GDN_TAIL").as_deref() == Ok("1"),
            #[cfg(test)]
            mia_prefill_qualified: mia,
            b: Projection::load(
                checkpoint,
                &format!("{prefix}.in_proj_b"),
                hidden,
                value_heads,
                false,
            )?,
            a: Projection::load(
                checkpoint,
                &format!("{prefix}.in_proj_a"),
                hidden,
                value_heads,
                false,
            )?,
            output: Projection::load(
                checkpoint,
                &format!("{prefix}.out_proj"),
                values,
                hidden,
                false,
            )?,
            conv_weight: weight,
            norm: half_weight(
                checkpoint,
                &format!("{prefix}.norm.weight"),
                Some(&[value_dim]),
            )?,
            a_log,
            dt_bias,
            conv_state: None,
            recurrent_state: None,
            verification_conv_input: None,
            verification_recurrent_tape: None,
            verification_tree: None,
            hidden,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_length,
            eps,
            sigmoid_output_gate: false,
            prompt_glue: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_mia_prefill_for_test(&mut self, group: bool, tail: bool) -> Result<()> {
        ensure!(self.mia_prefill_qualified, "not a compatible Mia v2 GDN");
        self.mia_group_prefill = group;
        self.mia_tail_prefill = tail;
        Ok(())
    }

    pub(crate) fn prefill_inputs(&self, x: &Array, time: i32, trace: bool) -> Result<Vec<Array>> {
        if self.mia_group_prefill
            && time == 512
            && !trace
            && let ProjectionBundle::Grouped(g) = &self.inputs
            && let Some(outputs) = g.mia_gdn_prefill(x)?
        {
            #[cfg(test)]
            MIA_GDN_HITS.with(|v| v.set((v.get().0 + 1, v.get().1)));
            return Ok(outputs);
        }
        self.inputs.forward(x)
    }

    /// Gate the normalized output with `sigmoid(z)` (Qwen4) instead of `silu(z)`.
    pub(crate) fn with_sigmoid_output_gate(mut self) -> Self {
        self.sigmoid_output_gate = true;
        self
    }

    /// SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE: fuses the prompt-chunk glue for inputs of
    /// exactly `rows` rows (one compiled kernel variant; other lengths keep the MLX chains).
    pub(crate) fn with_prompt_glue(mut self, rows: Option<i32>) -> Self {
        self.prompt_glue = rows.filter(|&rows| rows > 8);
        self
    }

    #[cfg(test)]
    pub(crate) fn set_prompt_glue(&mut self, rows: Option<i32>) {
        self.prompt_glue = rows.filter(|&rows| rows > 8);
    }

    /// `act(z) * normalized` in FP32, returned in `z`'s dtype.
    fn output_gate(&self, z: &Array, normalized: &Array) -> Result<Array> {
        if self.sigmoid_output_gate
            && self.prompt_glue.is_some()
            && self.prompt_glue == z.shape().get(1).copied()
            && gated_delta::sigmoid_gate_ready(z, normalized)
        {
            return gated_delta::sigmoid_gate(z, normalized);
        }
        if self.sigmoid_output_gate {
            normalized
                .astype(Dtype::Float32)?
                .mul(&z.astype(Dtype::Float32)?.sigmoid()?)?
                .astype(z.dtype())
        } else {
            z.precise_swiglu(normalized)
        }
    }

    pub fn set_state(&mut self, conv: Option<Array>, recurrent: Option<Array>) -> Result<()> {
        let conv_dims = 2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim;
        ensure!(
            conv.as_ref().is_none_or(|x| {
                x.shape() == [1, self.conv_length - 1, conv_dims] && x.dtype() == Dtype::Float16
            }),
            "invalid convolution state"
        );
        ensure!(
            recurrent.as_ref().is_none_or(|x| {
                x.shape() == [1, self.value_heads, self.value_dim, self.key_dim]
                    && x.dtype() == Dtype::Float32
            }),
            "invalid recurrent state"
        );
        self.conv_state = conv;
        self.recurrent_state = recurrent;
        self.verification_conv_input = None;
        self.verification_recurrent_tape = None;
        self.verification_tree = None;
        Ok(())
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        self.verification_conv_input = None;
        self.verification_recurrent_tape = None;
        Ok(self.run(x, false)?.0)
    }

    fn forward_verification(&mut self, x: &Array) -> Result<Array> {
        self.forward_verification_impl(x, false)
    }

    pub(crate) fn forward_verification_dflash(&mut self, x: &Array) -> Result<Array> {
        self.forward_verification_impl(x, true)
    }

    fn prepare_recurrence_inputs(
        &mut self,
        qkv: &Array,
        time: i32,
        retain_history: bool,
        fused: bool,
    ) -> Result<(Array, Array, Array, Option<Array>)> {
        let keys = self.key_heads * self.key_dim;
        let values = self.value_heads * self.value_dim;
        let conv_dims = 2 * keys + values;
        let q_scale =
            Array::from_f16_bits(&[f16::from_f32(1.0 / self.key_dim as f32).to_bits()], &[])?;
        let k_scale = Array::from_f16_bits(
            &[f16::from_f32(1.0 / (self.key_dim as f32).sqrt()).to_bits()],
            &[],
        )?;
        let conv_state = match &self.conv_state {
            Some(state) => state.try_clone()?,
            None => Array::zeros_dtype(&[1, self.conv_length - 1, conv_dims], Dtype::Float16)?,
        };
        if fused {
            self.verification_conv_input = if retain_history {
                Some(Array::concatenate(&[&conv_state, qkv], 1)?)
            } else {
                None
            };
            let (q, k, v, state) = gated_delta::prepare_qkv(
                qkv,
                &conv_state,
                &self.conv_weight,
                &q_scale,
                &k_scale,
                self.key_heads,
                self.value_heads,
                self.key_dim,
                self.value_dim,
                self.conv_length,
            )?;
            self.conv_state = Some(state);
            return Ok((q, k, v, None));
        }
        let conv_input = Array::concatenate(&[&conv_state, qkv], 1)?;
        self.conv_state = Some(conv_input.slice(1, time, time + self.conv_length - 1)?);
        self.verification_conv_input = retain_history.then(|| conv_input.clone());
        let conv = conv_input.conv1d(&self.conv_weight, conv_dims)?.silu()?;
        let q = conv
            .slice(2, 0, keys)?
            .reshape(&[1, time, self.key_heads, self.key_dim])?
            .rms_norm_without_weight(1e-6)?
            .mul(&q_scale)?;
        let k = conv
            .slice(2, keys, 2 * keys)?
            .reshape(&[1, time, self.key_heads, self.key_dim])?
            .rms_norm_without_weight(1e-6)?
            .mul(&k_scale)?;
        let v = conv.slice(2, 2 * keys, conv_dims)?.reshape(&[
            1,
            time,
            self.value_heads,
            self.value_dim,
        ])?;
        Ok((q, k, v, Some(conv)))
    }

    fn forward_verification_impl(&mut self, x: &Array, retain_history: bool) -> Result<Array> {
        let time = *x.shape().get(1).context("Qwen GDN input must have time")?;
        ensure!(
            x.shape() == [1, time, self.hidden] && (1..=8).contains(&time),
            "invalid Qwen verification GDN input"
        );
        let values = self.value_heads * self.value_dim;
        let inputs = self.inputs.forward(x)?;
        let qkv = inputs[0].try_clone()?;
        let z = inputs[1].reshape(&[1, time, self.value_heads, self.value_dim])?;
        // Q27D-21: TensorOps mode (dense 27B, not bit-exact) projects a/b for the whole block.
        let block = self.hidden == 5120
            && self.value_heads == 48
            && crate::linear::dense_tensor_block_enabled()
            && crate::linear::dense_tensor_rows_threshold()?.is_some_and(|first| time >= first);
        let (b, a) = if retain_history && time > 1 && !block {
            let project = |projection: &Projection| -> Result<Array> {
                let rows = (0..time)
                    .map(|row| projection.forward(&x.slice(1, row, row + 1)?))
                    .collect::<Result<Vec<_>>>()?;
                Array::concatenate(&rows.iter().collect::<Vec<_>>(), 1)
            };
            (project(&self.b)?, project(&self.a)?)
        } else {
            (self.b.forward(x)?, self.a.forward(x)?)
        };
        let (q, k, v, _) = self.prepare_recurrence_inputs(&qkv, time, retain_history, true)?;
        let recurrent_state = match &self.recurrent_state {
            Some(state) => state.try_clone()?,
            None => Array::zeros_dtype(
                &[1, self.value_heads, self.value_dim, self.key_dim],
                Dtype::Float32,
            )?,
        };
        let (out, recurrent_state) = if retain_history {
            let (out, state, tape) = gated_delta::step_with_gates_tape(
                &q,
                &k,
                &v,
                &a,
                &b,
                &self.a_log,
                &self.dt_bias,
                &recurrent_state,
            )?;
            self.verification_recurrent_tape = Some(tape);
            (out, state)
        } else {
            self.verification_recurrent_tape = None;
            gated_delta::step_with_gates(
                &q,
                &k,
                &v,
                &a,
                &b,
                &self.a_log,
                &self.dt_bias,
                &recurrent_state,
            )?
        };
        self.recurrent_state = Some(recurrent_state);
        let normalized = out.rms_norm(&self.norm, self.eps)?;
        self.output.forward(
            &self
                .output_gate(&z, &normalized)?
                .reshape(&[1, time, values])?,
        )
    }

    /// Q27D-37: GDN mixer of a verification tree. Convolution and recurrence run once per
    /// root-to-leaf path from the committed state (left untouched) with the chain kernels; each
    /// row takes its output from the first path that contains it.
    fn forward_verification_tree(&mut self, x: &Array, plan: &TreePlan) -> Result<Array> {
        let rows = plan.rows;
        ensure!(
            x.shape() == [1, rows, self.hidden],
            "invalid Qwen tree verification GDN input"
        );
        let keys = self.key_heads * self.key_dim;
        let values = self.value_heads * self.value_dim;
        let conv_dims = 2 * keys + values;
        let inputs = self.inputs.forward(x)?;
        let qkv = inputs[0].try_clone()?;
        let z = inputs[1].reshape(&[1, rows, self.value_heads, self.value_dim])?;
        let (b, a) = (self.b.forward(x)?, self.a.forward(x)?);
        let q_scale =
            Array::from_f16_bits(&[f16::from_f32(1.0 / self.key_dim as f32).to_bits()], &[])?;
        let k_scale = Array::from_f16_bits(
            &[f16::from_f32(1.0 / (self.key_dim as f32).sqrt()).to_bits()],
            &[],
        )?;
        let conv_state = match &self.conv_state {
            Some(state) => state.try_clone()?,
            None => Array::zeros_dtype(&[1, self.conv_length - 1, conv_dims], Dtype::Float16)?,
        };
        let recurrent_state = match &self.recurrent_state {
            Some(state) => state.try_clone()?,
            None => Array::zeros_dtype(
                &[1, self.value_heads, self.value_dim, self.key_dim],
                Dtype::Float32,
            )?,
        };
        if plan.batched_gdn {
            let paths = i32::try_from(plan.path_indices.len())?;
            let padded = plan.padded;
            let qkv_batch = qkv
                .take(&plan.padded_indices, 1)?
                .reshape(&[paths, padded, conv_dims])?;
            let (q, k, v, _) = gated_delta::prepare_qkv(
                &qkv_batch,
                &conv_state,
                &self.conv_weight,
                &q_scale,
                &k_scale,
                self.key_heads,
                self.value_heads,
                self.key_dim,
                self.value_dim,
                self.conv_length,
            )?;
            let gates = |values: &Array| -> Result<Array> {
                values
                    .take(&plan.padded_indices, 1)?
                    .reshape(&[paths, padded, self.value_heads])
            };
            let (out, tape) = gated_delta::step_with_gates_tape_shared(
                &q,
                &k,
                &v,
                &gates(&a)?,
                &gates(&b)?,
                &self.a_log,
                &self.dt_bias,
                &recurrent_state,
            )?;
            let records = (0..paths)
                .map(|path| -> Result<(Array, gated_delta::RecurrentTape)> {
                    let conv_input = Array::concatenate(
                        &[&conv_state, &qkv_batch.slice(0, path, path + 1)?],
                        1,
                    )?;
                    Ok((conv_input, tape.member(path)?))
                })
                .collect::<Result<Vec<_>>>()?;
            self.verification_conv_input = None;
            self.verification_recurrent_tape = None;
            self.verification_tree = Some(records);
            let out = out
                .reshape(&[1, paths * padded, self.value_heads, self.value_dim])?
                .take(&plan.gather_padded, 1)?;
            let normalized = out.rms_norm(&self.norm, self.eps)?;
            return self.output.forward(
                &self
                    .output_gate(&z, &normalized)?
                    .reshape(&[1, rows, values])?,
            );
        }
        let mut outputs = Vec::with_capacity(plan.path_indices.len());
        let mut records = Vec::with_capacity(plan.path_indices.len());
        for indices in &plan.path_indices {
            let qkv_path = qkv.take(indices, 1)?;
            let (q, k, v, _) = gated_delta::prepare_qkv(
                &qkv_path,
                &conv_state,
                &self.conv_weight,
                &q_scale,
                &k_scale,
                self.key_heads,
                self.value_heads,
                self.key_dim,
                self.value_dim,
                self.conv_length,
            )?;
            let conv_input = Array::concatenate(&[&conv_state, &qkv_path], 1)?;
            let (out, _, tape) = gated_delta::step_with_gates_tape(
                &q,
                &k,
                &v,
                &a.take(indices, 1)?,
                &b.take(indices, 1)?,
                &self.a_log,
                &self.dt_bias,
                &recurrent_state,
            )?;
            outputs.push(out);
            records.push((conv_input, tape));
        }
        self.verification_conv_input = None;
        self.verification_recurrent_tape = None;
        self.verification_tree = Some(records);
        let out =
            Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 1)?.take(&plan.gather, 1)?;
        let normalized = out.rms_norm(&self.norm, self.eps)?;
        self.output.forward(
            &self
                .output_gate(&z, &normalized)?
                .reshape(&[1, rows, values])?,
        )
    }

    /// Q27D-37: commit the first `retained` rows of tree path `path`.
    fn commit_verification_tree(&mut self, path: usize, retained: i32) -> Result<()> {
        let mut records = self
            .verification_tree
            .take()
            .context("GDN has no pending tree verification")?;
        ensure!(path < records.len(), "invalid GDN tree path");
        let (conv_input, tape) = records.swap_remove(path);
        ensure!(
            retained > 0 && retained + self.conv_length - 1 <= conv_input.shape()[1],
            "invalid GDN tree commit"
        );
        self.conv_state = Some(conv_input.slice(1, retained, retained + self.conv_length - 1)?);
        self.recurrent_state = Some(tape.replay(retained)?);
        Ok(())
    }

    pub(crate) fn commit_verification_prefix(&mut self, retained: i32, total: i32) -> Result<()> {
        ensure!(
            retained > 0 && retained <= total && total <= 8,
            "invalid GDN verification commit"
        );
        let conv_input = self
            .verification_conv_input
            .take()
            .context("GDN has no pending DFlash convolution history")?;
        let recurrent_tape = self
            .verification_recurrent_tape
            .take()
            .context("GDN has no pending DFlash recurrent history")?;
        if retained < total {
            self.conv_state =
                Some(conv_input.slice(1, retained, retained + self.conv_length - 1)?);
            self.recurrent_state = Some(recurrent_tape.replay(retained)?);
        }
        Ok(())
    }

    pub fn trace(&mut self, x: &Array) -> Result<(Array, Vec<Array>)> {
        self.run(x, true)
    }

    fn run(&mut self, x: &Array, trace: bool) -> Result<(Array, Vec<Array>)> {
        let time = *x.shape().get(1).context("Qwen GDN input must have time")?;
        ensure!(
            x.shape() == [1, time, self.hidden] && time > 0,
            "invalid Qwen GDN input"
        );
        let values = self.value_heads * self.value_dim;
        let inputs = self.prefill_inputs(x, time, trace)?;
        let qkv = inputs[0].try_clone()?;
        let z = inputs[1].reshape(&[1, time, self.value_heads, self.value_dim])?;
        let b = self.b.forward(x)?;
        let a = self.a.forward(x)?;
        let tail = !trace
            && self.mia_tail_prefill
            && self.sigmoid_output_gate
            && self.prompt_glue == Some(512)
            && crate::contracts::mia_gdn::tail(time);
        let use_fused = !trace && (time <= 8 || self.prompt_glue == Some(time) || tail);
        let (q, k, v, conv) = self.prepare_recurrence_inputs(&qkv, time, false, use_fused)?;
        let state = match &self.recurrent_state {
            Some(state) => state.try_clone()?,
            None => Array::zeros_dtype(
                &[1, self.value_heads, self.value_dim, self.key_dim],
                Dtype::Float32,
            )?,
        };
        let (out, state, beta, softplus, g) = if time == 1 && !trace {
            let (out, state) = gated_delta::step_with_gates(
                &q,
                &k,
                &v,
                &a,
                &b,
                &self.a_log,
                &self.dt_bias,
                &state,
            )?;
            (out, state, None, None, None)
        } else {
            let beta = b.sigmoid()?;
            let zero = Array::from_f16_bits(&[0], &[])?;
            let softplus = a.add(&self.dt_bias)?.logaddexp(&zero)?;
            let g = self.a_log.exp()?.mul(&softplus)?.negative()?.exp()?;
            let (out, state) = gated_delta::step(&q, &k, &v, &g, &beta, &state)?;
            (out, state, Some(beta), Some(softplus), Some(g))
        };
        self.recurrent_state = Some(state);
        let normalized = out.rms_norm(&self.norm, self.eps)?;
        let gated = if tail {
            #[cfg(test)]
            MIA_GDN_HITS.with(|v| v.set((v.get().0, v.get().1 + 1)));
            gated_delta::sigmoid_gate(&z, &normalized)?
        } else {
            self.output_gate(&z, &normalized)?
        };
        let output = self.output.forward(&gated.reshape(&[1, time, values])?)?;
        let arrays = if trace {
            vec![
                qkv,
                z,
                a,
                b,
                conv.context("missing traced Gated DeltaNet convolution")?,
                q,
                k,
                v,
                beta.context("missing traced Gated DeltaNet beta")?,
                softplus.context("missing traced Gated DeltaNet softplus")?,
                g.context("missing traced Gated DeltaNet decay")?,
                out,
                normalized,
                gated,
                output.try_clone()?,
            ]
        } else {
            Vec::new()
        };
        Ok((output, arrays))
    }

    /// MEASURE-2026-12-06-QWEN4-MIA-GDN-DECODE-PARTS: the evaluated intermediates of `time` rows
    /// from an empty state, in the order `[x, qkv, z, a, b, q, k, v, state, out, normalized,
    /// gated]`. The layer's state is left untouched.
    #[cfg(test)]
    pub(crate) fn decode_parts_inputs(&self, x: &Array) -> Result<Vec<Array>> {
        let mut parts = vec![x.try_clone()?];
        for index in 1..12 {
            let mut part = self.decode_part(index, &parts)?;
            Array::eval_many(&part.iter().collect::<Vec<_>>())?;
            // parts 5 and 9 also return the state they write
            if matches!(index, 5 | 9) {
                part.pop();
            }
            parts.extend(part);
        }
        ensure!(parts.len() == 12, "unexpected Gated DeltaNet parts");
        Ok(parts)
    }

    /// One part of [`Self::run`] built from the evaluated intermediates of
    /// [`Self::decode_parts_inputs`]: 1 `inputs` (qkv and z), 3 `a`, 4 `b`, 5 `prepare` (q, k,
    /// v and the convolution state), 8 the empty state, 9 `step` (output and new state), 10
    /// `norm`, 11 `gate`, 12 `out`. Above 8 rows `prepare` and `step` are the MLX chains of the
    /// prompt path, as in [`Self::run`].
    #[cfg(test)]
    pub(crate) fn decode_part(&self, index: usize, parts: &[Array]) -> Result<Vec<Array>> {
        let time = parts[0].shape()[1];
        let values = self.value_heads * self.value_dim;
        let keys = self.key_heads * self.key_dim;
        let conv_dims = 2 * keys + values;
        Ok(match index {
            1 => {
                let inputs = self.inputs.forward(&parts[0])?;
                vec![
                    inputs[0].try_clone()?,
                    inputs[1].reshape(&[1, time, self.value_heads, self.value_dim])?,
                ]
            }
            2 | 6 | 7 => Vec::new(),
            3 => vec![self.a.forward(&parts[0])?],
            4 => vec![self.b.forward(&parts[0])?],
            5 => {
                let q_scale = Array::from_f16_bits(
                    &[f16::from_f32(1.0 / self.key_dim as f32).to_bits()],
                    &[],
                )?;
                let k_scale = Array::from_f16_bits(
                    &[f16::from_f32(1.0 / (self.key_dim as f32).sqrt()).to_bits()],
                    &[],
                )?;
                let conv_state =
                    Array::zeros_dtype(&[1, self.conv_length - 1, conv_dims], Dtype::Float16)?;
                if time <= 8 {
                    let (q, k, v, state) = gated_delta::prepare_qkv(
                        &parts[1],
                        &conv_state,
                        &self.conv_weight,
                        &q_scale,
                        &k_scale,
                        self.key_heads,
                        self.value_heads,
                        self.key_dim,
                        self.value_dim,
                        self.conv_length,
                    )?;
                    vec![q, k, v, state]
                } else {
                    let conv_input = Array::concatenate(&[&conv_state, &parts[1]], 1)?;
                    let state = conv_input.slice(1, time, time + self.conv_length - 1)?;
                    let conv = conv_input.conv1d(&self.conv_weight, conv_dims)?.silu()?;
                    let q = conv
                        .slice(2, 0, keys)?
                        .reshape(&[1, time, self.key_heads, self.key_dim])?
                        .rms_norm_without_weight(1e-6)?
                        .mul(&q_scale)?;
                    let k = conv
                        .slice(2, keys, 2 * keys)?
                        .reshape(&[1, time, self.key_heads, self.key_dim])?
                        .rms_norm_without_weight(1e-6)?
                        .mul(&k_scale)?;
                    let v = conv.slice(2, 2 * keys, conv_dims)?.reshape(&[
                        1,
                        time,
                        self.value_heads,
                        self.value_dim,
                    ])?;
                    vec![q, k, v, state]
                }
            }
            8 => vec![Array::zeros_dtype(
                &[1, self.value_heads, self.value_dim, self.key_dim],
                Dtype::Float32,
            )?],
            9 => {
                let (out, state) = if time == 1 {
                    gated_delta::step_with_gates(
                        &parts[5],
                        &parts[6],
                        &parts[7],
                        &parts[3],
                        &parts[4],
                        &self.a_log,
                        &self.dt_bias,
                        &parts[8],
                    )?
                } else {
                    let beta = parts[4].sigmoid()?;
                    let zero = Array::from_f16_bits(&[0], &[])?;
                    let softplus = parts[3].add(&self.dt_bias)?.logaddexp(&zero)?;
                    let g = self.a_log.exp()?.mul(&softplus)?.negative()?.exp()?;
                    gated_delta::step(&parts[5], &parts[6], &parts[7], &g, &beta, &parts[8])?
                };
                vec![out, state]
            }
            10 => vec![parts[9].rms_norm(&self.norm, self.eps)?],
            11 => vec![self.output_gate(&parts[2], &parts[10])?],
            12 => vec![
                self.output
                    .forward(&parts[11].reshape(&[1, time, values])?)?,
            ],
            _ => anyhow::bail!("unknown Gated DeltaNet decode part"),
        })
    }

    pub fn states(&self) -> Result<(&Array, &Array)> {
        Ok((
            self.conv_state
                .as_ref()
                .context("missing convolution state")?,
            self.recurrent_state
                .as_ref()
                .context("missing recurrent state")?,
        ))
    }

    pub(crate) fn reset(&mut self) {
        self.conv_state = None;
        self.recurrent_state = None;
        self.verification_conv_input = None;
        self.verification_recurrent_tape = None;
        self.verification_tree = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_partial_rotary_factor_is_copied_up_only_when_missing() {
        let mut nested = serde_json::json!({"text_config": {
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25}}});
        normalize_text_config(&mut nested);
        assert_eq!(nested["text_config"]["partial_rotary_factor"], 0.25);
        let mut both = serde_json::json!({"text_config": {"partial_rotary_factor": 0.5,
            "rope_parameters": {"partial_rotary_factor": 0.25}}});
        normalize_text_config(&mut both);
        assert_eq!(both["text_config"]["partial_rotary_factor"], 0.5);
        for mut other in [
            serde_json::json!({"text_config": {"rope_parameters": {"rope_theta": 1e7}}}),
            serde_json::json!({"text_config": {"rope_parameters": {"partial_rotary_factor": "x"}}}),
            serde_json::json!({"model_type": "qwen3_5"}),
        ] {
            let before = other.clone();
            normalize_text_config(&mut other);
            assert_eq!(other, before);
        }
    }

    #[test]
    #[ignore = "physical Qwen checkpoint: capture independent MLX oracle for the direct Metal port"]
    fn write_direct_metal_session_oracle() -> Result<()> {
        use std::io::Write;
        let root = std::path::PathBuf::from(std::env::var("MLXL3_QWEN_NATIVE_ORACLE")?);
        std::fs::create_dir(&root)?;
        std::fs::write(
            root.join("status.json"),
            br#"{"status":"in_progress","parity":false}"#,
        )?;
        let result = (|| {
            let mut model = Qwen35Moe::load(Path::new(&std::env::var("MLXL3_QWEN_TEST_MODEL")?))?;
            let mut steps = Vec::new();
            let save = |name: &str, data: &[u8]| -> Result<()> {
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(root.join(name))?
                    .write_all(data)?;
                Ok(())
            };
            for (step, token) in [248044, 1, 42, 11].into_iter().enumerate() {
                let (logits, layers) = model.trace(token)?;
                let logits = logits.to_f16_bits()?;
                ensure!(
                    logits.len() == 248320
                        && logits.iter().all(|&v| f16::from_bits(v).is_finite())
                        && layers.len() == 42,
                    "incomplete Qwen oracle"
                );
                save(
                    &format!("{step}-logits.bin"),
                    &logits
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
                for (i, layer) in layers.iter().enumerate() {
                    ensure!(
                        layer.len() == 2048 && layer.iter().all(|&v| f16::from_bits(v).is_finite()),
                        "invalid Qwen layer oracle"
                    );
                    save(
                        &format!("{step}-layer-{i}.bin"),
                        &layer
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                }
                let mut states = Vec::new();
                for (i, (name, value)) in model.state_trace()?.into_iter().enumerate() {
                    let values = value.to_f32()?;
                    ensure!(
                        !values.is_empty() && values.iter().all(|v| v.is_finite()),
                        "invalid Qwen state oracle"
                    );
                    let file = format!("{step}-state-{i}.bin");
                    save(&file, &value.to_bytes()?)?;
                    states.push(serde_json::json!({"name":name,"shape":value.shape(),"file":file,"count":values.len()}));
                }
                ensure!(states.len() == 80, "missing Qwen state oracle");
                steps.push(serde_json::json!({"token":token,"states":states}));
            }
            std::fs::write(
                root.join("manifest.json"),
                serde_json::to_vec_pretty(&steps)?,
            )?;
            Ok(())
        })();
        std::fs::write(
            root.join("status.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"status":if result.is_ok(){"captured"}else{"failed"},"parity":false,"error":result.as_ref().err().map(|e:&anyhow::Error|format!("{e:#}"))}),
            )?,
        )?;
        result
    }
    use std::time::Instant;

    fn empty_checkpoint(path: &Path) -> Checkpoint {
        Checkpoint {
            path: path.to_owned(),
            model_type: "qwen3_5".into(),
            bits: None,
            size_bytes: 0,
            modules: Vec::new(),
            tensors: std::collections::BTreeMap::new(),
        }
    }

    #[test]
    #[ignore = "physical Apple GPU; run alone, allocator override absent or 0/1 MiB"]
    fn moe_loading_bounds_allocator_cache_and_preserves_live_arrays() -> Result<()> {
        let limit = match std::env::var("MLXL3_ALLOCATOR_CACHE_MIB") {
            Ok(value) => value.parse::<u64>()?,
            Err(std::env::VarError::NotPresent) => 512,
            Err(error) => return Err(error.into()),
        } << 20;
        crate::array::set_default_cache_limit(4096 << 20)?;
        let live = Array::from_f32(&[1.25, -3.5, 0.0], &[3])?;
        live.eval()?;
        {
            let temporary = Array::zeros_dtype(&[320 * 1024 * 1024], Dtype::Float16)?;
            temporary.eval()?;
        }
        let directory = tempfile::tempdir()?;
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"text_config":{}}"#,
        )?;
        let mut checkpoint = empty_checkpoint(directory.path());
        checkpoint.model_type = "qwen3_5_moe".to_owned();
        let error = Qwen35Moe::from_checkpoint(&checkpoint)
            .err()
            .context("incomplete checkpoint accepted")?;
        assert!(error.to_string().contains("missing field"), "{error:#}");
        let next = live.add(&live)?;
        next.eval()?;
        crate::array::synchronize()?;
        assert!(crate::array::memory_stats(false)?.mlx_cache_bytes <= limit);
        assert_eq!(next.to_f32()?, [2.5, -7.0, 0.0]);
        assert_eq!(live.to_f32()?, [1.25, -3.5, 0.0]);
        Ok(())
    }

    #[test]
    fn invalid_config_is_rejected_before_weight_loading() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let checkpoint = empty_checkpoint(directory.path());
        let valid = serde_json::json!({
            "model_type": "qwen3_5", "text_config": {
                "hidden_size": 5120, "vocab_size": 248320,
                "num_hidden_layers": 2, "max_position_embeddings": 4096,
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "intermediate_size": 17408,
                "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.25,
                "rope_parameters": {"rope_theta": 10000000},
                "layer_types": ["full_attention", "linear_attention"],
                "tie_word_embeddings": false
            }
        });
        let load_error = |config: &serde_json::Value| -> Result<String> {
            std::fs::write(
                directory.path().join("config.json"),
                serde_json::to_vec(config)?,
            )?;
            Ok(Qwen35Moe::from_checkpoint(&checkpoint)
                .err()
                .context("empty checkpoint unexpectedly loaded")?
                .to_string())
        };
        assert!(load_error(&valid)?.contains("missing tensor"));
        for (pointer, value, expected) in [
            (
                "/text_config/rms_norm_eps",
                serde_json::json!(0),
                "numerical",
            ),
            (
                "/text_config/rms_norm_eps",
                serde_json::json!(-1),
                "numerical",
            ),
            (
                "/text_config/rope_parameters/rope_theta",
                serde_json::json!(0),
                "numerical",
            ),
            (
                "/text_config/rope_parameters/rope_theta",
                serde_json::json!(-1),
                "numerical",
            ),
            (
                "/text_config/num_attention_heads",
                serde_json::json!(i32::MAX - 3),
                "attention dimensions",
            ),
            (
                "/text_config/num_key_value_heads",
                serde_json::json!(0),
                "attention dimensions",
            ),
            (
                "/text_config/partial_rotary_factor",
                serde_json::json!(0.012),
                "attention dimensions",
            ),
            (
                "/text_config/linear_num_value_heads",
                serde_json::json!(i32::MAX - 15),
                "Gated DeltaNet dimensions",
            ),
            (
                "/text_config/linear_key_head_dim",
                serde_json::json!(64),
                "Gated DeltaNet dimensions",
            ),
            (
                "/text_config/linear_conv_kernel_dim",
                serde_json::json!(0),
                "Gated DeltaNet dimensions",
            ),
            (
                "/text_config/layer_types/0",
                serde_json::json!("unknown_attention"),
                "unsupported Qwen layer type",
            ),
        ] {
            let mut config = valid.clone();
            *config.pointer_mut(pointer).context("missing test field")? = value;
            let error = load_error(&config)?;
            assert!(error.contains(expected), "{pointer}: {error}");
        }
        let mut negative_experts = valid;
        negative_experts["text_config"]["num_experts"] = serde_json::json!(-1);
        assert!(load_error(&negative_experts)?.contains("unsupported Qwen3.5 configuration"));
        Ok(())
    }

    #[test]
    fn public_layers_reject_overflow_and_invalid_epsilon_before_weights() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let checkpoint = empty_checkpoint(directory.path());
        for (heads, kv_heads, head_dim, eps, expected) in [
            (i32::MAX, 1, 128, 1e-6, "projection widths"),
            (1, 1, i32::MAX, 1e-6, "projection widths"),
            (24, 4, 256, 0., "attention dimensions"),
            (24, 4, 256, -1., "attention dimensions"),
            (24, 4, 256, f32::INFINITY, "attention dimensions"),
            (24, 4, 256, f32::NAN, "attention dimensions"),
        ] {
            let error = Attention::load(
                &checkpoint,
                "unused",
                5120,
                heads,
                kv_heads,
                head_dim,
                64,
                1e7,
                eps,
            )
            .err()
            .context("invalid attention unexpectedly loaded")?;
            assert!(error.to_string().contains(expected), "{error}");
        }
        for (key_heads, value_heads, value_dim) in [
            (i32::MAX, i32::MAX, 128),
            (1, 1, i32::MAX - 7),
            (1 << 23, 1 << 23, 8),
        ] {
            let error = GatedDelta::load(
                &checkpoint,
                "unused",
                5120,
                key_heads,
                value_heads,
                128,
                value_dim,
                4,
                1e-6,
            )
            .err()
            .context("overflowing GDN unexpectedly loaded")?;
            assert!(error.to_string().contains("projection widths"), "{error}");
        }
        Ok(())
    }

    pub(super) fn state_bytes(model: &Qwen35Moe) -> Result<Vec<Vec<u8>>> {
        model
            .layers
            .iter()
            .flat_map(|layer| match layer {
                Layer::Linear(layer) => [
                    layer.attention.conv_state.as_ref(),
                    layer.attention.recurrent_state.as_ref(),
                ],
                Layer::Attention(layer) => [
                    layer.attention.keys.as_ref(),
                    layer.attention.values.as_ref(),
                ],
            })
            .map(|state| {
                let state = state.context("missing Qwen test state")?;
                let values = state.to_f32()?;
                let count = state.shape().iter().try_fold(1usize, |count, &dimension| {
                    count.checked_mul(usize::try_from(dimension).ok()?)
                });
                ensure!(
                    count == Some(values.len())
                        && !values.is_empty()
                        && values.iter().all(|value| value.is_finite()),
                    "empty, malformed or non-finite Qwen test state"
                );
                state.to_bytes()
            })
            .collect()
    }

    #[test]
    #[ignore = "physical M5 and Qwen 35B"]
    fn q36_final_row_partials() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new(&std::env::var("MLXL3_QWEN_TEST_MODEL")?))?;
        for time in [73, 256] {
            model.reset();
            let ids = (0..time)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let mut x = model.mtp_embeddings(&ids)?;
            let (last, prefix) = model.layers.split_last_mut().context("empty model")?;
            for block in prefix {
                x = block.forward(&x)?;
            }
            let Layer::Attention(last) = last else {
                anyhow::bail!("expected final attention");
            };
            let attention = last
                .attention
                .forward(&x.rms_norm(&last.input_norm, last.eps)?)?;
            let (_, post) = post_attention_norm(&x, &attention, &last.post_norm, last.eps)?;
            let post = post.reshape(&[time, 2048])?;
            let Mlp::Moe(mlp) = &last.mlp else {
                anyhow::bail!("expected MoE");
            };
            let row = |a: &Array| a.slice(0, time - 1, time);
            let (routes, scores) = mlp.routes(&post)?;
            let (indices, actual_scores) = (row(&routes)?, row(&scores)?);
            let route_ids = indices.to_u32()?;
            ensure!(
                route_ids.len() == 8
                    && route_ids.iter().all(|id| *id < 256)
                    && route_ids
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        == 8
            );
            let weights = actual_scores.to_f32()?;
            ensure!(weights.len() == 8 && weights.iter().all(|v| v.is_finite() && *v > 0.0));
            let input = row(&post)?;
            let full = row(&mlp.forward(&post)?)?;
            let reduced = mlp
                .experts
                .forward_segmented_last(&input, &indices, &actual_scores)?;
            let shared = row(&mlp.shared(&post)?)?;
            ensure!(full.to_bytes()? == reduced.add(&shared)?.to_bytes()?);
            for lane in 0..8 {
                let mut one = [0.0; 8];
                one[lane] = 1.0;
                let one = Array::from_f32(&one, &[1, 8])?.astype(scores.dtype())?;
                let base =
                    row(&mlp
                        .experts
                        .forward(&post, &routes, &one.broadcast_to(&[time, 8])?)?)?;
                let value = mlp.experts.forward_segmented_last(&input, &indices, &one)?;
                let values = base.to_f32()?;
                ensure!(
                    values.len() == 2048
                        && values.iter().all(|v| v.is_finite())
                        && values.iter().any(|v| *v != 0.0)
                );
                ensure!(
                    base.to_bytes()? == value.to_bytes()?,
                    "T{time} expert {lane}"
                );
            }
            eprintln!(
                "T{time}: ordered routes {route_ids:?}, scores {weights:?}, all eight lane contributions and routed+shared exact"
            );
        }
        Ok(())
    }

    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "physical M5, Qwen 35B and 1097-token benchmark prompt"]
    fn q36_final_row_paired_prefill() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let prompt = std::fs::read_to_string(std::env::var("MLXL3_QWEN_PREFILL_PROMPT")?)?;
        let tokenizer = crate::tokenizer::ChatTokenizer::load(Path::new(&path))?;
        let text = tokenizer
            .render_values(&serde_json::json!([{"role":"user","content":prompt}]), None)?;
        let tokens = tokenizer.encode(&text)?;
        ensure!(
            tokens.len() == 1097,
            "unexpected token count {}",
            tokens.len()
        );
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        ensure!(model.final_moe_row);
        let mut run = |enabled| -> Result<_> {
            model.reset();
            model.final_moe_row = enabled;
            let now = std::time::Instant::now();
            let mut logits = None;
            for chunk in tokens.chunks(256) {
                logits = Some(model.forward_tokens(chunk)?);
            }
            Ok((
                now.elapsed().as_secs_f64(),
                logits.context("empty prefill")?,
            ))
        };
        let a = run(false)?.1.to_f16_bits()?;
        let b = run(true)?.1.to_f16_bits()?;
        ensure!(a.len() == 248320 && a.iter().all(|v| f16::from_bits(*v).is_finite()) && a == b);
        for pair in 0..12 {
            let mut seconds = [0.0; 2];
            for enabled in [pair % 2 == 1, pair % 2 == 0] {
                let (elapsed, logits) = run(enabled)?;
                seconds[usize::from(enabled)] = elapsed;
                ensure!(
                    logits.to_f16_bits()? == a,
                    "different logits in pair {pair}"
                );
            }
            eprintln!(
                "paired {pair} baseline_seconds={} candidate_seconds={}",
                seconds[0], seconds[1]
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "physical M5 and Qwen 35B"]
    fn q36_final_row_parity() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        ensure!(
            model.final_moe_row,
            "expected qualified M5, format and final bank"
        );
        for time in [1, 63, 64, 73, 128, 255, 256, 257] {
            let ids = (0..time)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let mut run = |mode| -> Result<_> {
                model.reset();
                model.final_moe_row = mode;
                let l = model.forward_tokens(&ids)?.to_f16_bits()?;
                let h = model.mtp_hidden()?.to_f16_bits()?;
                let states = state_bytes(&model)?;
                let next = model.forward(42)?.to_f16_bits()?;
                ensure!(
                    h.len() == 2048
                        && l.len() == 248320
                        && next.len() == 248320
                        && states.len() == 80
                        && l.iter()
                            .chain(&next)
                            .chain(&h)
                            .all(|&v| f16::from_bits(v).is_finite())
                );
                Ok((l, h, states, next))
            };
            let (l, h, states, next) = run(false)?;
            let (ll, hh, ss, nn) = run(true)?;
            let changed = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            let diffs = [
                changed(&l, &ll),
                changed(&h, &hh),
                states.iter().zip(&ss).filter(|(x, y)| x != y).count(),
                changed(&next, &nn),
            ];
            eprintln!(
                "final MoE T{time} differences logits/hidden/80states/continuation {diffs:?}"
            );
            ensure!(diffs == [0; 4], "final MoE diverged");
        }
        Ok(())
    }

    /// Prefill through `prefill_span_end` like the bridge, `group == 1` being
    /// the established one-call-per-chunk path.
    fn q36_grouped_prefill(model: &mut Qwen35Moe, ids: &[u32], group: usize) -> Result<Array> {
        q36_grouped_prefill_tail(model, ids, group, crate::Q36_MOE_TAIL_MIN)
    }

    fn q36_grouped_prefill_tail(
        model: &mut Qwen35Moe,
        ids: &[u32],
        group: usize,
        min_tail: usize,
    ) -> Result<Array> {
        model.reset();
        let (mut start, mut logits) = (0, None);
        while let Some(end) = crate::prefill_span_end_merged(start, ids.len(), 256, group, min_tail)
        {
            let chunk = &ids[start..end];
            logits = Some(if chunk.len() > 256 {
                model.forward_tokens_grouped(chunk)?
            } else {
                model.forward_tokens(chunk)?
            });
            start = end;
        }
        logits.context("empty grouped prefill")
    }

    type Q36Observation = (Vec<u16>, Vec<u16>, Vec<Vec<u8>>, Vec<Vec<u16>>);

    fn q36_group_observation(
        model: &mut Qwen35Moe,
        ids: &[u32],
        group: usize,
    ) -> Result<Q36Observation> {
        let logits = q36_grouped_prefill(model, ids, group)?.to_f16_bits()?;
        let hidden = model.mtp_hidden()?.to_f16_bits()?;
        let states = state_bytes(model)?;
        ensure!(
            model.offset == i32::try_from(ids.len())?,
            "grouped prefill offset"
        );
        let mut next = Vec::new();
        for token in [42, 1234, 7, 99_999] {
            next.push(model.forward(token)?.to_f16_bits()?);
        }
        ensure!(
            logits.len() == 248320
                && hidden.len() == 2048
                && states.len() == 80
                && next.iter().all(|row| row.len() == 248320)
                && logits
                    .iter()
                    .chain(&hidden)
                    .chain(next.iter().flatten())
                    .all(|&v| f16::from_bits(v).is_finite()),
            "invalid grouped prefill observation"
        );
        Ok((logits, hidden, states, next))
    }

    fn q36_group_differences(a: &Q36Observation, b: &Q36Observation) -> [usize; 4] {
        let changed = |x: &[u16], y: &[u16]| x.iter().zip(y).filter(|(p, q)| p != q).count();
        [
            changed(&a.0, &b.0),
            changed(&a.1, &b.1),
            a.2.iter().zip(&b.2).filter(|(x, y)| x != y).count(),
            a.3.iter().zip(&b.3).map(|(x, y)| changed(x, y)).sum(),
        ]
    }

    /// Timing split of one GDN layer (0) and one attention layer (3) at
    /// several MoE batch widths; GPU synchronised after every measured call.
    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_moe_group_breakdown() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let repeats = 6;
        let time = |f: &mut dyn FnMut() -> Result<Array>| -> Result<f64> {
            f()?.eval()?;
            let mut best = f64::INFINITY;
            for _ in 0..repeats {
                let now = std::time::Instant::now();
                f()?.eval()?;
                best = best.min(now.elapsed().as_secs_f64());
            }
            Ok(best * 1e3)
        };
        for index in [0usize, 3] {
            for rows in [256i32, 1024, 2048] {
                model.reset();
                let ids = (0..rows)
                    .map(|i| ((i * 239 + 37) % 7919) as u32)
                    .collect::<Vec<_>>();
                let x = model.mtp_embeddings(&ids)?;
                x.eval()?;
                let mix_ms = {
                    let mut total = 0.0;
                    for _ in 0..repeats {
                        model.reset();
                        let layer = &mut model.layers[index];
                        let now = std::time::Instant::now();
                        let mut outs = Vec::new();
                        for start in (0..rows).step_by(256) {
                            outs.push(layer.mix(&x.slice(1, start, start + 256)?)?.1);
                        }
                        for out in &outs {
                            out.eval()?;
                        }
                        total += now.elapsed().as_secs_f64();
                    }
                    total / f64::from(repeats) * 1e3
                };
                model.reset();
                let layer = &mut model.layers[index];
                let mut posts = Vec::new();
                for start in (0..rows).step_by(256) {
                    posts.push(layer.mix(&x.slice(1, start, start + 256)?)?.1);
                }
                let post = Array::concatenate(&posts.iter().collect::<Vec<_>>(), 1)?
                    .reshape(&[rows, 2048])?;
                post.eval()?;
                let Mlp::Moe(mlp) = layer.mlp() else {
                    anyhow::bail!("expected MoE")
                };
                let sliced_ms = time(&mut || {
                    let parts = (0..rows)
                        .step_by(256)
                        .map(|s| mlp.forward(&post.slice(0, s, s + 256)?))
                        .collect::<Result<Vec<_>>>()?;
                    Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)
                })?;
                let grouped_ms = time(&mut || mlp.forward_slices(&post, 256))?;
                let (routes, scores) = mlp.routes(&post)?;
                routes.eval()?;
                scores.eval()?;
                let experts_ms = time(&mut || mlp.experts.forward(&post, &routes, &scores))?;
                let shared_ms = time(&mut || mlp.shared(&post))?;
                eprintln!(
                    "layer {index} rows {rows}: mixers_per256 {mix_ms:.2} ms, moe_per256 {sliced_ms:.2} ms, moe_grouped {grouped_ms:.2} ms (experts {experts_ms:.2}, shared {shared_ms:.2}); per token mix {:.4} moe_grouped {:.4} ms",
                    mix_ms / f64::from(rows),
                    grouped_ms / f64::from(rows)
                );
            }
        }
        Ok(())
    }

    /// Walks the per-slice prefill layer by layer and reports, for each layer,
    /// which MoE component differs when the same rows are batched.
    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_moe_group_localize() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        for len in [329i32, 1152] {
            model.reset();
            let ids = (0..len)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let x = model.mtp_embeddings(&ids)?;
            let bounds = (0..len)
                .step_by(256)
                .map(|s| (s, (s + 256).min(len)))
                .collect::<Vec<_>>();
            let mut hidden = bounds
                .iter()
                .map(|&(a, b)| x.slice(1, a, b))
                .collect::<Result<Vec<_>>>()?;
            let count = model.layers.len();
            for (index, layer) in model.layers.iter_mut().enumerate().take(count - 1) {
                let mixed = hidden
                    .iter()
                    .map(|h| layer.mix(h))
                    .collect::<Result<Vec<_>>>()?;
                let post = Array::concatenate(&mixed.iter().map(|m| &m.1).collect::<Vec<_>>(), 1)?
                    .reshape(&[len, 2048])?;
                let Mlp::Moe(mlp) = layer.mlp() else {
                    anyhow::bail!("expected MoE")
                };
                let per = |f: &dyn Fn(&Array) -> Result<Array>| -> Result<Array> {
                    let parts = bounds
                        .iter()
                        .map(|&(a, b)| f(&post.slice(0, a, b)?))
                        .collect::<Result<Vec<_>>>()?;
                    Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)
                };
                let differ = |a: &Array, b: &Array| -> Result<usize> {
                    let (a, b) = (a.to_bytes()?, b.to_bytes()?);
                    ensure!(a.len() == b.len() && !a.is_empty());
                    Ok(a.iter().zip(&b).filter(|(x, y)| x != y).count())
                };
                let reference = per(&|p| mlp.forward(p))?;
                let grouped = mlp.forward_slices(&post, 256)?;
                let total = differ(&reference, &grouped)?;
                if total > 0 {
                    let (routes, scores) = mlp.routes(&post)?;
                    let gate = per(&|p| mlp.gate.forward(p))?;
                    let (g_routes, g_scores) =
                        router::topk(&gate.softmax_precise()?, mlp.top_k, true)?;
                    let route = differ(&routes, &g_routes)?;
                    let score = differ(&scores, &g_scores)?;
                    let ref_routes = per(&|p| Ok(mlp.routes(p)?.0))?;
                    let ref_scores = per(&|p| Ok(mlp.routes(p)?.1))?;
                    let route_ref = differ(&ref_routes, &g_routes)?;
                    let score_ref = differ(&ref_scores, &g_scores)?;
                    let experts_ref = {
                        let parts = bounds
                            .iter()
                            .map(|&(a, b)| {
                                let r = |v: &Array| v.slice(0, a, b);
                                mlp.experts
                                    .forward(&r(&post)?, &r(&ref_routes)?, &r(&ref_scores)?)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)?
                    };
                    let experts = differ(
                        &experts_ref,
                        &mlp.experts.forward(&post, &ref_routes, &ref_scores)?,
                    )?;
                    let shared = differ(&per(&|p| mlp.shared(p))?, &mlp.shared(&post)?)?;
                    let rows = {
                        let (a, b) = (reference.to_f32()?, grouped.to_f32()?);
                        let mut rows = std::collections::BTreeSet::new();
                        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                            if x.to_bits() != y.to_bits() {
                                rows.insert(i / 2048);
                            }
                        }
                        rows.into_iter().take(12).collect::<Vec<_>>()
                    };
                    eprintln!(
                        "L{len} layer {index}: moe bytes {total} rows {rows:?}; routes(all-vs-sliced-gate) {route} scores {score}; routes(per-slice-vs-grouped) {route_ref} scores {score_ref}; experts(same routes) {experts}; shared {shared}"
                    );
                }
                hidden = mixed
                    .iter()
                    .zip(&bounds)
                    .map(|((residual, _), &(a, b))| {
                        residual.add(&reference.slice(0, a, b)?.reshape(&[1, b - a, 2048])?)
                    })
                    .collect::<Result<Vec<_>>>()?;
            }
        }
        Ok(())
    }

    /// Localizes a grouped divergence to one MoE component of layer 0.
    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_moe_group_components() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        for rows in [768, 1024, 1280] {
            model.reset();
            let ids = (0..rows)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let x = model.mtp_embeddings(&ids)?;
            let layer = &mut model.layers[0];
            let mut posts = Vec::new();
            for start in (0..rows).step_by(256) {
                posts.push(layer.mix(&x.slice(1, start, start + 256)?)?.1);
            }
            let post =
                Array::concatenate(&posts.iter().collect::<Vec<_>>(), 1)?.reshape(&[rows, 2048])?;
            let Mlp::Moe(mlp) = layer.mlp() else {
                anyhow::bail!("expected MoE")
            };
            let sliced = |f: &dyn Fn(&Array) -> Result<Array>| -> Result<Array> {
                let parts = (0..rows)
                    .step_by(256)
                    .map(|start| f(&post.slice(0, start, start + 256)?))
                    .collect::<Result<Vec<_>>>()?;
                Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)
            };
            let differ = |a: &Array, b: &Array| -> Result<usize> {
                let (a, b) = (a.to_bytes()?, b.to_bytes()?);
                ensure!(a.len() == b.len() && !a.is_empty());
                Ok(a.iter().zip(&b).filter(|(x, y)| x != y).count())
            };
            let gate = differ(
                &mlp.gate.forward(&post)?,
                &sliced(&|p| mlp.gate.forward(p))?,
            )?;
            let probs = differ(
                &mlp.gate.forward(&post)?.softmax_precise()?,
                &sliced(&|p| mlp.gate.forward(p)?.softmax_precise())?,
            )?;
            let (routes, scores) = mlp.routes(&post)?;
            let route = differ(&routes, &sliced(&|p| Ok(mlp.routes(p)?.0))?)?;
            let score = differ(&scores, &sliced(&|p| Ok(mlp.routes(p)?.1))?)?;
            // Same routes for both: isolates the expert kernels from the router.
            let experts_full = mlp.experts.forward(&post, &routes, &scores)?;
            let experts_sliced = {
                let parts = (0..rows)
                    .step_by(256)
                    .map(|start| {
                        let r = |a: &Array| a.slice(0, start, start + 256);
                        mlp.experts.forward(&r(&post)?, &r(&routes)?, &r(&scores)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)?
            };
            let experts = differ(&experts_full, &experts_sliced)?;
            let shared_inputs = differ(
                &mlp.shared_inputs.forward(&post)?[0],
                &sliced(&|p| Ok(mlp.shared_inputs.forward(p)?.remove(0)))?,
            )?;
            let shared = differ(&mlp.shared(&post)?, &sliced(&|p| mlp.shared(p))?)?;
            let multiplier = differ(
                &mlp.shared_multiplier.forward(&post)?,
                &sliced(&|p| mlp.shared_multiplier.forward(p))?,
            )?;
            eprintln!(
                "rows {rows}: differing bytes gate {gate} softmax {probs} routes {route} scores {score} experts {experts} shared_inputs {shared_inputs} shared_multiplier {multiplier} shared {shared}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_moe_group_matches_chunks_256() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        ensure!(
            model.layers.len() == 40 && model.vocab == 248320 && model.supports_moe_grouping(),
            "expected the 35B MoE"
        );
        let mut failed = Vec::new();
        for (len, group) in [
            (512, 2),
            (768, 3),
            (1024, 4),
            (1097, 4),
            (1097, 3),
            (1097, 2),
            (1280, 4),
            (2121, 4),
            (1024 + 63, 4),
            (1024 + 64, 4),
            (1024 + 65, 4),
            (1024 + 128, 4),
            (1024 + 255, 4),
            (256 + 73, 2),
            (512 + 200, 4),
            (2048, 8),
            (2048 + 73, 8),
            (1792 + 100, 8),
            (4096 + 73, 8),
        ] {
            let ids = (0..len)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let reference = q36_group_observation(&mut model, &ids, 1)?;
            let candidate = q36_group_observation(&mut model, &ids, group)?;
            let diffs = q36_group_differences(&reference, &candidate);
            eprintln!(
                "grouped MoE L{len} G{group} differences logits/hidden/80states/4continuations {diffs:?}"
            );
            if diffs != [0; 4] {
                failed.push((len, group, diffs));
            }
        }
        ensure!(failed.is_empty(), "grouped MoE diverged: {failed:?}");
        Ok(())
    }

    /// T4: grouped MTP prefill (trunk over whole slices + merged tail) must
    /// return the same residual rows, logits, states, continuations and
    /// checkpoint as `forward_mtp` per 256-token slice.
    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_mtp_group_matches_chunks_256() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        ensure!(model.supports_moe_grouping(), "expected the 35B MoE");
        let mut failed = Vec::new();
        let changed = |x: &[u16], y: &[u16]| -> Result<usize> {
            ensure!(
                x.len() == y.len() && !x.is_empty(),
                "empty/mismatched observation"
            );
            ensure!(
                x.iter().all(|&v| f16::from_bits(v).is_finite()),
                "non-finite observation"
            );
            Ok(x.iter().zip(y).filter(|(p, q)| p != q).count())
        };
        // Logits, last hidden and three continuations (f16 bits), then the
        // number of the 80 layer-state byte buffers.
        type Seen = (Vec<Vec<u16>>, Vec<Vec<u8>>);
        let finish = |model: &mut Qwen35Moe, logits: Array| -> Result<Seen> {
            let mut out = vec![logits.to_f16_bits()?, model.mtp_hidden()?.to_f16_bits()?];
            ensure!(
                out[0].len() == 248320 && out[1].len() == 2048,
                "observation shape"
            );
            let states = state_bytes(model)?;
            ensure!(states.len() == 80, "state count");
            for token in [42, 1234, 7] {
                out.push(model.forward(token)?.to_f16_bits()?);
            }
            Ok((out, states))
        };
        let compare = |a: &Seen, b: &Seen| -> Result<Vec<usize>> {
            let mut diffs =
                a.0.iter()
                    .zip(&b.0)
                    .map(|(x, y)| changed(x, y))
                    .collect::<Result<Vec<_>>>()?;
            diffs.push(a.1.iter().zip(&b.1).filter(|(x, y)| x != y).count());
            Ok(diffs)
        };
        for (len, group) in [
            (256 + 73, 2),
            (1097, 4),
            (1097, 8),
            (1024 + 63, 8),
            (2048 + 73, 8),
            (2048, 8),
        ] {
            let ids = (0..len)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let checkpoint = len / 256 * 256;
            // Reference: forward_mtp per 256-token slice.
            model.reset();
            let mut parts = Vec::new();
            let mut logits = None;
            for chunk in ids.chunks(256) {
                let (out, raw) = model.forward_mtp(chunk)?;
                parts.push(raw);
                logits = Some(out);
            }
            let reference_raw =
                Array::concatenate(&parts.iter().collect::<Vec<_>>(), 1)?.to_f16_bits()?;
            let reference = finish(&mut model, logits.context("empty reference")?)?;
            // Candidate: grouped spans, as `prefill_mtp` runs them.
            model.reset();
            let (mut start, mut parts, mut logits, mut saved) = (0, Vec::new(), None, None);
            while let Some(end) =
                crate::prefill_span_end_merged(start, len, 256, group, crate::Q36_MOE_TAIL_MIN)
            {
                let chunk = &ids[start..end];
                if chunk.len() > 256 {
                    let inner = start < checkpoint && checkpoint < end;
                    let (out, raw, found) = model.forward_mtp_grouped(chunk, inner)?;
                    ensure!(found.is_some() == inner, "checkpoint presence");
                    if found.is_some() {
                        saved = found;
                    }
                    parts.push(raw);
                    logits = Some(out);
                } else {
                    let (out, raw) = model.forward_mtp(chunk)?;
                    parts.push(raw);
                    logits = Some(out);
                }
                start = end;
            }
            let candidate_raw =
                Array::concatenate(&parts.iter().collect::<Vec<_>>(), 1)?.to_f16_bits()?;
            ensure!(
                reference_raw.len() == len * 2048,
                "raw rows: {}",
                reference_raw.len()
            );
            let candidate = finish(&mut model, logits.context("empty candidate")?)?;
            let mut diffs = vec![changed(&reference_raw, &candidate_raw)?];
            diffs.extend(compare(&reference, &candidate)?);
            eprintln!(
                "grouped MTP L{len} G{group} raw/logits/hidden/3continuations/states {diffs:?}"
            );
            if diffs.iter().any(|&d| d != 0) {
                failed.push((len, group, "span", diffs));
            }
            if let Some((snapshot, logits)) = saved {
                ensure!(
                    snapshot.offset() == i32::try_from(checkpoint)?,
                    "checkpoint offset"
                );
                model.reset();
                let mut prefix_logits = None;
                for chunk in ids[..checkpoint].chunks(256) {
                    prefix_logits = Some(model.forward_mtp(chunk)?.0);
                }
                let reference = finish(&mut model, prefix_logits.context("empty prefix")?)?;
                model.reset();
                model.restore(snapshot.compact_for_cache()?)?;
                let candidate = finish(&mut model, logits)?;
                let diffs = compare(&reference, &candidate)?;
                eprintln!(
                    "grouped MTP L{len} G{group} checkpoint @{checkpoint} logits/hidden/3continuations/states {diffs:?}"
                );
                if diffs.iter().any(|&d| d != 0) {
                    failed.push((len, group, "checkpoint", diffs));
                }
            } else {
                ensure!(
                    len % 256 == 0 || len % 256 < crate::Q36_MOE_TAIL_MIN,
                    "merged tail without checkpoint"
                );
            }
        }
        ensure!(
            failed.is_empty(),
            "grouped MTP prefill diverged: {failed:?}"
        );
        Ok(())
    }

    /// T3: the shared-decode expert kernel must be bit-identical to the
    /// two-subblock reference kernel, at the component and full-model level,
    /// then a same-session alternating timing of the expert component.
    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_expert_qmm_shared_matches_reference() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let mut failed = Vec::new();
        let differ = |a: &Array, b: &Array| -> Result<usize> {
            let (a, b) = (a.to_bytes()?, b.to_bytes()?);
            ensure!(
                a.len() == b.len() && !a.is_empty(),
                "empty/mismatched output"
            );
            Ok(a.iter().zip(&b).filter(|(x, y)| x != y).count())
        };
        let mut timings = Vec::new();
        for rows in [64i32, 100, 256, 1024, 2048] {
            model.reset();
            let ids = (0..rows)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let x = model.mtp_embeddings(&ids)?;
            for index in [0usize, 3, 21] {
                let layer = &mut model.layers[index];
                let (_, post) = layer.mix(&x)?;
                let post = post.reshape(&[rows, 2048])?;
                post.eval()?;
                let Mlp::Moe(mlp) = layer.mlp() else {
                    anyhow::bail!("expected MoE")
                };
                let (routes, scores) = mlp.routes(&post)?;
                routes.eval()?;
                scores.eval()?;
                let run = |shared: bool| -> Result<Array> {
                    crate::moe::set_expert_qmm_shared(Some(shared));
                    let y = mlp.experts.forward(&post, &routes, &scores)?;
                    y.eval()?;
                    Ok(y)
                };
                let reference = run(false)?;
                let candidate = run(true)?;
                let values = reference.to_f32()?;
                ensure!(
                    values.len() == (rows * 2048) as usize && values.iter().all(|v| v.is_finite()),
                    "non-finite or wrong-shaped expert output"
                );
                let d = differ(&reference, &candidate)?;
                eprintln!("experts rows {rows} layer {index}: differing bytes {d}");
                if d != 0 {
                    failed.push(("component", rows, index, d));
                }
                if index == 0 && rows >= 256 {
                    let time = |shared: bool| -> Result<f64> {
                        let start = std::time::Instant::now();
                        for _ in 0..5 {
                            run(shared)?;
                        }
                        Ok(start.elapsed().as_secs_f64() * 1000.0 / 5.0)
                    };
                    time(false)?;
                    time(true)?;
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    for round in 0..6 {
                        if round % 2 == 0 {
                            a.push(time(false)?);
                            b.push(time(true)?);
                        } else {
                            b.push(time(true)?);
                            a.push(time(false)?);
                        }
                    }
                    a.sort_by(f64::total_cmp);
                    b.sort_by(f64::total_cmp);
                    timings.push((rows, a[3], b[3]));
                }
            }
        }
        for (rows, a, b) in &timings {
            eprintln!(
                "experts layer0 rows {rows}: reference {a:.3} ms, shared {b:.3} ms ({:+.1}%)",
                (b / a - 1.0) * 100.0
            );
        }
        for (len, group) in [(329, 1), (1097, 1), (1097, 4), (2121, 8)] {
            let ids = (0..len)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            crate::moe::set_expert_qmm_shared(Some(false));
            let reference = q36_group_observation(&mut model, &ids, 1)?;
            crate::moe::set_expert_qmm_shared(Some(true));
            let candidate = q36_group_observation(&mut model, &ids, group)?;
            let diffs = q36_group_differences(&reference, &candidate);
            eprintln!(
                "shared-decode L{len} G{group} vs reference G1 logits/hidden/80states/4continuations {diffs:?}"
            );
            if diffs != [0; 4] {
                failed.push(("model", len, group, diffs.iter().sum()));
            }
        }
        crate::moe::set_expert_qmm_shared(None);
        ensure!(
            failed.is_empty(),
            "shared-decode expert kernel diverged: {failed:?}"
        );
        Ok(())
    }

    /// Same-session rotation of G1, G4 without tail merge and G4 with it.
    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "physical M5, Qwen 35B and 1097-token benchmark prompt; run alone"]
    fn q36_moe_group_tail_rotation() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let prompt = std::fs::read_to_string(std::env::var("MLXL3_QWEN_PREFILL_PROMPT")?)?;
        let tokenizer = crate::tokenizer::ChatTokenizer::load(Path::new(&path))?;
        let text = tokenizer
            .render_values(&serde_json::json!([{"role":"user","content":prompt}]), None)?;
        let tokens = tokenizer.encode(&text)?;
        ensure!(tokens.len() == 1097);
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let group = std::env::var("MLXL3_Q36_GROUP_CANDIDATE")
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(4);
        let modes = [
            (1, usize::MAX),
            (group, usize::MAX),
            (group, crate::Q36_MOE_TAIL_MIN),
        ];
        let reference = q36_grouped_prefill(&mut model, &tokens, 1)?.to_f16_bits()?;
        for &(g, t) in &modes {
            q36_grouped_prefill_tail(&mut model, &tokens, g, t)?;
        }
        let mut seconds = vec![Vec::new(); 3];
        for round in 0..9 {
            for k in 0..3 {
                let mode = (round + k) % 3;
                let (g, t) = modes[mode];
                let now = std::time::Instant::now();
                let logits = q36_grouped_prefill_tail(&mut model, &tokens, g, t)?;
                seconds[mode].push(now.elapsed().as_secs_f64());
                ensure!(logits.to_f16_bits()? == reference, "logits changed");
            }
        }
        for (mode, values) in seconds.iter_mut().enumerate() {
            values.sort_by(f64::total_cmp);
            eprintln!(
                "mode {:?}: median {:.4} s = {:.1} tok/s, min {:.4}, max {:.4}",
                modes[mode],
                values[4],
                tokens.len() as f64 / values[4],
                values[0],
                values[8]
            );
        }
        Ok(())
    }

    /// The prefix-cache state captured inside a merged-tail span equals the
    /// state after a per-slice prefill of the whole slices.
    #[test]
    #[ignore = "physical M5 and Qwen 35B; run alone"]
    fn q36_moe_group_checkpoint_matches_chunks_256() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        for (len, group) in [
            (1097, 4),
            (1024 + 255, 4),
            (256 + 64, 2),
            (2048 + 73, 4),
            (2048 + 73, 8),
        ] {
            let ids = (0..len)
                .map(|i| ((i * 239 + 37) % 7919) as u32)
                .collect::<Vec<_>>();
            let checkpoint = len / 256 * 256;
            let observe = |model: &mut Qwen35Moe, logits: Array| -> Result<_> {
                let logits = logits.to_f16_bits()?;
                let hidden = model.mtp_hidden()?.to_f16_bits()?;
                let states = state_bytes(model)?;
                let next = model.forward(42)?.to_f16_bits()?;
                ensure!(
                    logits.len() == 248320 && hidden.len() == 2048 && states.len() == 80,
                    "invalid checkpoint observation"
                );
                Ok((logits, hidden, states, vec![next]))
            };
            let reference = {
                let logits = q36_grouped_prefill(&mut model, &ids[..checkpoint], 1)?;
                observe(&mut model, logits)?
            };
            model.reset();
            let (mut start, mut saved) = (0, None);
            while let Some(end) =
                crate::prefill_span_end_merged(start, len, 256, group, crate::Q36_MOE_TAIL_MIN)
            {
                let chunk = &ids[start..end];
                if chunk.len() > 256 {
                    let inner = start < checkpoint && checkpoint < end;
                    let (_, found) = model.forward_tokens_grouped_checkpoint(chunk, inner)?;
                    ensure!(found.is_some() == inner, "checkpoint presence");
                    if found.is_some() {
                        saved = found;
                    }
                } else {
                    model.forward_tokens(chunk)?;
                }
                start = end;
            }
            let (snapshot, logits) = saved.context("merged span returned no checkpoint")?;
            ensure!(snapshot.offset() == i32::try_from(checkpoint)?);
            model.restore(snapshot.compact_for_cache()?)?;
            let candidate = observe(&mut model, logits)?;
            let diffs = q36_group_differences(&reference, &candidate);
            eprintln!("checkpoint L{len} G{group} at {checkpoint}: differences {diffs:?}");
            ensure!(diffs == [0; 4], "merged checkpoint diverged");
        }
        Ok(())
    }

    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "physical M5, Qwen 35B and 1097-token benchmark prompt; run alone"]
    fn q36_moe_group_paired_prefill() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let prompt = std::fs::read_to_string(std::env::var("MLXL3_QWEN_PREFILL_PROMPT")?)?;
        let tokenizer = crate::tokenizer::ChatTokenizer::load(Path::new(&path))?;
        let text = tokenizer
            .render_values(&serde_json::json!([{"role":"user","content":prompt}]), None)?;
        let tokens = tokenizer.encode(&text)?;
        ensure!(
            tokens.len() == 1097,
            "unexpected token count {}",
            tokens.len()
        );
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let reference = q36_group_observation(&mut model, &tokens, 1)?;
        for group in [2, 3, 4] {
            let candidate = q36_group_observation(&mut model, &tokens, group)?;
            let diffs = q36_group_differences(&reference, &candidate);
            eprintln!("prompt1097 G{group} differences {diffs:?}");
            ensure!(diffs == [0; 4], "prompt grouped MoE diverged at G{group}");
        }
        let pairs: usize = std::env::var("MLXL3_Q36_GROUP_PAIRS")
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(6);
        let group: usize = std::env::var("MLXL3_Q36_GROUP_CANDIDATE")
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(4);
        for _ in 0..2 {
            q36_grouped_prefill(&mut model, &tokens, 1)?;
            q36_grouped_prefill(&mut model, &tokens, group)?;
        }
        for pair in 0..pairs {
            let mut seconds = [0.0; 2];
            let order = if pair % 2 == 0 {
                [1, group]
            } else {
                [group, 1]
            };
            for g in order {
                let now = std::time::Instant::now();
                let logits = q36_grouped_prefill(&mut model, &tokens, g)?;
                let elapsed = now.elapsed().as_secs_f64();
                ensure!(
                    logits.to_f16_bits()? == reference.0,
                    "logits changed in pair {pair}"
                );
                seconds[usize::from(g != 1)] = elapsed;
            }
            eprintln!(
                "paired {pair} order {order:?} baseline_seconds={:.4} candidate_G{group}_seconds={:.4} baseline_tok_s={:.1} candidate_tok_s={:.1}",
                seconds[0],
                seconds[1],
                tokens.len() as f64 / seconds[0],
                tokens.len() as f64 / seconds[1]
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires physical M5 and 35B"]
    fn q36_qualified_verify_logits_states() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        ensure!(
            model.layers.len() == 40 && model.vocab == 248320,
            "expected 35B"
        );
        model.forward_tokens(&(0..73).map(|i| i * 37 + 1).collect::<Vec<_>>())?;
        let saved = model.snapshot()?;
        for width in 1..=4 {
            let mut run = || -> Result<_> {
                model.restore(saved.clone())?;
                let (logits, _) = model.verify_mtp(&[53, 106, 159, 212][..width])?;
                let logits = logits.to_f16_bits()?;
                ensure!(
                    logits.len() == width * 248320
                        && logits.iter().all(|&v| f16::from_bits(v).is_finite()),
                    "invalid verify logits"
                );
                let states = state_bytes(&model)?;
                assert_eq!(states.len(), 80);
                Ok((logits, states))
            };
            let reference = crate::linear::with_q36_reference(&mut run)?;
            let candidate = run()?;
            ensure!(reference == candidate, "verify mismatch at width {width}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL; run alone, no concurrent builds"]
    fn checkpoint_grouped_mb3_verify_paired() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        ensure!(
            model.layers.len() == 64 && model.vocab == 248320,
            "requires Qwen27B fixture"
        );
        let prefix = (0..69).map(|i| (i * 37 + 1) as u32).collect::<Vec<_>>();
        model.forward_mtp(&prefix)?;
        let snapshot = model.snapshot()?;
        let mut execute = |enabled| -> Result<(f64, Vec<u16>, Vec<Vec<u8>>)> {
            crate::linear::with_grouped_mb3_test(enabled, || {
                model.restore(snapshot.clone())?;
                let started = Instant::now();
                let mut last = None;
                for block in 0..8 {
                    let tokens = [block * 53 + 1, block * 53 + 2, block * 53 + 3];
                    let (logits, raw) = model.verify_mtp(&tokens)?;
                    logits.eval()?;
                    model.commit_dflash_verification(3, 3)?;
                    model.set_mtp_hidden(raw.slice(1, 2, 3)?)?;
                    last = Some(logits);
                }
                crate::array::synchronize()?;
                let seconds = started.elapsed().as_secs_f64();
                let logits = last.context("missing verify logits")?.to_f16_bits()?;
                ensure!(
                    logits.len() == 3 * 248320
                        && logits.iter().all(|&v| f16::from_bits(v).is_finite()),
                    "invalid verify logits"
                );
                let states = state_bytes(&model)?;
                ensure!(
                    states.len() == 128 && states.iter().all(|s| !s.is_empty()),
                    "incomplete target states"
                );
                Ok((seconds, logits, states))
            })
        };
        for enabled in [false, true, true, false] {
            execute(enabled)?;
        }
        for pair in 0..8 {
            let (a, b) = if pair % 2 == 0 {
                (execute(false)?, execute(true)?)
            } else {
                let b = execute(true)?;
                (execute(false)?, b)
            };
            ensure!(
                a.1 == b.1 && a.2 == b.2,
                "grouped MB3 verify differs at pair={pair}"
            );
            println!(
                "{}",
                serde_json::json!({"pair": pair, "tokens": 24, "A_seconds": a.0, "B_seconds": b.0, "bit_exact": true, "state_arrays": a.2.len(), "logits": a.1.len(), "boundary": "eight dependent verify_mtp M3 blocks, forced IDs, one model"})
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "physical Qwen27 GPU; writes MLXL3_SMALLM_REPORT; run alone after parity tests"]
    fn dense_smallm_factorial_profile() -> Result<()> {
        let output = std::path::PathBuf::from(std::env::var("MLXL3_SMALLM_REPORT")?);
        ensure!(!output.exists(), "preserve previous small-M reports");
        let mut report = serde_json::json!({
            "status":"running", "parity":false, "samples":[],
            "configurations":[[false,false],[true,false],[false,true],[true,true]],
            "boundary":"four dependent target blocks, forced IDs, commit included; excludes prefill, draft and text IO; final GPU synchronize included"
        });
        let save = |report: &serde_json::Value| -> Result<()> {
            std::fs::write(&output, serde_json::to_vec_pretty(report)?)?;
            Ok(())
        };
        save(&report)?;
        let result: Result<()> = (|| {
            let mut model = Qwen35Moe::load(Path::new(&std::env::var("MLXL3_QWEN_TEST_MODEL")?))?;
            ensure!(
                model.layers.len() == 64
                    && model.vocab == 248320
                    && model.mtp_layout.hidden_size == 5120,
                "requires dense Qwen27B fixture"
            );
            model.pipeline = false;
            model.mtp_pipeline = false;
            let prefix = (0..69).map(|i| (i * 37 + 1) as u32).collect::<Vec<_>>();
            model.forward_mtp(&prefix)?;
            crate::array::synchronize()?;
            let snapshot = model.snapshot()?;
            // Williams orders balance position and predecessor for all four configurations.
            let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
            let mut references = [None, None, None, None];
            for round in 0..10usize {
                for rows in 1..=4usize {
                    let reference = &mut references[rows - 1];
                    let order = if round < 2 {
                        [0, 1, 2, 3]
                    } else {
                        orders[(round - 2) % 4]
                    };
                    for config in order {
                        let batch = config & 1 != 0;
                        let mb3 = config & 2 != 0;
                        let (seconds, logits, hidden, states, memory) =
                            with_dense_mlp_batch(batch, || {
                                crate::linear::with_grouped_mb3_test(mb3, || -> Result<_> {
                                    model.restore(snapshot.clone())?;
                                    crate::array::synchronize()?;
                                    crate::array::memory_stats(true)?;
                                    let started = Instant::now();
                                    let mut last = None;
                                    for block in 0..4u32 {
                                        let tokens = (0..rows)
                                            .map(|i| block * 53 + i as u32 + 1)
                                            .collect::<Vec<_>>();
                                        let logits = if rows == 1 {
                                            model.forward(tokens[0])?
                                        } else {
                                            let (logits, raw) = model.verify_mtp(&tokens)?;
                                            logits.eval()?;
                                            model.commit_dflash_verification(rows, rows)?;
                                            model.set_mtp_hidden(raw.slice(
                                                1,
                                                rows as i32 - 1,
                                                rows as i32,
                                            )?)?;
                                            logits
                                        };
                                        logits.eval()?;
                                        last = Some(logits);
                                    }
                                    crate::array::synchronize()?;
                                    let seconds = started.elapsed().as_secs_f64();
                                    ensure!(seconds.is_finite() && seconds > 0.0, "invalid timing");
                                    let memory = crate::array::memory_stats(false)?;
                                    let logits =
                                        last.context("missing target logits")?.to_f16_bits()?;
                                    let hidden = model.mtp_hidden()?.to_f16_bits()?;
                                    ensure!(
                                        logits.len() == rows * 248320
                                            && hidden.len() == 5120
                                            && logits
                                                .iter()
                                                .chain(&hidden)
                                                .all(|&v| f16::from_bits(v).is_finite()),
                                        "incomplete or nonfinite target output"
                                    );
                                    let states = state_bytes(&model)?;
                                    ensure!(states.len() == 128, "incomplete target states");
                                    Ok((seconds, logits, hidden, states, memory))
                                })
                            })?;
                        let actual = (logits, hidden, states);
                        if let Some(expected) = &*reference {
                            ensure!(
                                actual == *expected,
                                "factorial divergence M={rows} config={config} round={round}"
                            );
                        }
                        let sample = serde_json::json!({
                            "phase":if round < 2 {"warmup"} else {"measure"},
                            "round":round.saturating_sub(2), "rows":rows, "config":config,
                            "batch":batch, "mb3":mb3, "blocks":4, "seconds":seconds,
                            "logits":actual.0.len(), "hidden":actual.1.len(), "state_arrays":actual.2.len(),
                            "bit_exact":true, "memory":memory
                        });
                        if reference.is_none() {
                            *reference = Some(actual);
                        }
                        report["samples"]
                            .as_array_mut()
                            .context("invalid samples")?
                            .push(sample.clone());
                        save(&report)?;
                        println!("{sample}");
                    }
                }
                model.restore(snapshot.clone())?;
                crate::array::synchronize()?;
                crate::array::clear_cache()?;
            }
            ensure!(
                report["samples"]
                    .as_array()
                    .is_some_and(|samples| samples.len() == 160),
                "incomplete factorial campaign"
            );
            Ok(())
        })();
        if let Err(error) = &result {
            report["status"] = "failed".into();
            report["error"] = format!("{error:#}").into();
        } else {
            report["status"] = "complete".into();
            report["parity"] = true.into();
        }
        save(&report)?;
        result
    }

    #[cfg(feature = "chat")]
    #[test]
    #[ignore = "physical GPU/model/head, writes MLXL3_DENSE_RESIDENT_REPORT; run alone"]
    fn dense_resident_sessions_paired() -> Result<()> {
        use crate::{
            mtp::{Head, Session},
            tokenizer::ChatTokenizer,
        };
        struct Sample {
            seconds: f64,
            tokens: Vec<u32>,
            counts: (usize, usize, usize),
            states: Vec<Vec<u8>>,
            hidden: Vec<u16>,
            cache: (Vec<u8>, Vec<u8>),
        }
        let output = std::path::PathBuf::from(std::env::var("MLXL3_DENSE_RESIDENT_REPORT")?);
        ensure!(!output.exists(), "preserve previous resident reports");
        let mut report = serde_json::json!({"status":"running","parity":false,"samples":[],"pairs":[],"boundary":"resident production Session::advance, excludes prefill/text IO, includes final GPU synchronize"});
        let save = |report: &serde_json::Value| -> Result<()> {
            std::fs::write(&output, serde_json::to_vec_pretty(report)?)?;
            Ok(())
        };
        save(&report)?;
        let result: Result<()> = (|| {
            let path = std::env::var("MLXL3_MTP_TEST_MODEL")?;
            let mut model = Qwen35Moe::load(Path::new(&path))?;
            ensure!(
                model.layers.len() == 64 && model.mtp_layout.hidden_size == 5120,
                "requires dense Qwen27B"
            );
            model.pipeline = false;
            model.mtp_pipeline = false;
            let mut head = Head::load(Path::new(&std::env::var("MLXL3_MTP_TEST_HEAD")?), &model)?;
            let tokenizer = ChatTokenizer::load(Path::new(&path))?;
            let prompt = std::fs::read_to_string(std::env::var("MLXL3_DENSE_RESIDENT_PROMPT")?)?;
            let rendered = tokenizer.render_values(
                &serde_json::json!([{"role":"user","content":prompt}]),
                Some(&[]),
            )?;
            let input = tokenizer.encode(&rendered)?;
            ensure!(
                input.len() > 1 && input.len() < 256 && input.len() + 128 <= 4096,
                "unsupported resident prefill/budget"
            );
            report["input_tokens"] = input.len().into();
            let mut sample = |enabled: bool, budget: usize| -> Result<Sample> {
                with_dense_mlp_batch(enabled, || {
                    crate::linear::with_grouped_mb3_test(enabled, || {
                        model.reset();
                        head.reset()?;
                        let (logits, raw) = model.forward_mtp(&input)?;
                        head.extend_cache(
                            &model,
                            &raw.slice(1, 0, input.len() as i32 - 1)?,
                            &input[1..],
                        )?;
                        drop(raw);
                        let mut next = logits.chat_greedy_ids()?[0];
                        let mut session = Session::new(2)?;
                        let mut tokens = Vec::with_capacity(budget);
                        let started = Instant::now();
                        while tokens.len() < budget {
                            ensure!(
                                !tokenizer.eos_ids().contains(&next),
                                "resident sample ended before budget"
                            );
                            tokens.push(next);
                            if tokens.len() < budget {
                                next = session.advance(
                                    &mut model,
                                    &mut head,
                                    next,
                                    4096,
                                    budget - tokens.len(),
                                    |ids| {
                                        tokenizer
                                            .tokenizer()
                                            .decode(ids, false)
                                            .is_ok_and(|text| text.contains('\n'))
                                    },
                                )?;
                            }
                        }
                        crate::array::synchronize()?;
                        let seconds = started.elapsed().as_secs_f64();
                        ensure!(
                            seconds.is_finite() && seconds > 0.0 && tokens.len() == budget,
                            "invalid sample timing/count"
                        );
                        ensure!(
                            session.blocks > 0 && session.accepted <= session.proposed,
                            "MTP inactive or invalid"
                        );
                        let states = state_bytes(&model)?;
                        ensure!(states.len() == 128, "incomplete target states");
                        let hidden = model.mtp_hidden()?.to_f16_bits()?;
                        ensure!(
                            hidden.len() == 5120
                                && hidden.iter().all(|&v| f16::from_bits(v).is_finite()),
                            "invalid hidden"
                        );
                        let cache = head.cache_bytes()?;
                        for bytes in [&cache.0, &cache.1] {
                            ensure!(
                                !bytes.is_empty() && bytes.len() % 2 == 0,
                                "invalid F16 head cache bytes"
                            );
                            ensure!(
                                bytes
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .all(|b| f16::from_bits(u16::from_ne_bytes([b[0], b[1]]))
                                        .is_finite()),
                                "nonfinite head cache"
                            );
                        }
                        let counts = (session.accepted, session.proposed, session.blocks);
                        drop(session);
                        drop(logits);
                        model.reset();
                        head.reset()?;
                        crate::array::release_idle_cache()?;
                        Ok(Sample {
                            seconds,
                            tokens,
                            counts,
                            states,
                            hidden,
                            cache,
                        })
                    })
                })
            };
            let mut warm_reference: Option<Sample> = None;
            for enabled in [false, true] {
                let warm = sample(enabled, 128)?;
                let row = serde_json::json!({"phase":"warmup","enabled":enabled,"seconds":warm.seconds,"tokens":warm.tokens,"counts":warm.counts});
                report["samples"]
                    .as_array_mut()
                    .context("invalid samples")?
                    .push(row);
                if let Some(reference) = &warm_reference {
                    ensure!(
                        warm.tokens == reference.tokens
                            && warm.counts == reference.counts
                            && warm.states == reference.states
                            && warm.hidden == reference.hidden
                            && warm.cache == reference.cache,
                        "warmup diverged"
                    );
                } else {
                    warm_reference = Some(warm);
                }
                save(&report)?;
            }
            if std::env::var("MLXL3_DENSE_RESIDENT_STABILIZE").as_deref() == Ok("1") {
                let mut seconds = Vec::new();
                let mut reference: Option<Sample> = None;
                let mut stable = false;
                for probe in 0..12 {
                    let current = sample(false, 32)?;
                    if let Some(reference) = &reference {
                        ensure!(
                            current.tokens == reference.tokens
                                && current.counts == reference.counts
                                && current.states == reference.states
                                && current.hidden == reference.hidden
                                && current.cache == reference.cache,
                            "stabilization probe diverged"
                        );
                    }
                    seconds.push(current.seconds);
                    let row = serde_json::json!({"phase":"stabilize","probe":probe,"enabled":false,"seconds":current.seconds,"tokens":current.tokens,"counts":current.counts});
                    report["samples"]
                        .as_array_mut()
                        .context("invalid samples")?
                        .push(row);
                    save(&report)?;
                    if reference.is_none() {
                        reference = Some(current);
                    }
                    if seconds.len() >= 3 {
                        let window = &seconds[seconds.len() - 3..];
                        let min = window.iter().copied().fold(f64::INFINITY, f64::min);
                        let max = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        if max / min <= 1.03 {
                            stable = true;
                            break;
                        }
                    }
                }
                ensure!(stable, "baseline did not stabilize within 12 probes");
                report["stabilized"] = true.into();
            }
            let mut reference_tokens = None;
            for pair in 0..8 {
                let mut results = Vec::new();
                for enabled in if pair % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let current = sample(enabled, 32)?;
                    ensure!(
                        reference_tokens
                            .as_ref()
                            .is_none_or(|tokens| current.tokens == *tokens),
                        "resident token divergence"
                    );
                    if reference_tokens.is_none() {
                        reference_tokens = Some(current.tokens.clone());
                    }
                    let row = serde_json::json!({"phase":"measure","pair":pair,"enabled":enabled,"seconds":current.seconds,"tokens":current.tokens,"counts":current.counts});
                    report["samples"]
                        .as_array_mut()
                        .context("invalid samples")?
                        .push(row.clone());
                    save(&report)?;
                    println!("{row}");
                    results.push((enabled, current));
                }
                results.sort_by_key(|(enabled, _)| *enabled);
                let (a, b) = (&results[0].1, &results[1].1);
                ensure!(
                    a.tokens == b.tokens
                        && a.counts == b.counts
                        && a.states == b.states
                        && a.hidden == b.hidden
                        && a.cache == b.cache,
                    "resident states/counts/cache diverged at pair={pair}"
                );
                let row = serde_json::json!({"pair":pair,"A_seconds":a.seconds,"B_seconds":b.seconds,"tokens":32,"bit_exact":true,"counts":a.counts});
                report["pairs"]
                    .as_array_mut()
                    .context("invalid pairs")?
                    .push(row.clone());
                save(&report)?;
                println!("{row}");
            }
            ensure!(
                report["pairs"]
                    .as_array()
                    .is_some_and(|pairs| pairs.len() == 8),
                "incomplete resident campaign"
            );
            Ok(())
        })();
        if let Err(error) = &result {
            report["status"] = "failed".into();
            report["error"] = format!("{error:#}").into();
        } else {
            report["status"] = "complete".into();
            report["parity"] = true.into();
        }
        save(&report)?;
        result
    }

    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL; run alone"]
    fn dense_mlp_batch_matches_serial_layers() -> Result<()> {
        let model = crate::linear::with_lane_order_test(true, || {
            Qwen35Moe::load(Path::new(&std::env::var("MLXL3_QWEN_TEST_MODEL")?))
        })?;
        ensure!(
            model.layers.len() == 64 && model.mtp_layout.hidden_size == 5120,
            "requires dense Qwen27B fixture"
        );
        let mut cases = 0;
        for (index, layer) in model.layers.iter().enumerate() {
            let mlp = match layer {
                Layer::Linear(layer) => &layer.mlp,
                Layer::Attention(layer) => &layer.mlp,
            };
            let Mlp::Dense(dense) = mlp else {
                anyhow::bail!("fixture is not dense");
            };
            ensure!(
                matches!(dense.inputs, ProjectionBundle::Grouped(_)) && dense.down.is_exl3(),
                "requires EXL3 MLP fixture"
            );
            if index == 0 {
                let value = Array::from_f16_bits(&vec![0; 5120], &[1, 1, 5120])?;
                let too_many = (0..9)
                    .map(|_| value.try_clone())
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    mlp.forward_verification(&too_many, 5120).is_err(),
                    "oversized MLP accepted"
                );
                let wrong_rank = value.reshape(&[1, 5120])?;
                ensure!(
                    mlp.forward_verification(&[wrong_rank], 5120).is_err(),
                    "malformed MLP accepted"
                );
                ensure!(
                    mlp.forward_verification(&[value], 4096).is_err(),
                    "wrong MLP width accepted"
                );
            }
            for rows in [2, 3, 4] {
                let inputs = (0..rows)
                    .map(|row| {
                        let bits = (0..5120)
                            .map(|column| match column % 257 {
                                0 => 0,
                                1 => 0x8000,
                                2 => 1,
                                3 => 0x8001,
                                _ => f16::from_f32(
                                    ((index * 17 + row * 71 + column * 37) % 1021) as f32 / 512.0
                                        - 1.0,
                                )
                                .to_bits(),
                            })
                            .collect::<Vec<_>>();
                        Array::from_f16_bits(&bits, &[1, 1, 5120])
                    })
                    .collect::<Result<Vec<_>>>()?;
                let expected = crate::linear::with_lane_order_test(false, || {
                    with_dense_mlp_batch(false, || mlp.forward_verification(&inputs, 5120))
                })?
                .iter()
                .map(Array::to_f16_bits)
                .collect::<Result<Vec<_>>>()?;
                ensure!(
                    expected.len() == rows
                        && expected.iter().all(|row| row.len() == 5120
                            && row.iter().all(|&v| f16::from_bits(v).is_finite())),
                    "invalid serial MLP oracle"
                );
                for mb3 in [false, true] {
                    let actual = crate::linear::with_lane_order_test(true, || {
                        crate::linear::with_grouped_mb3_test(mb3, || {
                            with_dense_mlp_batch(true, || mlp.forward_verification(&inputs, 5120))
                        })
                    })?;
                    ensure!(
                        actual.len() == rows
                            && actual.iter().all(|row| row.shape() == [1, 1, 5120]),
                        "invalid MLP batch shape"
                    );
                    let actual = actual
                        .iter()
                        .map(Array::to_f16_bits)
                        .collect::<Result<Vec<_>>>()?;
                    ensure!(
                        actual == expected,
                        "MLP differs layer={index} rows={rows} MB3={mb3}"
                    );
                    cases += 1;
                }
            }
            ensure!(
                mlp.forward_verification(&[], 5120).is_err(),
                "empty MLP accepted"
            );
            println!("dense MLP exact: layer={index}, M2/3/4, MB3 OFF/ON");
        }
        ensure!(cases == 384, "missing MLP comparisons");
        Ok(())
    }

    #[test]
    fn dense_mlp_batch_override_restores_after_panic() {
        assert_eq!(DENSE_MLP_BATCH_OVERRIDE.with(std::cell::Cell::get), None);
        with_dense_mlp_batch(false, || {
            assert!(!dense_mlp_batch_enabled());
            with_dense_mlp_batch(true, || assert!(dense_mlp_batch_enabled()));
            assert!(
                std::panic::catch_unwind(|| with_dense_mlp_batch(true, || panic!("test failure")))
                    .is_err()
            );
            assert!(!dense_mlp_batch_enabled());
            std::thread::spawn(|| {
                assert_eq!(DENSE_MLP_BATCH_OVERRIDE.with(std::cell::Cell::get), None)
            })
            .join()
            .unwrap();
        });
        assert_eq!(DENSE_MLP_BATCH_OVERRIDE.with(std::cell::Cell::get), None);
    }

    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL; run alone"]
    fn dense_smallm_dispatch_matches_serial_prefixes() -> Result<()> {
        check_dense_smallm_prefixes(&[2, 3, 4, 8], false)
    }

    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL; run alone"]
    fn dense_m3_fallback_matches_serial_prefixes() -> Result<()> {
        check_dense_smallm_prefixes(&[3], false)
    }

    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL; run alone"]
    fn dense_lane_order_matches_stock_prefixes() -> Result<()> {
        check_dense_smallm_prefixes(&[1, 2, 3, 4], true)
    }

    fn check_dense_smallm_prefixes(widths: &[usize], lane_order: bool) -> Result<()> {
        let mut model = crate::linear::with_lane_order_test(lane_order, || {
            Qwen35Moe::load(Path::new(&std::env::var("MLXL3_QWEN_TEST_MODEL")?))
        })?;
        ensure!(
            model.layers.len() == 64
                && model.vocab == 248320
                && model.mtp_layout.hidden_size == 5120,
            "requires dense Qwen27B fixture"
        );
        model.pipeline = false;
        model.mtp_pipeline = false;
        for length in [24, 257] {
            model.reset();
            let prefix = (0..length).map(|i| (i * 37 + 1) as u32).collect::<Vec<_>>();
            crate::linear::with_lane_order_test(false, || model.forward_mtp(&prefix))?;
            let base = model.snapshot()?;
            for &total in widths {
                model.mtp_pipeline = false;
                model.restore(base.clone())?;
                let tokens = (0..total).map(|i| (i * 53 + 1) as u32).collect::<Vec<_>>();
                let mut expected_logits = Vec::new();
                let mut expected_prefixes = Vec::new();
                crate::linear::with_lane_order_test(false, || {
                    crate::linear::with_grouped_mb3_test(false, || -> Result<()> {
                        for &token in &tokens {
                            let bits = model.forward(token)?.to_f16_bits()?;
                            ensure!(
                                bits.len() == 248320
                                    && bits.iter().all(|&v| f16::from_bits(v).is_finite()),
                                "invalid serial logits"
                            );
                            expected_logits.extend(bits);
                            let hidden = model.mtp_hidden()?.to_f16_bits()?;
                            ensure!(
                                hidden.len() == 5120
                                    && hidden.iter().all(|&v| f16::from_bits(v).is_finite()),
                                "invalid serial hidden"
                            );
                            expected_prefixes.push((state_bytes(&model)?, hidden));
                        }
                        Ok(())
                    })
                })?;
                for (batch, mb3, pipeline) in [
                    (false, false, false),
                    (true, false, false),
                    (false, true, false),
                    (true, true, false),
                    (true, true, true),
                ] {
                    model.mtp_pipeline = pipeline;
                    crate::linear::with_lane_order_test(lane_order, || {
                        with_dense_mlp_batch(batch, || -> Result<()> {
                            crate::linear::with_grouped_mb3_test(mb3, || -> Result<()> {
                                for retained in 1..=total {
                                    model.restore(base.clone())?;
                                    let (logits, raw) = model.verify_mtp(&tokens)?;
                                    let bits = logits.to_f16_bits()?;
                                    ensure!(
                                        bits.len() == total * 248320
                                            && bits.iter().all(|&v| f16::from_bits(v).is_finite()),
                                        "invalid verify logits"
                                    );
                                    ensure!(
                                        bits == expected_logits,
                                        "logits differ prefix={length} M={total} MB3={mb3} pipeline={pipeline}"
                                    );
                                    ensure!(
                                        raw.shape() == [1, total as i32, 5120],
                                        "invalid verify hidden shape"
                                    );
                                    let hidden = raw.to_f16_bits()?;
                                    ensure!(
                                        hidden.len() == total * 5120
                                            && hidden
                                                .iter()
                                                .all(|&v| f16::from_bits(v).is_finite()),
                                        "invalid verify hidden"
                                    );
                                    for (row, (_, expected)) in expected_prefixes.iter().enumerate()
                                    {
                                        ensure!(
                                            hidden[row * 5120..(row + 1) * 5120] == *expected,
                                            "verify hidden differs"
                                        );
                                    }
                                    model.commit_dflash_verification(retained, total)?;
                                    model.set_mtp_hidden(raw.slice(
                                        1,
                                        retained as i32 - 1,
                                        retained as i32,
                                    )?)?;
                                    let actual =
                                        (state_bytes(&model)?, model.mtp_hidden()?.to_f16_bits()?);
                                    ensure!(
                                        actual == expected_prefixes[retained - 1],
                                        "rollback differs prefix={length} M={total} retained={retained} batch={batch} MB3={mb3} pipeline={pipeline}"
                                    );
                                    let saved = model.snapshot()?;
                                    let mut continuation = Vec::new();
                                    for token in [113, 127] {
                                        let bits = model.forward(token)?.to_f16_bits()?;
                                        ensure!(
                                            bits.len() == 248320
                                                && bits
                                                    .iter()
                                                    .all(|&v| f16::from_bits(v).is_finite()),
                                            "invalid post-commit continuation logits"
                                        );
                                        continuation.push(bits);
                                    }
                                    let continued_states = state_bytes(&model)?;
                                    crate::linear::with_lane_order_test(
                                        false,
                                        || -> Result<()> {
                                            model.restore(base.clone())?;
                                            for &token in &tokens[..retained] {
                                                model.forward(token)?;
                                            }
                                            for (index, token) in [113, 127].into_iter().enumerate()
                                            {
                                                let bits = model.forward(token)?.to_f16_bits()?;
                                                ensure!(
                                                    bits.len() == 248320
                                                        && bits.iter().all(|&v| f16::from_bits(v).is_finite()),
                                                    "invalid serial continuation logits"
                                                );
                                                ensure!(
                                                    bits == continuation[index],
                                                    "post-commit continuation logits differ"
                                                );
                                            }
                                            ensure!(
                                                state_bytes(&model)? == continued_states,
                                                "post-commit continuation states differ"
                                            );
                                            Ok(())
                                        },
                                    )?;
                                    model.restore(saved)?;
                                }
                                Ok(())
                            })
                        })
                    })?;
                    println!(
                        "dense dispatch exact: prefix={length} M={total} batch={batch} MB3={mb3} pipeline={pipeline}, {total} commits and continuations, 128 state arrays"
                    );
                }
                crate::array::synchronize()?;
                crate::array::clear_cache()?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL; run alone, no concurrent builds"]
    fn checkpoint_dense_decode_tiles_paired() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let prefix = (0..69).map(|i| (i * 37 + 1) as u32).collect::<Vec<_>>();
        model.forward_tokens(&prefix)?;
        let snapshot = model.snapshot()?;
        let mut execute = |enabled| -> Result<(f64, Vec<u16>, Vec<Vec<u8>>)> {
            crate::linear::with_dense_decode_nt4_test(enabled, || {
                model.restore(snapshot.clone())?;
                let started = Instant::now();
                let mut last = None;
                for i in 0..16 {
                    last = Some(model.forward((i * 53 + 1) as u32)?);
                }
                let seconds = started.elapsed().as_secs_f64();
                let logits = last
                    .context("missing decode benchmark logits")?
                    .to_f16_bits()?;
                ensure!(
                    logits.len() == 248320 && logits.iter().all(|&v| f16::from_bits(v).is_finite()),
                    "invalid dense benchmark logits"
                );
                let states = state_bytes(&model)?;
                ensure!(states.len() == 128, "invalid dense benchmark state count");
                Ok((seconds, logits, states))
            })
        };
        for enabled in [false, true, true, false] {
            execute(enabled)?;
        }
        for pair in 0..8 {
            let (a, b) = if pair % 2 == 0 {
                (execute(false)?, execute(true)?)
            } else {
                let b = execute(true)?;
                (execute(false)?, b)
            };
            ensure!(a.1 == b.1, "paired benchmark logits differ at pair={pair}");
            for (index, (expected, actual)) in a.2.iter().zip(&b.2).enumerate() {
                ensure!(
                    expected == actual,
                    "paired benchmark state differs at pair={pair}, array={index}"
                );
            }
            println!(
                "{}",
                serde_json::json!({
                    "pair": pair, "tokens": 16, "A_seconds": a.0, "B_seconds": b.0,
                    "bit_exact": true, "state_arrays": a.2.len(), "logits": a.1.len(),
                    "boundary": "eager model forward only, forced IDs, one checkpoint and snapshot"
                })
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires MLXL3_QWEN_TEST_MODEL, reference directory and physical Apple GPU"]
    fn checkpoint_optimization_matches_saved_logits_and_states() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let reference = std::path::PathBuf::from(std::env::var("MLXL3_QWEN_REFERENCE_DIR")?);
        let write = std::env::var("MLXL3_QWEN_WRITE_REFERENCE").as_deref() == Ok("1");
        if write {
            std::fs::create_dir_all(&reference)?;
        }
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        if std::env::var("MLXL3_QWEN_TEST_CLEAR_CACHE").as_deref() == Ok("1") {
            crate::array::clear_cache()?;
        }
        for length in [23, 128, 256] {
            model.reset();
            let tokens = (0..length).map(|i| (i * 37 + 1) as u32).collect::<Vec<_>>();
            let mut logits = model.forward_tokens(&tokens)?;
            for step in 0..=3 {
                if step > 0 {
                    logits = model.forward((step * 53) as u32)?;
                }
                let bits = logits.to_f16_bits()?;
                assert_eq!(bits.len(), model.vocab as usize);
                assert!(bits.iter().all(|&value| f16::from_bits(value).is_finite()));
                let mut arrays = state_bytes(&model)?;
                assert_eq!(arrays.len(), model.layers.len() * 2);
                arrays.push(bits.iter().flat_map(|bits| bits.to_ne_bytes()).collect());
                for (index, bytes) in arrays.iter().enumerate() {
                    let file =
                        reference.join(format!("prefill{length}-step{step}-array{index}.bin"));
                    if write {
                        std::fs::write(file, bytes)?;
                    } else {
                        ensure!(
                            std::fs::read(&file)? == *bytes,
                            "optimization parity differs at prefill={length} step={step} array={index}"
                        );
                    }
                }
                println!(
                    "prefill={length} step={step}: {} state arrays and {} finite logits {}",
                    arrays.len() - 1,
                    bits.len(),
                    if write { "saved" } else { "bit-identical" }
                );
            }
        }
        let enabled_layers = model
            .layers
            .iter()
            .filter(|layer| matches!(layer, Layer::Linear(layer) if layer.replay_enabled))
            .count();
        assert_eq!(
            crate::array::replay_calls_for_check(),
            enabled_layers * 6,
            "wrong replay path"
        );
        eprintln!(
            "Q36 actual replay applications: {}; enabled layers: {enabled_layers}",
            crate::array::replay_calls_for_check()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and physical Apple GPU"]
    fn mtp_prefill_verification_and_rollback_match_target() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new(
            &std::env::var("MLXL3_MTP_TEST_MODEL")
                .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-EXL3-2.49bpw".into()),
        ))?;
        for time in [1, 23, 24, 129, 256] {
            let prefix = (0..time).map(|i| 1 + i % 31).collect::<Vec<_>>();
            model.reset();
            let expected = if time < 24 {
                model.prefill_serial(&prefix)?
            } else {
                model.forward_tokens(&prefix)?
            }
            .to_f16_bits()?;
            let state = state_bytes(&model)?;
            model.reset();
            let (actual, raw) = model.forward_mtp(&prefix)?;
            assert_eq!(actual.to_f16_bits()?, expected, "MTP prefill {time}");
            assert_eq!(state_bytes(&model)?, state, "MTP prefill states {time}");
            assert_eq!(raw.shape(), [1, time as i32, model.mtp_layout.hidden_size]);
            let saved = model.snapshot()?;
            for total in 1..=8 {
                let verification = (1..=total as u32).collect::<Vec<_>>();
                for retained in 1..=total {
                    model.restore(saved.clone())?;
                    let mut expected_logits = Vec::new();
                    for &token in &verification {
                        expected_logits.extend(model.forward(token)?.to_f16_bits()?);
                    }
                    model.restore(saved.clone())?;
                    for token in &verification[..retained] {
                        model.forward(*token)?.eval()?;
                    }
                    let states = state_bytes(&model)?;
                    let hidden = model.mtp_hidden()?.to_f16_bits()?;
                    model.restore(saved.clone())?;
                    let (actual, raw) = model.verify_mtp(&verification)?;
                    assert_eq!(actual.to_f16_bits()?, expected_logits, "MTP verify {time}");
                    model.commit_dflash_verification(retained, total)?;
                    model.set_mtp_hidden(raw.slice(1, retained as i32 - 1, retained as i32)?)?;
                    assert_eq!(
                        state_bytes(&model)?,
                        states,
                        "MTP rollback {time}/{retained}"
                    );
                    assert_eq!(model.mtp_hidden()?.to_f16_bits()?, hidden);
                }
            }
        }
        for invalid in [vec![], vec![model.vocab as u32], vec![1; 9]] {
            assert!(model.verify_mtp(&invalid).is_err());
            assert_eq!(
                model.offset(),
                0,
                "failed verification must discard partial state"
            );
        }
        assert!(model.forward_mtp(&[]).is_err());
        assert!(model.forward_mtp(&[model.vocab as u32]).is_err());
        model.context_limit = 1;
        model.forward_mtp(&[1])?;
        assert!(model.verify_mtp(&[1]).is_err());
        assert_eq!(model.offset(), 0);
        Ok(())
    }

    /// Q36-GPU-ATTRIBUTION-P8: one AR step split into synchronously evaluated blocks, each
    /// stamped with CLOCK_UPTIME_RAW so CB timing records can be attributed; the split path
    /// must reproduce `forward` bit for bit (logits and every state) at every step.
    #[test]
    #[ignore = "physical GPU, MLXL3_QWEN_TEST_MODEL and MLXL3_Q36_TIMELINE_PATH; diagnostic, run alone"]
    fn q36_decode_block_timeline() -> Result<()> {
        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock: u32) -> u64;
        }
        const CLOCK_UPTIME_RAW: u32 = 8;
        let now = || unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) };
        let output_path = std::env::var("MLXL3_Q36_TIMELINE_PATH")?;
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        model.pipeline = false;
        let prompt = (0..23)
            .map(|index| (index * 37 + 1) as u32)
            .collect::<Vec<_>>();
        let mut token = model.forward_tokens(&prompt)?.argmax()?.to_u32()?[0];
        let (warmup, measured) = (2usize, 16usize);
        let mut rows = Vec::new();
        let stamp = |rows: &mut Vec<serde_json::Value>,
                     step: usize,
                     layer: i64,
                     block: &str,
                     start: u64,
                     outputs: &[&Array]|
         -> Result<()> {
            for value in outputs {
                value.eval()?;
            }
            rows.push(serde_json::json!({
                "step": step, "layer": layer, "block": block, "t0_ns": start, "t1_ns": now()
            }));
            Ok(())
        };
        for step in 0..warmup + measured {
            let before = model.snapshot()?;
            let expected = model.forward(token)?.to_f16_bits()?;
            let expected_state = state_bytes(&model)?;
            let expected_offset = model.offset;
            model.restore(before)?;

            let start = now();
            let id = Array::from_i32(&[token as i32], &[1, 1])?;
            let mut hidden = model.embeddings.take(&id, 0)?;
            stamp(&mut rows, step, -1, "embed", start, &[&hidden])?;
            for (index, layer) in model.layers.iter_mut().enumerate() {
                let index = index as i64;
                let (x, mlp, residual) = match layer {
                    Layer::Linear(l) => {
                        let start = now();
                        let g = &mut l.attention;
                        g.verification_conv_input = None;
                        g.verification_recurrent_tape = None;
                        let normalized = hidden.rms_norm(&l.input_norm, l.eps)?;
                        let inputs = g.inputs.forward(&normalized)?;
                        let qkv = inputs[0].try_clone()?;
                        let z = inputs[1].reshape(&[1, 1, g.value_heads, g.value_dim])?;
                        let b = g.b.forward(&normalized)?;
                        let a = g.a.forward(&normalized)?;
                        stamp(&mut rows, step, index, "gdn_in", start, &[&qkv, &z, &b, &a])?;
                        let start = now();
                        let (q, k, v, _) = g.prepare_recurrence_inputs(&qkv, 1, false, true)?;
                        let state = g.recurrent_state.as_ref().context("missing state")?;
                        let (out, state) = gated_delta::step_with_gates(
                            &q, &k, &v, &a, &b, &g.a_log, &g.dt_bias, state,
                        )?;
                        let conv = g.conv_state.as_ref().context("missing conv state")?;
                        stamp(
                            &mut rows,
                            step,
                            index,
                            "gdn_recurrence",
                            start,
                            &[&out, &state, conv],
                        )?;
                        g.recurrent_state = Some(state);
                        let start = now();
                        let values = g.value_heads * g.value_dim;
                        let gated = g.output_gate(&z, &out.rms_norm(&g.norm, g.eps)?)?;
                        let attention = g.output.forward(&gated.reshape(&[1, 1, values])?)?;
                        stamp(&mut rows, step, index, "gdn_out", start, &[&attention])?;
                        let start = now();
                        let (residual, post) =
                            post_attention_norm(&hidden, &attention, &l.post_norm, l.eps)?;
                        (start, &l.mlp, (residual, post, l.hidden))
                    }
                    Layer::Attention(l) => {
                        let start = now();
                        let attention = l
                            .attention
                            .forward(&hidden.rms_norm(&l.input_norm, l.eps)?)?;
                        stamp(&mut rows, step, index, "attn_mixer", start, &[&attention])?;
                        let start = now();
                        let (residual, post) =
                            post_attention_norm(&hidden, &attention, &l.post_norm, l.eps)?;
                        (start, &l.mlp, (residual, post, l.hidden))
                    }
                };
                let (residual, post, width) = residual;
                let Mlp::Moe(moe) = mlp else {
                    anyhow::bail!("timeline expects the MoE Qwen target");
                };
                let post = post.reshape(&[1, width])?;
                let (selected, scores) = moe.routes(&post)?;
                stamp(
                    &mut rows,
                    step,
                    index,
                    "moe_router",
                    x,
                    &[&selected, &scores, &residual],
                )?;
                let start = now();
                let routed = moe.experts.forward(&post, &selected, &scores)?;
                stamp(&mut rows, step, index, "moe_experts", start, &[&routed])?;
                let start = now();
                let mlp = routed.add(&moe.shared(&post)?)?;
                hidden = residual.add(&mlp.reshape(&[1, 1, width])?)?;
                stamp(&mut rows, step, index, "moe_shared", start, &[&hidden])?;
            }
            let start = now();
            model.last_hidden = Some(hidden.slice(1, 0, 1)?);
            let normalized = hidden.slice(1, 0, 1)?.rms_norm(&model.norm, model.eps)?;
            let logits = model.head.forward(&normalized)?;
            stamp(&mut rows, step, 40, "head", start, &[&logits])?;
            model.offset += 1;
            let actual = logits.to_f16_bits()?;
            ensure!(
                actual.len() == model.vocab as usize
                    && actual
                        .iter()
                        .all(|&value| f16::from_bits(value).is_finite()),
                "invalid split logits at step {step}"
            );
            ensure!(actual == expected, "split logits differ at step {step}");
            ensure!(
                state_bytes(&model)? == expected_state && model.offset == expected_offset,
                "split states differ at step {step}"
            );
            token = logits.argmax()?.to_u32()?[0];
        }
        let report = serde_json::json!({
            "test": "q36_decode_block_timeline", "warmup_steps": warmup, "measured_steps": measured,
            "prompt_tokens": prompt.len(), "parity": "logits and 80 states bit-identical to forward at every step",
            "layers": model.layers.len(), "rows": rows,
        });
        std::fs::write(&output_path, serde_json::to_vec_pretty(&report)?)?;
        println!(
            "timeline exact: {} steps, {} rows -> {output_path}",
            warmup + measured,
            report["rows"].as_array().map_or(0, Vec::len)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and physical Apple GPU; run alone"]
    fn layer_pipeline_matches_unscheduled_logits_and_states() -> Result<()> {
        let path = std::env::var("MLXL3_MTP_TEST_MODEL")
            .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-EXL3-2.49bpw".into());
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        match std::env::var("MLXL3_QWEN_PIPELINE").as_deref() {
            Ok("0") => assert!(!model.pipeline && !model.mtp_pipeline),
            _ => assert!(model.pipeline && model.mtp_pipeline),
        }
        println!("pipeline stride={}", model.pipeline_stride);
        for length in [23, 24, 257] {
            let tokens = (0..length)
                .map(|index| (index * 37 + 1) as u32)
                .collect::<Vec<_>>();
            let mut expected = Vec::new();
            for enabled in [false, true] {
                model.pipeline = enabled;
                model.mtp_pipeline = enabled;
                model.reset();
                let mut logits = model.forward_mtp(&tokens)?.0;
                for step in 0..=16 {
                    if step > 0 {
                        logits = model.forward((step * 53) as u32)?;
                    }
                    let bits = logits.to_f16_bits()?;
                    assert_eq!(bits.len(), model.vocab as usize);
                    assert!(bits.iter().all(|&value| f16::from_bits(value).is_finite()));
                    let state = state_bytes(&model)?;
                    assert_eq!(state.len(), model.layers.len() * 2);
                    assert_eq!(
                        model.mtp_hidden()?.shape(),
                        [1, 1, model.mtp_layout.hidden_size]
                    );
                    let hidden = model.mtp_hidden()?.to_f16_bits()?;
                    assert_eq!(hidden.len(), model.mtp_layout.hidden_size as usize);
                    assert!(
                        hidden
                            .iter()
                            .all(|&value| f16::from_bits(value).is_finite())
                    );
                    let row = (bits, state, hidden);
                    if enabled {
                        assert!(
                            row == expected[step],
                            "pipeline parity length={length} step={step}"
                        );
                    } else {
                        expected.push(row);
                    }
                }
            }
            println!(
                "pipeline exact: prefill={length}, 17 finite logits/hidden/states, {} state arrays",
                model.layers.len() * 2
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen/MTP checkpoints and physical Apple GPU"]
    fn mtp_lookup_accepts_rejects_and_repairs_exact_caches() -> Result<()> {
        use crate::mtp::{Head, Session};
        let mut model = Qwen35Moe::load(Path::new(
            &std::env::var("MLXL3_MTP_TEST_MODEL")
                .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-EXL3-2.49bpw".into()),
        ))?;
        let mut head = Head::load(
            Path::new(
                &std::env::var("MLXL3_MTP_TEST_HEAD")
                    .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-MTP-4bit".into()),
            ),
            &model,
        )?;
        for depth in 1..=3 {
            for accepted_count in (0..=depth).chain(std::iter::once(usize::MAX)) {
                model.reset();
                head.reset()?;
                let prefix = vec![1; 24];
                let (logits, raw) = model.forward_mtp(&prefix)?;
                head.extend_cache(&model, &raw.slice(1, 0, 23)?, &prefix[1..])?;
                let mut anchor = logits.chat_greedy_ids()?[0];
                let initial = model.snapshot()?;
                let mut next = anchor;
                let mut oracle = Vec::new();
                for _ in 0..depth {
                    next = model.forward(next)?.chat_greedy_ids()?[0];
                    oracle.push(next);
                }
                model.restore(initial)?;
                let truncated = accepted_count == usize::MAX;
                let proposals = if truncated {
                    vec![anchor]
                } else {
                    let mut proposals = oracle.clone();
                    if accepted_count < depth {
                        proposals[accepted_count] =
                            (proposals[accepted_count] + 1) % model.mtp_layout().vocab_size as u32;
                    }
                    proposals
                };
                // An adversarial proposer fixture, independent of model history:
                // force each acceptance boundary, including a one-ID overlap.
                let history = if truncated {
                    vec![anchor; 9]
                } else {
                    let suffix = [101, 102, 103, 104, 105, 106, 107];
                    let mut history = suffix.to_vec();
                    history.push(anchor);
                    history.extend(&proposals);
                    history.push(123);
                    history.extend(suffix);
                    history
                };
                assert_eq!(
                    crate::speculative::prompt_lookup(&history, anchor, depth, |_| true),
                    Some(proposals.as_slice())
                );
                let expected_accepted = if truncated {
                    usize::from(oracle[0] == anchor)
                } else {
                    accepted_count
                };
                let mut session = Session::new(depth)?;
                session.enable_prompt_lookup(&history);
                for block in 0..2 {
                    let saved = model.snapshot()?;
                    let head_saved = head.snapshot()?;
                    let start = model.offset();
                    let first =
                        session.advance(&mut model, &mut head, anchor, 512, 64, |_| true)?;
                    let retained = (model.offset() - start) as usize;
                    assert!((1..=depth + 1).contains(&retained));
                    let mut actual = vec![first];
                    for _ in 1..retained {
                        actual.push(session.advance(
                            &mut model,
                            &mut head,
                            *actual.last().unwrap(),
                            512,
                            64,
                            |_| true,
                        )?);
                    }
                    if block == 0 {
                        assert_eq!(session.lookup_blocks, 1);
                        assert_eq!(session.proposed, proposals.len());
                        assert_eq!(session.accepted, expected_accepted);
                        assert_eq!(retained, 1 + expected_accepted);
                    } else if expected_accepted == 0 {
                        assert_eq!(
                            session.lookup_blocks, 1,
                            "lookup must stop after full rejection"
                        );
                    }
                    let actual_states = state_bytes(&model)?;
                    assert_eq!(actual_states.len(), model.layers.len() * 2);
                    let actual_hidden = model.mtp_hidden()?.to_bytes()?;
                    let actual_head = head.cache_bytes()?;
                    model.restore(saved)?;
                    head.restore(head_saved)?;
                    let mut expected = Vec::new();
                    for _ in 0..retained {
                        head.extend_cache(&model, &model.mtp_hidden()?.try_clone()?, &[anchor])?;
                        anchor = model.forward(anchor)?.chat_greedy_ids()?[0];
                        expected.push(anchor);
                    }
                    assert_eq!(
                        actual, expected,
                        "lookup tokens D{depth}/accept{accepted_count}/block{block}"
                    );
                    assert_eq!(actual_states, state_bytes(&model)?);
                    assert_eq!(actual_hidden, model.mtp_hidden()?.to_bytes()?);
                    assert_eq!(actual_head, head.cache_bytes()?);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen/MTP checkpoints and physical Apple GPU"]
    fn mtp_recursive_sessions_match_greedy_and_exact_caches() -> Result<()> {
        use crate::mtp::{Head, Session};
        let mut model = Qwen35Moe::load(Path::new(
            &std::env::var("MLXL3_MTP_TEST_MODEL")
                .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-EXL3-2.49bpw".into()),
        ))?;
        let head_path = std::env::var("MLXL3_MTP_TEST_HEAD")
            .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-MTP-4bit".into());
        let mut head = Head::load(Path::new(&head_path), &model)?;
        for depth in 1..=4 {
            model.reset();
            head.reset()?;
            let prefix_len = 24;
            let prefix = vec![1; prefix_len as usize];
            let (logits, raw) = model.forward_mtp(&prefix)?;
            head.extend_cache(&model, &raw.slice(1, 0, prefix_len - 1)?, &prefix[1..])?;
            let mut anchor = logits.chat_greedy_ids()?[0];
            let saved_head = head.snapshot()?;
            let standalone = head.forward(
                &model,
                &raw.slice(1, prefix_len - 1, prefix_len)?,
                &[anchor],
            )?;
            assert_eq!(standalone.shape(), &[1, 1, model.mtp_layout().vocab_size]);
            let values = standalone.to_f32()?;
            assert_eq!(values.len(), model.mtp_layout().vocab_size as usize);
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.));
            head.restore(saved_head)?;
            let mut session = Session::new(depth.min(3))?;
            type StoredKv = Vec<(Vec<i32>, Dtype, Vec<u8>)>;
            let stored_kv = |model: &Qwen35Moe| -> Result<StoredKv> {
                let mut buffers = Vec::new();
                for layer in &model.layers {
                    if let Layer::Attention(layer) = layer {
                        for cache in [&layer.attention.keys, &layer.attention.values]
                            .into_iter()
                            .flatten()
                        {
                            buffers.push((
                                cache.shape().to_vec(),
                                cache.dtype(),
                                cache.to_bytes()?,
                            ));
                        }
                    }
                }
                ensure!(!buffers.is_empty(), "missing raw KV storage");
                Ok(buffers)
            };
            for block in 0..8 {
                let effective_depth = if depth == 4 {
                    [0, 3, 0, 1, 2, 0, 3, 1][block]
                } else {
                    depth
                };
                if depth == 4 {
                    session.force_depth_for_check(effective_depth);
                }
                let saved = model.snapshot()?;
                let head_saved = head.snapshot()?;
                let start = model.offset();
                let first = session.advance(&mut model, &mut head, anchor, 512, 64, |_| true)?;
                let retained = (model.offset() - start) as usize;
                assert!((1..=effective_depth + 1).contains(&retained));
                let mut actual = vec![first];
                assert!(
                    session
                        .advance(&mut model, &mut head, first, 512, 0, |_| true)
                        .is_err()
                );
                for _ in 1..retained {
                    let next = session.advance(
                        &mut model,
                        &mut head,
                        *actual.last().unwrap(),
                        512,
                        64,
                        |_| true,
                    )?;
                    actual.push(next);
                }
                let actual_state = state_bytes(&model)?;
                let actual_storage = stored_kv(&model)?;
                let actual_hidden = model.mtp_hidden()?.to_bytes()?;
                let actual_head = head.cache_bytes()?;
                model.restore(saved)?;
                head.restore(head_saved)?;
                let mut expected = Vec::new();
                for _ in 0..retained {
                    let previous_hidden = model.mtp_hidden()?.try_clone()?;
                    head.extend_cache(&model, &previous_hidden, &[anchor])?;
                    anchor = model.forward(anchor)?.chat_greedy_ids()?[0];
                    expected.push(anchor);
                }
                assert_eq!(
                    actual, expected,
                    "target tokens depth={depth} block={block}"
                );
                assert_eq!(
                    actual_state,
                    state_bytes(&model)?,
                    "target states depth={depth} block={block}"
                );
                assert_eq!(actual_hidden, model.mtp_hidden()?.to_bytes()?);
                assert_eq!(
                    actual_storage,
                    stored_kv(&model)?,
                    "raw KV depth={depth} block={block}"
                );
                let expected_head = head.cache_bytes()?;
                assert!(
                    actual_head == expected_head,
                    "head KV depth={depth} block={block}, first key/value byte differences={:?}/{:?}",
                    actual_head
                        .0
                        .iter()
                        .zip(&expected_head.0)
                        .position(|(a, b)| a != b),
                    actual_head
                        .1
                        .iter()
                        .zip(&expected_head.1)
                        .position(|(a, b)| a != b)
                );
            }
            eprintln!(
                "MTP{depth}: {}/{} accepted in {} exact blocks",
                session.accepted, session.proposed, session.blocks
            );
        }
        assert!(Session::new(0).is_err());
        assert!(Session::new(4).is_err());
        // Exercise the actual optional artifact loader, including incomplete
        // conversions, without rewriting either original checkpoint.
        let temporary = tempfile::tempdir()?;
        for file in ["config.json", "model.safetensors"] {
            std::os::unix::fs::symlink(
                Path::new(&head_path).join(file).canonicalize()?,
                temporary.path().join(file),
            )?;
        }
        let h = model.mtp_layout();
        let metadata = serde_json::json!({"input":h.hidden_size,"output":h.vocab_size,
                                         "bits":4,"group_size":64,"mode":"affine"});
        let mut invalid = vec![serde_json::Value::Null, serde_json::json!({})];
        for (key, value) in [
            ("input", serde_json::json!(h.hidden_size + 64)),
            ("output", serde_json::json!(h.vocab_size + 1)),
            ("bits", serde_json::json!(8)),
            ("group_size", serde_json::json!(32)),
            ("mode", serde_json::json!("symmetric")),
            ("unknown", serde_json::json!(true)),
        ] {
            let mut altered = metadata.clone();
            altered[key] = value;
            invalid.push(altered);
        }
        invalid.push(metadata.clone()); // valid metadata, missing weight payload
        for ids in [
            serde_json::json!([]),
            serde_json::json!([0]),
            serde_json::json!([1, 1]),
            serde_json::json!([2, 1]),
            serde_json::json!([0, h.vocab_size]),
            serde_json::json!([-1, 0]),
            serde_json::json!([0, 4294967296u64]),
            serde_json::Value::Null,
        ] {
            let mut altered = metadata.clone();
            altered["output"] = serde_json::json!(2);
            altered["token_ids"] = ids;
            invalid.push(altered);
        }
        let offset = model.offset();
        for metadata in invalid {
            std::fs::write(
                temporary.path().join("draft_head_q4.json"),
                serde_json::to_vec(&metadata)?,
            )?;
            assert!(Head::load(temporary.path(), &model).is_err());
            assert_eq!(model.offset(), offset);
        }
        // Sparse disposable payloads exercise real header validation without
        // reading or allocating an incompatible projection on the GPU.
        std::fs::write(
            temporary.path().join("draft_head_q4.json"),
            serde_json::to_vec(&metadata)?,
        )?;
        for (weight_dtype, scales_dtype, biases_dtype) in [
            ("F32", "F16", "F16"),
            ("U32", "U16", "F16"),
            ("U32", "F16", "U16"),
        ] {
            use std::io::Write;
            let mut header = serde_json::Map::new();
            let mut end = 0u64;
            for (name, dtype, width, bytes) in [
                ("weight", weight_dtype, h.hidden_size / 8, 4),
                ("scales", scales_dtype, h.hidden_size / 64, 2),
                ("biases", biases_dtype, h.hidden_size / 64, 2),
            ] {
                let start = end;
                end += h.vocab_size as u64 * width as u64 * bytes;
                header.insert(
                    format!("lm_head.{name}"),
                    serde_json::json!({
                        "dtype":dtype, "shape":[h.vocab_size,width], "data_offsets":[start,end]
                    }),
                );
            }
            let encoded = serde_json::to_vec(&header)?;
            let mut file =
                std::fs::File::create(temporary.path().join("draft_head_q4.safetensors"))?;
            file.write_all(&(encoded.len() as u64).to_le_bytes())?;
            file.write_all(&encoded)?;
            file.set_len(8 + encoded.len() as u64 + end)?;
            let error = Head::load(temporary.path(), &model)
                .err()
                .expect("incompatible dtype must fail before GPU allocation");
            assert!(
                error
                    .to_string()
                    .contains("invalid draft Q4 tensor coverage, shapes or dtypes"),
                "dtype fixture failed before the tensor validator: {error}"
            );
            assert_eq!(model.offset(), offset);
        }
        Ok(())
    }

    fn batched_head_token_major(model: &mut Qwen35Moe, tokens: &[u32]) -> Result<Array> {
        let mut hidden = Vec::with_capacity(tokens.len());
        for &token in tokens {
            hidden.push(model.run_hidden_tokens(&[token], false)?.0);
            model.offset += 1;
        }
        let hidden = Array::concatenate(&hidden.iter().collect::<Vec<_>>(), 1)?;
        let output = model.head.forward(&hidden)?;
        output.eval()?;
        Ok(output)
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn dense_gate_rows_match_serial() -> Result<()> {
        let checkpoint =
            crate::checkpoint::inspect(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        let gate = Projection::load(
            &checkpoint,
            "model.language_model.layers.0.mlp.gate",
            2048,
            256,
            false,
        )?;
        for rows in [2, 4, 8] {
            let values = (0..rows * 2048)
                .map(|index| f16::from_f32(((index % 251) as f32 - 125.0) / 128.0).to_bits())
                .collect::<Vec<_>>();
            let input = Array::from_f16_bits(&values, &[rows, 2048])?;
            let serial = (0..rows)
                .map(|row| gate.forward(&input.slice(0, row, row + 1)?))
                .collect::<Result<Vec<_>>>()?;
            let serial = Array::concatenate(&serial.iter().collect::<Vec<_>>(), 0)?;
            let actual = gate.forward_dense_rows_exact(&input)?;
            assert_eq!(
                actual.to_f16_bits()?,
                serial.to_f16_bits()?,
                "dense gate differs at M={rows}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn fused_gdn_preparation_matches_mlx() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        let Layer::Linear(layer) = &mut model.layers[0] else {
            anyhow::bail!("Qwen layer 0 is not Gated DeltaNet");
        };
        let gdn = &layer.attention;
        let keys = gdn.key_heads * gdn.key_dim;
        let values = gdn.value_heads * gdn.value_dim;
        let conv_dims = 2 * keys + values;
        let q_scale =
            Array::from_f16_bits(&[f16::from_f32(1.0 / gdn.key_dim as f32).to_bits()], &[])?;
        let k_scale = Array::from_f16_bits(
            &[f16::from_f32(1.0 / (gdn.key_dim as f32).sqrt()).to_bits()],
            &[],
        )?;
        let state_values = (0..(gdn.conv_length - 1) * conv_dims)
            .map(|index| f16::from_f32(((index % 127) as f32 - 63.0) / 128.0).to_bits())
            .collect::<Vec<_>>();
        let state = Array::from_f16_bits(&state_values, &[1, gdn.conv_length - 1, conv_dims])?;
        for time in [1, 6, 8] {
            let qkv_values = (0..time * conv_dims)
                .map(|index| f16::from_f32(((index % 251) as f32 - 125.0) / 128.0).to_bits())
                .collect::<Vec<_>>();
            let qkv = Array::from_f16_bits(&qkv_values, &[1, time, conv_dims])?;
            let conv_input = Array::concatenate(&[&state, &qkv], 1)?;
            let expected_state = conv_input.slice(1, time, time + gdn.conv_length - 1)?;
            let conv = conv_input.conv1d(&gdn.conv_weight, conv_dims)?.silu()?;
            let expected_q = conv
                .slice(2, 0, keys)?
                .reshape(&[1, time, gdn.key_heads, gdn.key_dim])?
                .rms_norm_without_weight(1e-6)?
                .mul(&q_scale)?;
            let expected_k = conv
                .slice(2, keys, 2 * keys)?
                .reshape(&[1, time, gdn.key_heads, gdn.key_dim])?
                .rms_norm_without_weight(1e-6)?
                .mul(&k_scale)?;
            let expected_v = conv.slice(2, 2 * keys, conv_dims)?.reshape(&[
                1,
                time,
                gdn.value_heads,
                gdn.value_dim,
            ])?;
            let (q, k, v, next_state) = gated_delta::prepare_qkv(
                &qkv,
                &state,
                &gdn.conv_weight,
                &q_scale,
                &k_scale,
                gdn.key_heads,
                gdn.value_heads,
                gdn.key_dim,
                gdn.value_dim,
                gdn.conv_length,
            )?;
            for (name, actual, expected) in [
                ("q", q, expected_q),
                ("k", k, expected_k),
                ("v", v, expected_v),
                ("state", next_state, expected_state),
            ] {
                assert_eq!(
                    actual.to_f16_bits()?,
                    expected.to_f16_bits()?,
                    "fused GDN {name} differs at T={time}"
                );
            }
            if std::env::var_os("MLXL3_GDN_PREP_BENCH").is_some() {
                let reference = || -> Result<(Array, Array, Array, Array)> {
                    let conv_input = Array::concatenate(&[&state, &qkv], 1)?;
                    let next_state = conv_input.slice(1, time, time + gdn.conv_length - 1)?;
                    let conv = conv_input.conv1d(&gdn.conv_weight, conv_dims)?.silu()?;
                    let q = conv
                        .slice(2, 0, keys)?
                        .reshape(&[1, time, gdn.key_heads, gdn.key_dim])?
                        .rms_norm_without_weight(1e-6)?
                        .mul(&q_scale)?;
                    let k = conv
                        .slice(2, keys, 2 * keys)?
                        .reshape(&[1, time, gdn.key_heads, gdn.key_dim])?
                        .rms_norm_without_weight(1e-6)?
                        .mul(&k_scale)?;
                    let v = conv.slice(2, 2 * keys, conv_dims)?.reshape(&[
                        1,
                        time,
                        gdn.value_heads,
                        gdn.value_dim,
                    ])?;
                    Ok((q, k, v, next_state))
                };
                let fused = || {
                    gated_delta::prepare_qkv(
                        &qkv,
                        &state,
                        &gdn.conv_weight,
                        &q_scale,
                        &k_scale,
                        gdn.key_heads,
                        gdn.value_heads,
                        gdn.key_dim,
                        gdn.value_dim,
                        gdn.conv_length,
                    )
                };
                let evaluate = |output: (Array, Array, Array, Array)| -> Result<()> {
                    output.0.eval()?;
                    output.1.eval()?;
                    output.2.eval()?;
                    output.3.eval()
                };
                for _ in 0..8 {
                    evaluate(reference()?)?;
                    evaluate(fused()?)?;
                }
                let mut reference_ms = Vec::with_capacity(40);
                let mut fused_ms = Vec::with_capacity(40);
                for index in 0..40 {
                    for use_fused in [index % 2 == 0, index % 2 != 0] {
                        let started = Instant::now();
                        evaluate(if use_fused { fused()? } else { reference()? })?;
                        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                        if use_fused {
                            fused_ms.push(elapsed);
                        } else {
                            reference_ms.push(elapsed);
                        }
                    }
                }
                reference_ms.sort_by(f64::total_cmp);
                fused_ms.sort_by(f64::total_cmp);
                eprintln!(
                    "GDN prepare T={time}: fused={:.3} ms reference={:.3} ms delta={:+.1}%",
                    fused_ms[fused_ms.len() / 2],
                    reference_ms[reference_ms.len() / 2],
                    (fused_ms[fused_ms.len() / 2] / reference_ms[reference_ms.len() / 2] - 1.0)
                        * 100.0
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn qwen_serial_prefill_skips_only_unused_heads() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        for length in [1, 2, 23, 24, 25] {
            let tokens: Vec<_> = (1..=length).collect();
            model.reset();
            let mut expected = None;
            for &token in &tokens {
                expected = Some(model.forward(token)?);
            }
            let expected = expected.unwrap().to_f16_bits()?;
            let expected_state = state_bytes(&model)?;
            model.reset();
            assert_eq!(model.prefill_serial(&tokens)?.to_f16_bits()?, expected);
            assert_eq!(state_bytes(&model)?, expected_state);
            assert_eq!(model.offset, length as i32);
            let mut times = [Vec::new(), Vec::new()];
            for fast in [false, true, true, false, false, true, true, false] {
                model.reset();
                let started = std::time::Instant::now();
                if fast {
                    model.prefill_serial(&tokens)?.eval()?;
                } else {
                    for &token in &tokens {
                        model.forward(token)?.eval()?;
                    }
                }
                times[usize::from(fast)].push(started.elapsed().as_secs_f64() * 1000.);
            }
            for sample in &mut times {
                sample.sort_by(f64::total_cmp);
            }
            eprintln!(
                "Qwen serial prefill {length}: full head {:.3} ms, final head {:.3} ms; logits + 80 states exact",
                (times[0][1] + times[0][2]) / 2.,
                (times[1][1] + times[1][2]) / 2.
            );
        }
        assert!(model.prefill_serial(&[u32::MAX]).is_err());
        assert_eq!(model.offset, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn snapshot_restore_replays_logits_and_state_exactly() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        for token in [1, 2, 3] {
            model.forward(token)?;
        }
        let snapshot = model.snapshot()?;
        let expected_logits = [4, 5]
            .into_iter()
            .map(|token| model.forward(token)?.to_f16_bits())
            .collect::<Result<Vec<_>>>()?;
        let expected_state = state_bytes(&model)?;

        assert!(!expected_logits.is_empty());
        for logits in &expected_logits {
            assert!(!logits.is_empty());
            assert!(
                logits
                    .iter()
                    .all(|&bits| half::f16::from_bits(bits).is_finite())
            );
        }
        assert!(!expected_state.is_empty());
        assert!(expected_state.iter().all(|bytes| !bytes.is_empty()));
        // The resident bridge releases final decode state at idle; the separate
        // prefill snapshot must still restore exact logits and all layer state.
        model.reset();
        crate::array::release_idle_cache_with_policy(true)?;
        model.restore(snapshot)?;
        for (token, expected) in [4, 5].into_iter().zip(expected_logits) {
            assert_eq!(model.forward(token)?.to_f16_bits()?, expected);
        }
        assert_eq!(state_bytes(&model)?, expected_state);
        assert_eq!(model.offset, 5);
        // Bridge cache checkpoints sit on full prefill chunks, not only M=1.
        for chunk in [128, 256] {
            model.reset();
            let prefix: Vec<_> = (0..chunk).map(|index| (index % 97 + 1) as u32).collect();
            model.forward_tokens(&prefix)?.eval()?;
            let snapshot = model.snapshot()?;
            let expected_logits = model.forward_tokens(&[42; 24])?.to_f16_bits()?;
            let expected_state = state_bytes(&model)?;
            model.restore(snapshot)?;
            assert_eq!(
                model.forward_tokens(&[42; 24])?.to_f16_bits()?,
                expected_logits
            );
            assert_eq!(
                state_bytes(&model)?,
                expected_state,
                "state after chunk {chunk}"
            );
            assert_eq!(model.offset, chunk + 24);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn long_prompt_dflash_capture_keeps_target_exact() -> Result<()> {
        use crate::tokenizer::ChatTokenizer;
        let path = Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw");
        let tokenizer = ChatTokenizer::load(path)?;
        let prompt = std::fs::read_to_string("docs/audit-runtime-2026-09-04.md")?;
        let rendered = tokenizer.render_values(
            &serde_json::json!([{"role":"user", "content":prompt}]),
            None,
        )?;
        let tokens = tokenizer.encode(&rendered)?;
        assert_eq!(tokens.len(), 2825);
        let mut model = Qwen35Moe::load(path)?;
        let mut run = |capture: bool| -> Result<_> {
            model.reset();
            let mut logits = None;
            for part in tokens.chunks(crate::dflash::PREFILL_CHUNK) {
                logits = Some(if capture {
                    model.forward_tokens_with_dflash_capture(part)?.0
                } else {
                    model.forward_tokens(part)?
                });
            }
            Ok((
                logits.context("empty prompt")?.to_f16_bits()?,
                state_bytes(&model)?,
            ))
        };
        let expected = run(false)?;
        let actual = run(true)?;
        ensure!(actual.0 == expected.0, "capture changed final logits");
        ensure!(actual.1 == expected.1, "capture changed final states");
        model.reset();
        let (prefix, tail) = tokens
            .split_at(tokens.len() / crate::dflash::PREFILL_CHUNK * crate::dflash::PREFILL_CHUNK);
        for part in prefix.chunks(crate::dflash::PREFILL_CHUNK) {
            model.forward_tokens(part)?;
        }
        let expected_logits = model.prefill_serial(tail)?.to_f16_bits()?;
        let expected_state = state_bytes(&model)?;
        model.reset();
        for part in prefix.chunks(crate::dflash::PREFILL_CHUNK) {
            model.forward_tokens_with_dflash_capture(part)?;
        }
        let (actual_logits, captured) = model.prefill_serial_with_dflash_capture(tail)?;
        ensure!(
            actual_logits.to_f16_bits()? == expected_logits,
            "serial tail logits"
        );
        ensure!(state_bytes(&model)? == expected_state, "serial tail states");
        assert_eq!(captured.shape(), [tail.len() as i32, 8 * 2048]);
        for length in [1, 23] {
            model.reset();
            model.forward_tokens(&tokens[..crate::dflash::PREFILL_CHUNK])?;
            let expected_logits = model.prefill_serial(&tokens[..length])?.to_f16_bits()?;
            let expected_state = state_bytes(&model)?;
            model.reset();
            model.forward_tokens_with_dflash_capture(&tokens[..crate::dflash::PREFILL_CHUNK])?;
            let (actual_logits, captured) =
                model.prefill_serial_with_dflash_capture(&tokens[..length])?;
            ensure!(
                actual_logits.to_f16_bits()? == expected_logits,
                "serial tail logits at {length}"
            );
            ensure!(
                state_bytes(&model)? == expected_state,
                "serial tail states at {length}"
            );
            assert_eq!(captured.shape(), [length as i32, 8 * 2048]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn long_prefix_verification_keeps_exact_state() -> Result<()> {
        use crate::tokenizer::ChatTokenizer;
        let path = Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw");
        let tokenizer = ChatTokenizer::load(path)?;
        let prompt = std::fs::read_to_string("docs/audit-runtime-2026-09-04.md")?;
        let tokens = tokenizer.encode(&tokenizer.render_values(
            &serde_json::json!([{"role":"user", "content":prompt}]),
            None,
        )?)?;
        let mut model = Qwen35Moe::load(path)?;
        let mut logits = None;
        for part in tokens.chunks(crate::dflash::PREFILL_CHUNK) {
            logits = Some(model.forward_tokens(part)?);
        }
        let mut logits = logits.context("empty prompt")?;
        for generated in [0, 48] {
            let saved = model.snapshot()?;
            let verify = [1, 2, 3, 4, 5, 6];
            for retained in 1..=verify.len() {
                model.restore(saved.clone())?;
                let expected = batched_head_token_major(&mut model, &verify[..retained])?;
                let expected_logits = (retained == verify.len())
                    .then(|| expected.to_f16_bits())
                    .transpose()?;
                let expected_state = state_bytes(&model)?;
                model.restore(saved.clone())?;
                let (actual, _) = model.verify_tokens_exact_with_dflash_capture(&verify)?;
                let mismatch = if let Some(expected_logits) = expected_logits {
                    actual
                        .to_f16_bits()?
                        .iter()
                        .zip(&expected_logits)
                        .position(|(left, right)| left != right)
                } else {
                    None
                };
                model.commit_dflash_verification(retained, verify.len())?;
                let actual_state = state_bytes(&model)?;
                let state_mismatch = actual_state
                    .iter()
                    .zip(&expected_state)
                    .position(|(left, right)| left != right);
                eprintln!(
                    "verify after {generated}, retained={retained}: logit row {:?}, state index {state_mismatch:?}",
                    mismatch.map(|index| index / model.vocab as usize)
                );
                ensure!(
                    state_mismatch.is_none(),
                    "verification state differs after {generated} generated tokens, retained={retained}, first state={}",
                    state_mismatch.unwrap()
                );
                ensure!(
                    mismatch.is_none(),
                    "verification logits differ after {generated} generated tokens, retained={retained}, first row={}",
                    mismatch.unwrap() / model.vocab as usize
                );
            }
            model.restore(saved)?;
            if generated == 0 {
                for _ in 0..48 {
                    let next = logits.chat_greedy_ids()?[0];
                    logits = model.forward(next)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn captured_prefill_keeps_uncaptured_target_state() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        for length in [23, 24, 127, 128, 129] {
            model.reset();
            model.forward_tokens(&[37; 128])?.eval()?;
            let snapshot = model.snapshot()?;
            let tokens: Vec<_> = (0..length).map(|i| (i % 97 + 1) as u32).collect();
            let expected = model.forward_tokens(&tokens)?.to_f16_bits()?;
            let states = state_bytes(&model)?;
            model.restore(snapshot)?;
            let (actual, captured) = model.forward_tokens_with_dflash_capture(&tokens)?;
            assert_eq!(
                actual.to_f16_bits()?,
                expected,
                "capture changed logits at {length}"
            );
            assert_eq!(
                state_bytes(&model)?,
                states,
                "capture changed states at {length}"
            );
            assert_eq!(captured.shape(), [length, 8 * 2048]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "physical GPU and MLXL3_QWEN_TEST_MODEL; run alone"]
    fn dflash_capture_verification_and_commits_match_serial_states() -> Result<()> {
        let path = std::env::var("MLXL3_QWEN_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let family = model
            .dflash_family()
            .context("unsupported DFlash test target")?;
        let pipeline = model.pipeline;
        for prefill in [23, 24, 256] {
            let prefix = (1..=prefill).collect::<Vec<u32>>();
            model.pipeline = false;
            model.reset();
            let expected_logits = model.forward_tokens(&prefix)?.to_f16_bits()?;
            ensure!(
                expected_logits.len() == model.vocab as usize
                    && expected_logits
                        .iter()
                        .all(|&v| f16::from_bits(v).is_finite()),
                "invalid prefill oracle logits"
            );
            let expected_state = state_bytes(&model)?;
            model.pipeline = pipeline;
            model.reset();
            let (actual, captured) = model.forward_tokens_with_dflash_capture(&prefix)?;
            ensure!(
                actual.to_f16_bits()? == expected_logits && state_bytes(&model)? == expected_state,
                "capture altered prefill"
            );
            let values = captured.to_f32()?;
            ensure!(
                captured.shape() == [prefill as i32, family.target_hidden() as i32]
                    && captured.dtype() == Dtype::BFloat16
                    && values.len() == prefill as usize * family.target_hidden() as usize
                    && values.iter().all(|v| v.is_finite()),
                "invalid capture"
            );
            let before = model.snapshot()?;
            for width in 1..=8 {
                let forced = (100..100 + width).collect::<Vec<u32>>();
                model.pipeline = false;
                model.restore(before.clone())?;
                let expected = batched_head_token_major(&mut model, &forced)?.to_f16_bits()?;
                ensure!(
                    expected.len() == width as usize * model.vocab as usize
                        && expected.iter().all(|&v| f16::from_bits(v).is_finite()),
                    "invalid verification oracle logits"
                );
                let expected_states = state_bytes(&model)?;
                model.pipeline = pipeline;
                model.restore(before.clone())?;
                let (actual, captured) = model.verify_tokens_exact_with_dflash_capture(&forced)?;
                ensure!(
                    actual.to_f16_bits()? == expected && state_bytes(&model)? == expected_states,
                    "verify differs: prefill={prefill}, width={width}"
                );
                let values = captured.to_f32()?;
                ensure!(
                    captured.shape() == [width as i32, family.target_hidden() as i32]
                        && captured.dtype() == Dtype::BFloat16
                        && values.len() == width as usize * family.target_hidden() as usize
                        && values.iter().all(|v| v.is_finite()),
                    "invalid verify captures"
                );
                for retained in 1..=width {
                    model.pipeline = false;
                    model.restore(before.clone())?;
                    for &token in &forced[..retained as usize] {
                        model.forward(token)?;
                    }
                    let expected = state_bytes(&model)?;
                    model.pipeline = pipeline;
                    model.restore(before.clone())?;
                    model.verify_tokens_exact_with_dflash_capture(&forced)?;
                    model.commit_dflash_verification(retained as usize, width as usize)?;
                    ensure!(
                        state_bytes(&model)? == expected,
                        "commit differs: width={width}, retained={retained}"
                    );
                }
            }
        }
        eprintln!(
            "{}: 24 captured verifies / 108 commits / {} finite state arrays bit exact",
            family.name(),
            model.layers.len() * 2
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn verification_widths_match_token_major() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        for width in 1..=8 {
            model.reset();
            for token in [1, 2, 3] {
                model.forward(token)?;
            }
            let tokens = (4..4 + width).collect::<Vec<_>>();
            let expected = batched_head_token_major(&mut model, &tokens)?.to_f16_bits()?;
            let expected_state = state_bytes(&model)?;

            model.reset();
            for token in [1, 2, 3] {
                model.forward(token)?;
            }
            assert_eq!(
                model.verify_tokens_exact(&tokens)?.to_f16_bits()?,
                expected,
                "verification logits differ at M={width}"
            );
            assert_eq!(
                state_bytes(&model)?,
                expected_state,
                "verification state differs at M={width}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn dflash_limited_head_matches_full_rows() -> Result<()> {
        let model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        let hidden = model.dflash_input(1, 2)?;
        let limited = model.dflash_logits(&hidden, 5)?.to_f16_bits()?;
        let full = model
            .head
            .forward(&hidden.astype(Dtype::Float16)?)?
            .slice(0, 1, 6)?
            .to_f16_bits()?;
        assert_eq!(limited, full);
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn selective_dflash_commit_matches_exact_prefix() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        let tokens = [4, 5, 6, 7, 8, 9, 10, 11];
        for retained in 1..=8 {
            model.reset();
            model.forward_tokens(&[1, 2, 3])?;
            model.verify_tokens_exact(&tokens[..retained])?;
            let expected = state_bytes(&model)?;

            model.reset();
            model.forward_tokens(&[1, 2, 3])?;
            model.verify_tokens_exact_with_dflash_capture(&tokens)?;
            model.commit_dflash_verification(retained, tokens.len())?;
            assert_eq!(model.offset(), 3 + retained as i32);
            assert_eq!(
                state_bytes(&model)?,
                expected,
                "selective DFlash state differs at M={retained}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Qwen checkpoint and Apple GPU"]
    fn deferred_target_verification_matches_sequential() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw"))?;
        for token in [1, 2, 3] {
            model.forward(token)?;
        }
        let snapshot = model.snapshot()?;
        let tokens = [4, 5, 6, 7, 8, 9, 10, 11];

        model.verify_tokens_exact(&tokens)?;
        model.restore(snapshot)?;
        let mut token_major_samples = Vec::new();
        let mut layer_major_samples = Vec::new();
        let mut expected = None;
        for candidate_first in [false, true, true, false, false, true] {
            for candidate in [candidate_first, !candidate_first] {
                let snapshot = model.snapshot()?;
                let start = Instant::now();
                let output = if candidate {
                    model.verify_tokens_exact(&tokens)?
                } else {
                    batched_head_token_major(&mut model, &tokens)?
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                let bits = output.to_f16_bits()?;
                let state = state_bytes(&model)?;
                if let Some((expected_bits, expected_state)) = &expected {
                    assert_eq!(&bits, expected_bits, "target logits differ");
                    assert_eq!(&state, expected_state, "target state differs");
                } else {
                    expected = Some((bits, state));
                }
                if candidate {
                    layer_major_samples.push(elapsed);
                } else {
                    token_major_samples.push(elapsed);
                }
                model.restore(snapshot)?;
            }
        }
        token_major_samples.sort_by(f64::total_cmp);
        layer_major_samples.sort_by(f64::total_cmp);
        let token_major_ms = token_major_samples[token_major_samples.len() / 2];
        let layer_major_ms = layer_major_samples[layer_major_samples.len() / 2];
        eprintln!(
            "Qwen target M=8: token_major={token_major_ms:.3}ms layer_major={layer_major_ms:.3}ms speedup={:.2}x samples={token_major_samples:?}/{layer_major_samples:?}",
            token_major_ms / layer_major_ms
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "chat"))]
mod memory_feature_tests {
    use super::*;
    use crate::{array, embedding::Embedding};

    #[test]
    #[ignore = "local Qwen checkpoint and physical Apple GPU; run alone"]
    fn compact_prefill_snapshot_preserves_logits_states_and_budget() -> Result<()> {
        let mut model = Qwen35Moe::load(Path::new(&std::env::var("MLXL3_MTP_TEST_MODEL")?))?;
        let prefix = (0..256).map(|i| (i % 127 + 1) as u32).collect::<Vec<_>>();
        let anchor = model.forward_tokens(&prefix)?.chat_greedy_ids()?[0];
        let original = model.snapshot()?;
        let before = original.retained_bytes()?;
        let logical = original.byte_len()?;
        let states = tests::state_bytes(&model)?;
        let hidden = model.mtp_hidden()?.to_bytes()?;
        let compact = original.clone().compact_for_cache()?;
        let after = compact.retained_bytes()?;
        assert_eq!(compact.byte_len()?, logical);
        assert!(after < before && after <= crate::memory_policy::DEFAULT_PROMPT_CACHE_BYTES);
        model.restore(compact)?;
        assert_eq!(tests::state_bytes(&model)?, states);
        assert_eq!(model.mtp_hidden()?.to_bytes()?, hidden);
        let candidate = model.forward(anchor)?;
        let bits = candidate.to_f16_bits()?;
        let following_states = tests::state_bytes(&model)?;
        let following_hidden = model.mtp_hidden()?.to_bytes()?;
        model.restore(original)?;
        let expected = model.forward(anchor)?;
        assert_eq!(expected.to_f16_bits()?, bits);
        assert_eq!(tests::state_bytes(&model)?, following_states);
        assert_eq!(model.mtp_hidden()?.to_bytes()?, following_hidden);
        assert_eq!(bits.len(), model.vocab as usize);
        assert!(expected.to_f32()?.iter().all(|v| v.is_finite()));
        let report = serde_json::json!({"status":"complete","prefix_tokens":256,"logits":bits.len(),"state_arrays":states.len(),"logical_bytes":logical,"retained_before":before,"retained_after":after,"budget_bytes":crate::memory_policy::DEFAULT_PROMPT_CACHE_BYTES,"speed":"not_measured"});
        println!("{report}");
        if let Ok(path) = std::env::var("MLXL3_COMPACT_REPORT") {
            std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "local Qwen checkpoint and physical Apple GPU; run alone"]
    fn packed_embedding_model_logits_states_and_memory_are_qualified() -> Result<()> {
        let path = std::env::var("MLXL3_MTP_TEST_MODEL")?;
        let mut model = Qwen35Moe::load(Path::new(&path))?;
        let Embedding::Dense(weight) = &model.embeddings else {
            anyhow::bail!("run baseline without packed env")
        };
        let mut alternative = Embedding::new(weight.try_clone()?, true)?;
        ensure!(
            matches!(alternative, Embedding::Packed { .. }),
            "real table did not compress"
        );
        let dense_bytes = model.embeddings.retained_bytes()?;
        let packed_bytes = alternative.retained_bytes()?;
        let mut positions = 0;
        for length in [24usize, 257] {
            let prefix = (0..length)
                .map(|i| (i % 127 + 1) as u32)
                .collect::<Vec<_>>();
            model.reset();
            let baseline = model.forward_tokens(&prefix)?;
            let baseline_logits = baseline.to_f16_bits()?;
            ensure!(
                baseline_logits.len() == model.vocab as usize
                    && baseline.to_f32()?.iter().all(|x| x.is_finite()),
                "invalid baseline logits"
            );
            let expected_states = tests::state_bytes(&model)?;
            let expected_hidden = model.mtp_hidden()?.to_bytes()?;
            let profile = model.context_memory_profile()?;
            let expected_bytes =
                expected_states.iter().map(Vec::len).sum::<usize>() + expected_hidden.len();
            assert_eq!(
                profile["fixed_bytes"].as_u64().unwrap()
                    + profile["layers"][0]["bytes_per_token"].as_u64().unwrap() * length as u64,
                expected_bytes as u64
            );
            std::mem::swap(&mut model.embeddings, &mut alternative);
            model.reset();
            let actual = model.forward_tokens(&prefix)?;
            assert_eq!(actual.to_f16_bits()?, baseline_logits);
            assert_eq!(tests::state_bytes(&model)?, expected_states);
            assert_eq!(model.mtp_hidden()?.to_bytes()?, expected_hidden);
            let mut anchor = actual.chat_greedy_ids()?[0];
            positions += 1;
            for _ in 0..3 {
                let saved = model.snapshot()?;
                std::mem::swap(&mut model.embeddings, &mut alternative);
                let expected = model.forward(anchor)?;
                let logits = expected.to_f16_bits()?;
                let states = tests::state_bytes(&model)?;
                let hidden = model.mtp_hidden()?.to_bytes()?;
                model.restore(saved)?;
                std::mem::swap(&mut model.embeddings, &mut alternative);
                let actual = model.forward(anchor)?;
                assert_eq!(actual.to_f16_bits()?, logits);
                assert_eq!(tests::state_bytes(&model)?, states);
                assert_eq!(model.mtp_hidden()?.to_bytes()?, hidden);
                anchor = actual.chat_greedy_ids()?[0];
                positions += 1;
            }
            std::mem::swap(&mut model.embeddings, &mut alternative);
        }
        model.reset();
        // Drop before clearing: freed candidate must not inflate the baseline.
        drop(alternative);
        array::synchronize()?;
        array::clear_cache()?;
        let before = array::memory_stats(false)?;
        let Embedding::Dense(weight) = &model.embeddings else {
            unreachable!()
        };
        let packed = Embedding::new(weight.try_clone()?, true)?;
        drop(std::mem::replace(&mut model.embeddings, packed));
        array::synchronize()?;
        array::clear_cache()?;
        let after = array::memory_stats(false)?;
        assert_eq!(
            before.mlx_cache_bytes, 0,
            "baseline contains free allocator cache"
        );
        assert_eq!(
            after.mlx_cache_bytes, 0,
            "candidate contains free allocator cache"
        );
        let report = serde_json::json!({"status":"complete", "bitexact_positions":positions,
            "logits_per_position":model.vocab,"state_arrays":model.layers.len()*2,
            "dense_embedding_bytes":dense_bytes,"packed_embedding_bytes":packed_bytes,
            "before":before,"after":after,"speed":"not_measured"});
        if let Ok(path) = std::env::var("MLXL3_EMBEDDINGS_REPORT") {
            std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
        }
        println!("{report}");
        Ok(())
    }
}

#[cfg(all(test, feature = "chat"))]
#[path = "qwen35_head_lane.rs"]
mod head_lane;

#[cfg(test)]
#[path = "qwen35_q27_anatomy.rs"]
mod q27_anatomy;
