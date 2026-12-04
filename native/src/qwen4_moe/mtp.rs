//! ENGINE-2026-12-04-QWEN4-MTP: the MTP head stored in Qwen4-MoE checkpoints (`mtp.*`) and the
//! speculative decode cycle built on it.
//!
//! The head is one QSA layer of the trunk's shape (hyper-connections, sparse attention with its
//! own K/V cache, routed experts) between two input projections and a stream mixer; it reuses
//! the trunk's token embedding and `lm_head`. Row `i` of its cache is the pair (output streams
//! of trunk row `i`, token `i + 1`), so the cache is always one row behind the trunk.
//!
//! The head only proposes tokens. What is emitted comes from the trunk's own logits
//! ([`Qwen4Moe::verify_rows`]): a wrong head costs speed, never a token.
use super::{
    Hc, Layer, MAX_VERIFY_ROWS, Mixer, Norm, Qsa, QsaMark, Qwen4Moe, Root, STREAMS, qsa_mark_valid,
};
use crate::{
    array::{Array, Dtype},
    lfm2::Projection,
    speculative::AcceptHistogram,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::{collections::VecDeque, fs::File, path::Path};

/// A tensor every checkpoint with the head has.
pub(super) const HEAD_MARKER: &str = "mtp.pre_fc_norm_hidden.weight";
/// Deepest draft chain: [`MAX_VERIFY_ROWS`] rows are the anchor and the drafts.
const MAX_DEPTH: usize = MAX_VERIFY_ROWS - 1;

#[derive(Deserialize)]
struct MtpRoot {
    text_config: MtpText,
}

#[derive(Deserialize)]
struct MtpText {
    #[serde(default)]
    mtp_num_hidden_layers: usize,
    #[serde(default)]
    mtp_use_dedicated_embeddings: bool,
    #[serde(default)]
    mtp: Option<MtpBlock>,
    rope_parameters: MtpRope,
}

#[derive(Deserialize)]
struct MtpRope {
    rope_theta: f64,
}

#[derive(Deserialize)]
struct MtpBlock {
    #[serde(default)]
    layer_types: Vec<String>,
    /// `null` (the last layer's output) is the only supported choice.
    #[serde(default)]
    mtp_use_hidden_state_from_layer: Option<serde_json::Value>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f64>,
}

impl MtpText {
    /// Why this head is not the one this module runs (a single QSA layer fed by the last
    /// trunk layer, with the trunk's embedding and rotation), if it is not.
    fn unsupported(&self) -> Option<&'static str> {
        let Some(block) = &self.mtp else {
            return Some("the configuration has no mtp block");
        };
        if self.mtp_num_hidden_layers != 1 || block.num_hidden_layers.is_some_and(|n| n != 1) {
            return Some("the head must have exactly one layer");
        }
        if self.mtp_use_dedicated_embeddings {
            return Some("dedicated MTP embeddings are not supported");
        }
        if block.layer_types.len() != 1 || block.layer_types[0] != "full_attention" {
            return Some("the head layer must be full attention");
        }
        if block.mtp_use_hidden_state_from_layer.is_some() {
            return Some("the head must read the last trunk layer");
        }
        if block
            .rope_theta
            .is_some_and(|theta| theta != self.rope_parameters.rope_theta)
        {
            return Some("the head must use the trunk's rotary base");
        }
        None
    }
}

/// How many hidden rows a prompt chunk of `rows` tokens pairs inside itself, and whether its
/// first token is paired with the last row of the previous chunk (`start` > 0).
///
/// Chunk `[start, start + rows)` yields the hidden rows of its tokens; row `i` goes with token
/// `i + 1`. The last row stays unpaired until the next token is known.
fn prefill_pairs(start: usize, rows: usize) -> Option<(bool, usize)> {
    Some((start > 0, rows.checked_sub(1)?))
}

/// Where the head's cache was at a trunk prefix, kept with it
/// ([`super::Qwen4Prefix::set_head`]). The rows themselves stay in the head.
pub struct Qwen4MtpPrefix {
    epoch: u64,
    mark: QsaMark,
}

impl Qwen4MtpPrefix {
    /// The array this prefix retains (indexer keys of an incomplete block).
    pub(super) fn tail(&self) -> Option<&Array> {
        self.mark.tail.as_ref()
    }
}

/// A cache epoch no other head of this process has had: a prefix saved by a head that was
/// dropped can never match the head loaded after it.
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub struct Qwen4MtpHead {
    embedding_norm: Norm,
    hidden_norm: Norm,
    embedding_fc: Projection,
    hidden_fc: Projection,
    layer: Layer,
    mixer: Hc,
    hidden: i32,
    /// Renewed by every reset and every resumed prefix: a [`Qwen4MtpPrefix`] of another epoch
    /// does not match the live cache.
    epoch: u64,
}

impl Qwen4MtpHead {
    /// The head of the checkpoint `target` was loaded from; `path` must be that checkpoint.
    pub fn load(path: &Path, target: &Qwen4Moe) -> Result<Self> {
        ensure!(
            target.has_mtp_head(),
            "this Qwen4-MoE checkpoint has no MTP head"
        );
        let c = crate::checkpoint::inspect(path)?;
        ensure!(
            c.path.canonicalize()? == target.checkpoint_path().canonicalize()?
                && c.model_type == "qwen4_moe",
            "Qwen4-MoE MTP uses the head of the target checkpoint"
        );
        let config = c.path.join("config.json");
        let mtp: MtpRoot = serde_json::from_reader(File::open(&config)?)?;
        if let Some(reason) = mtp.text_config.unsupported() {
            bail!("unsupported Qwen4-MoE MTP head: {reason}");
        }
        let root: Root = serde_json::from_reader(File::open(&config)?)?;
        let text = root.text_config;
        let d = text.dims()?;
        ensure!(
            d.hidden == target.dims.hidden && d.vocab == target.dims.vocab,
            "Qwen4-MoE MTP head does not match the target"
        );
        let width = d.hidden * STREAMS;
        Ok(Self {
            embedding_norm: Norm::load(
                &c,
                "mtp.pre_fc_norm_embedding.weight",
                d.hidden,
                1,
                d.eps,
                true,
            )?,
            hidden_norm: Norm::load(&c, HEAD_MARKER, width, 1, d.eps, true)?,
            embedding_fc: Projection::load(&c, "mtp.fc_embedding", d.hidden, d.hidden, false)?,
            hidden_fc: Projection::load(&c, "mtp.fc_hidden", d.hidden, d.hidden, false)?,
            layer: Layer::load_at(&c, "mtp.layers.0", false, false, &text, &d)
                .context("loading the Qwen4-MoE MTP layer")?,
            mixer: Hc::load(&c, "mtp.hyper_connection_mixer", &d, false)?,
            hidden: d.hidden,
            epoch: next_epoch(),
        })
    }

    fn qsa(&self) -> Result<&Qsa> {
        match &self.layer.mixer {
            Mixer::Qsa(qsa) => Ok(qsa),
            Mixer::Gdn(_) => bail!("invalid Qwen4-MoE MTP attention"),
        }
    }

    fn qsa_mut(&mut self) -> Result<&mut Qsa> {
        match &mut self.layer.mixer {
            Mixer::Qsa(qsa) => Ok(qsa),
            Mixer::Gdn(_) => bail!("invalid Qwen4-MoE MTP attention"),
        }
    }

    /// Rows of the head cache: one less than the trunk position between two cycles.
    pub fn position(&self) -> i32 {
        self.qsa().map_or(0, |qsa| qsa.offset)
    }

    /// The layer's input streams `[T, 4H]` (F32) for the pairs (`hidden[i]`, `tokens[i]`):
    /// the projected token embedding added to every projected stream of `hidden [T, 4H]`.
    fn mixed(&self, target: &Qwen4Moe, hidden: &Array, tokens: &[u32]) -> Result<Array> {
        let rows = i32::try_from(tokens.len())?;
        let h = self.hidden;
        ensure!(
            hidden.shape() == [rows, STREAMS * h],
            "invalid Qwen4-MoE MTP hidden shape"
        );
        let embedding = self
            .embedding_fc
            .forward(
                &self
                    .embedding_norm
                    .forward(&target.embedding_rows(tokens)?.astype(Dtype::Float32)?)?,
            )?
            .astype(Dtype::Float32)?
            .reshape(&[rows, 1, h])?;
        let streams = self
            .hidden_fc
            .forward(
                &self
                    .hidden_norm
                    .forward(&hidden.astype(Dtype::Float32)?)?
                    .reshape(&[rows * STREAMS, h])?,
            )?
            .astype(Dtype::Float32)?
            .reshape(&[rows, STREAMS, h])?;
        embedding.add(&streams)?.reshape(&[rows, STREAMS * h])
    }

    /// One draft step: appends the pair (`hidden`, `token`) to the cache and returns the
    /// logits `[1, vocab]` of the token after `token` with the layer's output streams
    /// `[1, 4H]`.
    fn step(&mut self, target: &Qwen4Moe, hidden: &Array, token: u32) -> Result<(Array, Array)> {
        crate::lfm2::with_mixed_gemv(|| {
            let streams = self.mixed(target, hidden, &[token])?;
            let output = self.layer.forward(&streams, &[token])?;
            let (mixed, _) = self.mixer.read(&output)?;
            let logits = target.head.forward(&mixed.astype(Dtype::Float16)?)?;
            logits.eval()?;
            Ok((logits, output))
        })
    }

    /// The head's greedy continuation of `anchor`: `width` tokens (1 to 3). The first comes
    /// from the pair (`hidden`, `anchor`), which stays in the cache; each next one feeds the
    /// layer's own output streams back with the token just proposed, and those speculative
    /// rows are taken out again.
    pub fn draft_chain(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        anchor: u32,
        width: usize,
    ) -> Result<Vec<u32>> {
        ensure!(
            (1..=MAX_DEPTH).contains(&width),
            "invalid Qwen4-MoE MTP draft width"
        );
        let mut proposals = Vec::with_capacity(width);
        let mut hidden = hidden.try_clone()?;
        let mut token = anchor;
        let mut first = None;
        for index in 0..width {
            let (logits, output) = self.step(target, &hidden, token)?;
            if index == 0 && width > 1 {
                first = Some(self.qsa()?.mark()?);
            }
            token = logits
                .chat_greedy_ids()?
                .first()
                .copied()
                .context("missing Qwen4-MoE MTP proposal")?;
            proposals.push(token);
            hidden = output;
        }
        if let Some(first) = &first {
            self.qsa_mut()?.restore(first)?;
        }
        self.eval_cache()?;
        Ok(proposals)
    }

    /// Appends the pairs (`hidden[i]`, `tokens[i]`) without computing their outputs: known
    /// history only needs its cache rows.
    pub fn extend_cache(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        tokens: &[u32],
    ) -> Result<()> {
        crate::lfm2::with_mixed_gemv(|| {
            let streams = self.mixed(target, hidden, tokens)?;
            let (input, _) = self.layer.attn_hc.read(&streams)?;
            self.qsa_mut()?.append_cache(&input)
        })
    }

    /// One prompt chunk `tokens[start..end]` (at most [`super::PREFILL_CHUNK`] tokens, `start`
    /// being the trunk position): the trunk reads it as a plain prefill chunk does and the head
    /// caches its pairs ([`prefill_pairs`]). Returns the logits of the chunk's last token. On
    /// error the caller resets both.
    pub fn prefill_chunk(
        &mut self,
        target: &mut Qwen4Moe,
        tokens: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Array> {
        ensure!(
            start < end
                && end <= tokens.len()
                && usize::try_from(target.position()).ok() == Some(start)
                && usize::try_from(self.position()).ok() == Some(start.saturating_sub(1)),
            "Qwen4-MoE MTP prefill chunk is not at the cache position"
        );
        let (carried, inside) =
            prefill_pairs(start, end - start).context("empty Qwen4-MoE MTP prefill chunk")?;
        if carried {
            // the last row of the previous chunk goes with this chunk's first token
            let last = target.mtp_hidden()?.try_clone()?;
            self.extend_cache(target, &last, &tokens[start..=start])?;
        }
        let (logits, hidden) = target.forward_chunk_hidden(&tokens[start..end])?;
        if inside > 0 {
            self.extend_cache(
                target,
                &hidden.slice(0, 0, i32::try_from(inside)?)?,
                &tokens[start + 1..end],
            )?;
        }
        self.eval_cache()?;
        Ok(logits)
    }

    /// Evaluates the cache, so that it does not keep the graph that produced it.
    pub fn eval_cache(&self) -> Result<()> {
        self.qsa()?.eval_cache()
    }

    /// The current cache position, to keep with the trunk prefix taken at the same moment.
    pub fn prefix(&self) -> Result<Qwen4MtpPrefix> {
        let mut mark = self.qsa()?.mark()?;
        if let Some(tail) = &mut mark.tail {
            tail.eval()?;
            *tail = tail.compact_exact_for_cache()?;
        }
        Ok(Qwen4MtpPrefix {
            epoch: self.epoch,
            mark,
        })
    }

    /// Whether [`Self::resume`] would go back to `prefix`, for a trunk prefix of
    /// `target_offset` rows.
    pub fn can_resume(&self, prefix: &Qwen4MtpPrefix, target_offset: i32) -> bool {
        let Ok(qsa) = self.qsa() else {
            return false;
        };
        prefix.epoch == self.epoch
            && prefix.mark.offset.checked_add(1) == Some(target_offset)
            && qsa_mark_valid(
                prefix.mark.offset,
                prefix.mark.blocks,
                prefix.mark.tail.as_ref().map_or(0, |tail| tail.shape()[0]),
                qsa.offset,
                qsa.blocks.as_ref().map_or(0, |blocks| blocks.shape()[0]),
                qsa.d.ratio,
            )
    }

    /// Goes back to `prefix` when the cache still holds its rows (same epoch, at or before the
    /// current position). Returns whether it did; a refusal changes nothing. On error the cache
    /// is reset.
    pub fn resume(&mut self, prefix: &Qwen4MtpPrefix, target_offset: i32) -> Result<bool> {
        if !self.can_resume(prefix, target_offset) {
            return Ok(false);
        }
        if let Err(error) = self.qsa_mut().and_then(|qsa| qsa.restore(&prefix.mark)) {
            self.reset();
            return Err(error.context("Qwen4-MoE MTP prefix resume failed; its cache was reset"));
        }
        // rows past the prefix are about to be overwritten: later positions are gone
        self.epoch = next_epoch();
        Ok(true)
    }

    pub fn reset(&mut self) {
        self.layer.reset();
        self.epoch = next_epoch();
    }
}

/// One generation's speculative decode: the head drafts up to `depth` tokens after each
/// committed token and the trunk verifies them in one pass.
pub struct Qwen4MtpSession {
    depth: usize,
    /// Verified tokens not handed out yet.
    pending: VecDeque<u32>,
    pub proposed: usize,
    pub accepted: usize,
    /// Speculative cycles.
    pub blocks: usize,
    /// Cycles by configured depth, target-only steps included.
    pub depth_blocks: [usize; 4],
    /// Cycles by draft width and accepted prefix.
    pub accept_histogram: AcceptHistogram,
}

impl Qwen4MtpSession {
    pub fn new(depth: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_DEPTH).contains(&depth),
            "Qwen4-MoE MTP depth must be 1, 2 or 3"
        );
        Ok(Self {
            depth,
            pending: VecDeque::new(),
            proposed: 0,
            accepted: 0,
            blocks: 0,
            depth_blocks: [0; 4],
            accept_histogram: AcceptHistogram::default(),
        })
    }

    /// The token after `anchor`, which is the last token handed out (or the token sampled from
    /// the prompt's logits) and is not in the trunk yet. A greedy policy, or none, keeps the
    /// trunk's argmax; any other verifies the drafts by exact speculative rejection sampling.
    /// On error the trunk and the head are reset.
    pub fn advance_sampled(
        &mut self,
        target: &mut Qwen4Moe,
        head: &mut Qwen4MtpHead,
        anchor: u32,
        context_limit: usize,
        output_remaining: usize,
        draw: Option<crate::sampling::Draw<'_>>,
    ) -> Result<u32> {
        let draw = draw.filter(|draw| !draw.sampler.is_greedy());
        ensure!(
            output_remaining > 0,
            "Qwen4-MoE MTP output budget exhausted"
        );
        if let Some(token) = self.pending.pop_front() {
            return Ok(token);
        }
        let result = self.cycle(target, head, anchor, context_limit, output_remaining, draw);
        if result.is_err() {
            self.pending.clear();
            target.reset();
            head.reset();
        }
        result
    }

    fn cycle(
        &mut self,
        target: &mut Qwen4Moe,
        head: &mut Qwen4MtpHead,
        anchor: u32,
        context_limit: usize,
        output_remaining: usize,
        mut draw: Option<crate::sampling::Draw<'_>>,
    ) -> Result<u32> {
        let remaining = context_limit
            .checked_sub(usize::try_from(target.position())?)
            .context("Qwen4-MoE MTP context exhausted")?;
        let width = crate::speculative::mtp_width(self.depth, remaining, output_remaining)
            .context("Qwen4-MoE MTP context or output exhausted")?;
        ensure!(
            target.position() > 0 && head.position() == target.position() - 1,
            "Qwen4-MoE MTP cache is not aligned with the target"
        );
        let hidden = target.mtp_hidden()?.try_clone()?;
        if width == 0 {
            // no room for a draft: one ordinary step, the head cache still follows
            head.extend_cache(target, &hidden, &[anchor])?;
            head.eval_cache()?;
            let logits = target.forward(anchor)?;
            let next = match draw.as_mut() {
                Some(draw) => draw.sample_last_row(&logits)?,
                None => logits
                    .chat_greedy_ids()?
                    .last()
                    .copied()
                    .context("missing Qwen4-MoE MTP fallback token")?,
            };
            ensure!(
                self.accept_histogram.record(0, 0),
                "invalid Qwen4-MoE MTP target step"
            );
            self.depth_blocks[self.depth] = self.depth_blocks[self.depth].saturating_add(1);
            return Ok(next);
        }
        let proposals = head.draft_chain(target, &hidden, anchor, width)?;
        let verification = std::iter::once(anchor)
            .chain(proposals.iter().copied())
            .collect::<Vec<_>>();
        let logits = target.verify_rows(&verification)?;
        let acceptance = match draw.as_mut() {
            Some(draw) => draw.speculative_accept_logits(&proposals, &logits)?,
            None => crate::speculative::greedy_accept(&proposals, &logits.chat_greedy_ids()?)
                .context("invalid Qwen4-MoE MTP verification output")?,
        };
        let accepted = acceptance.accepted_draft_tokens;
        // validated before any commit: an impossible cycle fails closed
        let mut histogram = self.accept_histogram;
        ensure!(
            histogram.record(width, accepted),
            "invalid Qwen4-MoE MTP cycle"
        );
        let rows = target.commit_verified(1 + accepted)?;
        // trunk row `i` of this cycle goes with the draft it accepted next
        for (row, &token) in rows.iter().zip(&proposals[..accepted]) {
            head.extend_cache(target, row, &[token])?;
        }
        if accepted > 0 {
            head.eval_cache()?;
        }
        self.pending.extend(proposals[..accepted].iter().copied());
        self.pending.push_back(acceptance.target_token);
        self.accept_histogram = histogram;
        self.proposed += width;
        self.accepted += accepted;
        self.blocks += 1;
        self.depth_blocks[self.depth] = self.depth_blocks[self.depth].saturating_add(1);
        self.pending
            .pop_front()
            .context("missing Qwen4-MoE MTP target token")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: serde_json::Value) -> MtpText {
        serde_json::from_value(value).unwrap()
    }

    fn shipped() -> serde_json::Value {
        // the fields of the 2.46 bpw and 2.65 bpw Qwen4-35B-A3B EXL3 builds
        serde_json::json!({
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false,
            "mtp": {
                "hybrid": true,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": null,
                "num_hidden_layers": 1,
                "rope_theta": 10_000_000
            },
            "rope_parameters": {"rope_theta": 10_000_000, "partial_rotary_factor": 0.25}
        })
    }

    #[test]
    fn shipped_head_configuration_is_supported() {
        assert_eq!(text(shipped()).unsupported(), None);
    }

    #[test]
    fn every_unsupported_head_shape_is_refused() {
        let cases: [(&str, serde_json::Value); 7] = [
            ("/mtp_num_hidden_layers", 2.into()),
            ("/mtp_num_hidden_layers", 0.into()),
            ("/mtp_use_dedicated_embeddings", true.into()),
            ("/mtp/layer_types", serde_json::json!(["linear_attention"])),
            (
                "/mtp/layer_types",
                serde_json::json!(["full_attention", "full_attention"]),
            ),
            ("/mtp/mtp_use_hidden_state_from_layer", 39.into()),
            ("/mtp/rope_theta", 10_000.into()),
        ];
        for (pointer, value) in cases {
            let mut config = shipped();
            *config.pointer_mut(pointer).unwrap() = value;
            assert!(text(config).unsupported().is_some(), "{pointer} accepted");
        }
        let mut config = shipped();
        config["mtp"]["num_hidden_layers"] = 2.into();
        assert!(text(config).unsupported().is_some());
        let mut config = shipped();
        config.as_object_mut().unwrap().remove("mtp");
        assert!(text(config).unsupported().is_some());
        // a checkpoint without the counter has no head either
        let mut config = shipped();
        config
            .as_object_mut()
            .unwrap()
            .remove("mtp_num_hidden_layers");
        assert!(text(config).unsupported().is_some());
    }

    #[test]
    fn prefill_pairs_cover_every_row_but_the_last_once() {
        assert_eq!(prefill_pairs(0, 0), None);
        assert_eq!(prefill_pairs(0, 1), Some((false, 0)));
        assert_eq!(prefill_pairs(0, 512), Some((false, 511)));
        assert_eq!(prefill_pairs(512, 1), Some((true, 0)));
        // whatever the chunking, a prompt of n tokens leaves n - 1 rows in the head cache
        for (total, chunk) in [
            (1usize, 512usize),
            (511, 512),
            (512, 512),
            (1300, 512),
            (97, 7),
        ] {
            let mut paired = 0;
            let mut start = 0;
            while start < total {
                let rows = chunk.min(total - start);
                let (carried, inside) = prefill_pairs(start, rows).unwrap();
                paired += usize::from(carried) + inside;
                start += rows;
            }
            assert_eq!(paired, total - 1, "{total} tokens in chunks of {chunk}");
        }
    }

    #[test]
    fn session_depth_is_bounded_by_the_verification_width() {
        assert!(Qwen4MtpSession::new(0).is_err());
        for depth in 1..=3 {
            let session = Qwen4MtpSession::new(depth).unwrap();
            assert_eq!(
                (session.proposed, session.accepted, session.blocks),
                (0, 0, 0)
            );
            // the widest cycle fits the trunk's verification rows
            let width = crate::speculative::mtp_width(depth, usize::MAX, usize::MAX).unwrap();
            assert!(width < MAX_VERIFY_ROWS);
        }
        assert!(Qwen4MtpSession::new(4).is_err());
    }
}
