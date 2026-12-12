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
//!
//! ENGINE-2026-12-04-QWEN4-MTP-BOOSTS: the draft chain stays on the device and is read back
//! once (Q4M-CHAIN), its scores come from a compact Q4 projection of the trunk's `lm_head`
//! when one can be prepared (Q4M-HEAD, `MLXL3_QWEN4_MTP_COMPACT=0` keeps the full head), the
//! verified width follows the draft's confidence (Q4M-EVICT, on by default since
//! DECISION-2026-12-06-QWEN4-MTP-EVICT-ON, `MLXL3_QWEN4_MTP_EVICT=0` turns it off) and a cycle can take its drafts from the prompt instead
//! (Q4M-LOOKUP, opt-in by the caller). None of them changes what verification emits.
use super::{
    Hc, Layer, MAX_VERIFY_ROWS, Mixer, Norm, Qsa, QsaMark, Qwen4Moe, Root, STREAMS, qsa_mark_valid,
};
use crate::{
    array::{Array, Dtype},
    lfm2::Projection,
    mtp_projection::{self, Compact, Family},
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

/// Q4M-CHAIN: the chain's single transfer, `width` proposals then (with `tops`) as many f32
/// bit patterns, split into the proposals and the top-1 log-probabilities.
fn split_draft_transfer(
    mut ids: Vec<u32>,
    width: usize,
    tops: bool,
) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
    let expected = if tops { 2 * width } else { width };
    ensure!(
        width > 0 && ids.len() == expected,
        "invalid Qwen4-MoE MTP draft transfer"
    );
    let tops = tops.then(|| {
        ids.split_off(width)
            .into_iter()
            .map(f32::from_bits)
            .collect()
    });
    Ok((ids, tops))
}

/// Q4M-EVICT: how many of the drafted `tops.len()` proposals to verify under `tables`.
fn evict_kept(tables: &crate::contracts::EvictTables, tops: &[f32]) -> Result<usize> {
    let bands = tops
        .iter()
        .map(|&top| crate::contracts::evict_band(top))
        .collect::<Option<Vec<_>>>()
        .context("non-finite Qwen4-MoE MTP draft confidence")?;
    crate::contracts::evict_width_for(tables, &bands, tops.len())
        .context("invalid Qwen4-MoE MTP EVICT width")
}

/// Where the head's cache was at a trunk prefix, kept with it
/// ([`super::Qwen4Prefix::set_head`]). The rows themselves stay in the head.
pub struct Qwen4MtpPrefix {
    epoch: u64,
    pub(super) mark: QsaMark,
}

impl Qwen4MtpPrefix {
    /// The array this prefix retains (indexer keys of an incomplete block).
    pub(super) fn tail(&self) -> Option<&Array> {
        self.mark.tail.as_ref()
    }
}

/// A strict `0`/`1` environment switch read once with the head.
fn switch(name: &str, default: bool) -> Result<bool> {
    let value = match std::env::var(name) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error).with_context(|| format!("{name} must be 0 or 1")),
    };
    crate::contracts::binary_setting(value.as_deref(), default)
        .with_context(|| format!("{name} must be 0 or 1"))
}

/// Q4M-HEAD: the compact draft projection of the trunk's EXL3 `lm_head`, prepared on first use
/// in the managed drafts folder. `None` (drafts then use the full head) when the head is not
/// a supported EXL3 head or when preparing or loading it fails; failures are reported.
fn compact_projection(
    checkpoint: &crate::checkpoint::Checkpoint,
    hidden: i32,
    vocab: i32,
) -> Option<Compact> {
    let source = mtp_projection::source_for(checkpoint, Family::Qwen4)?;
    let prepared = mtp_projection::prepare_for(
        &source,
        Family::Qwen4,
        &std::sync::atomic::AtomicBool::new(false),
    )
    .and_then(|path| {
        mtp_projection::load(&path, usize::try_from(hidden)?, usize::try_from(vocab)?)
    });
    match prepared {
        Ok(compact) => Some(compact),
        Err(error) => {
            eprintln!("Compact Qwen4 MTP projection unavailable; using the full head: {error:#}");
            None
        }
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
    /// Q4M-HEAD: draft scores over a vocabulary subset; `None` uses the trunk's `lm_head`.
    draft: Option<Compact>,
    /// ENGINE-2026-12-05-QWEN4-MTP-DRAFT-EMBED: the embedding rows `[R, H]` of the compact
    /// vocabulary. Built once on the first multi-level chain with on-demand trunk embeddings.
    /// A width-one chain needs only the anchor and never reads this table.
    draft_rows: Option<Array>,
    /// Q4M-EVICT: return each level's top-1 log-probability with the proposals.
    evict: bool,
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
        let evict = switch("MLXL3_QWEN4_MTP_EVICT", true)?;
        let draft = if switch("MLXL3_QWEN4_MTP_COMPACT", true)? {
            compact_projection(&c, d.hidden, d.vocab)
        } else {
            None
        };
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
            draft,
            draft_rows: None,
            evict,
        })
    }

    /// Whether drafts are scored by the compact projection (Q4M-HEAD).
    pub fn compact(&self) -> bool {
        self.draft.is_some()
    }

    /// Whether cycles truncate their verified width by draft confidence (Q4M-EVICT).
    pub fn evict(&self) -> bool {
        self.evict
    }

    /// Drafts with the trunk's full `lm_head` from now on (A/B and tests).
    pub fn use_full_head(&mut self) {
        self.draft = None;
        self.draft_rows = None;
    }

    /// Q4M-EVICT on or off from now on (A/B and tests).
    pub fn set_evict(&mut self, evict: bool) {
        self.evict = evict;
    }

    pub(super) fn qsa(&self) -> Result<&Qsa> {
        match &self.layer.mixer {
            Mixer::Qsa(qsa) => Ok(qsa),
            Mixer::Gdn(_) => bail!("invalid Qwen4-MoE MTP attention"),
        }
    }

    pub(super) fn qsa_mut(&mut self) -> Result<&mut Qsa> {
        match &mut self.layer.mixer {
            Mixer::Qsa(qsa) => Ok(qsa),
            Mixer::Gdn(_) => bail!("invalid Qwen4-MoE MTP attention"),
        }
    }

    /// ENGINE-2026-12-05-QWEN4-VISION: the head's rows take the trunk's rotary positions (its
    /// row `i` pairs the trunk row `i` with the next token).
    fn follow_positions(&mut self, target: &Qwen4Moe) -> Result<()> {
        let qsa = self.qsa_mut()?;
        if qsa.positions != *target.positions() {
            qsa.positions = target.positions().clone();
        }
        Ok(())
    }

    /// Rows of the head cache: one less than the trunk position between two cycles.
    pub fn position(&self) -> i32 {
        self.qsa().map_or(0, |qsa| qsa.offset)
    }

    /// The layer's input streams `[T, 4H]` (F32) for the pairs (`hidden[i]`, `tokens[i]`):
    /// the projected token embedding added to every projected stream of `hidden [T, 4H]`.
    fn mixed(&self, target: &Qwen4Moe, hidden: &Array, tokens: &[u32]) -> Result<Array> {
        self.mixed_embedding(hidden, &target.embedding_rows(tokens)?)
    }

    /// [`Self::mixed`] of the embedding rows `[T, H]` of the tokens, wherever they were read.
    fn mixed_embedding(&self, hidden: &Array, embedding: &Array) -> Result<Array> {
        let rows = embedding.shape()[0];
        let h = self.hidden;
        ensure!(
            embedding.shape() == [rows, h] && hidden.shape() == [rows, STREAMS * h],
            "invalid Qwen4-MoE MTP hidden shape"
        );
        let embedding = self
            .embedding_fc
            .forward(
                &self
                    .embedding_norm
                    .forward(&embedding.astype(Dtype::Float32)?)?,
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

    /// Draft scores `[1, V]` of the mixed row `[1, H]`: the compact projection's rows
    /// (`V` = its vocabulary subset) or the trunk's whole `lm_head`.
    fn draft_logits(&self, target: &Qwen4Moe, mixed: &Array) -> Result<Array> {
        let mixed = mixed.astype(Dtype::Float16)?;
        match &self.draft {
            Some(draft) => draft.head.forward(&mixed),
            None => target.head.forward(&mixed),
        }
    }

    /// The head's greedy continuation of `anchor`: `width` tokens (1 to 3). The first comes
    /// from the pair (`hidden`, `anchor`), which stays in the cache; each next one feeds the
    /// layer's own output streams back with the token just proposed, and those speculative
    /// rows are taken out again.
    ///
    /// Q4M-CHAIN: the proposals stay device arrays from level to level (embedding by `take`,
    /// argmax of the scores) and are read back once with, under Q4M-EVICT, each level's
    /// top-1 log-probability (its f32 bits riding the same transfer).
    pub fn draft_chain(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        anchor: u32,
        width: usize,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        ensure!(
            (1..=MAX_DEPTH).contains(&width),
            "invalid Qwen4-MoE MTP draft width"
        );
        ensure!(
            anchor < target.dims.vocab as u32,
            "Qwen4-MoE token batch is empty or outside vocabulary"
        );
        if let Some(draft) = &self.draft {
            crate::speculative::prepare_chain_embeddings(
                &mut self.draft_rows,
                width,
                target.embeddings_resident(),
                || -> Result<_> {
                    let rows = target.embedding_rows(&draft.ids.to_u32()?)?;
                    rows.eval()?;
                    Ok(rows)
                },
            )?;
        }
        let (proposals, first) = crate::lfm2::with_mixed_gemv(|| -> Result<_> {
            let mut token = Array::from_u32(&[anchor], &[1])?;
            let mut hidden = hidden.try_clone()?;
            let mut proposed = Vec::with_capacity(width);
            let mut tops = Vec::new();
            let mut first = None;
            // compact row of the last proposal, when its embedding row is kept on the device
            let mut row: Option<Array> = None;
            for index in 0..width {
                let embedding = match (index, &self.draft_rows, &row) {
                    // the anchor is known on the host
                    (0, _, _) => target.embedding_rows(&[anchor])?,
                    (_, Some(rows), Some(row)) => rows.take(row, 0)?,
                    _ => target.embedding_ids(&token)?,
                };
                let streams = self.mixed_embedding(&hidden, &embedding)?;
                let output = self.layer.forward_without_ple(&streams)?;
                if index == 0 && width > 1 {
                    first = Some(self.qsa()?.mark()?);
                }
                let (mixed, _) = self.mixer.read(&output)?;
                let logits = self.draft_logits(target, &mixed)?;
                let top = logits.argmax()?.reshape(&[1])?;
                if self.evict {
                    let scores = *logits.shape().last().context("empty MTP draft scores")?;
                    tops.push(
                        logits
                            .log_probs()?
                            .reshape(&[scores])?
                            .take(&top, 0)?
                            .astype(Dtype::Float32)?
                            .view(Dtype::UInt32)?
                            .reshape(&[1])?,
                    );
                }
                token = match &self.draft {
                    Some(draft) => draft.ids.take(&top, 0)?,
                    None => top.astype(Dtype::UInt32)?,
                };
                row = Some(top);
                proposed.push(token.try_clone()?);
                hidden = output;
            }
            #[cfg(test)]
            cycle_trace::mark("draft_graph");
            // one transfer for the whole chain instead of one synchronization per level
            let ids = Array::concatenate(&proposed.iter().chain(&tops).collect::<Vec<_>>(), 0)?
                .to_u32()?;
            Ok((ids, first))
        })?;
        let (proposals, tops) = split_draft_transfer(proposals, width, self.evict)?;
        if let Some(first) = &first {
            self.qsa_mut()?.restore(first)?;
        }
        self.eval_cache()?;
        Ok((proposals, tops))
    }

    /// Q4M-CHAIN reference (tests only): the chain as it was before Q4M-CHAIN, one host
    /// argmax of the log-probabilities per level, scored by the same projection as
    /// [`Self::draft_chain`]. Leaves the cache as `draft_chain` does.
    #[cfg(test)]
    pub(super) fn host_draft_chain(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        anchor: u32,
        width: usize,
    ) -> Result<Vec<u32>> {
        ensure!((1..=MAX_DEPTH).contains(&width), "invalid width");
        let ids = self.draft.as_ref().map(|d| d.ids.to_u32()).transpose()?;
        let mut proposals = Vec::with_capacity(width);
        let mut hidden = hidden.try_clone()?;
        let mut token = anchor;
        let mut first = None;
        for index in 0..width {
            let (logits, output) = crate::lfm2::with_mixed_gemv(|| -> Result<_> {
                let streams = self.mixed(target, &hidden, &[token])?;
                let output = self.layer.forward(&streams, &[token])?;
                let (mixed, _) = self.mixer.read(&output)?;
                let logits = self.draft_logits(target, &mixed)?;
                logits.eval()?;
                Ok((logits, output))
            })?;
            if index == 0 && width > 1 {
                first = Some(self.qsa()?.mark()?);
            }
            let top = *logits.chat_greedy_ids()?.first().context("no proposal")? as usize;
            token = match &ids {
                Some(ids) => *ids.get(top).context("compact row outside its IDs")?,
                None => u32::try_from(top)?,
            };
            proposals.push(token);
            hidden = output;
        }
        if let Some(first) = &first {
            self.qsa_mut()?.restore(first)?;
        }
        self.eval_cache()?;
        Ok(proposals)
    }

    /// Tests only: the device chain and the host chain from the same cache state, the cache
    /// left as after the device chain.
    #[cfg(test)]
    pub(super) fn both_chains(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        anchor: u32,
        width: usize,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let mark = self.qsa()?.mark()?;
        let host = self.host_draft_chain(target, hidden, anchor, width)?;
        self.qsa_mut()?.restore(&mark)?;
        let (device, _) = self.draft_chain(target, hidden, anchor, width)?;
        Ok((device, host))
    }

    /// Q4M-HEAD oracle (tests only): the first level's compact scores `[1, R]` (F32), the full
    /// head's scores of the same rows `[1, R]` (F32), and the rows' token IDs. The cache is
    /// left unchanged.
    #[cfg(test)]
    pub(super) fn compact_and_full_scores(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        anchor: u32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>)> {
        let draft = self.draft.as_ref().context("no compact projection")?;
        let ids = draft.ids.try_clone()?;
        let mark = self.qsa()?.mark()?;
        let mixed = crate::lfm2::with_mixed_gemv(|| -> Result<_> {
            let streams = self.mixed(target, hidden, &[anchor])?;
            let output = self.layer.forward(&streams, &[anchor])?;
            self.mixer.read(&output)?.0.astype(Dtype::Float16)
        })?;
        let compact = self.draft_logits(target, &mixed)?.astype(Dtype::Float32)?;
        let full = target
            .head
            .forward(&mixed)?
            .astype(Dtype::Float32)?
            .take(&ids, 1)?;
        let result = (compact.to_f32()?, full.to_f32()?, ids.to_u32()?);
        self.qsa_mut()?.restore(&mark)?;
        self.eval_cache()?;
        Ok(result)
    }

    /// Tests only: the bytes of every cache array and the position, to compare two caches.
    #[cfg(test)]
    pub(super) fn cache_bytes(&self) -> Result<Vec<Vec<u8>>> {
        let qsa = self.qsa()?;
        let mut bytes = vec![qsa.offset.to_le_bytes().to_vec()];
        for array in [
            qsa.keys.view.as_ref(),
            qsa.values.view.as_ref(),
            qsa.blocks.as_ref(),
            qsa.index_tail.as_ref(),
        ] {
            bytes.push(match array {
                Some(array) => array.to_bytes()?,
                None => Vec::new(),
            });
        }
        Ok(bytes)
    }

    /// Appends the pairs (`hidden[i]`, `tokens[i]`) without computing their outputs: known
    /// history only needs its cache rows.
    pub fn extend_cache(
        &mut self,
        target: &Qwen4Moe,
        hidden: &Array,
        tokens: &[u32],
    ) -> Result<()> {
        self.follow_positions(target)?;
        crate::lfm2::with_mixed_gemv(|| {
            let streams = self.mixed(target, hidden, tokens)?;
            let (input, _) = self.layer.attn_hc.read(&streams)?;
            self.qsa_mut()?.append_cache(&input)
        })
    }

    /// Q4M-CHAIN: [`Self::extend_cache`] of one pair per row (`rows[i]` `[1, 4H]` with
    /// `tokens[i]`) in one call: each row keeps the arithmetic of a lone row (mix, HC read and
    /// cache projections per row, as in verification) and the weights are read once. Not
    /// evaluated here: the next draft or target step evaluates it.
    pub fn extend_cache_rows(
        &mut self,
        target: &Qwen4Moe,
        rows: &[Array],
        tokens: &[u32],
    ) -> Result<()> {
        ensure!(
            !rows.is_empty() && rows.len() == tokens.len(),
            "Qwen4-MoE MTP cache rows and tokens differ"
        );
        if let ([row], [token]) = (rows, tokens) {
            return self.extend_cache(target, row, &[*token]);
        }
        self.follow_positions(target)?;
        crate::lfm2::with_mixed_gemv(|| {
            let streams = rows
                .iter()
                .zip(tokens)
                .map(|(row, &token)| self.mixed(target, row, &[token]))
                .collect::<Result<Vec<_>>>()?;
            let inputs = self
                .layer
                .attn_hc
                .read_rows(&streams)?
                .into_iter()
                .map(|(input, _)| input)
                .collect::<Vec<_>>();
            self.qsa_mut()?.append_cache_rows(&inputs)
        })
    }

    /// SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP: [`Self::prefill_chunk`] of a span `tokens[start..end]`
    /// of two or more whole chunks whose trunk MoE rows run together; the head caches each chunk's
    /// pairs with the same calls and widths as the per-chunk path. A span of one chunk or a tail
    /// is a plain [`Self::prefill_chunk`].
    pub fn prefill_span(
        &mut self,
        target: &mut Qwen4Moe,
        tokens: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Array> {
        let chunk = super::PREFILL_CHUNK;
        if end.saturating_sub(start) <= chunk || !(end - start).is_multiple_of(chunk) {
            return self.prefill_chunk(target, tokens, start, end);
        }
        ensure!(
            end <= tokens.len()
                && usize::try_from(target.position()).ok() == Some(start)
                && usize::try_from(self.position()).ok() == Some(start.saturating_sub(1)),
            "Qwen4-MoE MTP prefill span is not at the cache position"
        );
        // what the previous chunk left unpaired, before the trunk moves on
        let mut carried = if start > 0 {
            Some(target.mtp_hidden()?.try_clone()?)
        } else {
            None
        };
        let (logits, hidden) = target.forward_group_hidden(&tokens[start..end])?;
        let width = i32::try_from(chunk)?;
        for (index, rows) in hidden.iter().enumerate() {
            let first = start + index * chunk;
            let (_, inside) = prefill_pairs(first, chunk).context("empty prefill chunk")?;
            if let Some(last) = carried.take() {
                self.extend_cache(target, &last, &tokens[first..=first])?;
            }
            if inside > 0 {
                self.extend_cache(
                    target,
                    &rows.slice(0, 0, i32::try_from(inside)?)?,
                    &tokens[first + 1..first + chunk],
                )?;
            }
            self.eval_cache()?;
            carried = Some(rows.slice(0, width - 1, width)?);
        }
        Ok(logits)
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
    /// Q4M-LOOKUP: the last committed tokens (at most [`crate::speculative::LOOKUP_WINDOW`]);
    /// empty when prompt lookup is off or was turned off by a cycle it drafted in vain.
    history: Vec<u32>,
    pub proposed: usize,
    pub accepted: usize,
    /// Speculative cycles, prompt-lookup cycles included.
    pub blocks: usize,
    /// Q4M-LOOKUP cycles.
    pub lookup_blocks: usize,
    /// Cycles by configured depth, target-only steps included.
    pub depth_blocks: [usize; 4],
    /// Head-drafted cycles and target-only steps by draft width and accepted prefix.
    pub accept_histogram: AcceptHistogram,
    /// Prompt-lookup cycles by width and accepted prefix.
    pub lookup_accept_histogram: AcceptHistogram,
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
            history: Vec::new(),
            proposed: 0,
            accepted: 0,
            blocks: 0,
            lookup_blocks: 0,
            depth_blocks: [0; 4],
            accept_histogram: AcceptHistogram::default(),
            lookup_accept_histogram: AcceptHistogram::default(),
        })
    }

    /// Q4M-LOOKUP: drafts may come from the last [`crate::speculative::LOOKUP_WINDOW`] tokens
    /// of `prompt` and of the committed output. Seed once, after the prefill.
    pub fn enable_prompt_lookup(&mut self, prompt: &[u32]) {
        self.history = prompt[prompt
            .len()
            .saturating_sub(crate::speculative::LOOKUP_WINDOW)..]
            .to_vec();
    }

    /// Appends committed target inputs to the lookup history while it is on.
    fn remember(&mut self, tokens: &[u32]) {
        if !self.history.is_empty() {
            self.history.extend_from_slice(tokens);
            let excess = self
                .history
                .len()
                .saturating_sub(crate::speculative::LOOKUP_WINDOW);
            self.history.drain(..excess);
        }
    }

    /// The token after `anchor`, which is the last token handed out (or the token sampled from
    /// the prompt's logits) and is not in the trunk yet. A greedy policy, or none, keeps the
    /// trunk's argmax; any other verifies the drafts by exact speculative rejection sampling.
    /// `allow_lookup` vets a prompt-lookup draft (Q4M-LOOKUP; only asked when lookup is on).
    /// On error the trunk and the head are reset.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_sampled(
        &mut self,
        target: &mut Qwen4Moe,
        head: &mut Qwen4MtpHead,
        anchor: u32,
        context_limit: usize,
        output_remaining: usize,
        allow_lookup: impl Fn(&[u32]) -> bool,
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
        let result = self.cycle(
            target,
            head,
            anchor,
            context_limit,
            output_remaining,
            allow_lookup,
            draw,
        );
        if result.is_err() {
            self.pending.clear();
            target.reset();
            head.reset();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn cycle(
        &mut self,
        target: &mut Qwen4Moe,
        head: &mut Qwen4MtpHead,
        anchor: u32,
        context_limit: usize,
        output_remaining: usize,
        allow_lookup: impl Fn(&[u32]) -> bool,
        mut draw: Option<crate::sampling::Draw<'_>>,
    ) -> Result<u32> {
        #[cfg(test)]
        cycle_trace::mark("cycle_start");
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
            self.remember(&[anchor]);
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
            #[cfg(test)]
            cycle_trace::mark("target_step_end");
            return Ok(next);
        }
        let lookup = crate::speculative::prompt_lookup(&self.history, anchor, width, allow_lookup)
            .map(<[u32]>::to_vec);
        let is_lookup = lookup.is_some();
        let mut proposals = match lookup {
            // the head drafts nothing; its row for the anchor joins the commit's extension
            Some(proposals) => proposals,
            None => {
                let (mut proposals, tops) = head.draft_chain(target, &hidden, anchor, width)?;
                if let Some(tops) = tops {
                    // any verified prefix is exact; EVICT only chooses its length
                    let kept = evict_kept(&crate::contracts::QWEN4_EVICT, &tops)?;
                    #[cfg(test)]
                    cycle_trace::evict(tops.len(), kept);
                    proposals.truncate(kept);
                }
                proposals
            }
        };
        #[cfg(test)]
        cycle_trace::mark("draft_ready");
        let width = proposals.len();
        ensure!(width > 0, "empty Qwen4-MoE MTP draft");
        let verification = std::iter::once(anchor)
            .chain(proposals.iter().copied())
            .collect::<Vec<_>>();
        let logits = target.verify_rows(&verification)?;
        let acceptance = match draw.as_mut() {
            Some(draw) => draw.speculative_accept_logits(&proposals, &logits)?,
            None => crate::speculative::greedy_accept(&proposals, &logits.chat_greedy_ids()?)
                .context("invalid Qwen4-MoE MTP verification output")?,
        };
        #[cfg(test)]
        cycle_trace::mark("accept_ready");
        let accepted = acceptance.accepted_draft_tokens;
        // validated before any commit: an impossible cycle fails closed
        let mut histogram = if is_lookup {
            self.lookup_accept_histogram
        } else {
            self.accept_histogram
        };
        ensure!(
            histogram.record(width, accepted),
            "invalid Qwen4-MoE MTP cycle"
        );
        let rows = target.commit_verified(1 + accepted)?;
        // trunk row `i` of this cycle goes with the draft it accepted next; a lookup cycle
        // also owes the head the pair of the anchor, which no draft step appended
        let (rows, tokens) = extension(is_lookup, hidden, anchor, rows, &proposals[..accepted]);
        if !tokens.is_empty() {
            head.extend_cache_rows(target, &rows[..tokens.len()], &tokens)?;
        }
        if is_lookup {
            // no draft evaluates the head between lookup cycles: keep its graph bounded
            head.eval_cache()?;
        }
        proposals.truncate(accepted);
        if is_lookup && accepted == 0 {
            self.history.clear();
        } else {
            self.remember(&verification[..=accepted]);
        }
        self.pending.extend(proposals.iter().copied());
        self.pending.push_back(acceptance.target_token);
        if is_lookup {
            self.lookup_accept_histogram = histogram;
        } else {
            self.accept_histogram = histogram;
        }
        self.proposed += width;
        self.accepted += accepted;
        self.blocks += 1;
        self.lookup_blocks += usize::from(is_lookup);
        self.depth_blocks[self.depth] = self.depth_blocks[self.depth].saturating_add(1);
        #[cfg(test)]
        cycle_trace::mark("cycle_end");
        self.pending
            .pop_front()
            .context("missing Qwen4-MoE MTP target token")
    }
}

/// The pairs a committed cycle appends to the head cache: trunk row `i` with accepted draft
/// `i`, preceded by (`hidden`, `anchor`) when the drafts came from the prompt (a head draft
/// appended that pair itself). The rows past the returned tokens are not used.
fn extension<R>(
    lookup: bool,
    hidden: R,
    anchor: u32,
    rows: Vec<R>,
    accepted: &[u32],
) -> (Vec<R>, Vec<u32>) {
    if lookup {
        let tokens = std::iter::once(anchor)
            .chain(accepted.iter().copied())
            .collect();
        (std::iter::once(hidden).chain(rows).collect(), tokens)
    } else {
        (rows, accepted.to_vec())
    }
}

/// Q4M-DIAG: test-only cycle markers (no production cost). Off until [`cycle_trace::start`].
#[cfg(test)]
pub(super) mod cycle_trace {
    use std::{cell::RefCell, time::Instant};

    #[derive(Default)]
    pub(crate) struct Trace {
        pub marks: Vec<(&'static str, Instant)>,
        /// (drafted width, kept width) of each EVICT decision.
        pub evictions: Vec<(usize, usize)>,
    }

    thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }

    pub(crate) fn start() {
        TRACE.with(|trace| *trace.borrow_mut() = Some(Trace::default()));
    }

    pub(crate) fn take() -> Trace {
        TRACE.with(|trace| trace.borrow_mut().take().unwrap_or_default())
    }

    pub(crate) fn mark(label: &'static str) {
        TRACE.with(|trace| {
            if let Some(trace) = trace.borrow_mut().as_mut() {
                trace.marks.push((label, Instant::now()));
            }
        });
    }

    pub(crate) fn evict(drafted: usize, kept: usize) {
        TRACE.with(|trace| {
            if let Some(trace) = trace.borrow_mut().as_mut() {
                trace.evictions.push((drafted, kept));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs MLXL3_QWEN4_TEST_MODEL with on-demand embeddings and a physical Apple GPU"]
    fn lazy_chain_matches_host_and_preserves_cache() -> Result<()> {
        let path = std::env::var_os("MLXL3_QWEN4_TEST_MODEL").context("missing model")?;
        let mut target = Qwen4Moe::load(Path::new(&path))?;
        let mut head = Qwen4MtpHead::load(Path::new(&path), &target)?;
        assert!(head.compact() && !target.embeddings_resident() && head.draft_rows.is_none());
        head.set_evict(true);
        let tokens: Vec<u32> = (1..=128).collect();
        let logits = head.prefill_chunk(&mut target, &tokens, 0, tokens.len())?;
        let values = logits.astype(Dtype::Float32)?.to_f32()?;
        assert_eq!(values.len(), target.dims.vocab as usize);
        assert!(values.iter().all(|v| v.is_finite()));
        let start = head.cache_bytes()?;
        for (anchor, width) in [(1, 0), (1, 4), (target.dims.vocab as u32, 2)] {
            assert!(
                head.draft_chain(&target, target.mtp_hidden()?, anchor, width)
                    .is_err()
            );
            assert!(head.draft_rows.is_none() && head.cache_bytes()? == start);
        }
        for (anchor, width, cached) in [
            (129, 1, false),
            (130, 1, false),
            (131, 2, true),
            (132, 1, true),
            (133, 3, true),
        ] {
            let hidden = target.mtp_hidden()?;
            let mark = head.qsa()?.mark()?;
            let expected = head.host_draft_chain(&target, hidden, anchor, width)?;
            let bytes = head.cache_bytes()?;
            assert!(bytes.iter().skip(1).any(|b| !b.is_empty()));
            head.qsa_mut()?.restore(&mark)?;
            let (actual, tops) = head.draft_chain(&target, hidden, anchor, width)?;
            assert_eq!(actual.len(), width);
            assert_eq!(actual, expected);
            let tops = tops.context("missing confidence")?;
            assert_eq!(tops.len(), width);
            assert!(tops.iter().all(|v| v.is_finite()));
            assert!(head.cache_bytes()? == bytes);
            assert_eq!(head.draft_rows.is_some(), cached);
            target.forward(anchor)?;
            assert_eq!(head.position(), target.position() - 1);
        }
        head.reset();
        let ids = head.draft.as_ref().unwrap().ids.to_u32()?;
        let rows = head.draft_rows.as_ref().unwrap();
        assert_eq!(
            rows.shape(),
            &[i32::try_from(ids.len())?, target.dims.hidden]
        );
        assert!(!ids.is_empty());
        eprintln!("compact embeddings {:?} {:?}", rows.shape(), rows.dtype());
        for i in [0, ids.len() / 2, ids.len() - 1] {
            let at = i32::try_from(i)?;
            let row = rows
                .slice(0, at, at + 1)?
                .astype(Dtype::Float32)?
                .to_f32()?;
            let direct = target
                .embedding_rows(&[ids[i]])?
                .astype(Dtype::Float32)?
                .to_f32()?;
            assert_eq!(row.len(), target.dims.hidden as usize);
            assert!(row.iter().all(|v| v.is_finite()));
            assert_eq!(row, direct);
        }
        head.use_full_head();
        assert!(!head.compact() && head.draft_rows.is_none());
        Ok(())
    }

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
    fn draft_transfer_splits_proposals_and_confidences() {
        let tops = [-0.25f32, -1.5, 0.0];
        let mut ids = vec![7, 8, 9];
        ids.extend(tops.iter().map(|top| top.to_bits()));
        assert_eq!(
            split_draft_transfer(ids.clone(), 3, true).unwrap(),
            (vec![7, 8, 9], Some(tops.to_vec()))
        );
        assert_eq!(
            split_draft_transfer(vec![7, 8], 2, false).unwrap(),
            (vec![7, 8], None)
        );
        // a transfer of another length fails closed
        assert!(split_draft_transfer(ids.clone(), 3, false).is_err());
        assert!(split_draft_transfer(ids[..5].to_vec(), 3, true).is_err());
        assert!(split_draft_transfer(Vec::new(), 0, false).is_err());
    }

    #[test]
    fn evict_keeps_a_prefix_and_refuses_non_finite_confidence() {
        let tables = crate::contracts::QWEN4_EVICT;
        assert_eq!(evict_kept(&tables, &[0.0, 0.0, 0.0]).unwrap(), 3);
        assert_eq!(evict_kept(&tables, &[-3.0, -3.0, -3.0]).unwrap(), 1);
        for top in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            assert!(evict_kept(&tables, &[0.0, top]).is_err());
        }
        assert!(evict_kept(&tables, &[0.0; 4]).is_err());
    }

    #[test]
    fn commit_extension_pairs_rows_with_their_next_token() {
        // head draft: the anchor's pair is already cached
        assert_eq!(
            extension(false, "h", 5, vec!["r0", "r1", "r2"], &[11, 12]),
            (vec!["r0", "r1", "r2"], vec![11, 12])
        );
        assert_eq!(
            extension(false, "h", 5, vec!["r0"], &[]),
            (vec!["r0"], vec![])
        );
        // prompt lookup: the anchor's pair first, then the accepted drafts
        assert_eq!(
            extension(true, "h", 5, vec!["r0", "r1"], &[11]),
            (vec!["h", "r0", "r1"], vec![5, 11])
        );
        assert_eq!(
            extension(true, "h", 5, vec!["r0"], &[]),
            (vec!["h", "r0"], vec![5])
        );
        // every token has its row
        for lookup in [false, true] {
            for accepted in 0..=3usize {
                let drafts = [21, 22, 23];
                let rows = (0..=accepted).collect::<Vec<_>>();
                let (rows, tokens) = extension(lookup, 99, 5, rows, &drafts[..accepted]);
                assert!(rows.len() >= tokens.len());
                assert_eq!(tokens.len(), accepted + usize::from(lookup));
            }
        }
    }

    #[test]
    fn lookup_history_keeps_the_window_and_stays_off_until_seeded() {
        let mut session = Qwen4MtpSession::new(2).unwrap();
        session.remember(&[1, 2, 3]);
        assert!(session.history.is_empty(), "lookup is opt-in");
        let window = crate::speculative::LOOKUP_WINDOW;
        let prompt = (0..window as u32 + 10).collect::<Vec<_>>();
        session.enable_prompt_lookup(&prompt);
        assert_eq!(session.history, prompt[10..]);
        session.remember(&[7, 8]);
        assert_eq!(session.history.len(), window);
        assert_eq!(&session.history[window - 2..], &[7, 8]);
        assert_eq!(session.history[0], 12);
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
