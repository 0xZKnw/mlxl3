//! LFM3 contracts and shared rotary layout, following LiquidAI's reference.
// Reference: LiquidAI/LFM3-1.7B and LFM3-VL-2B (Apache-2.0 model code).

/// The sliding window counts the query itself. Subtract only after ordering.
pub fn window_contains(query: u32, key: u32, window: u32) -> bool {
    key <= query && query - key < window
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn reconstruction_elements(input: i32, output: i32, bits: usize) -> Option<i32> {
    if bits != 8
        || !matches!(
            (input, output),
            (2048, 7680) | (7680, 2048) | (2048, 6144) | (2048, 2048)
        )
    {
        return None;
    }
    input.checked_mul(output)
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn reconstructed_prefill_allowed(
    rows: i32,
    input: i32,
    output: i32,
    bits: usize,
) -> bool {
    rows <= 256
        && rows >= if output == 2048 { 128 } else { 256 }
        && reconstruction_elements(input, output, bits).is_some()
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn grouped_prefill_layout(rows: i32, input: i32, widths: &[i32]) -> Option<[i32; 3]> {
    if rows < 24 || input != 2048 || (widths != [7680, 7680] && widths != [2048, 512, 512]) {
        return None;
    }
    let groups = i32::try_from(widths.len()).ok()?;
    let output = widths
        .iter()
        .try_fold(0i32, |sum, width| sum.checked_add(*width))?;
    let padded = rows.checked_add(31)? / 32 * 32;
    padded.checked_mul(input)?.checked_mul(groups)?;
    padded.checked_mul(output)?;
    Some([padded, output, groups])
}

#[test]
fn prefill_prototypes_reject_invalid_shapes_and_overflow() {
    assert_eq!(reconstruction_elements(2048, 7680, 8), Some(15728640));
    assert!(reconstructed_prefill_allowed(128, 7680, 2048, 8));
    assert!(!reconstructed_prefill_allowed(127, 7680, 2048, 8));
    assert!(!reconstructed_prefill_allowed(128, 2048, 6144, 8));
    assert!(reconstructed_prefill_allowed(256, 2048, 6144, 8));
    assert!(!reconstructed_prefill_allowed(257, 2048, 6144, 8));
    assert!(reconstruction_elements(2048, 7680, 7).is_none());
    assert!(reconstruction_elements(i32::MAX - 127, 2048, 8).is_none());
    assert_eq!(
        grouped_prefill_layout(66, 2048, &[2048, 512, 512]),
        Some([96, 3072, 3])
    );
    assert!(grouped_prefill_layout(23, 2048, &[7680, 7680]).is_none());
    assert!(grouped_prefill_layout(256, 2048, &[7680, 512]).is_none());
    assert!(grouped_prefill_layout(i32::MAX, 2048, &[7680, 7680]).is_none());
}

#[cfg(kani)]
#[kani::proof]
fn lfm3_reconstruction_grid_and_trellis_bounds_are_checked() {
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let bits: usize = kani::any();
    let rows: i32 = kani::any();
    assert_eq!(
        reconstructed_prefill_allowed(rows, input, output, bits),
        rows <= 256
            && rows >= if output == 2048 { 128 } else { 256 }
            && bits == 8
            && matches!(
                (input, output),
                (2048, 7680) | (7680, 2048) | (2048, 6144) | (2048, 2048)
            )
    );
    let elements = reconstruction_elements(input, output, bits);
    let count = i64::from(input) * i64::from(output);
    assert_eq!(
        elements.is_some(),
        bits == 8
            && matches!(
                (input, output),
                (2048, 7680) | (7680, 2048) | (2048, 6144) | (2048, 2048)
            )
            && count <= i64::from(i32::MAX)
    );
    if let Some(elements) = elements {
        let index: u32 = kani::any();
        if index < elements as u32 {
            let row = index / output as u32;
            let col = index % output as u32;
            assert!(row < input as u32 && col < output as u32);
            let tile = (row / 16) * (output as u32 / 16) + col / 16;
            assert!(u64::from(tile) * 64 + 63 < elements as u64 / 4);
        }
        kani::cover!(input == 2048 && output == 7680);
    }
    kani::cover!(input == 2048 && output == 2048 && bits == 7 && elements.is_none());
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(13)]
fn lfm3_grouped_prefill_keeps_all_groups_tiles_and_padding_in_bounds() {
    let rows: i32 = kani::any();
    let input: i32 = kani::any();
    let a: i32 = kani::any();
    let b: i32 = kani::any();
    let c: i32 = kani::any();
    let triple: bool = kani::any();
    let widths = [a, b, c];
    let selected = &widths[..if triple { 3 } else { 2 }];
    let result = grouped_prefill_layout(rows, input, selected);
    let padded_wide = (i64::from(rows) + 31) / 32 * 32;
    let groups_wide = if triple { 3 } else { 2 };
    let output_wide = if triple { 3072 } else { 15360 };
    let valid = rows >= 24
        && input == 2048
        && (selected == [7680, 7680] || selected == [2048, 512, 512])
        && i64::from(rows) + 31 <= i64::from(i32::MAX)
        && padded_wide * 2048 * groups_wide <= i64::from(i32::MAX)
        && padded_wide * output_wide <= i64::from(i32::MAX);
    assert_eq!(result.is_some(), valid);
    if let Some([padded, output, groups]) = result {
        assert!(rows >= 24 && padded >= rows && padded - rows < 32 && padded % 32 == 0);
        assert!(
            input == 2048 && ((groups == 2 && output == 15360) || (groups == 3 && output == 3072))
        );
        assert!(i64::from(padded) * i64::from(input) * i64::from(groups) <= i64::from(i32::MAX));
        assert!(i64::from(padded) * i64::from(output) <= i64::from(i32::MAX));
        kani::cover!(rows == 66 && groups == 3 && padded == 96);
        kani::cover!(rows == 256 && groups == 2 && padded == 256);
    }
    kani::cover!(rows == 1 && grouped_prefill_layout(rows, input, &widths).is_none());
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn short_conv_sizes(dim: i32) -> Option<[i32; 2]> {
    if dim <= 0 {
        return None;
    }
    dim.checked_mul(7)?;
    Some([dim.checked_mul(3)?, dim.checked_mul(6)?])
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn attention_gate_sizes(time: i32, heads: i32, dim: i32) -> Option<[i32; 2]> {
    if time <= 0 || heads <= 0 || dim <= 0 {
        return None;
    }
    let gates = time.checked_mul(heads)?;
    Some([gates, gates.checked_mul(dim)?])
}

/// Raster coordinates to the merge-block order used by the vision checkpoint.
pub fn patch_index(row: u32, column: u32, height: u32, width: u32, merge: u32) -> Option<u32> {
    if merge == 0
        || height == 0
        || width == 0
        || !height.is_multiple_of(merge)
        || !width.is_multiple_of(merge)
        || row >= height
        || column >= width
    {
        return None;
    }
    height.checked_mul(width)?;
    Some(
        ((row / merge) * (width / merge) + column / merge) * merge * merge
            + (row % merge) * merge
            + column % merge,
    )
}

/// Decoded, normalized patches; no device arrays or retained file handles.
pub struct PreparedImage {
    pub height: u32,
    pub width: u32,
    pub patches: Vec<f32>,
}
impl PreparedImage {
    pub fn token_count(&self) -> usize {
        (u64::from(self.height) * u64::from(self.width) / 4) as usize
    }

    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: SHA-256 of the grid and of every patch value's bits,
    /// so that a prompt state computed from this image is resumed only for the same image (its
    /// placeholder tokens alone do not tell two images apart).
    pub fn digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(self.height.to_le_bytes());
        hasher.update(self.width.to_le_bytes());
        hasher.update((self.patches.len() as u64).to_le_bytes());
        let mut bytes = Vec::with_capacity(self.patches.len().min(1 << 16) * 4);
        for chunk in self.patches.chunks(1 << 16) {
            bytes.clear();
            bytes.extend(chunk.iter().flat_map(|value| value.to_bits().to_le_bytes()));
            hasher.update(&bytes);
        }
        hasher.finalize().into()
    }
}

#[cfg(feature = "mlx")]
mod runtime {
    use super::PreparedImage;
    use crate::{
        array::{Array, Dtype},
        checkpoint::Checkpoint,
        lfm2::Lfm2,
        lfm3_vision::Vision,
    };
    use anyhow::{Context, Result, ensure};
    use serde_json::Value;

    pub(crate) struct Rope {
        inverse: Vec<f32>,
        dim: i32,
    }
    impl Rope {
        pub(crate) fn from_config(value: &Value, kind: &str, dim: i32) -> Result<Self> {
            let params = &value[kind];
            ensure!(
                params["rope_type"] == "default",
                "unsupported LFM3 RoPE type"
            );
            let theta = params["rope_theta"]
                .as_f64()
                .context("missing LFM3 RoPE theta")?;
            let factor = params
                .get("partial_rotary_factor")
                .map_or(Some(1.), Value::as_f64)
                .context("invalid LFM3 partial rotary factor")?;
            ensure!(
                theta.is_finite()
                    && theta > 0.
                    && factor.is_finite()
                    && factor > 0.
                    && factor <= 1.,
                "invalid LFM3 RoPE parameters"
            );
            ensure!(dim > 0 && dim % 2 == 0, "invalid LFM3 rotary dimensions");
            let count = (factor * f64::from(dim)) as i32 / 2;
            let inverse = (0..dim / 2)
                .map(|i| {
                    if i < count {
                        theta.powf(-f64::from(2 * i) / f64::from(dim)) as f32
                    } else {
                        0.
                    }
                })
                .collect();
            Ok(Self { inverse, dim })
        }
        pub(crate) fn apply(&self, x: &Array, offset: i32) -> Result<Array> {
            let time = x.shape()[2];
            let angles = (0..time)
                .flat_map(|t| self.inverse.iter().map(move |f| (offset + t) as f32 * f))
                .collect::<Vec<_>>();
            rotate(x, &angles, self.dim)
        }
    }

    /// Half-split pairing over the full head: partial RoPE zeroes the tail
    /// frequencies, rather than pairing the prefix as a smaller rotary head.
    pub(crate) fn rotate(x: &Array, angles: &[f32], dim: i32) -> Result<Array> {
        ensure!(
            x.shape().len() == 4 && x.shape()[3] == dim && dim > 0 && dim % 2 == 0,
            "invalid rotary input"
        );
        let time = x.shape()[2];
        ensure!(
            angles.len() == time as usize * (dim / 2) as usize
                && angles.iter().all(|a| a.is_finite()),
            "invalid rotary angles"
        );
        let (cos, sin) = rotation(angles, time, dim)?;
        rotate_with(x, &cos, &sin, dim)
    }

    /// The `[1, 1, time, dim / 2]` cosines and sines of `angles` that [`rotate_with`] reads.
    pub(crate) fn rotation(angles: &[f32], time: i32, dim: i32) -> Result<(Array, Array)> {
        let cos = Array::from_f32(
            &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
            &[1, 1, time, dim / 2],
        )?;
        let sin = Array::from_f32(
            &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
            &[1, 1, time, dim / 2],
        )?;
        Ok((cos, sin))
    }

    /// SPEED-2026-12-07-QWEN4-VISION-EXACT: [`rotate`] with its cosines and sines built once
    /// ([`rotation`]), for inputs rotated by the same angles.
    pub(crate) fn rotate_with(x: &Array, cos: &Array, sin: &Array, dim: i32) -> Result<Array> {
        ensure!(
            x.shape().len() == 4
                && x.shape()[3] == dim
                && dim > 0
                && dim % 2 == 0
                && cos.shape() == [1, 1, x.shape()[2], dim / 2]
                && sin.shape() == cos.shape(),
            "invalid rotary input"
        );
        let a = x.slice(3, 0, dim / 2)?.astype(Dtype::Float32)?;
        let b = x.slice(3, dim / 2, dim)?.astype(Dtype::Float32)?;
        let left = a.mul(cos)?.add(&b.mul(sin)?.negative()?)?;
        let right = b.mul(cos)?.add(&a.mul(sin)?)?;
        Array::concatenate(&[&left, &right], 3)?.astype(x.dtype())
    }

    pub(crate) fn sliding_mask(time: i32, keys: i32, window: i32) -> Result<Array> {
        ensure!(
            time > 0 && keys >= time && window > 0,
            "invalid LFM3 sliding attention shape"
        );
        let count = (time as usize)
            .checked_mul(keys as usize)
            .context("attention mask overflow")?;
        let mut mask = Vec::with_capacity(count);
        for row in 0..time {
            for key in 0..keys {
                mask.push(
                    if super::window_contains((keys - time + row) as u32, key as u32, window as u32)
                    {
                        0.
                    } else {
                        f32::NEG_INFINITY
                    },
                );
            }
        }
        Array::from_f32(&mask, &[time, keys])
    }

    /// LFM3-PLD: greedy decoding that verifies prompt-lookup continuations on
    /// the target. Every emitted ID is the target's T1 argmax; only the number
    /// of weight reads changes.
    pub struct PromptLookup {
        history: Vec<u32>,
        queue: std::collections::VecDeque<u32>,
        /// L4+L3 (`v2`): whole-context n-gram index, two-ID matches.
        index: Option<crate::speculative::NgramIndex>,
        /// L4+L3: steps without a proposal use the certified greedy head.
        certified_steps: bool,
        pub blocks: usize,
        pub proposed: usize,
        pub accepted: usize,
        /// Certified-head steps without a proposal: `[certified, fallback]`.
        pub certified: [usize; 2],
    }

    impl PromptLookup {
        pub fn new(prompt: &[u32]) -> Self {
            Self {
                history: prompt.to_vec(),
                queue: Default::default(),
                index: None,
                certified_steps: false,
                blocks: 0,
                proposed: 0,
                accepted: 0,
                certified: [0; 2],
            }
        }

        /// L4+L3: proposals from `NgramIndex` instead of the 7+1-ID match
        /// over the last 1024 IDs.
        pub fn new_v2(prompt: &[u32]) -> Self {
            Self {
                index: Some(crate::speculative::NgramIndex::new(prompt)),
                ..Self::new(&[])
            }
        }

        /// L4+L3: steps without a proposal run `forward_greedy_certified`
        /// (the certified head must be enabled on the model).
        pub fn use_certified_head(&mut self) {
            self.certified_steps = true;
        }

        fn push(&mut self, id: u32) {
            match &mut self.index {
                Some(index) => index.push(id),
                None => self.history.push(id),
            }
        }

        /// Next ID after `anchor`, which was just emitted. `remaining` counts
        /// the IDs that may still be emitted including the returned one, so a
        /// block never commits a token the caller cannot emit. Accepted IDs
        /// stop before an end ID, which T1 decoding would never forward.
        pub fn advance(
            &mut self,
            model: &mut Lfm3,
            anchor: u32,
            remaining: usize,
            eos: &[u32],
            allow_context: impl Fn(&[u32]) -> bool,
        ) -> Result<u32> {
            ensure!(remaining > 0, "prompt lookup has no token budget");
            if let Some(next) = self.queue.pop_front() {
                self.push(anchor);
                return Ok(next);
            }
            let room =
                usize::try_from(model.context_limit() - model.language.position()).unwrap_or(0);
            let width = remaining
                .min(room)
                .saturating_sub(1)
                .min(crate::lfm2::LFM3_VERIFY_MAX_ROWS as usize - 1);
            let draft = match &mut self.index {
                Some(index) => {
                    index.push(anchor);
                    index.lookup(width).map(<[u32]>::to_vec)
                }
                None => {
                    let draft = (width > 0)
                        .then(|| {
                            crate::speculative::prompt_lookup(
                                &self.history,
                                anchor,
                                width,
                                allow_context,
                            )
                            .map(<[u32]>::to_vec)
                        })
                        .flatten();
                    self.history.push(anchor);
                    draft
                }
            }
            .filter(|draft| !draft.is_empty());
            let Some(draft) = draft else {
                if self.certified_steps {
                    let (id, certified) = model.forward_greedy_certified(anchor)?;
                    self.certified[usize::from(!certified)] += 1;
                    return Ok(id);
                }
                return greedy(&model.forward(&[anchor])?);
            };
            let mut rows = Vec::with_capacity(draft.len() + 1);
            rows.push(anchor);
            rows.extend_from_slice(&draft);
            let (logits, verification) = match model.verify_rows(&rows) {
                Ok(result) => result,
                Err(error) => {
                    model.reset();
                    return Err(error.context("LFM3 prompt-lookup verification failed"));
                }
            };
            let ids = row_greedy(&logits, rows.len())?;
            let accepted = draft
                .iter()
                .zip(&ids)
                .take_while(|(draft, target)| draft == target && !eos.contains(target))
                .count();
            model.commit_verified(verification, accepted as i32 + 1)?;
            self.blocks += 1;
            self.proposed += draft.len();
            self.accepted += accepted;
            self.queue.extend(&draft[..accepted]);
            self.queue.push_back(ids[accepted]);
            Ok(self.queue.pop_front().expect("queued target ID"))
        }
    }

    /// The bridge's greedy rule: argmax of log-probabilities of one row.
    fn greedy(logits: &Array) -> Result<u32> {
        logits
            .chat_greedy_ids()?
            .first()
            .copied()
            .context("model returned no logits")
    }

    /// `greedy` on each `[1, 1, vocab]` row, read back with one synchronization.
    fn row_greedy(logits: &Array, rows: usize) -> Result<Vec<u32>> {
        let vocab = *logits.shape().last().context("empty verification logits")?;
        ensure!(
            logits.shape() == [rows as i32, vocab],
            "verification logits have the wrong shape"
        );
        let ids = (0..rows as i32)
            .map(|row| {
                logits
                    .slice(0, row, row + 1)?
                    .reshape(&[1, 1, vocab])?
                    .log_probs()?
                    .argmax()?
                    .reshape(&[1])
            })
            .collect::<Result<Vec<_>>>()?;
        let ids = Array::concatenate(&ids.iter().collect::<Vec<_>>(), 0)?.to_u32()?;
        ensure!(
            ids.len() == rows,
            "verification returned the wrong ID count"
        );
        Ok(ids)
    }

    pub struct Lfm3 {
        pub(crate) language: Lfm2,
        vision: Option<Vision>,
        audio: Option<crate::lfm3_audio::AudioEncoder>,
        images: Vec<(usize, Array)>,
        image_token: u32,
    }
    impl Lfm3 {
        pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self> {
            let config: Value =
                serde_json::from_slice(&std::fs::read(checkpoint.path.join("config.json"))?)?;
            let omni = checkpoint.model_type == "lfm3_omni";
            let vl = omni || checkpoint.model_type == "lfm3_vl";
            ensure!(
                vl || checkpoint.model_type == "lfm3",
                "expected LFM3 checkpoint"
            );
            crate::array::set_default_cache_limit(512 << 20)?;
            let text = if vl { &config["text_config"] } else { &config };
            let language = Lfm2::from_config(
                checkpoint,
                serde_json::from_value(text.clone())?,
                if vl { "model.language_model" } else { "model" },
            )?;
            let vision = vl.then(|| Vision::load(checkpoint, &config)).transpose()?;
            let audio = omni
                .then(|| {
                    let hidden = i32::try_from(
                        config["text_config"]["hidden_size"]
                            .as_i64()
                            .context("missing LFM3 hidden size")?,
                    )?;
                    crate::lfm3_audio::AudioEncoder::load(checkpoint, &config, hidden)
                })
                .transpose()?;
            let image_token = if vl {
                u32::try_from(
                    config["image_token_id"]
                        .as_u64()
                        .context("missing image token")?,
                )?
            } else {
                0
            };
            Ok(Self {
                language,
                vision,
                audio,
                images: Vec::new(),
                image_token,
            })
        }
        pub fn supports_audio(&self) -> bool {
            self.audio.is_some()
        }
        /// A clip's features in the language model's space, `[tokens, hidden]`.
        pub fn audio_features(&self, clip: &crate::lfm3_audio::Clip) -> Result<Array> {
            self.audio
                .as_ref()
                .context("this LFM3 checkpoint does not take audio")?
                .features(clip)
        }
        /// Encoder output and projected features in float32, for parity checks.
        pub fn audio_features_f32(&self, clip: &crate::lfm3_audio::Clip) -> Result<(Array, Array)> {
            self.audio
                .as_ref()
                .context("this LFM3 checkpoint does not take audio")?
                .features_f32(clip)
        }
        /// Media features `[count, hidden]` placed at token positions of the next sequence:
        /// each item fills `count` consecutive tokens from its start. Replaces any earlier media.
        pub fn place_features(&mut self, placements: Vec<(usize, Array)>) -> Result<()> {
            ensure!(
                self.language.position() == 0,
                "media require an empty model cache"
            );
            let mut spans: Vec<(usize, usize)> = placements
                .iter()
                .map(|(start, features)| (*start, *start + features.shape()[0] as usize))
                .collect();
            spans.sort_unstable();
            ensure!(
                spans.windows(2).all(|w| w[0].1 <= w[1].0)
                    && placements
                        .iter()
                        .all(|(_, f)| f.shape().len() == 2 && f.shape()[0] > 0),
                "media features overlap or are empty"
            );
            self.images = placements;
            Ok(())
        }
        pub fn supports_images(&self) -> bool {
            self.vision.is_some()
        }
        pub fn image_features(&self, image: &PreparedImage) -> Result<Array> {
            self.vision
                .as_ref()
                .context("this LFM3 checkpoint does not support images")?
                .forward(image)
        }
        pub fn prepare_images(&mut self, tokens: &[u32], images: &[PreparedImage]) -> Result<()> {
            ensure!(
                self.language.position() == 0,
                "images require an empty model cache"
            );
            self.images.clear();
            let vision = self
                .vision
                .as_ref()
                .context("this LFM3 checkpoint does not support images")?;
            let positions = tokens
                .iter()
                .enumerate()
                .filter_map(|(i, &t)| (t == self.image_token).then_some(i))
                .collect::<Vec<_>>();
            ensure!(
                positions.len() == images.iter().map(PreparedImage::token_count).sum::<usize>(),
                "image token/feature count mismatch"
            );
            let mut used = 0;
            let mut prepared = Vec::new();
            for image in images {
                let count = image.token_count();
                ensure!(
                    count > 0
                        && positions[used..used + count]
                            .windows(2)
                            .all(|p| p[1] == p[0] + 1),
                    "image tokens must be contiguous"
                );
                let features = vision.forward(image)?;
                ensure!(
                    features.shape()[0] as usize == count,
                    "invalid projected image feature count"
                );
                features.eval()?;
                prepared.push((positions[used], features));
                used += count;
            }
            self.images = prepared;
            Ok(())
        }
        pub fn forward(&mut self, tokens: &[u32]) -> Result<Array> {
            let hidden = self.embedded(tokens)?;
            match self.language.forward_embedded(tokens, Some(hidden)) {
                Ok(logits) => Ok(logits),
                Err(error) => {
                    self.reset();
                    Err(error)
                }
            }
        }
        /// One d1 decision sequence under `set` attention: final hidden states `[1, T, D]`.
        /// Media prepared by `prepare_images` fill their placeholders and stay prepared for
        /// the request's next sequence (same prefix); the caller resets the model when done.
        pub fn decide_hidden(
            &mut self,
            tokens: &[u32],
            state: usize,
            mask: &[f32],
        ) -> Result<Array> {
            self.language.reset();
            let result = self.embedded(tokens).and_then(|hidden| {
                self.language
                    .decide_hidden(tokens, Some(hidden), state, mask)
            });
            if result.is_err() {
                self.reset();
            }
            result
        }
        /// Vocabulary logits of final hidden rows `[S, D]`.
        pub fn project_rows(&self, rows: &Array) -> Result<Array> {
            self.language.project_rows(rows)
        }
        /// LFM3-CERT-HEAD: see `Lfm2::enable_certified_head`.
        pub fn enable_certified_head(&mut self) -> Result<bool> {
            self.language.enable_certified_head()
        }
        /// LFM3-CERT-HEAD with the chosen screening copy.
        pub fn enable_certified_head_kind(
            &mut self,
            kind: crate::lfm2::CertScreenKind,
        ) -> Result<bool> {
            self.language.enable_certified_head_kind(kind)
        }
        /// LFM3-CERT-HEAD: one decode step returning the greedy ID of
        /// `forward` and whether the screening head certified it.
        pub fn forward_greedy_certified(&mut self, token: u32) -> Result<(u32, bool)> {
            let step = self.forward_greedy_checked(token, false)?;
            Ok((step.id, step.certified))
        }
        /// `forward_greedy_certified` with the optional full-head oracle.
        pub fn forward_greedy_checked(
            &mut self,
            token: u32,
            check: bool,
        ) -> Result<crate::lfm2::CertifiedStep> {
            let tokens = [token];
            let hidden = self.embedded(&tokens)?;
            match self
                .language
                .forward_certified_checked(&tokens, Some(hidden), check)
            {
                Ok(value) => Ok(value),
                Err(error) => {
                    self.reset();
                    Err(error)
                }
            }
        }
        /// L1: one decode step returning the log probabilities for
        /// `sampler.distribution(.., history, &[])`; see
        /// `Lfm2::forward_sampled_embedded`.
        pub fn forward_sampled_certified(
            &mut self,
            token: u32,
            sampler: &crate::sampling::Sampler,
            history: &crate::sampling::History,
            check: bool,
        ) -> Result<crate::lfm2::SampledStep> {
            let tokens = [token];
            let hidden = self.embedded(&tokens)?;
            match self.language.forward_sampled_embedded(
                &tokens,
                Some(hidden),
                sampler,
                history,
                check,
            ) {
                Ok(value) => Ok(value),
                Err(error) => {
                    self.reset();
                    Err(error)
                }
            }
        }
        /// Token embeddings with the prepared image features spliced in.
        fn embedded(&self, tokens: &[u32]) -> Result<Array> {
            let begin = self.language.position() as usize;
            let end = begin
                .checked_add(tokens.len())
                .context("LFM3 position overflow")?;
            let mut hidden = self.language.embed_tokens(tokens)?;
            for (start, features) in &self.images {
                let left = begin.max(*start);
                let right = end.min(*start + features.shape()[0] as usize);
                if left < right {
                    let prefix = hidden.slice(1, 0, (left - begin) as i32)?;
                    let image = features
                        .slice(0, (left - start) as i32, (right - start) as i32)?
                        .reshape(&[1, (right - left) as i32, features.shape()[1]])?;
                    let suffix = hidden.slice(1, (right - begin) as i32, tokens.len() as i32)?;
                    hidden = Array::concatenate(&[&prefix, &image, &suffix], 1)?;
                }
            }
            Ok(hidden)
        }
        /// LFM3-PLD: logits `[rows, vocab]` of successive T1 steps over
        /// `tokens`, leaving the caches unchanged until `commit_verified`.
        pub fn verify_rows(
            &self,
            tokens: &[u32],
        ) -> Result<(Array, crate::lfm2::Lfm3Verification)> {
            let begin = self.language.position() as usize;
            anyhow::ensure!(
                self.images
                    .iter()
                    .all(|(start, features)| start + features.shape()[0] as usize <= begin),
                "LFM3 verification cannot cover image positions"
            );
            self.language
                .verify_rows(tokens, self.language.embed_tokens(tokens)?)
        }
        /// Commits the first `accepted` verified rows; resets on failure.
        pub fn commit_verified(
            &mut self,
            verification: crate::lfm2::Lfm3Verification,
            accepted: i32,
        ) -> Result<()> {
            let result = self.language.commit_verified(verification, accepted);
            if result.is_err() {
                self.reset();
            }
            result
        }
        pub fn reset(&mut self) {
            self.language.reset();
            self.images.clear();
        }
        pub fn context_limit(&self) -> i32 {
            self.language.context_limit()
        }
        pub fn state_arrays(&self) -> Vec<(String, &Array)> {
            self.language.state_arrays()
        }
        pub fn name(&self) -> &'static str {
            if self.supports_images() {
                "LFM3-VL"
            } else {
                "LFM3"
            }
        }
    }
}
#[cfg(feature = "mlx")]
pub use runtime::Lfm3;
#[cfg(feature = "mlx")]
pub use runtime::PromptLookup;
#[cfg(feature = "mlx")]
pub(crate) use runtime::{Rope, rotate, rotation, sliding_mask};

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "mlx")]
    #[test]
    #[ignore = "physical Apple GPU; run alone, allocator override absent or 0/1 MiB"]
    fn loading_selects_bounded_allocator_cache_and_preserves_live_arrays() -> anyhow::Result<()> {
        use crate::{
            array::{self, Array, Dtype},
            checkpoint::Checkpoint,
        };
        let limit = match std::env::var("MLXL3_ALLOCATOR_CACHE_MIB") {
            Ok(value) => value.parse::<u64>()?,
            Err(std::env::VarError::NotPresent) => 512,
            Err(error) => return Err(error.into()),
        } << 20;
        array::set_default_cache_limit(4096 << 20)?;
        let live = Array::from_f32(&[1.25, -3.5, 0.0], &[3])?;
        live.eval()?;
        let directory = tempfile::tempdir()?;
        for kind in ["lfm3", "lfm3_vl"] {
            {
                let temporary = Array::zeros_dtype(&[320 * 1024 * 1024], Dtype::Float16)?;
                temporary.eval()?;
            }
            // Configuration errors must propagate after the allocator is selected, without weights.
            std::fs::write(
                directory.path().join("config.json"),
                r#"{"text_config":{}}"#,
            )?;
            let checkpoint = Checkpoint {
                path: directory.path().to_owned(),
                model_type: kind.to_owned(),
                bits: None,
                size_bytes: 0,
                modules: Vec::new(),
                tensors: Default::default(),
            };
            let error = match Lfm3::from_checkpoint(&checkpoint) {
                Ok(_) => anyhow::bail!("incomplete checkpoint accepted"),
                Err(error) => error,
            };
            assert!(error.to_string().contains("missing field"), "{error:#}");
            let next = live.add(&live)?;
            next.eval()?;
            array::synchronize()?;
            assert!(array::memory_stats(false)?.mlx_cache_bytes <= limit);
            assert_eq!(next.to_f32()?, [2.5, -7.0, 0.0]);
            assert_eq!(live.to_f32()?, [1.25, -3.5, 0.0]);
        }
        Ok(())
    }

    #[test]
    fn fused_kernel_sizes_reject_invalid_and_overflowing_buffers() {
        assert_eq!(short_conv_sizes(2048), Some([6144, 12288]));
        assert_eq!(
            short_conv_sizes(i32::MAX / 7),
            Some([920350134, 1840700268])
        );
        for dim in [i32::MIN, -1, 0, i32::MAX / 7 + 1, i32::MAX] {
            assert!(short_conv_sizes(dim).is_none());
        }
        assert_eq!(attention_gate_sizes(257, 16, 128), Some([4112, 526336]));
        for shape in [
            (0, 16, 128),
            (1, -1, 128),
            (1, 16, 0),
            (i32::MAX, 2, 1),
            (1, 2, i32::MAX),
        ] {
            assert!(attention_gate_sizes(shape.0, shape.1, shape.2).is_none());
        }
        for time in 1..32 {
            for heads in 1..16 {
                for dim in [1, 7, 32, 128] {
                    let gates = i64::from(time) * i64::from(heads);
                    assert_eq!(
                        attention_gate_sizes(time, heads, dim),
                        Some([gates as i32, (gates * i64::from(dim)) as i32])
                    );
                }
            }
        }
    }
    #[test]
    fn window_counts_query_and_excludes_future() {
        for q in 0..300 {
            for k in 0..300 {
                for w in [0, 1, 2, 7, 256] {
                    assert_eq!(
                        window_contains(q, k, w),
                        k <= q && u64::from(k) + u64::from(w) > u64::from(q)
                    );
                }
            }
        }
        assert!(window_contains(u32::MAX, u32::MAX, 1));
        assert!(!window_contains(0, u32::MAX, 256));
    }
    #[test]
    fn patch_order_is_bijective_for_rectangles() {
        assert_eq!(
            (0..4)
                .flat_map(|r| (0..6).map(move |c| patch_index(r, c, 4, 6, 2).unwrap()))
                .collect::<Vec<_>>(),
            vec![
                0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11, 12, 13, 16, 17, 20, 21, 14, 15, 18, 19, 22,
                23
            ]
        );
        for h in [2, 4, 6, 16] {
            for w in [2, 4, 8, 18] {
                let mut ids = (0..h)
                    .flat_map(|r| (0..w).map(move |c| patch_index(r, c, h, w, 2).unwrap()))
                    .collect::<Vec<_>>();
                ids.sort_unstable();
                assert_eq!(ids, (0..h * w).collect::<Vec<_>>());
            }
        }
        for args in [
            (0, 0, 0, 2, 2),
            (0, 0, 2, 2, 0),
            (0, 0, 3, 2, 2),
            (2, 0, 2, 2, 2),
            (0, 2, 2, 2, 2),
            (0, 0, u32::MAX, u32::MAX, 1),
        ] {
            assert!(patch_index(args.0, args.1, args.2, args.3, args.4).is_none());
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn lfm3_window_is_causal_and_bounded() {
    let q: u32 = kani::any();
    let k: u32 = kani::any();
    let w: u32 = kani::any();
    let visible = window_contains(q, k, w);
    assert_eq!(
        visible,
        k <= q && u64::from(k) + u64::from(w) > u64::from(q)
    );
    kani::cover!(visible && q > 256 && k == q - 255 && w == 256);
    kani::cover!(!visible && k > q);
}
#[cfg(kani)]
#[kani::proof]
fn lfm3_patch_index_is_in_bounds() {
    let h: u8 = kani::any();
    let w: u8 = kani::any();
    let r: u8 = kani::any();
    let c: u8 = kani::any();
    let m: u8 = kani::any();
    if let Some(i) = patch_index(r.into(), c.into(), h.into(), w.into(), m.into()) {
        assert!(i < u32::from(h) * u32::from(w));
        assert!(r < h && c < w && m > 0);
        kani::cover!(h == 4 && w == 6 && m == 2 && r == 3 && c == 5 && i == 23);
    }
}

#[cfg(kani)]
#[kani::proof]
fn lfm3_short_conv_buffers_are_bounded() {
    let dim: i32 = kani::any();
    let sizes = short_conv_sizes(dim);
    assert_eq!(
        sizes.is_some(),
        dim > 0 && i64::from(dim) * 7 <= i64::from(i32::MAX)
    );
    if let Some([input, state]) = sizes {
        assert_eq!(i64::from(input), i64::from(dim) * 3);
        assert_eq!(i64::from(state), i64::from(dim) * 6);
        assert!(state == 2 * input && state > dim);
        kani::cover!(dim == 2048);
    }
    kani::cover!(dim == i32::MAX && sizes.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn lfm3_attention_gate_buffers_are_bounded() {
    let time: i32 = kani::any();
    let heads: i32 = kani::any();
    let dim: i32 = kani::any();
    let gates = i64::from(time) * i64::from(heads);
    let valid = time > 0
        && heads > 0
        && dim > 0
        && gates <= i64::from(i32::MAX)
        && gates * i64::from(dim) <= i64::from(i32::MAX);
    let sizes = attention_gate_sizes(time, heads, dim);
    assert_eq!(sizes.is_some(), valid);
    if let Some([gate_count, output]) = sizes {
        assert!(gate_count > 0 && output >= gate_count);
        assert_eq!(i64::from(output), i64::from(gate_count) * i64::from(dim));
        kani::cover!(time == 257 && heads == 16 && dim == 128);
    }
    kani::cover!(time == i32::MAX && heads == 2 && sizes.is_none());
}

#[cfg(all(kani, feature = "mlx"))]
#[kani::proof]
fn allocator_default_runtime_has_no_rust_panics() {
    let bytes: u32 = kani::any();
    let _ = crate::array::set_default_cache_limit(u64::from(bytes));
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn m5_text8(lfm3: bool, bits: Option<f64>, m5: bool) -> bool {
    lfm3 && bits == Some(8.0) && m5
}

#[cfg(any(feature = "mlx", test, kani))]
pub(crate) fn prefill_selected(qualified: bool, setting: Option<&str>) -> bool {
    qualified && matches!(setting, None | Some("1"))
}

#[test]
fn prefill_defaults_and_overrides_keep_unqualified_models_off() {
    for qualified in [false, true] {
        for value in [
            None,
            Some("0"),
            Some("1"),
            Some(""),
            Some("true"),
            Some("01"),
            Some("é"),
        ] {
            assert_eq!(
                prefill_selected(qualified, value),
                qualified && (value.is_none() || value == Some("1"))
            );
        }
    }
    assert!(m5_text8(true, Some(8.), true));
    assert!(!m5_text8(false, Some(8.), true));
    assert!(!m5_text8(true, Some(4.), true));
    assert!(!m5_text8(true, Some(8.), false));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn lfm3_prefill_defaults_require_qualified_hardware_and_exact_overrides() {
    let lfm3: bool = kani::any();
    let m5: bool = kani::any();
    let bits: Option<f64> = kani::any();
    let qualified = m5_text8(lfm3, bits, m5);
    assert_eq!(qualified, lfm3 && bits == Some(8.) && m5);
    let none: bool = kani::any();
    let bytes: [u8; 2] = kani::any();
    let length = (kani::any::<u8>() % 3) as usize;
    if let Ok(value) = std::str::from_utf8(&bytes[..length]) {
        let setting = if none { None } else { Some(value) };
        let selected = prefill_selected(qualified, setting);
        assert_eq!(
            selected,
            lfm3 && bits == Some(8.) && m5 && (none || value == "1")
        );
        kani::cover!(selected && none);
        kani::cover!(selected && setting == Some("1"));
        kani::cover!(!selected && qualified && setting == Some("0"));
        kani::cover!(!selected && !m5 && none);
    }
}
