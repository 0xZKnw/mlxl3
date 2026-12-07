//! ENGINE-2026-12-05-QWEN4-VISION: the Qwen4 vision encoder (`model.visual.*`) and the
//! multimodal RoPE positions of its image tokens.
//!
//! Follows `Qwen4ExpVisionModel` of Hugging Face Transformers 5.16 (the Qwen3-VL layout): 16-pixel
//! patches over two identical frames (a Conv3d, here a matrix product), learned 48 x 48 positions
//! resampled bilinearly (`align_corners`) to the patch grid, pre-norm blocks (LayerNorm, full
//! attention with a 2D rotary embedding over (row, column), GELU-tanh MLP), then four neighbouring
//! patches merged into one language-model token (LayerNorm, Linear, GELU, Linear). The images
//! arrive as `vision_input` prepares them for the Qwen2-VL processor layout (shared with LFM3-VL):
//! sides multiples of 32 pixels, each patch's 3 x 2 x 16 x 16 values `(x / 127.5 - 1)`, patches in
//! merged-block order.
//!
//! In the language model an image takes `h * w / 4` rows but fewer positions: its rows sit at
//! `(t, h, w) = (start, start + row, start + column)` of the merged grid, and the text after it
//! goes on at `start + max(rows, columns)` (`get_rope_index`). The rotary frequencies are shared
//! between the three axes in turn (`apply_interleaved_mrope`, sections [11, 11, 10]).
//!
//! Architecture: Qwen / transformers (Apache-2.0); see THIRD_PARTY_NOTICES.md.
use anyhow::{Result, ensure};

/// Pixels on a side of one patch.
pub const PATCH: u32 = 16;
/// Patches on a side of the square merged into one language-model token.
pub const MERGE: u32 = 2;
/// Values of one patch: 3 channels x 2 frames x 16 x 16.
pub const PATCH_VALUES: usize = 1536;
/// `<|image_pad|>`: the placeholder of each image token.
pub const IMAGE_TOKEN_ID: u32 = 248_056;
/// Text the chat template writes once per image part, before the placeholders are expanded.
pub const IMAGE_PLACEHOLDER: &str = "<|image_pad|>";
/// Learned position table side (`num_position_embeddings` 2304).
pub const POSITION_SIDE: u32 = 48;
/// Interleaved M-RoPE sections of the language model (T, H, W).
pub const MROPE_SECTIONS: [usize; 3] = [11, 11, 10];

/// `(row, column)` of each patch of a `height` x `width` patch grid, in the encoder's order:
/// merged 2 x 2 blocks in raster order, each block's patches in raster order.
pub fn patch_positions(height: u32, width: u32) -> Result<Vec<(u32, u32)>> {
    ensure!(
        height > 0 && width > 0 && height.is_multiple_of(MERGE) && width.is_multiple_of(MERGE),
        "invalid Qwen4 patch grid {height} x {width}"
    );
    let blocks = width / MERGE;
    Ok((0..height * width)
        .map(|index| {
            let in_column = index % MERGE;
            let in_row = (index / MERGE) % MERGE;
            let block_column = (index / (MERGE * MERGE)) % blocks;
            let block_row = index / (MERGE * MERGE * blocks);
            (block_row * MERGE + in_row, block_column * MERGE + in_column)
        })
        .collect())
}

/// The two taps and weights of `index` of an axis of `size` patches on the `side`-long learned
/// table (bilinear, `align_corners`: the ends map to 0 and `side - 1`).
fn axis_taps(index: u32, size: u32, side: u32) -> ([u32; 2], [f32; 2]) {
    let source = index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
    let floor = source.floor();
    let fraction = source - floor;
    let low = floor as u32;
    (
        [low.min(side - 1), (low + 1).min(side - 1)],
        [1. - fraction, fraction],
    )
}

/// Per patch (encoder order): the four rows of the learned table and their weights.
pub fn position_taps(height: u32, width: u32) -> Result<Vec<([u32; 4], [f32; 4])>> {
    Ok(patch_positions(height, width)?
        .into_iter()
        .map(|(row, column)| {
            let (rows, row_weights) = axis_taps(row, height, POSITION_SIDE);
            let (columns, column_weights) = axis_taps(column, width, POSITION_SIDE);
            let mut taps = [0; 4];
            let mut weights = [0.; 4];
            for (i, (r, rw)) in rows.iter().zip(row_weights).enumerate() {
                for (j, (c, cw)) in columns.iter().zip(column_weights).enumerate() {
                    taps[i * 2 + j] = r * POSITION_SIDE + c;
                    weights[i * 2 + j] = rw * cw;
                }
            }
            (taps, weights)
        })
        .collect())
}

/// Rotary angles of the encoder's attention, per patch (encoder order): `head_dim / 2` angles,
/// the first half `row * f_i`, the second `column * f_i`, `f_i = 10000^(-2i / (head_dim / 2))`.
pub fn vision_angles(height: u32, width: u32, head_dim: usize) -> Result<Vec<f32>> {
    ensure!(
        head_dim.is_multiple_of(4) && head_dim > 0,
        "invalid vision head size"
    );
    let quarter = head_dim / 4;
    let frequencies = (0..quarter)
        .map(|i| 1. / 10_000f64.powf((2 * i) as f64 / (head_dim / 2) as f64))
        .collect::<Vec<_>>();
    let mut angles = Vec::with_capacity((height * width) as usize * head_dim / 2);
    for (row, column) in patch_positions(height, width)? {
        angles.extend(frequencies.iter().map(|f| (f64::from(row) * f) as f32));
        angles.extend(frequencies.iter().map(|f| (f64::from(column) * f) as f32));
    }
    Ok(angles)
}

/// Axis (0 = T, 1 = H, 2 = W) of rotary frequency `index` under the interleaved M-RoPE: H takes
/// every third frequency from 1 up to `3 * sections[1]`, W every third from 2 up to
/// `3 * sections[2]`, T the rest.
pub fn mrope_axis(index: usize) -> usize {
    match index % 3 {
        1 if index < 3 * MROPE_SECTIONS[1] => 1,
        2 if index < 3 * MROPE_SECTIONS[2] => 2,
        _ => 0,
    }
}

/// One image in the language model's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    /// First row (cache index) of its tokens.
    pub first: i32,
    /// Rows and columns of its merged token grid.
    pub rows: i32,
    pub columns: i32,
}

impl ImageSpan {
    pub fn tokens(&self) -> i32 {
        self.rows * self.columns
    }
    pub fn end(&self) -> i32 {
        self.first + self.tokens()
    }
}

/// Position of each row of a prompt with images: the rows of `spans` (sorted, apart) at their
/// grid positions, every other row at its index plus the shift of the images before it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Positions {
    spans: Vec<ImageSpan>,
}

/// Rotary positions of a run of rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowPositions {
    /// Text rows only, all with this shift: row `r` is at `r + shift` on every axis.
    Shifted(i32),
    /// `(t, h, w)` of each row.
    Grid(Vec<[i64; 3]>),
}

impl Positions {
    pub fn new(mut spans: Vec<ImageSpan>) -> Result<Self> {
        spans.sort_by_key(|span| span.first);
        let mut end = 0;
        for span in &spans {
            ensure!(
                span.first >= end && span.rows > 0 && span.columns > 0,
                "invalid image rows"
            );
            span.first
                .checked_add(span.tokens())
                .ok_or_else(|| anyhow::anyhow!("image rows overflow"))?;
            end = span.end();
        }
        Ok(Self { spans })
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Shift of text row `row` (`row` lies outside every image): each image before it moved the
    /// positions by `max(rows, columns) - rows * columns`.
    fn shift(&self, row: i32) -> i64 {
        self.spans
            .iter()
            .take_while(|span| span.end() <= row)
            .map(|span| i64::from(span.rows.max(span.columns)) - i64::from(span.tokens()))
            .sum()
    }

    /// `(t, h, w)` of row `row`.
    pub fn position(&self, row: i32) -> [i64; 3] {
        let shift = self.shift(row);
        match self
            .spans
            .iter()
            .find(|span| span.first <= row && row < span.end())
        {
            Some(span) => {
                let start = i64::from(span.first) + shift;
                let index = row - span.first;
                [
                    start,
                    start + i64::from(index / span.columns),
                    start + i64::from(index % span.columns),
                ]
            }
            None => [i64::from(row) + shift; 3],
        }
    }

    /// Positions of rows `start..start + rows`: one shift when no image row is among them and
    /// no image ends inside the run, else each row's `(t, h, w)`.
    pub fn rows(&self, start: i32, rows: i32) -> RowPositions {
        let end = start.saturating_add(rows);
        let touched = self
            .spans
            .iter()
            .any(|span| span.first < end && span.end() > start);
        if !touched {
            let shift = self.shift(start);
            if let Ok(shift) = i32::try_from(shift) {
                return RowPositions::Shifted(shift);
            }
        }
        RowPositions::Grid((start..end).map(|row| self.position(row)).collect())
    }
}

/// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE: an image of a prompt, as its first placeholder row and
/// the digest of its prepared patches ([`crate::lfm3::PreparedImage::digest`]).
pub type ImageKey = (usize, [u8; 32]);

/// `(first row, length)` of each run of `<|image_pad|>` tokens of `tokens`, in order.
pub fn image_runs(tokens: &[u32]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut index = 0;
    while index < tokens.len() {
        if tokens[index] == IMAGE_TOKEN_ID {
            let first = index;
            while index < tokens.len() && tokens[index] == IMAGE_TOKEN_ID {
                index += 1;
            }
            runs.push((first, index - first));
        } else {
            index += 1;
        }
    }
    runs
}

/// The keys of `images` placed at the placeholder runs of `tokens`: the `i`-th run must hold
/// exactly the `i`-th image's tokens.
pub fn image_keys(tokens: &[u32], images: &[crate::lfm3::PreparedImage]) -> Result<Vec<ImageKey>> {
    let runs = image_runs(tokens);
    ensure!(
        runs.len() == images.len()
            && runs
                .iter()
                .zip(images)
                .all(|(&(_, length), image)| length == image.token_count()),
        "image placeholders of the prompt do not match its {} images",
        images.len()
    );
    Ok(runs
        .iter()
        .zip(images)
        .map(|(&(first, _), image)| (first, image.digest()))
        .collect())
}

/// The keys of the images that start before row `boundary` (an image cut by the boundary
/// counts: its first rows are in the prefix).
pub fn keys_before(keys: &[ImageKey], boundary: usize) -> Vec<ImageKey> {
    keys.iter()
        .copied()
        .filter(|&(first, _)| first < boundary)
        .collect()
}

/// Whether a prompt state saved after `boundary` rows with the images `saved` holds the rows
/// a prompt with the images `current` would compute for its first `boundary` rows (the tokens
/// being equal): the same images at the same rows, none missing, none extra.
pub fn same_images_before(saved: &[ImageKey], current: &[ImageKey], boundary: usize) -> bool {
    saved.iter().all(|&(first, _)| first < boundary) && keys_before(current, boundary) == saved
}

#[cfg(feature = "mlx")]
pub use runtime::Vision;

#[cfg(feature = "mlx")]
mod runtime {
    use super::*;
    use crate::{
        array::{Array, Dtype},
        checkpoint::Checkpoint,
        lfm2::{Projection, half_weight},
        lfm3::PreparedImage,
        linear::checkpoint_array,
    };
    use anyhow::Context;
    use serde::Deserialize;

    const EPS: f32 = 1e-6;
    /// Attention score bytes one slice of queries may hold (the scores are `heads x q x n` F32).
    const SCORE_BUDGET: usize = 256 << 20;

    #[derive(Deserialize)]
    struct Config {
        depth: usize,
        hidden_size: i32,
        intermediate_size: i32,
        num_heads: i32,
        num_position_embeddings: i32,
        out_hidden_size: i32,
        patch_size: u32,
        spatial_merge_size: u32,
        temporal_patch_size: u32,
        in_channels: u32,
        hidden_act: String,
        #[serde(default)]
        deepstack_visual_indexes: Vec<usize>,
    }

    struct Norm {
        weight: Array,
        bias: Array,
    }

    impl Norm {
        fn load(c: &Checkpoint, prefix: &str, dim: i32) -> Result<Self> {
            let load = |name: &str| -> Result<Array> {
                let weight = half_weight(c, &format!("{prefix}.{name}"), Some(&[dim]))?
                    .astype(Dtype::Float32)?;
                weight.eval()?;
                Ok(weight)
            };
            Ok(Self {
                weight: load("weight")?,
                bias: load("bias")?,
            })
        }
        /// LayerNorm of F32 rows.
        fn forward(&self, x: &Array) -> Result<Array> {
            x.layer_norm_without_weight(EPS)?
                .mul(&self.weight)?
                .add(&self.bias)
        }
    }

    struct Block {
        norm1: Norm,
        norm2: Norm,
        /// `attn.qkv` as stored (BF16 to F16) `[3 * hidden, hidden]`, and its bias (F32).
        qkv: Array,
        qkv_bias: Array,
        proj: Projection,
        fc1: Projection,
        fc2: Projection,
    }

    pub struct Vision {
        hidden: i32,
        heads: i32,
        out: i32,
        /// Patch embedding `[hidden, 1536]` (F32) and bias.
        patch: Array,
        patch_bias: Array,
        /// Learned positions `[2304, hidden]` (F32).
        positions: Array,
        blocks: Vec<Block>,
        merger_norm: Norm,
        merger_fc1: Projection,
        merger_fc2: Projection,
    }

    /// GELU with the tanh approximation (`gelu_pytorch_tanh`), in F32.
    fn gelu_tanh(x: &Array) -> Result<Array> {
        let inner = x
            .mul(&x.mul(x)?.scalar_mul(0.044_715)?.scalar_add(1.)?)?
            .scalar_mul((2. / std::f32::consts::PI).sqrt())?;
        x.mul(&inner.tanh()?.scalar_add(1.)?)?.scalar_mul(0.5)
    }

    impl Vision {
        /// Whether `c` carries the vision tower, quantized (EXL3 projections) or stored as
        /// BF16/F16 (ENGINE-2026-12-07-QWEN4-BF16-VISION): [`Projection::load`] reads both.
        pub fn present(c: &Checkpoint) -> bool {
            let fc2 = "model.visual.merger.linear_fc2";
            c.tensors
                .contains_key("model.visual.patch_embed.proj.weight")
                && (c.tensors.contains_key(&format!("{fc2}.trellis"))
                    || c.tensors.contains_key(&format!("{fc2}.weight")))
        }

        pub fn load(c: &Checkpoint) -> Result<Self> {
            let root: serde_json::Value =
                serde_json::from_reader(std::fs::File::open(c.path.join("config.json"))?)?;
            let config: Config = serde_json::from_value(root["vision_config"].clone())
                .context("reading the Qwen4 vision config")?;
            let hidden = config.hidden_size;
            ensure!(
                config.patch_size == PATCH
                    && config.spatial_merge_size == MERGE
                    && config.temporal_patch_size == 2
                    && config.in_channels == 3
                    && config.num_position_embeddings == (POSITION_SIDE * POSITION_SIDE) as i32
                    && config.hidden_act == "gelu_pytorch_tanh"
                    && config.deepstack_visual_indexes.is_empty()
                    && config.depth > 0
                    && hidden > 0
                    && config.num_heads > 0
                    && hidden % config.num_heads == 0
                    && (hidden / config.num_heads) % 4 == 0
                    && config.intermediate_size > 0
                    && config.out_hidden_size > 0,
                "unsupported Qwen4 vision layout"
            );
            ensure!(
                root["image_token_id"].as_u64() == Some(u64::from(IMAGE_TOKEN_ID)),
                "unexpected Qwen4 image token"
            );
            let p = "model.visual";
            let patch = half_weight(
                c,
                &format!("{p}.patch_embed.proj.weight"),
                Some(&[hidden, 3, 2, PATCH as i32, PATCH as i32]),
            )?
            .astype(Dtype::Float32)?
            .reshape(&[hidden, PATCH_VALUES as i32])?;
            let patch_bias =
                half_weight(c, &format!("{p}.patch_embed.proj.bias"), Some(&[hidden]))?
                    .astype(Dtype::Float32)?;
            let positions =
                checkpoint_array(c, &format!("{p}.pos_embed.weight"))?.astype(Dtype::Float32)?;
            ensure!(
                positions.shape() == [(POSITION_SIDE * POSITION_SIDE) as i32, hidden],
                "unexpected Qwen4 vision position table"
            );
            let mut blocks = Vec::with_capacity(config.depth);
            for index in 0..config.depth {
                let b = format!("{p}.blocks.{index}");
                let qkv = half_weight(
                    c,
                    &format!("{b}.attn.qkv.weight"),
                    Some(&[3 * hidden, hidden]),
                )?;
                let qkv_bias = half_weight(c, &format!("{b}.attn.qkv.bias"), Some(&[3 * hidden]))?
                    .astype(Dtype::Float32)?;
                blocks.push(Block {
                    norm1: Norm::load(c, &format!("{b}.norm1"), hidden)?,
                    norm2: Norm::load(c, &format!("{b}.norm2"), hidden)?,
                    qkv: qkv.transpose(&[1, 0])?,
                    qkv_bias,
                    proj: Projection::load(c, &format!("{b}.attn.proj"), hidden, hidden, true)?,
                    fc1: Projection::load(
                        c,
                        &format!("{b}.mlp.linear_fc1"),
                        hidden,
                        config.intermediate_size,
                        true,
                    )?,
                    fc2: Projection::load(
                        c,
                        &format!("{b}.mlp.linear_fc2"),
                        config.intermediate_size,
                        hidden,
                        true,
                    )?,
                });
            }
            let merged = hidden * (MERGE * MERGE) as i32;
            let vision = Self {
                hidden,
                heads: config.num_heads,
                out: config.out_hidden_size,
                patch: patch.transpose(&[1, 0])?,
                patch_bias,
                positions,
                blocks,
                merger_norm: Norm::load(c, &format!("{p}.merger.norm"), hidden)?,
                merger_fc1: Projection::load(
                    c,
                    &format!("{p}.merger.linear_fc1"),
                    merged,
                    merged,
                    true,
                )?,
                merger_fc2: Projection::load(
                    c,
                    &format!("{p}.merger.linear_fc2"),
                    merged,
                    config.out_hidden_size,
                    true,
                )?,
            };
            Array::eval_many(&[&vision.patch, &vision.patch_bias, &vision.positions])?;
            Ok(vision)
        }

        /// Width of the language model rows this encoder writes.
        pub fn output_size(&self) -> i32 {
            self.out
        }

        /// Image rows `[h * w / 4, out]` (F32) of `image`, in the merged grid's raster order.
        pub fn forward(&self, image: &PreparedImage) -> Result<Array> {
            let (height, width) = (image.height, image.width);
            let n = i32::try_from(u64::from(height) * u64::from(width))?;
            ensure!(
                height > 0
                    && width > 0
                    && height % MERGE == 0
                    && width % MERGE == 0
                    && image.patches.len() == n as usize * PATCH_VALUES
                    && image.patches.iter().all(|v| v.is_finite()),
                "invalid Qwen4 image patches"
            );
            let hidden = self.hidden;
            let head = hidden / self.heads;
            // Patches, plus their interpolated learned positions.
            let mut x = Array::from_f32(&image.patches, &[n, PATCH_VALUES as i32])?
                .matmul(&self.patch)?
                .add(&self.patch_bias)?;
            let taps = position_taps(height, width)?;
            let indices = taps
                .iter()
                .flat_map(|(rows, _)| rows.iter().map(|&r| r as i32))
                .collect::<Vec<_>>();
            let weights = taps
                .iter()
                .flat_map(|(_, weights)| weights.iter().copied())
                .collect::<Vec<_>>();
            let learned = self
                .positions
                .take(&Array::from_i32(&indices, &[n * 4])?, 0)?
                .reshape(&[n, 4, hidden])?
                .mul(&Array::from_f32(&weights, &[n, 4, 1])?)?
                .sum(1, false)?;
            x = x.add(&learned)?;
            x.eval()?;
            let angles = vision_angles(height, width, head as usize)?;
            let scale = (head as f32).powf(-0.5);
            // Queries per slice: the scores of a slice stay within the budget.
            let slice = (SCORE_BUDGET / (self.heads as usize * n as usize * 4)).max(1);
            let slice = i32::try_from(slice.min(n as usize))?;
            for block in &self.blocks {
                let normed = block.norm1.forward(&x)?.astype(Dtype::Float16)?;
                let qkv = normed
                    .matmul(&block.qkv)?
                    .astype(Dtype::Float32)?
                    .add(&block.qkv_bias)?
                    .astype(Dtype::Float16)?
                    .reshape(&[n, 3, self.heads, head])?;
                let part = |index: i32| -> Result<Array> {
                    qkv.slice(1, index, index + 1)?
                        .reshape(&[1, n, self.heads, head])?
                        .transpose(&[0, 2, 1, 3])
                };
                let q = crate::lfm3::rotate(&part(0)?, &angles, head)?;
                let k = crate::lfm3::rotate(&part(1)?, &angles, head)?;
                let v = part(2)?;
                let mut outputs = Vec::new();
                let mut from = 0;
                while from < n {
                    let to = (from + slice).min(n);
                    let attended = Array::sdpa(&q.slice(2, from, to)?, &k, &v, scale, false)?;
                    if to < n {
                        attended.eval()?;
                    }
                    outputs.push(attended);
                    from = to;
                }
                let attended = Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 2)?
                    .transpose(&[0, 2, 1, 3])?
                    .reshape(&[n, hidden])?;
                x = x.add(&block.proj.forward(&attended)?.astype(Dtype::Float32)?)?;
                let normed = block.norm2.forward(&x)?.astype(Dtype::Float16)?;
                let up = gelu_tanh(&block.fc1.forward(&normed)?.astype(Dtype::Float32)?)?;
                x = x.add(
                    &block
                        .fc2
                        .forward(&up.astype(Dtype::Float16)?)?
                        .astype(Dtype::Float32)?,
                )?;
                x.eval()?;
            }
            let merged = self
                .merger_norm
                .forward(&x)?
                .reshape(&[n / 4, hidden * 4])?
                .astype(Dtype::Float16)?;
            let up = self
                .merger_fc1
                .forward(&merged)?
                .astype(Dtype::Float32)?
                .gelu()?
                .astype(Dtype::Float16)?;
            let rows = self.merger_fc2.forward(&up)?.astype(Dtype::Float32)?;
            rows.eval()?;
            ensure!(
                rows.shape() == [n / 4, self.out],
                "unexpected Qwen4 image row shape"
            );
            Ok(rows)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ENGINE-2026-12-07-QWEN4-BF16-VISION: the tower is found quantized (turboderp builds) and
    /// stored as BF16 (Mia-AiLab builds), and not when it or its last projection is missing.
    #[cfg(feature = "mlx")]
    #[test]
    fn vision_tower_is_found_quantized_or_bf16() {
        use crate::checkpoint::{Checkpoint, TensorInfo};
        let info = |dtype: &str, shape: &[usize]| -> TensorInfo {
            serde_json::from_value(
                serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[0,0]}),
            )
            .unwrap()
        };
        let checkpoint = |names: &[(&str, TensorInfo)]| Checkpoint {
            path: std::path::PathBuf::new(),
            model_type: "qwen4_moe".into(),
            bits: Some(2.0),
            size_bytes: 0,
            modules: Vec::new(),
            tensors: names
                .iter()
                .map(|(name, info)| (name.to_string(), info.clone()))
                .collect(),
        };
        let patch = (
            "model.visual.patch_embed.proj.weight",
            info("BF16", &[1152, 3, 2, 16, 16]),
        );
        let quantized = (
            "model.visual.merger.linear_fc2.trellis",
            info("I16", &[288, 128, 96]),
        );
        let dense = (
            "model.visual.merger.linear_fc2.weight",
            info("BF16", &[2048, 4608]),
        );
        let text = (
            "model.language_model.embed_tokens.weight",
            info("BF16", &[8, 4]),
        );
        assert!(Vision::present(&checkpoint(&[patch.clone(), quantized])));
        assert!(Vision::present(&checkpoint(&[
            patch.clone(),
            dense.clone()
        ])));
        assert!(!Vision::present(&checkpoint(std::slice::from_ref(&text))));
        assert!(!Vision::present(&checkpoint(&[patch, text.clone()])));
        assert!(!Vision::present(&checkpoint(&[dense, text])));
    }

    fn image(height: u32, width: u32, seed: u32) -> crate::lfm3::PreparedImage {
        let count = (height * width) as usize * PATCH_VALUES;
        crate::lfm3::PreparedImage {
            height,
            width,
            patches: (0..count)
                .map(|i| ((i as u32).wrapping_mul(2_654_435_761) ^ seed) as f32 / 4e9)
                .collect(),
        }
    }

    /// SPEED-2026-12-07-QWEN4-IMAGE-PCACHE
    #[test]
    fn image_digest_follows_every_patch_bit_and_the_grid() {
        let base = image(4, 6, 1);
        assert_eq!(base.digest(), image(4, 6, 1).digest());
        for index in [0, 1, base.patches.len() / 2, base.patches.len() - 1] {
            let mut changed = image(4, 6, 1);
            changed.patches[index] = f32::from_bits(changed.patches[index].to_bits() ^ 1);
            assert_ne!(changed.digest(), base.digest(), "patch {index}");
        }
        // -0.0 and 0.0 compare equal as floats but are other bits
        let mut zero = image(2, 2, 3);
        zero.patches[5] = 0.0;
        let mut negative = image(2, 2, 3);
        negative.patches[5] = -0.0;
        assert_ne!(zero.digest(), negative.digest());
        // the same values on another grid
        let mut transposed = image(6, 4, 1);
        transposed.patches = base.patches.clone();
        assert_ne!(transposed.digest(), base.digest());
    }

    #[test]
    fn image_keys_pair_each_run_with_its_image() {
        let pad = IMAGE_TOKEN_ID;
        let (a, b) = (image(2, 4, 1), image(4, 2, 2));
        let mut tokens = vec![1, 2];
        tokens.extend([pad; 2]);
        tokens.extend([3, 4, 5]);
        tokens.extend([pad; 2]);
        tokens.push(6);
        assert_eq!(image_runs(&tokens), [(2, 2), (7, 2)]);
        assert_eq!(
            image_keys(&tokens, &[a, b]).unwrap(),
            [(2, image(2, 4, 1).digest()), (7, image(4, 2, 2).digest())]
        );
        // a run per image, of its exact length
        assert!(image_keys(&tokens, &[image(2, 4, 1)]).is_err());
        assert!(image_keys(&tokens, &[image(2, 4, 1), image(4, 4, 2)]).is_err());
        assert!(image_keys(&[1, 2, 3], &[image(2, 2, 1)]).is_err());
        assert_eq!(image_keys(&[1, 2, 3], &[]).unwrap(), []);
        assert_eq!(image_runs(&[pad, pad]), [(0, 2)]);
        assert_eq!(image_runs(&[]), []);
    }

    #[test]
    fn a_prefix_resumes_only_with_its_images() {
        let (a, b, c) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        let current = [(100, a), (600, b), (1500, c)];
        // text only before the boundary: an image after it does not matter
        assert!(same_images_before(&[], &current, 100));
        assert!(same_images_before(&[], &[], 512));
        // the images before the boundary, one of them cut by it
        assert!(same_images_before(&[(100, a)], &current, 512));
        assert!(same_images_before(&[(100, a), (600, b)], &current, 1024));
        assert!(same_images_before(&[(100, a), (600, b)], &current, 601));
        // another image, the same image elsewhere, one missing, one extra
        assert!(!same_images_before(&[(100, c)], &current, 512));
        assert!(!same_images_before(&[(101, a)], &current, 512));
        assert!(!same_images_before(&[], &current, 512));
        assert!(!same_images_before(&[(100, a)], &current, 1024));
        assert!(!same_images_before(
            &[(100, a), (600, b), (1500, c)],
            &current,
            1024
        ));
        // a saved image past its own boundary is never a valid prefix
        assert!(!same_images_before(
            &[(100, a), (600, b)],
            &current[..2],
            600
        ));
        assert_eq!(keys_before(&current, 600), [(100, a)]);
        assert_eq!(keys_before(&current, 0), []);
        // exhaustive: for every subset of the current images and every boundary, a saved list
        // resumes exactly when it is the images that start before the boundary
        for boundary in 0..1700 {
            for mask in 0..8u32 {
                let saved = current
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask >> i & 1 == 1)
                    .map(|(_, key)| *key)
                    .collect::<Vec<_>>();
                let expected = saved == keys_before(&current, boundary);
                assert_eq!(same_images_before(&saved, &current, boundary), expected);
            }
        }
    }

    #[test]
    fn patch_order_is_the_processor_order() {
        for (h, w) in [(2, 2), (4, 6), (40, 60), (8, 2)] {
            let positions = patch_positions(h, w).unwrap();
            assert_eq!(positions.len(), (h * w) as usize);
            for (index, &(row, column)) in positions.iter().enumerate() {
                assert_eq!(
                    crate::lfm3::patch_index(row, column, h, w, MERGE),
                    Some(index as u32)
                );
            }
        }
        assert!(patch_positions(3, 4).is_err());
    }

    #[test]
    fn position_taps_resample_the_table_with_aligned_corners() {
        // The corners read the table's corners, unmixed.
        let taps = position_taps(4, 6).unwrap();
        let order = patch_positions(4, 6).unwrap();
        let at = |row, column| {
            let index = order.iter().position(|&p| p == (row, column)).unwrap();
            taps[index]
        };
        let (rows, weights) = at(0, 0);
        assert_eq!((rows[0], weights[0]), (0, 1.));
        let (rows, weights) = at(3, 5);
        let corner = POSITION_SIDE * POSITION_SIDE - 1;
        let total: f32 = rows
            .iter()
            .zip(weights)
            .filter(|(r, _)| **r == corner)
            .map(|(_, w)| w)
            .sum();
        assert!((total - 1.).abs() < 1e-6);
        // Every patch's weights sum to one.
        for (_, weights) in &taps {
            assert!((weights.iter().sum::<f32>() - 1.).abs() < 1e-5);
        }
    }

    #[test]
    fn mrope_axes_follow_the_interleaved_sections() {
        let axes = (0..32).map(mrope_axis).collect::<Vec<_>>();
        assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
        assert_eq!(axes.iter().filter(|&&a| a == 0).count(), 11);
        assert_eq!(&axes[..7], &[0, 1, 2, 0, 1, 2, 0]);
        assert_eq!(&axes[27..], &[0, 1, 2, 0, 1]);
    }

    #[test]
    fn rows_after_an_image_go_on_from_its_largest_side() {
        // Text 0..5, a 2 x 3 image at rows 5..11, text after.
        let positions = Positions::new(vec![ImageSpan {
            first: 5,
            rows: 2,
            columns: 3,
        }])
        .unwrap();
        assert_eq!(positions.position(4), [4, 4, 4]);
        assert_eq!(positions.position(5), [5, 5, 5]);
        assert_eq!(positions.position(7), [5, 5, 7]);
        assert_eq!(positions.position(8), [5, 6, 5]);
        assert_eq!(positions.position(10), [5, 6, 7]);
        // max(2, 3) = 3 positions for 6 rows.
        assert_eq!(positions.position(11), [8, 8, 8]);
        assert_eq!(positions.rows(0, 5), RowPositions::Shifted(0));
        assert_eq!(positions.rows(11, 4), RowPositions::Shifted(-3));
        assert_eq!(positions.rows(12, 1), RowPositions::Shifted(-3));
        match positions.rows(3, 4) {
            RowPositions::Grid(rows) => {
                assert_eq!(rows, vec![[3; 3], [4; 3], [5, 5, 5], [5, 5, 6]]);
            }
            other => panic!("{other:?}"),
        }
        // Text only: one shift of zero, the fast path of a prompt without images.
        assert_eq!(Positions::default().rows(0, 4096), RowPositions::Shifted(0));
        assert!(
            Positions::new(vec![
                ImageSpan {
                    first: 0,
                    rows: 2,
                    columns: 2
                },
                ImageSpan {
                    first: 3,
                    rows: 1,
                    columns: 1
                }
            ])
            .is_err()
        );
    }
}
