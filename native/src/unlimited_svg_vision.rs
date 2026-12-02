//! DeepEncoder of baidu/Unlimited-SVG (DeepSeek-OCR): SAM ViT-B + CLIP-L + linear projector, one 2048 x 2048
//! global view without tiles (`infer(base_size=2048, image_size=2048, crop_mode=False)`).
//!
//! Output: 1057 rows of the language hidden size = 32 rows x (32 projected patches + `image_newline`) followed by
//! `view_seperator`. Everything runs in FP32 (the reference pipeline runs under BF16 autocast; FP32 stays closer to
//! the weights). Weights come from `model-vision.safetensors` (BF16, original names).
//!
//! Position tables that the reference resizes at every call (SAM `pos_embed` 64 -> 128 and CLIP positions 16 -> 32
//! with antialiased bicubic, the global blocks' relative positions 127 -> 255 with linear interpolation) are
//! resized once on the CPU with torch's algorithms.
use crate::{
    array::{Array, Dtype},
    checkpoint::Checkpoint,
    linear::checkpoint_array,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "chat")]
use std::path::Path;

pub const IMAGE_SIZE: usize = 2048;
const PATCH: usize = 16;
const GRID: usize = IMAGE_SIZE / PATCH; // 128
const SAM_WIDTH: i32 = 768;
const SAM_HEADS: i32 = 12;
const SAM_LAYERS: usize = 12;
const SAM_WINDOW: usize = 14;
const SAM_GLOBAL: [usize; 4] = [2, 5, 8, 11];
const SAM_EPS: f32 = 1e-6;
const CLIP_WIDTH: i32 = 1024;
const CLIP_HEADS: i32 = 16;
const CLIP_LAYERS: usize = 24;
const CLIP_EPS: f32 = 1e-5;
const FEATURE_GRID: usize = 32;
/// Query rows of the 128 x 128 grid per global-attention chunk (bounds the relative-position bias to
/// heads x rows*128 x 16384 FP32 values, ~400 MB at 4 rows).
const GLOBAL_ROWS: usize = 4;

// ---------------------------------------------------------------------------------------------- interpolation

/// torch `aa_filter` (Keys cubic, a = -0.5), as used by antialiased bicubic interpolation and PIL's BICUBIC.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// Per output index: (first input index, normalized weights) of the separable antialiased cubic filter
/// (torch `_upsample_bicubic2d_aa` with align_corners = False, identical to PIL `precompute_coeffs`).
pub fn aa_cubic_coefficients(input: usize, output: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let inverse = 1.0 / filterscale;
    (0..output)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let last = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let mut weights = (first..last)
                .map(|x| cubic((x as f64 - center + 0.5) * inverse))
                .collect::<Vec<_>>();
            let total = weights.iter().sum::<f64>();
            if total != 0.0 {
                weights.iter_mut().for_each(|w| *w /= total);
            }
            (first, weights)
        })
        .collect()
}

/// Antialiased bicubic resize of a (side, side, channels) row-major f32 grid to (out, out, channels): width pass
/// then height pass, f64 accumulation.
pub fn resize_grid_bicubic_aa(grid: &[f32], side: usize, channels: usize, out: usize) -> Vec<f32> {
    assert_eq!(grid.len(), side * side * channels);
    let coefficients = aa_cubic_coefficients(side, out);
    let mut horizontal = vec![0f64; side * out * channels];
    for y in 0..side {
        for (x, (first, weights)) in coefficients.iter().enumerate() {
            for c in 0..channels {
                let mut sum = 0f64;
                for (j, w) in weights.iter().enumerate() {
                    sum += w * grid[(y * side + first + j) * channels + c] as f64;
                }
                horizontal[(y * out + x) * channels + c] = sum;
            }
        }
    }
    let mut result = vec![0f32; out * out * channels];
    for (y, (first, weights)) in coefficients.iter().enumerate() {
        for x in 0..out {
            for c in 0..channels {
                let mut sum = 0f64;
                for (j, w) in weights.iter().enumerate() {
                    sum += w * horizontal[((first + j) * out + x) * channels + c];
                }
                result[(y * out + x) * channels + c] = sum as f32;
            }
        }
    }
    result
}

/// torch `F.interpolate(mode="linear", align_corners=False)` of (length, channels) rows to (out, channels).
pub fn resize_rows_linear(rows: &[f32], length: usize, channels: usize, out: usize) -> Vec<f32> {
    assert_eq!(rows.len(), length * channels);
    let scale = length as f64 / out as f64;
    let mut result = vec![0f32; out * channels];
    for index in 0..out {
        let source = (scale * (index as f64 + 0.5) - 0.5).max(0.0);
        let low = (source as usize).min(length - 1);
        let high = if low < length - 1 { low + 1 } else { low };
        let lambda = source - low as f64;
        for c in 0..channels {
            result[index * channels + c] = ((1.0 - lambda) * rows[low * channels + c] as f64
                + lambda * rows[high * channels + c] as f64)
                as f32;
        }
    }
    result
}

/// `get_rel_pos(size, size, table)` for an already resized table of 2*size-1 rows: (size, size, channels) with
/// R[q][k] = table[q - k + size - 1].
fn relative_table(table: &Array, size: usize) -> Result<Array> {
    let index = (0..size)
        .flat_map(|q| (0..size).map(move |k| (q + size - 1 - k) as i32))
        .collect::<Vec<_>>();
    let channels = table.shape()[1];
    table
        .take(&Array::from_i32(&index, &[(size * size) as i32])?, 0)?
        .reshape(&[size as i32, size as i32, channels])
}

// ---------------------------------------------------------------------------------------------- weights

fn tensor(checkpoint: &Checkpoint, name: &str, shape: &[i32]) -> Result<Array> {
    let value = checkpoint_array(checkpoint, name)?;
    ensure!(
        value.shape() == shape,
        "{name}: shape {:?}, expected {shape:?}",
        value.shape()
    );
    ensure!(
        matches!(
            value.dtype(),
            Dtype::BFloat16 | Dtype::Float16 | Dtype::Float32
        ),
        "{name}: expected floating-point weights"
    );
    let value = value.astype(Dtype::Float32)?;
    value.eval()?;
    Ok(value)
}

fn host_f32(checkpoint: &Checkpoint, name: &str, shape: &[i32]) -> Result<Vec<f32>> {
    tensor(checkpoint, name, shape)?.to_f32()
}

/// y = x W^T + b with W stored (out, in).
struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    fn load(
        checkpoint: &Checkpoint,
        prefix: &str,
        input: i32,
        output: i32,
        bias: bool,
    ) -> Result<Self> {
        let weight_t = tensor(checkpoint, &format!("{prefix}.weight"), &[output, input])?
            .transpose(&[1, 0])?;
        weight_t.eval()?;
        Ok(Self {
            weight_t,
            bias: if bias {
                Some(tensor(checkpoint, &format!("{prefix}.bias"), &[output])?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = x.matmul(&self.weight_t)?;
        match &self.bias {
            Some(bias) => y.add(bias),
            None => Ok(y),
        }
    }
}

struct LayerNorm {
    weight: Array,
    bias: Array,
    eps: f32,
}

impl LayerNorm {
    fn load(checkpoint: &Checkpoint, prefix: &str, width: i32, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: tensor(checkpoint, &format!("{prefix}.weight"), &[width])?,
            bias: tensor(checkpoint, &format!("{prefix}.bias"), &[width])?,
            eps,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        x.layer_norm_without_weight(self.eps)?
            .mul(&self.weight)?
            .add(&self.bias)
    }
}

// ---------------------------------------------------------------------------------------------- SAM

/// Attention with decomposed relative positions for a (batch, H, W) grid of queries/keys.
/// `rh_t`/`rw_t`: (H, C, H) and (W, C, W) = R^T per query row/column. Rows are processed `rows` at a time.
fn rel_pos_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    rh_t: &Array,
    rw_t: &Array,
    grid: (usize, usize),
    rows: usize,
) -> Result<Array> {
    // q, k, v: (B, heads, H*W, C)
    let [batch, heads, tokens, dim]: [i32; 4] =
        q.shape().try_into().map_err(|_| anyhow::anyhow!("rank"))?;
    let (h, w) = (grid.0 as i32, grid.1 as i32);
    ensure!(tokens == h * w, "relative attention grid mismatch");
    let scale = (dim as f32).powf(-0.5);
    let q_grid = q.reshape(&[batch, heads, h, w, dim])?;
    let mut outputs = Vec::new();
    let mut top = 0i32;
    while top < h {
        let n = (rows as i32).min(h - top);
        let q_rows = q_grid.slice(2, top, top + n)?; // (B, heads, n, W, C)
        // bias_h[b, head, y, x, kh] = q[y, x] . Rh[y, kh]
        let bias_h = q_rows.matmul(&rh_t.slice(0, top, top + n)?.reshape(&[1, 1, n, dim, h])?)?;
        // bias_w[b, head, y, x, kw] = q[y, x] . Rw[x, kw]
        let bias_w = q_rows
            .transpose(&[0, 1, 3, 2, 4])?
            .matmul(&rw_t.reshape(&[1, 1, w, dim, w])?)?
            .transpose(&[0, 1, 3, 2, 4])?;
        let bias = bias_h
            .reshape(&[batch, heads, n * w, h, 1])?
            .add(&bias_w.reshape(&[batch, heads, n * w, 1, w])?)?
            .reshape(&[batch, heads, n * w, h * w])?;
        let part = Array::sdpa_mask(
            &q_rows.reshape(&[batch, heads, n * w, dim])?,
            k,
            v,
            scale,
            &bias,
        )?;
        part.eval()?;
        outputs.push(part);
        top += n;
    }
    let refs = outputs.iter().collect::<Vec<_>>();
    Array::concatenate(&refs, 2)
}

struct SamBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    rh_t: Array,
    rw_t: Array,
    norm2: LayerNorm,
    lin1: Linear,
    lin2: Linear,
    window: usize,
}

impl SamBlock {
    fn load(checkpoint: &Checkpoint, index: usize) -> Result<Self> {
        let prefix = format!("model.sam_model.blocks.{index}");
        let global = SAM_GLOBAL.contains(&index);
        let size = if global { GRID } else { SAM_WINDOW };
        let head_dim = (SAM_WIDTH / SAM_HEADS) as usize;
        // Stored tables: 2*14-1 rows for window blocks, 2*64-1 for global blocks (resized to 2*128-1)
        let stored = if global {
            2 * 64 - 1
        } else {
            2 * SAM_WINDOW - 1
        };
        let table = |axis: &str| -> Result<Array> {
            let name = format!("{prefix}.attn.rel_pos_{axis}");
            let rows = host_f32(checkpoint, &name, &[stored as i32, head_dim as i32])?;
            let resized = if stored == 2 * size - 1 {
                rows
            } else {
                resize_rows_linear(&rows, stored, head_dim, 2 * size - 1)
            };
            let table = Array::from_f32(&resized, &[(2 * size - 1) as i32, head_dim as i32])?;
            let r_t = relative_table(&table, size)?.transpose(&[0, 2, 1])?; // (size, C, size)
            r_t.eval()?;
            Ok(r_t)
        };
        Ok(Self {
            norm1: LayerNorm::load(checkpoint, &format!("{prefix}.norm1"), SAM_WIDTH, SAM_EPS)?,
            qkv: Linear::load(
                checkpoint,
                &format!("{prefix}.attn.qkv"),
                SAM_WIDTH,
                3 * SAM_WIDTH,
                true,
            )?,
            proj: Linear::load(
                checkpoint,
                &format!("{prefix}.attn.proj"),
                SAM_WIDTH,
                SAM_WIDTH,
                true,
            )?,
            rh_t: table("h")?,
            rw_t: table("w")?,
            norm2: LayerNorm::load(checkpoint, &format!("{prefix}.norm2"), SAM_WIDTH, SAM_EPS)?,
            lin1: Linear::load(
                checkpoint,
                &format!("{prefix}.mlp.lin1"),
                SAM_WIDTH,
                4 * SAM_WIDTH,
                true,
            )?,
            lin2: Linear::load(
                checkpoint,
                &format!("{prefix}.mlp.lin2"),
                4 * SAM_WIDTH,
                SAM_WIDTH,
                true,
            )?,
            window: if global { 0 } else { SAM_WINDOW },
        })
    }

    /// x: (B, H, W, C) -> same
    fn attention(&self, x: &Array) -> Result<Array> {
        let [batch, h, w, _]: [i32; 4] =
            x.shape().try_into().map_err(|_| anyhow::anyhow!("rank"))?;
        let head_dim = SAM_WIDTH / SAM_HEADS;
        let tokens = h * w;
        let qkv = self
            .qkv
            .forward(&x.reshape(&[batch, tokens, SAM_WIDTH])?)?
            .reshape(&[batch, tokens, 3, SAM_HEADS, head_dim])?
            .transpose(&[2, 0, 3, 1, 4])?; // (3, B, heads, tokens, C)
        let pick = |i: i32| -> Result<Array> {
            qkv.slice(0, i, i + 1)?
                .reshape(&[batch, SAM_HEADS, tokens, head_dim])
        };
        let (q, k, v) = (pick(0)?, pick(1)?, pick(2)?);
        let rows = if self.window == 0 {
            GLOBAL_ROWS
        } else {
            h as usize
        };
        let out = rel_pos_attention(
            &q,
            &k,
            &v,
            &self.rh_t,
            &self.rw_t,
            (h as usize, w as usize),
            rows,
        )?;
        let out = out
            .reshape(&[batch, SAM_HEADS, h, w, head_dim])?
            .transpose(&[0, 2, 3, 1, 4])?
            .reshape(&[batch, h, w, SAM_WIDTH])?;
        self.proj.forward(&out)
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        // x: (1, 128, 128, 768)
        let shortcut = x;
        let normed = self.norm1.forward(x)?;
        let attended = if self.window == 0 {
            self.attention(&normed)?
        } else {
            let side = GRID as i32;
            let window = self.window as i32;
            let padded_side = (side + window - 1) / window * window;
            let pad = padded_side - side;
            // F.pad with zeros after norm1, at the bottom/right
            let padded = if pad > 0 {
                let right = Array::zeros_dtype(&[1, side, pad, SAM_WIDTH], Dtype::Float32)?;
                let wide = Array::concatenate(&[&normed, &right], 2)?;
                let bottom = Array::zeros_dtype(&[1, pad, padded_side, SAM_WIDTH], Dtype::Float32)?;
                Array::concatenate(&[&wide, &bottom], 1)?
            } else {
                normed
            };
            let count = padded_side / window;
            let windows = padded
                .reshape(&[1, count, window, count, window, SAM_WIDTH])?
                .transpose(&[0, 1, 3, 2, 4, 5])?
                .reshape(&[count * count, window, window, SAM_WIDTH])?;
            let attended = self.attention(&windows)?;
            let merged = attended
                .reshape(&[1, count, count, window, window, SAM_WIDTH])?
                .transpose(&[0, 1, 3, 2, 4, 5])?
                .reshape(&[1, padded_side, padded_side, SAM_WIDTH])?;
            merged.slice(1, 0, side)?.slice(2, 0, side)?
        };
        let x = shortcut.add(&attended)?;
        let mlp = self
            .lin2
            .forward(&self.lin1.forward(&self.norm2.forward(&x)?)?.gelu()?)?;
        let out = x.add(&mlp)?;
        out.eval()?;
        Ok(out)
    }
}

struct Sam {
    patch_t: Array,
    patch_bias: Array,
    pos: Array,
    blocks: Vec<SamBlock>,
    neck0_t: Array,
    neck1: LayerNorm,
    neck2: Array,
    neck3: LayerNorm,
    net2: Array,
    net3: Array,
}

/// torch conv weight (out, in, kh, kw) -> MLX (out, kh, kw, in)
fn conv_weight(checkpoint: &Checkpoint, name: &str, shape: [i32; 4]) -> Result<Array> {
    let weight = tensor(checkpoint, name, &shape)?.transpose(&[0, 2, 3, 1])?;
    weight.eval()?;
    Ok(weight)
}

impl Sam {
    fn load(checkpoint: &Checkpoint) -> Result<Self> {
        let p = "model.sam_model";
        let width = SAM_WIDTH as usize;
        // Patch embedding as a matmul over (kh, kw, c)-ordered patches
        let patch_t = tensor(
            checkpoint,
            &format!("{p}.patch_embed.proj.weight"),
            &[SAM_WIDTH, 3, 16, 16],
        )?
        .transpose(&[0, 2, 3, 1])?
        .reshape(&[SAM_WIDTH, 3 * 16 * 16])?
        .transpose(&[1, 0])?;
        patch_t.eval()?;
        let pos = host_f32(
            checkpoint,
            &format!("{p}.pos_embed"),
            &[1, 64, 64, SAM_WIDTH],
        )?;
        let pos = Array::from_f32(
            &resize_grid_bicubic_aa(&pos, 64, width, GRID),
            &[1, GRID as i32, GRID as i32, SAM_WIDTH],
        )?;
        let mut blocks = Vec::with_capacity(SAM_LAYERS);
        for index in 0..SAM_LAYERS {
            blocks.push(
                SamBlock::load(checkpoint, index).with_context(|| format!("SAM block {index}"))?,
            );
        }
        let neck0_t = tensor(
            checkpoint,
            &format!("{p}.neck.0.weight"),
            &[256, SAM_WIDTH, 1, 1],
        )?
        .reshape(&[256, SAM_WIDTH])?
        .transpose(&[1, 0])?;
        neck0_t.eval()?;
        Ok(Self {
            patch_t,
            patch_bias: tensor(
                checkpoint,
                &format!("{p}.patch_embed.proj.bias"),
                &[SAM_WIDTH],
            )?,
            pos,
            blocks,
            neck0_t,
            neck1: LayerNorm::load(checkpoint, &format!("{p}.neck.1"), 256, SAM_EPS)?,
            neck2: conv_weight(checkpoint, &format!("{p}.neck.2.weight"), [256, 256, 3, 3])?,
            neck3: LayerNorm::load(checkpoint, &format!("{p}.neck.3"), 256, SAM_EPS)?,
            net2: conv_weight(checkpoint, &format!("{p}.net_2.weight"), [512, 256, 3, 3])?,
            net3: conv_weight(checkpoint, &format!("{p}.net_3.weight"), [1024, 512, 3, 3])?,
        })
    }

    /// pixel (1, 2048, 2048, 3) -> (1, 32, 32, 1024)
    fn forward(&self, pixel: &Array) -> Result<Array> {
        let g = GRID as i32;
        let patches = pixel
            .reshape(&[g, 16, g, 16, 3])?
            .transpose(&[0, 2, 1, 3, 4])?
            .reshape(&[g * g, 16 * 16 * 3])?;
        let mut x = patches
            .matmul(&self.patch_t)?
            .add(&self.patch_bias)?
            .reshape(&[1, g, g, SAM_WIDTH])?
            .add(&self.pos)?;
        x.eval()?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        let x = x.matmul(&self.neck0_t)?;
        let x = self.neck1.forward(&x)?;
        let x = self.neck3.forward(&x.conv2d_same(&self.neck2)?)?;
        let x = x.conv2d_stride2(&self.net2, 1)?;
        let x = x.conv2d_stride2(&self.net3, 1)?;
        x.eval()?;
        Ok(x)
    }
}

// ---------------------------------------------------------------------------------------------- CLIP-L

struct ClipLayer {
    norm1: LayerNorm,
    qkv: Linear,
    out: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl ClipLayer {
    fn load(checkpoint: &Checkpoint, index: usize) -> Result<Self> {
        let p = format!("model.vision_model.transformer.layers.{index}");
        Ok(Self {
            norm1: LayerNorm::load(
                checkpoint,
                &format!("{p}.layer_norm1"),
                CLIP_WIDTH,
                CLIP_EPS,
            )?,
            qkv: Linear::load(
                checkpoint,
                &format!("{p}.self_attn.qkv_proj"),
                CLIP_WIDTH,
                3 * CLIP_WIDTH,
                true,
            )?,
            out: Linear::load(
                checkpoint,
                &format!("{p}.self_attn.out_proj"),
                CLIP_WIDTH,
                CLIP_WIDTH,
                true,
            )?,
            norm2: LayerNorm::load(
                checkpoint,
                &format!("{p}.layer_norm2"),
                CLIP_WIDTH,
                CLIP_EPS,
            )?,
            fc1: Linear::load(
                checkpoint,
                &format!("{p}.mlp.fc1"),
                CLIP_WIDTH,
                4 * CLIP_WIDTH,
                true,
            )?,
            fc2: Linear::load(
                checkpoint,
                &format!("{p}.mlp.fc2"),
                4 * CLIP_WIDTH,
                CLIP_WIDTH,
                true,
            )?,
        })
    }

    /// x: (1, tokens, 1024)
    fn forward(&self, x: &Array) -> Result<Array> {
        let tokens = x.shape()[1];
        let head_dim = CLIP_WIDTH / CLIP_HEADS;
        let qkv = self
            .qkv
            .forward(&self.norm1.forward(x)?)?
            .reshape(&[1, tokens, 3, CLIP_HEADS, head_dim])?
            .transpose(&[2, 0, 3, 1, 4])?;
        let pick = |i: i32| -> Result<Array> {
            qkv.slice(0, i, i + 1)?
                .reshape(&[1, CLIP_HEADS, tokens, head_dim])
        };
        let attended = Array::sdpa(
            &pick(0)?,
            &pick(1)?,
            &pick(2)?,
            (head_dim as f32).powf(-0.5),
            false,
        )?
        .transpose(&[0, 2, 1, 3])?
        .reshape(&[1, tokens, CLIP_WIDTH])?;
        let h = x.add(&self.out.forward(&attended)?)?;
        let up = self.fc1.forward(&self.norm2.forward(&h)?)?;
        // quick_gelu
        let act = up.mul(&up.scalar_mul(1.702)?.sigmoid()?)?;
        let out = h.add(&self.fc2.forward(&act)?)?;
        out.eval()?;
        Ok(out)
    }
}

struct Clip {
    class_embedding: Array,
    pos: Array,
    pre_norm: LayerNorm,
    layers: Vec<ClipLayer>,
}

impl Clip {
    fn load(checkpoint: &Checkpoint) -> Result<Self> {
        let p = "model.vision_model";
        let width = CLIP_WIDTH as usize;
        let table = host_f32(
            checkpoint,
            &format!("{p}.embeddings.position_embedding.weight"),
            &[257, CLIP_WIDTH],
        )?;
        let mut pos = table[..width].to_vec();
        pos.extend(resize_grid_bicubic_aa(
            &table[width..],
            16,
            width,
            FEATURE_GRID,
        ));
        let tokens = (FEATURE_GRID * FEATURE_GRID + 1) as i32;
        let mut layers = Vec::with_capacity(CLIP_LAYERS);
        for index in 0..CLIP_LAYERS {
            layers.push(
                ClipLayer::load(checkpoint, index)
                    .with_context(|| format!("CLIP layer {index}"))?,
            );
        }
        Ok(Self {
            class_embedding: tensor(
                checkpoint,
                &format!("{p}.embeddings.class_embedding"),
                &[CLIP_WIDTH],
            )?
            .reshape(&[1, 1, CLIP_WIDTH])?,
            pos: Array::from_f32(&pos, &[1, tokens, CLIP_WIDTH])?,
            pre_norm: LayerNorm::load(
                checkpoint,
                &format!("{p}.pre_layrnorm"),
                CLIP_WIDTH,
                CLIP_EPS,
            )?,
            layers,
        })
    }

    /// SAM features (1, 32, 32, 1024) used as patch embeddings -> (1, 1025, 1024)
    fn forward(&self, sam: &Array) -> Result<Array> {
        let patches = sam.reshape(&[1, (FEATURE_GRID * FEATURE_GRID) as i32, CLIP_WIDTH])?;
        let x = Array::concatenate(&[&self.class_embedding, &patches], 1)?.add(&self.pos)?;
        let mut x = self.pre_norm.forward(&x)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }
}

// ---------------------------------------------------------------------------------------------- encoder

pub struct VisionEncoder {
    sam: Sam,
    clip: Clip,
    projector: Linear,
    newline: Array,
    separator: Array,
    hidden: i32,
}

/// Intermediate outputs, for parity checks against the reference pipeline.
pub struct VisionTrace {
    pub sam: Array,
    pub clip: Array,
    pub projected: Array,
    pub features: Array,
}

impl VisionEncoder {
    pub fn from_checkpoint(checkpoint: &Checkpoint, hidden: i32) -> Result<Self> {
        Ok(Self {
            sam: Sam::load(checkpoint).context("SAM ViT-B")?,
            clip: Clip::load(checkpoint).context("CLIP-L")?,
            projector: Linear::load(
                checkpoint,
                "model.projector.layers",
                2 * CLIP_WIDTH,
                hidden,
                true,
            )?,
            newline: tensor(checkpoint, "model.image_newline", &[hidden])?,
            separator: tensor(checkpoint, "model.view_seperator", &[hidden])?,
            hidden,
        })
    }

    /// pixel (1, 2048, 2048, 3) normalized to [-1, 1] -> (1057, hidden) FP32
    pub fn encode(&self, pixel: &Array) -> Result<Array> {
        Ok(self.trace(pixel)?.features)
    }

    /// CLIP-L alone on given SAM features (1, 32, 32, 1024), for parity checks.
    pub fn clip_from_sam(&self, sam: &Array) -> Result<Array> {
        self.clip.forward(&sam.astype(Dtype::Float32)?)
    }

    pub fn trace(&self, pixel: &Array) -> Result<VisionTrace> {
        let side = IMAGE_SIZE as i32;
        ensure!(
            pixel.shape() == [1, side, side, 3],
            "vision input must be (1, 2048, 2048, 3)"
        );
        let pixel = pixel.astype(Dtype::Float32)?;
        let sam = self.sam.forward(&pixel)?; // (1, 32, 32, 1024)
        let clip = self.clip.forward(&sam)?; // (1, 1025, 1024)
        let n = (FEATURE_GRID * FEATURE_GRID) as i32;
        let joined = Array::concatenate(
            &[
                &clip.slice(1, 1, n + 1)?,
                &sam.reshape(&[1, n, CLIP_WIDTH])?,
            ],
            2,
        )?;
        let projected = self.projector.forward(&joined)?; // (1, 1024, hidden)
        let g = FEATURE_GRID as i32;
        let newline =
            self.newline
                .reshape(&[1, 1, self.hidden])?
                .broadcast_to(&[g, 1, self.hidden])?;
        let rows = Array::concatenate(&[&projected.reshape(&[g, g, self.hidden])?, &newline], 1)?
            .reshape(&[g * (g + 1), self.hidden])?;
        let features =
            Array::concatenate(&[&rows, &self.separator.reshape(&[1, self.hidden])?], 0)?;
        features.eval()?;
        Ok(VisionTrace {
            sam,
            clip,
            projected,
            features,
        })
    }
}

// ---------------------------------------------------------------------------------------------- preprocessing

/// PIL `ImageOps.pad(image, (2048, 2048), method=BICUBIC, color=(127, 127, 127))` after EXIF transpose and
/// compositing transparency on white (the model card's preprocessing), normalized (x/255 - 0.5)/0.5 and rounded to
/// BF16 like the reference. Returns (1, 2048, 2048, 3) FP32.
#[cfg(feature = "chat")]
pub fn load_image(path: &Path) -> Result<Array> {
    let rgb = padded_rgb(path)?;
    let values = rgb
        .iter()
        .map(|&v| (v as f32 / 255.0 - 0.5) / 0.5)
        .collect::<Vec<_>>();
    let side = IMAGE_SIZE as i32;
    Array::from_f32(&values, &[1, side, side, 3])?
        .astype(Dtype::BFloat16)?
        .astype(Dtype::Float32)
}

/// The padded 2048 x 2048 RGB8 view (row-major, 3 bytes per pixel).
#[cfg(feature = "chat")]
pub fn padded_rgb(path: &Path) -> Result<Vec<u8>> {
    use image::{DynamicImage, ImageDecoder, ImageReader};
    let mut decoder = ImageReader::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?
        .with_guessed_format()?
        .into_decoder()
        .context("unsupported image")?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder).context("cannot decode image")?;
    image.apply_orientation(orientation);
    let (width, height) = (image.width() as usize, image.height() as usize);
    ensure!(width > 0 && height > 0, "empty image");
    let rgb = if image.color().has_alpha() {
        let rgba = image.to_rgba8();
        let mut out = Vec::with_capacity(width * height * 3);
        for pixel in rgba.pixels() {
            let [r, g, b, a] = pixel.0;
            for c in [r, g, b] {
                out.push(blend_on_white(c, a));
            }
        }
        out
    } else {
        image.to_rgb8().into_raw()
    };
    Ok(pad_bicubic(
        &rgb,
        width,
        height,
        IMAGE_SIZE,
        [127, 127, 127],
    ))
}

/// PIL `Image.paste(rgba, mask=alpha)` onto white: DIV255(white * (255 - a) + c * a).
pub(crate) fn blend_on_white(c: u8, a: u8) -> u8 {
    let value = 255u32 * (255 - a as u32) + c as u32 * a as u32;
    let tmp = value + 128;
    (((tmp >> 8) + tmp) >> 8) as u8
}

/// Python's round() (half to even) of a non-negative value.
fn round_half_even(x: f64) -> i64 {
    let floor = x.floor();
    let diff = x - floor;
    let mut r = floor as i64;
    if diff > 0.5 || (diff == 0.5 && r % 2 != 0) {
        r += 1;
    }
    r
}

/// PIL `ImageOps.pad` geometry: (resized width, resized height, left, top) for a square target.
pub(crate) fn pad_geometry(
    width: usize,
    height: usize,
    side: usize,
) -> (usize, usize, usize, usize) {
    let (mut w, mut h) = (side, side);
    let image_ratio = width as f64 / height as f64;
    if image_ratio != 1.0 {
        if image_ratio > 1.0 {
            h = round_half_even(height as f64 / width as f64 * side as f64) as usize;
        } else {
            w = round_half_even(width as f64 / height as f64 * side as f64) as usize;
        }
    }
    let (w, h) = (w.max(1), h.max(1));
    let left = round_half_even((side - w) as f64 * 0.5) as usize;
    let top = round_half_even((side - h) as f64 * 0.5) as usize;
    (w, h, left, top)
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// PIL `precompute_coeffs` + `normalize_coeffs_8bpc` for BICUBIC.
fn pil_coefficients(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    aa_cubic_coefficients(input, output)
        .into_iter()
        .map(|(first, weights)| {
            let fixed = weights
                .iter()
                .map(|&w| {
                    let scaled = w * (1u32 << PRECISION_BITS) as f64;
                    if w < 0.0 {
                        (-0.5 + scaled) as i32
                    } else {
                        (0.5 + scaled) as i32
                    }
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

fn clip8(value: i64) -> u8 {
    if value >= (1i64 << PRECISION_BITS << 8) {
        255
    } else if value <= 0 {
        0
    } else {
        (value >> PRECISION_BITS) as u8
    }
}

/// PIL 8-bit BICUBIC resize of RGB8 (horizontal pass first when the width changes, then vertical).
pub(crate) fn resize_rgb_bicubic(
    rgb: &[u8],
    width: usize,
    height: usize,
    out_w: usize,
    out_h: usize,
) -> Vec<u8> {
    let mut current = rgb.to_vec();
    let mut cur_w = width;
    if out_w != width {
        let coefficients = pil_coefficients(width, out_w);
        let mut next = vec![0u8; out_w * height * 3];
        for y in 0..height {
            for (x, (first, weights)) in coefficients.iter().enumerate() {
                for c in 0..3 {
                    let mut sum = 1i64 << (PRECISION_BITS - 1);
                    for (j, &w) in weights.iter().enumerate() {
                        sum += current[(y * cur_w + first + j) * 3 + c] as i64 * w as i64;
                    }
                    next[(y * out_w + x) * 3 + c] = clip8(sum);
                }
            }
        }
        current = next;
        cur_w = out_w;
    }
    if out_h != height {
        let coefficients = pil_coefficients(height, out_h);
        let mut next = vec![0u8; cur_w * out_h * 3];
        for (y, (first, weights)) in coefficients.iter().enumerate() {
            for x in 0..cur_w {
                for c in 0..3 {
                    let mut sum = 1i64 << (PRECISION_BITS - 1);
                    for (j, &w) in weights.iter().enumerate() {
                        sum += current[((first + j) * cur_w + x) * 3 + c] as i64 * w as i64;
                    }
                    next[(y * cur_w + x) * 3 + c] = clip8(sum);
                }
            }
        }
        current = next;
    }
    current
}

pub fn pad_bicubic(
    rgb: &[u8],
    width: usize,
    height: usize,
    side: usize,
    color: [u8; 3],
) -> Vec<u8> {
    let (w, h, left, top) = pad_geometry(width, height, side);
    let resized = if (w, h) == (width, height) {
        rgb.to_vec()
    } else {
        resize_rgb_bicubic(rgb, width, height, w, h)
    };
    let mut out = color.repeat(side * side);
    for y in 0..h {
        let dst = ((top + y) * side + left) * 3;
        out[dst..dst + w * 3].copy_from_slice(&resized[y * w * 3..(y + 1) * w * 3]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aa_cubic_rows_are_normalized_and_identity_at_equal_sizes() {
        for (input, output) in [(16, 32), (64, 128), (100, 37), (5, 5)] {
            for (first, weights) in aa_cubic_coefficients(input, output) {
                assert!(first + weights.len() <= input);
                assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            }
        }
        let grid = (0..5 * 5 * 2).map(|v| v as f32).collect::<Vec<_>>();
        assert_eq!(resize_grid_bicubic_aa(&grid, 5, 2, 5), grid);
    }

    #[test]
    fn linear_resize_matches_hand_values() {
        // torch.nn.functional.interpolate([[[0, 1, 2]]], size=5, mode="linear") = [0, 0.4, 1, 1.6, 2]
        let out = resize_rows_linear(&[0.0, 1.0, 2.0], 3, 1, 5);
        for (a, b) in out.iter().zip([0.0, 0.4, 1.0, 1.6, 2.0]) {
            assert!((a - b).abs() < 1e-6, "{out:?}");
        }
    }

    #[test]
    fn pad_geometry_matches_pil_rounding() {
        assert_eq!(pad_geometry(2048, 2048, 2048), (2048, 2048, 0, 0));
        // 1000 x 500 -> 2048 x 1024, top = 512
        assert_eq!(pad_geometry(1000, 500, 2048), (2048, 1024, 0, 512));
        // odd margin: round((2048 - 1365) * 0.5) = round(341.5) = 342 (half to even)
        let (w, h, left, top) = pad_geometry(3, 2, 2048);
        assert_eq!((w, h, left, top), (2048, 1365, 0, 342));
        assert_eq!(round_half_even(0.5), 0);
        assert_eq!(round_half_even(1.5), 2);
        assert_eq!(round_half_even(2.5), 2);
    }

    #[test]
    fn white_blend_matches_pil_div255() {
        assert_eq!(blend_on_white(0, 255), 0);
        assert_eq!(blend_on_white(0, 0), 255);
        assert_eq!(blend_on_white(200, 255), 200);
        // (255 * 128 + 0 * 127 + 128) ... DIV255(255*(255-127)) = 128
        assert_eq!(blend_on_white(0, 127), 128);
    }

    #[test]
    fn bicubic_resize_keeps_flat_images_flat() {
        let rgb = [10u8, 200, 77].repeat(7 * 5);
        let out = resize_rgb_bicubic(&rgb, 7, 5, 13, 3);
        assert!(out.chunks(3).all(|p| p == [10, 200, 77]));
    }
}
