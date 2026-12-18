//! Append-only DSA storage for one layer. Each row packs K[256], V[256] and
//! the index key[128]. Full pages stay immutable for the life of the request.
use super::{DSA_WIDTH, MAX_CONTEXT, PAGE, append_end};
use crate::array::{self, Array, Dtype};
use anyhow::{Context, Result, ensure};

const WIDTH: i32 = DSA_WIDTH as i32;

// KV payload and four scale bit patterns in 132 words per row. The index
// keys and scales occupy separate planes so indexing need not touch KV.
struct Page {
    kv: Array,
    keys: Array,
    scales: Array,
}

impl Page {
    fn encode(input: &Array, rows: i32) -> Result<Self> {
        let [kv, keys, scales] = array::metal_kernel(
            "nemochonk_fp8_write",
            &["x"],
            &["kv", "keys", "scales"],
            "",
            include_str!("../../shaders/nemochonk_fp8_write.metal"),
            &[input],
            &[vec![rows, 132], vec![rows, 32], vec![rows, 1]],
            &[Dtype::UInt32, Dtype::UInt32, Dtype::Float32],
            [rows * WIDTH / 4, 1, 1],
            [32, 1, 1],
        )?
        .try_into()
        .map_err(|_| anyhow::anyhow!("missing DSA planes"))?;
        Ok(Self { kv, keys, scales })
    }

    fn decode(&self) -> Result<Array> {
        let rows = self.kv.shape()[0];
        array::metal_kernel(
            "nemochonk_fp8_read",
            &["kv", "keys", "scales"],
            &["result"],
            "",
            include_str!("../../shaders/nemochonk_fp8_read.metal"),
            &[&self.kv, &self.keys, &self.scales],
            &[vec![rows, WIDTH]],
            &[Dtype::Float32],
            [rows * WIDTH / 4, 1, 1],
            [32, 1, 1],
        )?
        .pop()
        .context("missing decoded DSA page")
    }

    fn map(&self, f: impl Fn(&Array) -> Result<Array>) -> Result<Self> {
        Ok(Self {
            kv: f(&self.kv)?,
            keys: f(&self.keys)?,
            scales: f(&self.scales)?,
        })
    }

    fn update(&self, src: &Self, offset: u32, count: u32) -> Result<Self> {
        let write = |dst: &Array, input: &Array| {
            dst.slice_update(&input.slice(0, 0, count as i32)?, &[offset as i32, 0])
        };
        Ok(Self {
            kv: write(&self.kv, &src.kv)?,
            keys: write(&self.keys, &src.keys)?,
            scales: write(&self.scales, &src.scales)?,
        })
    }

    #[cfg(test)]
    fn eval(&self) -> Result<()> {
        Array::eval_many(&[&self.kv, &self.keys, &self.scales])
    }
}

pub struct DsaCache {
    context: u32,
    used: u32,
    stride: u32,
    pages: Vec<Page>,
}

impl DsaCache {
    pub fn new(context: u32) -> Result<Self> {
        ensure!((1..=MAX_CONTEXT).contains(&context), "invalid DSA context");
        Ok(Self {
            context,
            used: 0,
            stride: PAGE,
            pages: Vec::with_capacity(context.div_ceil(PAGE) as usize),
        })
    }

    /// Append up to one page of finite FP16 rows (K, V, post-norm index key).
    /// A batch can straddle two pages. No CPU readback or normalization here.
    /// The caller evaluates each step before the next and releases old views.
    pub fn append(&mut self, packed: &Array) -> Result<()> {
        let [rows, WIDTH] = *packed.shape() else {
            anyhow::bail!("expected packed DSA rows [n,640]")
        };
        ensure!(packed.dtype() == Dtype::Float16, "DSA cache requires FP16");
        let rows = u32::try_from(rows)?;
        let end = append_end(self.context, self.used, rows)
            .context("invalid DSA append or context exhausted")?;
        let encoded = Page::encode(packed, rows as i32)?;
        let offset = self.used % self.stride;
        let fill = if offset == 0 {
            0
        } else {
            rows.min(self.stride - offset)
        };
        // Prepare both changes before publishing either. MLX can take ownership
        // of the old tail after replacement; a live reader only pins this page.
        let next = if rows > fill {
            let capacity = self.stride.min(self.context - self.used - fill);
            Some(encoded.map(|plane| {
                if fill == 0 && rows == capacity {
                    return plane.try_clone();
                }
                // A split must not retain the preceding page's storage.
                let fresh = plane.slice(0, fill as i32, rows as i32)?;
                Array::zeros_dtype(&[capacity as i32, plane.shape()[1]], plane.dtype())?
                    .slice_update(&fresh, &[0, 0])
            })?)
        } else {
            None
        };
        if fill > 0 {
            let tail = self.pages.last_mut().context("missing DSA tail")?;
            *tail = tail.update(&encoded, offset, fill)?;
        }
        if let Some(page) = next {
            self.pages.push(page);
        }
        self.used = end;
        Ok(())
    }

    pub fn positions(&self) -> u32 {
        self.used
    }

    fn prefix(&self, index: usize) -> Result<Page> {
        let page = self.pages.get(index).context("missing DSA page")?;
        let valid = (self.used - index as u32 * self.stride).min(self.stride);
        page.map(|a| a.slice(0, 0, valid as i32))
    }

    /// Initialized KV words, index words and index scales, without decoding.
    /// Release views before appending again to allow MLX buffer donation.
    pub fn compressed_page(&self, index: usize) -> Result<(Array, Array, Array)> {
        let page = self.prefix(index)?;
        Ok((page.kv, page.keys, page.scales))
    }

    /// Decode one valid prefix to FP32, never concatenate history.
    pub fn page(&self, index: usize) -> Result<Array> {
        self.prefix(index)?.decode()
    }

    /// Decode only selected page-local rows, retaining order and duplicates.
    pub fn gather_page(&self, index: usize, rows: &[u32]) -> Result<Array> {
        let page = self.prefix(index)?;
        ensure!(!rows.is_empty() && rows.len() <= 2048, "invalid DSA top-k");
        ensure!(
            rows.iter().all(|&r| r < page.kv.shape()[0] as u32),
            "invalid DSA row"
        );
        let ids = Array::from_u32(rows, &[rows.len() as i32])?;
        page.map(|plane| plane.take(&ids, 0))?.decode()
    }
}

#[cfg(feature = "chat")]
mod sparse;

#[cfg(test)]
mod tests;
