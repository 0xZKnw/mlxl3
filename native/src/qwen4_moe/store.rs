//! SPEED-2026-12-06-QWEN4-PREFIX-STORE: a Qwen4 prefix as named tensors, complete: the GDN and
//! PLE states a [`Qwen4Prefix`] holds and the QSA keys, values and block keys it leaves in the
//! live caches. What is exported is read back into reset caches, bit for bit; the file itself
//! is [`crate::prefix_store`]'s business.

use super::mtp::Qwen4MtpPrefix;
use super::{Layer, Mixer, Qsa, Qwen4Moe, Qwen4MtpHead, Qwen4Prefix, qsa_mark_valid};
use crate::array::{Array, Dtype};
use crate::prefix_store::Tensor;
use anyhow::{Context, Result, bail, ensure};

/// Name prefix of the MTP head's tensors.
const HEAD: &str = "head";
/// The logits of the prefix's last row.
const LOGITS: &str = "logits";

fn tensor(name: String, array: &Array) -> Result<Tensor> {
    Ok(Tensor {
        name,
        dtype: array.dtype() as i32 as u8,
        shape: array.shape().to_vec(),
        data: array.to_bytes()?,
    })
}

/// The tensors of an entry, each taken at most once.
struct Reader<'a> {
    tensors: &'a [Tensor],
    taken: Vec<bool>,
}

impl<'a> Reader<'a> {
    fn new(tensors: &'a [Tensor]) -> Self {
        Self {
            tensors,
            taken: vec![false; tensors.len()],
        }
    }

    fn find(&mut self, name: &str) -> Option<&'a Tensor> {
        let index = self.tensors.iter().position(|tensor| tensor.name == name)?;
        self.taken[index] = true;
        Some(&self.tensors[index])
    }

    fn optional(&mut self, name: &str) -> Result<Option<Array>> {
        self.find(name)
            .map(|tensor| {
                let dtype = Dtype::from_code(i32::from(tensor.dtype))?;
                Array::from_bytes(&tensor.data, &tensor.shape, dtype)
                    .with_context(|| format!("invalid prefix tensor {name}"))
            })
            .transpose()
    }

    fn array(&mut self, name: &str) -> Result<Array> {
        self.optional(name)?
            .with_context(|| format!("missing prefix tensor {name}"))
    }

    /// Fails when a tensor under `scope` was not read: an entry holds nothing but the state.
    fn finish(&self, scope: impl Fn(&str) -> bool) -> Result<()> {
        for (tensor, taken) in self.tensors.iter().zip(&self.taken) {
            ensure!(
                *taken || !scope(&tensor.name),
                "unexpected prefix tensor {}",
                tensor.name
            );
        }
        Ok(())
    }
}

impl Qsa {
    /// The cache rows `[0, offset)`, the block keys of their whole blocks and `tail`, the raw
    /// indexer keys of the incomplete block. `None` when the cache no longer holds them.
    fn export(&self, name: &str, offset: i32, tail: Option<&Array>) -> Result<Option<Vec<Tensor>>> {
        let ratio = self.d.ratio;
        let blocks = offset / ratio;
        if !self.positions.is_empty()
            || !qsa_mark_valid(
                offset,
                blocks,
                tail.map_or(0, |tail| tail.shape()[0]),
                self.offset,
                self.blocks.as_ref().map_or(0, |blocks| blocks.shape()[0]),
                ratio,
            )
            || offset <= 0
            || self.keys.len < offset
            || self.values.len < offset
        {
            return Ok(None);
        }
        let rows = |cache: &super::Cache| -> Result<Array> {
            cache
                .buffer
                .as_ref()
                .context("empty Qwen4 cache")?
                .slice(2, 0, offset)
        };
        let mut out = vec![
            tensor(format!("{name}.k"), &rows(&self.keys)?)?,
            tensor(format!("{name}.v"), &rows(&self.values)?)?,
        ];
        if blocks > 0 {
            let all = self.blocks.as_ref().context("missing QSA blocks")?;
            out.push(tensor(format!("{name}.blocks"), &all.slice(0, 0, blocks)?)?);
        }
        if let Some(tail) = tail {
            out.push(tensor(format!("{name}.tail"), tail)?);
        }
        Ok(Some(out))
    }

    /// Fills the reset cache with the `offset` rows of an [`Self::export`].
    fn import(&mut self, name: &str, offset: i32, reader: &mut Reader) -> Result<()> {
        let d = self.d;
        let keys = reader.array(&format!("{name}.k"))?;
        let values = reader.array(&format!("{name}.v"))?;
        let blocks = reader.optional(&format!("{name}.blocks"))?;
        let tail = reader.optional(&format!("{name}.tail"))?;
        let rows = [1, d.kv_heads, offset, d.head_dim];
        ensure!(
            offset > 0
                && keys.shape() == rows
                && values.shape() == rows
                && keys.dtype() == Dtype::Float16
                && values.dtype() == Dtype::Float16,
            "prefix rows of {name} do not fit the attention"
        );
        let index = |array: &Option<Array>, count: i32| {
            array.as_ref().map_or(count == 0, |array| {
                count > 0
                    && array.shape() == [count, d.index_dim]
                    && array.dtype() == Dtype::Float16
            })
        };
        ensure!(
            index(&blocks, offset / d.ratio) && index(&tail, offset % d.ratio),
            "prefix block keys of {name} do not fit its rows"
        );
        ensure!(self.positions.is_empty(), "prefix restored over image rows");
        self.reset();
        self.keys.append(&keys)?;
        self.values.append(&values)?;
        self.blocks = blocks;
        self.index_tail = tail;
        self.offset = offset;
        self.eval_cache()
    }
}

impl Layer {
    fn export(
        &self,
        name: &str,
        state: &super::LayerState,
        offset: i32,
    ) -> Result<Option<Vec<Tensor>>> {
        let mut out = match (&self.mixer, &state.gdn) {
            (Mixer::Gdn(_), Some((conv, recurrent))) => vec![
                tensor(format!("{name}.conv"), conv)?,
                tensor(format!("{name}.rec"), recurrent)?,
            ],
            (Mixer::Qsa(qsa), None) => match qsa.export(name, offset, None)? {
                Some(rows) => rows,
                None => return Ok(None),
            },
            _ => bail!("Qwen4 prefix does not match the layer mixers"),
        };
        match (&self.ple, &state.ple) {
            (Some(_), Some((history, previous))) => {
                if let Some(history) = history {
                    out.push(tensor(format!("{name}.ple"), history)?);
                }
                out.push(tensor(
                    format!("{name}.ple_prev"),
                    &Array::from_u32(previous, &[2])?,
                )?);
            }
            (None, None) => {}
            _ => bail!("Qwen4 prefix does not match the PLE layers"),
        }
        Ok(Some(out))
    }

    fn import(&mut self, name: &str, offset: i32, reader: &mut Reader) -> Result<()> {
        match &mut self.mixer {
            Mixer::Gdn(gdn) => {
                let conv = reader.array(&format!("{name}.conv"))?;
                let recurrent = reader.array(&format!("{name}.rec"))?;
                gdn.set_state(Some(conv), Some(recurrent))?;
            }
            Mixer::Qsa(qsa) => qsa.import(name, offset, reader)?,
        }
        if let Some(ple) = &mut self.ple {
            let history = reader.optional(&format!("{name}.ple"))?;
            let previous = reader.array(&format!("{name}.ple_prev"))?;
            ensure!(
                previous.shape() == [2] && previous.dtype() == Dtype::UInt32,
                "invalid PLE token history of {name}"
            );
            let previous: [u32; 2] = previous
                .to_u32()?
                .try_into()
                .ok()
                .context("invalid PLE token history")?;
            ple.set_state(&(history, previous))?;
        }
        Ok(())
    }
}

impl Qwen4Moe {
    /// Everything needed to come back to `prefix` in caches that hold nothing, or `None` when
    /// the live caches no longer hold its rows (another epoch) or hold image rows.
    pub fn export_prefix(
        &self,
        prefix: &Qwen4Prefix,
        logits: &Array,
    ) -> Result<Option<Vec<Tensor>>> {
        if self.pending.is_some()
            || prefix.epoch != self.epoch
            || prefix.offset <= 0
            || prefix.offset > self.offset
            || prefix.offset % self.dims.ratio != 0
            || prefix.layers.len() != self.layers.len()
            || !self.images.is_empty()
            || !self.positions.is_empty()
        {
            return Ok(None);
        }
        let mut out = Vec::new();
        for (index, (layer, state)) in self.layers.iter().zip(&prefix.layers).enumerate() {
            match layer.export(&format!("L{index}"), state, prefix.offset)? {
                Some(tensors) => out.extend(tensors),
                None => return Ok(None),
            }
        }
        if let Some(hidden) = &prefix.hidden {
            out.push(tensor("hidden".into(), hidden)?);
        }
        out.push(tensor(LOGITS.into(), logits)?);
        Ok(Some(out))
    }

    /// Resets the caches and fills them with an [`Self::export_prefix`] of `offset` rows.
    /// Returns the restored position and the logits exported with it. On error the cache is
    /// reset.
    pub fn import_prefix(
        &mut self,
        offset: i32,
        tensors: &[Tensor],
    ) -> Result<(Qwen4Prefix, Array)> {
        self.reset();
        let result = (|| {
            ensure!(
                offset > 0 && offset % self.dims.ratio == 0 && offset < self.dims.context,
                "invalid stored prefix position"
            );
            let mut reader = Reader::new(tensors);
            for (index, layer) in self.layers.iter_mut().enumerate() {
                layer.import(&format!("L{index}"), offset, &mut reader)?;
            }
            let hidden = reader.optional("hidden")?;
            if let Some(hidden) = &hidden {
                ensure!(
                    hidden.shape() == [1, super::STREAMS * self.dims.hidden],
                    "invalid stored prefix streams"
                );
                hidden.eval()?;
            }
            let logits = reader.array(LOGITS)?;
            ensure!(
                logits.shape().last() == Some(&self.dims.vocab),
                "invalid stored prefix logits"
            );
            logits.eval()?;
            reader.finish(|name| !name.starts_with(HEAD))?;
            self.last_hidden = hidden;
            self.offset = offset;
            Ok((self.prefix_snapshot()?, logits))
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("stored Qwen4 prefix refused; the cache was reset")
    }
}

impl Qwen4MtpHead {
    /// The head's rows at `position`, taken with a trunk prefix of `target_offset` rows, or
    /// `None` when its cache no longer holds them.
    pub fn export_prefix(
        &self,
        position: &Qwen4MtpPrefix,
        target_offset: i32,
    ) -> Result<Option<Vec<Tensor>>> {
        if !self.can_resume(position, target_offset) {
            return Ok(None);
        }
        self.qsa()?
            .export(HEAD, position.mark.offset, position.mark.tail.as_ref())
    }

    /// Resets the head's cache and fills it with an [`Self::export_prefix`] taken with a trunk
    /// prefix of `target_offset` rows. On error the cache is reset.
    pub fn import_prefix(
        &mut self,
        target_offset: i32,
        tensors: &[Tensor],
    ) -> Result<Qwen4MtpPrefix> {
        self.reset();
        let result = (|| {
            let mut reader = Reader::new(tensors);
            self.qsa_mut()?
                .import(HEAD, target_offset - 1, &mut reader)?;
            reader.finish(|name| name.starts_with(HEAD))?;
            self.prefix()
        })();
        if result.is_err() {
            self.reset();
        }
        result.context("stored Qwen4 MTP prefix refused; the cache was reset")
    }
}
