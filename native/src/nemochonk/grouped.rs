//! MCG decode. Keep independent immutable weight arrays so a queued MLX
//! operation can outlive eviction without a slot overwrite or a GPU fence.
use super::pipeline::{self, Reuse};
use super::{EXPERTS, INNER, LATENT, TOP, decode_budget, experts::relu2, retain_experts};
use crate::{
    array::{self, Array, Dtype},
    checkpoint::Checkpoint,
    codec::Codebook,
    contracts, linear,
};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, fs::File, sync::Arc, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Reference,
    Deferred,
    Grouped(usize),
}

impl Mode {
    pub(super) fn configured() -> Result<Self> {
        let value = match std::env::var("MLXL3_NEMO_DECODE") {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => {
                #[cfg(target_os = "macos")]
                let memory = crate::flash_support::physical_memory_bytes().ok();
                #[cfg(not(target_os = "macos"))]
                let memory = None;
                let slots =
                    super::default_expert_slots(array::is_m5_gpu().unwrap_or(false), memory);
                return Ok(slots.map_or(Self::Reference, Self::Grouped));
            }
            Err(e) => return Err(e.into()),
        };
        match value.as_str() {
            "reference" => Ok(Self::Reference),
            "deferred" => Ok(Self::Deferred),
            "budget" => Ok(Self::Grouped(decode_budget::SLOTS)),
            "10" | "32" | "64" => Ok(Self::Grouped(value.parse()?)),
            _ => {
                anyhow::bail!("MLXL3_NEMO_DECODE expects reference, deferred, 10, 32, 64 or budget")
            }
        }
    }
}

pub(super) fn supported(c: &Checkpoint, prefix: &str) -> bool {
    let get = |suffix: &str| c.tensors.get(&format!("{prefix}.{suffix}"));
    let (input, output) = if prefix.ends_with(".w1") {
        (LATENT, INNER)
    } else if prefix.ends_with(".w2") {
        (INNER, LATENT)
    } else {
        return false;
    };
    get("trellis").is_some_and(|t| {
        matches!(t.dtype.as_str(), "I16" | "U16")
            && matches!(t.shape.as_slice(), [i,o,k] if *i==input/16 && *o==output/16
                && (*k==32 || (*k==16 && input==INNER)))
    }) && get("suh").is_some_and(|t| t.dtype == "F16" && t.shape == [input])
        && get("svh").is_some_and(|t| t.dtype == "F16" && t.shape == [output])
        && get("bias").is_none()
}

struct Matrix {
    words: Array,
    suh: Array,
    svh: Array,
    k: i32,
}

impl Matrix {
    fn read(arrays: &mut impl Iterator<Item = Array>, input: i32, output: i32) -> Result<Self> {
        let t = arrays.next().context("missing expert weights")?;
        let suh = arrays.next().context("missing expert input scales")?;
        let svh = arrays.next().context("missing expert output scales")?;
        ensure!(
            matches!(t.dtype(), Dtype::Int16 | Dtype::UInt16)
                && matches!(t.shape(), [i,o,16|32] if *i==input/16 && *o==output/16)
                && suh.shape() == [input]
                && svh.shape() == [output]
                && suh.dtype() == Dtype::Float16
                && svh.dtype() == Dtype::Float16,
            "invalid MCG expert shape or scale type"
        );
        Ok(Self {
            k: t.shape()[2] / 16,
            words: t.reshape(&[-1])?.view(Dtype::UInt32)?,
            suh,
            svh,
        })
    }
}

type Pair = [Matrix; 2];

struct Span {
    file: Arc<File>,
    offset: u64,
    bytes: usize,
}

// Check every tensor, including the last one. Checkpoint order and even
// shard boundaries are exporter choices, never part of the EXL3 contract.
fn span(c: &Checkpoint, prefix: &str, parts: &[(&str, usize)]) -> Option<Span> {
    let mut group: Option<Span> = None;
    for &(suffix, bytes) in parts {
        let t = c.tensors.get(&format!("{prefix}.{suffix}"))?;
        let file = t.handle.as_ref()?;
        let offset = t.payload_offset.checked_add(t.data_offsets[0])?;
        if t.data_offsets[1].checked_sub(t.data_offsets[0])? != bytes as u64 {
            return None;
        }
        match group.as_mut() {
            None => {
                group = Some(Span {
                    file: Arc::clone(file),
                    offset,
                    bytes,
                })
            }
            Some(g)
                if Arc::ptr_eq(&g.file, file)
                    && decode_budget::adjacent(g.offset, g.bytes as u64, offset) =>
            {
                g.bytes = g.bytes.checked_add(bytes)?;
            }
            _ => return None,
        }
    }
    group
}

struct Layout {
    words: Span,
    scales: Span,
    k: i32,
}

impl Layout {
    fn new(c: &Checkpoint, prefix: &str) -> Option<Self> {
        for w in ["w1", "w2"] {
            let key = format!("{prefix}.{w}");
            if !supported(c, &key) || !c.tensors.contains_key(&format!("{key}.mcg")) {
                return None;
            }
        }
        let k = c.tensors.get(&format!("{prefix}.w2.trellis"))?.shape[2] / 16;
        Some(Self {
            words: span(
                c,
                prefix,
                &[("w1.trellis", 786432), ("w2.trellis", 393216 * k)],
            )?,
            scales: span(
                c,
                prefix,
                &[
                    ("w1.suh", 1536),
                    ("w1.svh", 8192),
                    ("w2.suh", 8192),
                    ("w2.svh", 1536),
                ],
            )?,
            k: k as i32,
        })
    }
}

#[derive(Default)]
pub(super) struct Reader {
    layers: HashMap<String, Vec<Layout>>,
    split: bool,
}

impl Reader {
    pub(super) fn new(c: &Checkpoint, mode: Mode) -> Result<Self> {
        let mut reader = Self::default();
        match std::env::var("MLXL3_NEMO_READER") {
            Ok(s) if s == "separate" => return Ok(reader),
            Ok(s) if s == "split" => reader.split = true,
            Ok(s) if s == "packed" => (),
            Err(std::env::VarError::NotPresent) => (),
            _ => anyhow::bail!("MLXL3_NEMO_READER expects packed, split or separate"),
        }
        if matches!(mode, Mode::Grouped(_)) {
            for i in super::moe_layers() {
                let p = format!("layers.{i}");
                let layer: Option<Vec<_>> = (0..EXPERTS)
                    .map(|id| Layout::new(c, &format!("{p}.experts.{id}")))
                    .collect();
                if let Some(layouts) = layer {
                    reader.layers.insert(p, layouts);
                }
            }
        }
        Ok(reader)
    }

    pub(super) fn packed_layers(&self) -> usize {
        self.layers.len()
    }
}

fn packed(layer: &[Layout], ids: &[u32], split: bool) -> Result<(Vec<Pair>, usize)> {
    if ids.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let read = PackedRead::start(layer, ids, split, None)?;
    let records = read.records;
    Ok((read.finish(layer, ids)?, records))
}

// Keep the join guard before the private destinations, including on early
// return, cancellation and unwinding. No view exists while writers run.
struct PackedRead {
    batch: Option<array::ReadBatch>,
    buffers: Vec<Array>,
    records: usize,
}

impl PackedRead {
    fn start(
        layer: &[Layout],
        ids: &[u32],
        split: bool,
        async_workers: Option<usize>,
    ) -> Result<Self> {
        ensure!((1..=TOP).contains(&ids.len()), "invalid read cohort");
        let mut buffers = Vec::with_capacity(ids.len() * 2);
        let count = ids.len() * if split && ids.len() <= 2 { 3 } else { 2 };
        let mut sources = Vec::with_capacity(count);
        let mut ranges = Vec::with_capacity(count);
        for &id in ids {
            let layout = layer.get(id as usize).context("invalid packed expert")?;
            for (s, dtype) in [
                (&layout.words, Dtype::UInt32),
                (&layout.scales, Dtype::Float16),
            ] {
                if split && let Some(mid) = decode_budget::split_at(ids.len(), s.bytes) {
                    let second = s
                        .offset
                        .checked_add(mid as u64)
                        .context("expert offset overflow")?;
                    sources.extend([(s.file.as_ref(), s.offset), (s.file.as_ref(), second)]);
                    ranges.extend([
                        [(buffers.len(), 0, mid)],
                        [(buffers.len(), mid, s.bytes - mid)],
                    ]);
                } else {
                    sources.push((s.file.as_ref(), s.offset));
                    ranges.push([(buffers.len(), 0, s.bytes)]);
                }
                let n = i32::try_from(s.bytes / dtype.item_size())?;
                // SAFETY: fresh, private arrays. Only finish exposes views after
                // successful complete reads. On error drop all.
                buffers.push(unsafe { Array::uninitialized(&[n], dtype)? });
            }
        }
        let views: Vec<_> = ranges.iter().map(|r| r.as_slice()).collect();
        let batch = if let Some(workers) = async_workers {
            // SAFETY: no aliases or prior users. Each range covers a disjoint
            // part of a new buffer. ReadBatch owns the files and joins on drop.
            Some(unsafe { Array::begin_read_records(&sources, &mut buffers, &views, workers)? })
        } else {
            Array::read_records(&sources, &mut buffers, &views, 4)?;
            None
        };
        Ok(Self {
            batch,
            buffers,
            records: sources.len(),
        })
    }

    fn finish(mut self, layer: &[Layout], ids: &[u32]) -> Result<Vec<Pair>> {
        if let Some(mut batch) = self.batch.take() {
            batch.finish()?;
        }
        let buffers = self.buffers;
        let (pairs, tail) = buffers.as_chunks::<2>();
        ensure!(
            tail.is_empty() && pairs.len() == ids.len(),
            "incomplete packed reads"
        );
        let loaded = ids
            .iter()
            .zip(pairs)
            .map(|(&id, [words, scales])| {
                Ok([
                    Matrix {
                        words: words.slice(0, 0, 196608)?,
                        suh: scales.slice(0, 0, 768)?,
                        svh: scales.slice(0, 768, 4864)?,
                        k: 2,
                    },
                    Matrix {
                        words: words.slice(0, 196608, words.shape()[0])?,
                        suh: scales.slice(0, 4864, 8960)?,
                        svh: scales.slice(0, 8960, 9728)?,
                        k: layer[id as usize].k,
                    },
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(loaded)
    }
}

pub(super) struct Prediction {
    ids: Vec<u32>,
    read: PackedRead,
}

impl Prediction {
    // Demand owns admission. Unused guesses never enter the cache. Failed
    // speculative I/O is retried by the checked demand path, for actual IDs only.
    fn fetch(
        self,
        layer: &[Layout],
        missing: &[u32],
        split: bool,
    ) -> Result<(Vec<Pair>, usize, usize)> {
        let cold: Vec<_> = missing
            .iter()
            .copied()
            .filter(|id| !self.ids.contains(id))
            .collect();
        let (loaded, mut records) = packed(layer, &cold, split)?;
        let mut ready: Vec<_> = cold.into_iter().zip(loaded).collect();
        let mut used = 0;
        if missing.iter().any(|id| self.ids.contains(id)) {
            match self.read.finish(layer, &self.ids) {
                Ok(pairs) => {
                    used = missing.len() - ready.len();
                    ready.extend(self.ids.into_iter().zip(pairs));
                }
                Err(_) => {
                    let retry: Vec<_> = missing
                        .iter()
                        .copied()
                        .filter(|id| self.ids.contains(id))
                        .collect();
                    let (pairs, n) = packed(layer, &retry, split)?;
                    records += n;
                    ready.extend(retry.into_iter().zip(pairs));
                }
            }
        }
        let result = missing
            .iter()
            .map(|id| {
                let i = ready
                    .iter()
                    .position(|(key, _)| key == id)
                    .context("missing demand read")?;
                Ok(ready.swap_remove(i).1)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((result, records, used))
    }
}

fn load(c: &Checkpoint, p: &str, ids: &[u32]) -> Result<Vec<Pair>> {
    let mut names = Vec::with_capacity(ids.len() * 6);
    for id in ids {
        for w in 1..=2 {
            let prefix = format!("{p}.experts.{id}.w{w}");
            ensure!(
                c.tensors.contains_key(&format!("{prefix}.mcg")) && supported(c, &prefix),
                "unsupported expert {prefix}"
            );
            for suffix in ["trellis", "suh", "svh"] {
                names.push(format!("{prefix}.{suffix}"));
            }
        }
    }
    let mut arrays = linear::checkpoint_arrays(c, &names, 4)?.into_iter();
    ids.iter()
        .map(|_| {
            Ok([
                Matrix::read(&mut arrays, LATENT as i32, INNER as i32)?,
                Matrix::read(&mut arrays, INNER as i32, LATENT as i32)?,
            ])
        })
        .collect()
}

// Load before mutating the cache. A failed batched pread cannot publish a
// partial pair, or evict a hit needed later in the same top-10.
fn reserve<T>(
    entries: &mut Vec<(u32, T)>,
    ids: &[u32; TOP],
    capacity: usize,
    fetch: impl FnOnce(&[u32]) -> Result<Vec<T>>,
) -> Result<()> {
    let mut missing = Vec::with_capacity(TOP);
    for (i, &id) in ids.iter().enumerate() {
        ensure!(
            id < EXPERTS as u32 && !ids[..i].contains(&id),
            "invalid expert cohort"
        );
        if !entries.iter().any(|e| e.0 == id) {
            missing.push(id);
        }
    }
    let keep = retain_experts(capacity, entries.len(), TOP - missing.len())
        .context("invalid expert cache capacity")?;
    let loaded = fetch(&missing)?;
    ensure!(loaded.len() == missing.len(), "incomplete expert cohort");
    let mut loaded = loaded.into_iter();
    let mut active = Vec::with_capacity(TOP);
    for &id in ids {
        let pair = match entries.iter().position(|e| e.0 == id) {
            Some(i) => entries.remove(i),
            None => (id, loaded.next().context("missing expert pair")?),
        };
        active.push(pair);
    }
    entries.truncate(keep);
    entries.splice(..0, active);
    Ok(())
}

#[derive(Default)]
pub(super) struct Cache {
    entries: Vec<(u32, Pair)>,
    reuse: Option<Box<Reuse>>,
    prediction: Option<Prediction>,
    pub(super) prefetched: usize,
    pub(super) useful: usize,
    pub(super) joint_batches: usize,
    pub(super) overlaps: usize,
    pub(super) early_submissions: usize,
    pub(super) hits: usize,
    pub(super) charged: u64,
    pub(super) profile: Profile,
}

// A speculative row borrows hits and owns only its misses until verification.
// The confirmed cache is unchanged between stage and commit.
pub(super) struct Pending {
    ids: [u32; TOP],
    missing: Vec<u32>,
    loaded: Vec<Pair>,
}

#[derive(Default, Clone, Copy, serde::Serialize)]
pub(super) struct Profile {
    pub(super) router_ns: u64,
    pub(super) read_ns: u64,
    pub(super) cache_ns: u64,
    pub(super) records: usize,
    pub(super) misses: usize,
}

impl Cache {
    pub(super) fn read_second(
        &mut self,
        reader: &Reader,
        p: &str,
        first: &[u32; TOP],
        second: &[u32; TOP],
    ) -> Option<Prediction> {
        let layer = reader.layers.get(p)?;
        let ids: Vec<_> = second
            .iter()
            .copied()
            .filter(|&id| {
                pipeline::second_read(first, id, self.entries.iter().any(|entry| entry.0 == id))
            })
            .collect();
        if ids.is_empty() {
            return None;
        }
        let read = PackedRead::start(layer, &ids, reader.split, Some(2)).ok()?;
        self.prefetched += ids.len();
        Some(Prediction { ids, read })
    }

    fn stage(
        &mut self,
        w: &super::generate::Weights,
        p: &str,
        ids: [u32; TOP],
        prediction: Option<Prediction>,
    ) -> Result<Pending> {
        let layer = w
            .reader
            .layers
            .get(p)
            .context("missing packed window layer")?;
        let hit = |id: &u32| self.entries.iter().find(|e| e.0 == *id).map(|e| &e.1);
        let missing: Vec<_> = ids.iter().copied().filter(|id| hit(id).is_none()).collect();
        let loaded = if let Some(prediction) = prediction {
            let (pairs, _, used) = prediction.fetch(layer, &missing, w.reader.split)?;
            self.useful += used;
            pairs
        } else {
            packed(layer, &missing, w.reader.split)?.0
        };
        ensure!(
            loaded.len() == missing.len(),
            "incomplete speculative expert batch"
        );
        Ok(Pending {
            ids,
            missing,
            loaded,
        })
    }

    pub(super) fn window(
        &mut self,
        w: &super::generate::Weights,
        p: &str,
        latent: &Array,
        a: [u32; TOP],
        b: [u32; TOP],
    ) -> Result<([Array; 2], Pending)> {
        let prediction = if w.parallel_reads {
            self.read_second(&w.reader, p, &a, &b)
        } else {
            None
        };
        let first = if w.joint_experts {
            self.prepare(w, p, &a, 32, None, None)?;
            None
        } else {
            let first = self.forward(w, p, &latent.slice(0, 0, 1)?, &a, 32)?;
            Array::async_eval_all(&[&first])?;
            Some(first)
        };
        // Resolve hits *after* admitting a: this also accounts for evictions.
        let pending = self.stage(w, p, b, prediction)?;
        let mut cold = pending.loaded.iter();
        let rows = b
            .iter()
            .map(|id| {
                self.entries
                    .iter()
                    .find(|e| e.0 == *id)
                    .map(|e| &e.1)
                    .or_else(|| cold.next())
            })
            .collect::<Option<Vec<_>>>()
            .context("missing speculative expert")?;
        let outputs = if let Some(first) = first {
            [
                first,
                project_subset(&latent.slice(0, 1, 2)?, &rows, w.expert_rotations)?,
            ]
        } else {
            let pairs = std::array::from_fn::<_, { 2 * TOP }, _>(|i| {
                if i < TOP {
                    &self.entries[i].1
                } else {
                    rows[i - TOP]
                }
            });
            let out = project_joint(latent, &pairs)?;
            self.joint_batches += 1;
            [
                out.slice(0, 0, TOP as i32)?,
                out.slice(0, TOP as i32, (2 * TOP) as i32)?,
            ]
        };
        Ok((outputs, pending))
    }

    pub(super) fn commit(&mut self, pending: Pending, limit: u64) -> Result<()> {
        reserve(
            &mut self.entries,
            &pending.ids,
            pipeline::MAX_SLOTS,
            |ids| {
                ensure!(ids == pending.missing, "stale speculative cache");
                Ok(pending.loaded)
            },
        )?;
        self.hits += TOP - pending.missing.len();
        self.early_submissions += 1;
        self.retain(true, limit)
    }

    pub(super) fn predict(&mut self, reader: &Reader, p: &str, ids: &[u32; TOP]) -> Result<()> {
        let Some(layer) = reader.layers.get(p) else {
            return Ok(());
        };
        ensure!(self.prediction.is_none(), "duplicate layer prediction");
        let ids: Vec<_> = ids
            .iter()
            .copied()
            .filter(|id| !self.entries.iter().any(|e| e.0 == *id))
            .take(pipeline::AHEAD)
            .collect();
        if !ids.is_empty()
            && let Ok(read) = PackedRead::start(layer, &ids, false, Some(2))
        {
            self.prefetched += ids.len();
            self.profile.records += read.records;
            self.prediction = Some(Prediction { ids, read });
        }
        Ok(())
    }

    pub(super) fn slots(&self, fixed: usize) -> usize {
        self.reuse.as_ref().map_or(fixed, |r| r.slots)
    }
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    fn charge(pair: &Pair) -> u64 {
        if pair[1].k == 1 {
            decode_budget::SMALL
        } else {
            decode_budget::LARGE
        }
    }

    fn prepare(
        &mut self,
        w: &super::generate::Weights,
        p: &str,
        ids: &[u32; TOP],
        capacity: usize,
        start: Option<Instant>,
        demand: Option<(Vec<u32>, PackedRead)>,
    ) -> Result<()> {
        let limit = w.layer_limit;
        ensure!(
            limit >= TOP as u64 * decode_budget::LARGE,
            "expert cache cannot hold top-10"
        );
        let plan = w.pipeline;
        let capacity = if plan.adaptive() {
            pipeline::MAX_SLOTS
        } else {
            capacity
        };
        let prediction = self.prediction.take();
        let mut read_ns = 0;
        reserve(&mut self.entries, ids, capacity, |missing| {
            let read = w.profile.then(Instant::now);
            let layer = w.reader.layers.get(p);
            let (loaded, records) = match layer {
                Some(layouts) => {
                    if let Some((ids, read)) = demand {
                        ensure!(ids == missing, "stale concurrent demand");
                        let records = read.records;
                        (read.finish(layouts, missing)?, records)
                    } else if let Some(prediction) = prediction {
                        let (pairs, n, used) =
                            prediction.fetch(layouts, missing, w.reader.split)?;
                        self.useful += used;
                        (pairs, n)
                    } else {
                        packed(layouts, missing, w.reader.split)?
                    }
                }
                None => (load(&w.checkpoint, p, missing)?, 6 * missing.len()),
            };
            if let Some(t) = read {
                read_ns = t.elapsed().as_nanos() as u64;
                self.profile.read_ns += read_ns;
                self.profile.records += records;
                self.profile.misses += missing.len();
            }
            self.hits += TOP - missing.len();
            Ok(loaded)
        })?;
        self.retain(plan.adaptive(), limit)?;
        if let Some(t) = start {
            self.profile.cache_ns += (t.elapsed().as_nanos() as u64).saturating_sub(read_ns);
        }
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        w: &super::generate::Weights,
        p: &str,
        latent: &Array,
        ids: &[u32; TOP],
        capacity: usize,
    ) -> Result<Array> {
        let start = w.profile.then(Instant::now);
        // Start only confirmed misses. Keep the private buffers guarded until
        // reserve joins the read, even when launching the resident GPU work fails.
        let mut demand = None;
        if w.pipeline == pipeline::Pipeline::Concurrent
            && let Some(layer) = w.reader.layers.get(p)
        {
            let cold: Vec<_> = ids
                .iter()
                .copied()
                .filter(|id| !self.entries.iter().any(|e| e.0 == *id))
                .collect();
            if pipeline::can_overlap(TOP - cold.len(), cold.len()) {
                let read = PackedRead::start(layer, &cold, w.reader.split, Some(4))?;
                demand = Some((cold, read));
            }
        }
        let hot = if w.pipeline.overlap() {
            self.launch_hot(latent, ids, w.expert_rotations)?
        } else {
            None
        };
        self.prepare(w, p, ids, capacity, start, demand)?;
        let active = &self.entries[..TOP];
        if let Some((ranks, resident)) = hot {
            let mut rows = ranks;
            let n = rows.len();
            for i in 0..TOP {
                if !rows[..n].contains(&i) {
                    rows.push(i);
                }
            }
            let cold: Vec<_> = rows[n..].iter().map(|&i| &active[i].1).collect();
            let fetched = project_subset(latent, &cold, w.expert_rotations)?;
            let mut restore = [0u32; TOP];
            for (row, &i) in rows.iter().enumerate() {
                restore[i] = row as u32;
            }
            self.overlaps += 1;
            return Array::concatenate(&[&resident, &fetched], 0)?
                .take(&Array::from_u32(&restore, &[TOP as i32])?, 0);
        }
        project_subset(
            latent,
            &std::array::from_fn::<_, TOP, _>(|i| &active[i].1),
            w.expert_rotations,
        )
    }

    fn retain(&mut self, adaptive: bool, limit: u64) -> Result<()> {
        if adaptive {
            self.reuse
                .get_or_insert_with(Default::default)
                .update(&mut self.entries);
        }
        self.charged = self
            .entries
            .iter()
            .map(|(_, pair)| Self::charge(pair))
            .sum();
        while self.charged > limit {
            let (_, evicted) = self.entries.pop().context("empty expert cache")?;
            self.charged -= Self::charge(&evicted);
        }
        Ok(())
    }

    fn launch_hot(
        &self,
        latent: &Array,
        ids: &[u32; TOP],
        rotations: bool,
    ) -> Result<Option<(Vec<usize>, Array)>> {
        let mut ranks = Vec::with_capacity(TOP);
        let mut hot = Vec::with_capacity(TOP);
        for (i, &id) in ids.iter().enumerate() {
            if let Some((_, pair)) = self.entries.iter().find(|e| e.0 == id) {
                ranks.push(i);
                hot.push(pair);
            }
        }
        if !pipeline::can_overlap(hot.len(), TOP - hot.len()) {
            return Ok(None);
        }
        let output = project_subset(latent, &hot, rotations)?;
        Array::async_eval_all(&[&output])?;
        Ok(Some((ranks, output)))
    }
}

// Both rows stay in router order. Only the two reductions after W2 mix slots.
fn project_joint(latent: &Array, rows: &[&Pair; 2 * TOP]) -> Result<Array> {
    ensure!(latent.shape() == [2, LATENT as i32], "invalid joint latent");
    let h = batch(latent, &rows.map(|p| &p[0]), true)?;
    batch(&h, &rows.map(|p| &p[1]), true)
}

// No reduction across experts: apply the same projections to each subset
// and undo the K grouping before restoring the complete router order.
fn project_subset(latent: &Array, rows: &[&Pair], rotations: bool) -> Result<Array> {
    let len = rows.len();
    ensure!((1..=TOP).contains(&len), "invalid expert subset");
    let mut indices = [0; TOP];
    let order = &mut indices[..len];
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i;
    }
    order.sort_unstable_by_key(|&i| rows[i][1].k);
    let split = order.partition_point(|&i| rows[i][1].k == 1);
    let mut restore = [0u32; TOP];
    for (row, &i) in order.iter().enumerate() {
        restore[i] = row as u32;
    }
    let w1 = indices.map(|i| &rows[i][0]);
    let w2 = indices.map(|i| &rows[i][1]);
    let h = batch(latent, &w1[..len], rotations)?;
    let h = if rotations { h } else { relu2(&h, true)? };
    let n = len as i32;
    let y = if split == 0 || split == len {
        batch(&h, &w2[..len], rotations)?
    } else {
        let a = batch(&h.slice(0, 0, split as i32)?, &w2[..split], rotations)?;
        let b = batch(&h.slice(0, split as i32, n)?, &w2[split..len], rotations)?;
        Array::concatenate(&[&a, &b], 0)?
    };
    y.take(&Array::from_u32(&restore[..len], &[n])?, 0)
}

// Each SIMD group transforms one H128 block. Bind the scales without
// gathering them. W1 output includes the routed activation, W2 does not.
fn rotate(x: &Array, scales: &[&Array], width: i32, input: bool) -> Result<Array> {
    let grid = super::rotation_grid(scales.len(), width).context("invalid rotation grid")?;
    let n = grid[1];
    let bindings = if scales.len() == 2 * TOP {
        2 * TOP
    } else {
        TOP
    };
    let two_latents = bindings == 2 * TOP && input && width == LATENT as i32;
    let rows = if two_latents { 2 } else { n };
    ensure!(
        x.dtype() == Dtype::Float32
            && (x.shape() == [rows, width]
                || (bindings == TOP && input && x.shape() == [1, width]))
            && scales
                .iter()
                .all(|s| s.shape() == [width] && s.dtype() == Dtype::Float16),
        "invalid expert rotation"
    );
    let activate = !input && width == INNER as i32;
    let mut key = [0; 16];
    key[..2].copy_from_slice(&[width.into(), i64::from(input)]);
    key[2] = bindings as i64;
    let kernel = array::prepared_kernel("nemo_expert_rotate", key, || {
        let mut header = linear::LANE_HADAMARD_HEADER.to_owned();
        if two_latents {
            header.push_str(&format!("\n#define NEMO_TWO_LATENTS {TOP}u\n"));
        }
        if activate {
            // Same radix order with a float scratch buffer for the W1 fallback.
            header.push_str(&linear::LANE_HADAMARD_HEADER.replace("half", "float"));
        }
        header.push_str(&format!("#define WIDTH {width}u\n#define INPUT_ROTATION {}\n#define ACTIVATE {}\n#define SCALE_BITS {}u\n",u8::from(input),u8::from(activate),(1./128f32.sqrt()).to_bits()));
        let mut names = vec!["x".to_owned()];
        let mut source = String::from(
            "const device half* scales = scale0;\nswitch(threadgroup_position_in_grid.y) {\n",
        );
        for i in 0..bindings {
            names.push(format!("scale{i}"));
            source.push_str(&format!("case {i}u: scales = scale{i}; break;\n"));
        }
        source.push_str("}\n");
        source.push_str(include_str!("../../shaders/nemo_expert_rotation.metal"));
        array::PreparedKernel::new(
            &format!("nemo_rotate_{width}_{}_{bindings}", u8::from(input)),
            &names.iter().map(String::as_str).collect::<Vec<_>>(),
            &["y"],
            &header,
            &source,
        )
    })?;
    let mut inputs = [x; 2 * TOP + 1];
    inputs[1..].fill(scales[0]);
    inputs[1..=scales.len()].copy_from_slice(scales);
    let dtype = if input {
        Dtype::Float16
    } else {
        Dtype::Float32
    };
    Ok(kernel
        .run(
            &inputs[..=bindings],
            &[&[n, width]],
            &[dtype],
            grid,
            [8, 1, 1],
        )?
        .remove(0))
}

/// One independent scalar QMV per grid row. Only the weight pointer varies.
/// The grid never launches a padded row; unused Metal bindings alias row 0.
fn batch(x: &Array, matrices: &[&Matrix], rotations: bool) -> Result<Array> {
    let joint = matrices.len() == 2 * TOP && rotations;
    ensure!(
        joint || (1..=TOP).contains(&matrices.len()),
        "invalid expert batch"
    );
    let bindings = if joint { 2 * TOP } else { TOP };
    let n = matrices.len() as i32;
    let first = matrices[0];
    let (input, output, k) = (first.suh.shape()[0], first.svh.shape()[0], first.k);
    let mixed = joint && input == INNER as i32;
    let rows = if joint && !mixed { 2 } else { n };
    ensure!(
        (x.shape() == [rows, input] || (!joint && x.shape() == [1, input]))
            && matrices.iter().all(|m| (mixed || m.k == k)
                && m.suh.shape() == [input]
                && m.svh.shape() == [output]
                && super::expert_words(input, output, m.k)
                    .is_some_and(|len| m.words.shape() == [len])
                && m.words.dtype() == Dtype::UInt32),
        "invalid grouped MCG projection"
    );
    let join = |arrays: &[&Array], width| Array::concatenate(arrays, 0)?.reshape(&[n, width]);
    let suh = matrices.iter().map(|m| &m.suh).collect::<Vec<_>>();
    let svh = matrices.iter().map(|m| &m.svh).collect::<Vec<_>>();
    let joined = if rotations {
        None
    } else {
        Some(join(&svh, output)?)
    };
    let xhat = if rotations {
        rotate(x, &suh, input, true)?
    } else {
        let suh = join(&suh, input)?;
        x.astype(Dtype::Float16)?
            .mul(&suh)?
            .reshape(&[n, input / 128, 128])?
            .hadamard_transform(Some(1. / 128f32.sqrt()))?
            .reshape(&[-1])?
    };
    let sg = if array::is_m5_gpu()? { 8 } else { 4 };
    let splits = contracts::exl3_projection_splits(input as u32, output as u32)
        .context("invalid split")? as i32;
    let mut key = [0i64; 16];
    let k = if mixed { 0 } else { k };
    key[..5].copy_from_slice(&[input, output, k, sg, splits].map(i64::from));
    key[5] = i64::from(rotations);
    key[6] = bindings as i64;
    let kernel = array::prepared_kernel("nemo_mcg_qmv", key, || {
        let lane = u8::from(rotations);
        let bits = if mixed {
            "slot_bits".to_owned()
        } else {
            k.to_string()
        };
        let header = linear::codebook_header(Codebook::Mcg)
            + &format!(
                "\n#define MLXL3_QMV_LANE_ORDER {lane}\n#define MLXL3_QMV_NT 4u\n#define MLXL3_QMV_MB 1u\n#define MLXL3_MATRIX_ROWS {bindings}u\n#define MLXL3_QMV_SG {sg}u\n#define MLXL3_K_BITS uint({bits})\n#define MLXL3_FUSE_OUTPUT 0\n#define K {bits}\n#define CB {}\n#define PACKED_U32 (8 * K)\n#define INPUT_DIMS {input}\n#define TILES_K {}\n#define TILES_N {}\n#define N_SPLITS {splits}\n#define OUTPUT_DIMS {output}\n",
                Codebook::Mcg as u32,
                input / 16,
                output / 16
            );
        let mut names = vec!["xhat".to_owned(), "svh".to_owned()];
        let mut source = String::from(
            "const device uint* trellis = bank0;\nswitch(threadgroup_position_in_grid.y) {\n",
        );
        for i in 0..bindings {
            names.push(format!("bank{i}"));
            source.push_str(&format!("case {i}u: trellis = bank{i}; break;\n"));
        }
        source.push_str("}\n");
        if mixed {
            names.push("rates".to_owned());
            source.push_str("const int slot_bits = int(rates[threadgroup_position_in_grid.y]);\n");
        }
        source.push_str(include_str!("../../shaders/_qmv_tile_kernel.metal"));
        array::PreparedKernel::new(
            &format!("nemo_mcg_{input}_{output}_{k}_{sg}_{splits}_{lane}_{bindings}"),
            &names.iter().map(String::as_str).collect::<Vec<_>>(),
            &["yhat"],
            &header,
            &source,
        )
    })?;
    // The product has MLXL3_FUSE_OUTPUT=0; svh is only a placeholder here.
    let mut inputs = vec![&xhat, joined.as_ref().unwrap_or(&first.svh)];
    inputs.extend((0..bindings).map(|i| &matrices.get(i).copied().unwrap_or(first).words));
    let rates;
    if mixed {
        let bits = std::array::from_fn::<_, { 2 * TOP }, _>(|i| matrices[i].k as u32);
        rates = Array::from_u32(&bits, &[n])?;
        inputs.push(&rates);
    }
    let partials = kernel
        .run(
            &inputs,
            &[&[n, splits, output]],
            &[Dtype::Float32],
            [output / 64 * sg * 32, n, splits],
            [sg * 32, 1, 1],
        )?
        .remove(0);
    let sum = if splits == 1 {
        partials.reshape(&[n, output])?
    } else {
        partials.sum(1, false)?
    };
    if rotations {
        return rotate(&sum, &svh, output, false);
    }
    let svh = joined.context("missing joined output scales")?;
    if input == LATENT as i32 {
        return linear::nemo_w1_output(&sum, &svh);
    }
    sum.astype(Dtype::Float16)?
        .reshape(&[n, output / 128, 128])?
        .hadamard_transform(Some(1. / 128f32.sqrt()))?
        .reshape(&[n, output])?
        .mul(&svh)?
        .astype(Dtype::Float32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "physical Apple GPU, MLX 0.32.2"]
    fn rotations_match_mlx_including_overflow() -> Result<()> {
        for width in [768, 4096] {
            for n in [1, 3, 10] {
                let mut values = (0..width * n)
                    .map(|i| (i as f32 * 0.17).sin() * 3.)
                    .collect::<Vec<_>>();
                let mut factors = (0..width * n)
                    .map(|i| (i % 37 + 1) as f32 / 64.)
                    .collect::<Vec<_>>();
                if width == 4096 {
                    // Sum 128000 overflows the half butterfly. Force both
                    // zero and nonzero scales on the affected coefficients.
                    values[..256].fill(1000.);
                    factors[0] = 0.;
                    factors[128] = 0.125;
                }
                let raw = Array::from_f32(&values, &[n, width])?;
                let all = Array::from_f32(&factors, &[n, width])?.astype(Dtype::Float16)?;
                let rows = (0..n)
                    .map(|i| all.slice(0, i, i + 1)?.reshape(&[width]))
                    .collect::<Result<Vec<_>>>()?;
                let scales = rows.iter().collect::<Vec<_>>();
                let h128 = |x: Array| {
                    x.reshape(&[n, width / 128, 128])?
                        .hadamard_transform(Some(1. / 128f32.sqrt()))?
                        .reshape(&[n, width])
                };
                let indices = Array::from_u32(
                    &(0..width as u32)
                        .map(contracts::exl3_lane_source_index)
                        .collect::<Vec<_>>(),
                    &[width],
                )?;
                for x in [&raw, &raw.slice(0, 0, 1)?] {
                    let expected = h128(x.astype(Dtype::Float16)?.mul(&all)?)?.take(&indices, 1)?;
                    assert_eq!(
                        expected.to_bytes()?,
                        rotate(x, &scales, width, true)?.to_bytes()?
                    );
                }
                let expected = if width == 4096 {
                    let h = linear::nemo_w1_output(&raw, &all)?;
                    let v = h.to_f32()?;
                    assert_eq!(v[0], 0.);
                    assert!(v[128] > 1400. && v[128] < 1420.);
                    relu2(&h, true)?
                } else {
                    h128(raw.astype(Dtype::Float16)?)?
                        .mul(&all)?
                        .astype(Dtype::Float32)?
                };
                let actual = rotate(&raw, &scales, width, false)?;
                super::super::generate::identical(&expected, &actual, &[n, width])?;
                assert!(rotate(&raw, &[], width, true).is_err());
                assert!(rotate(&raw, &[&raw], width, false).is_err());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Apple GPU"]
    fn packed_reads_match_original_bytes_and_reject_truncation() -> Result<()> {
        use std::io::Write;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("expert.safetensors");
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let prefix = "layers.5.experts.0";
        for (i, (name, dtype, shape, size)) in [
            ("w1.suh", "F16", vec![768], 1536),
            ("w1.svh", "F16", vec![4096], 8192),
            ("w2.suh", "F16", vec![4096], 8192),
            ("w2.svh", "F16", vec![768], 1536),
            ("w1.trellis", "I16", vec![48, 256, 32], 786432),
            ("w2.trellis", "I16", vec![256, 48, 16], 393216),
            ("w1.mcg", "I32", vec![], 4),
            ("w2.mcg", "I32", vec![], 4),
        ]
        .into_iter()
        .enumerate()
        {
            let start = data.len();
            data.extend((0..size).map(|j| ((j + 31 * i) % 113) as u8));
            header.insert(
                format!("{prefix}.{name}"),
                serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[start,data.len()]}),
            );
        }
        let header = serde_json::to_vec(&header)?;
        let mut file = File::create(&path)?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        let mut checkpoint = Checkpoint {
            path: dir.path().to_owned(),
            model_type: String::new(),
            bits: None,
            size_bytes: 0,
            modules: Vec::new(),
            tensors: crate::checkpoint::read_header(&path)?,
        };
        let layouts = [Layout::new(&checkpoint, prefix).unwrap()];
        let guess = |source: &[Layout]| -> Result<Prediction> {
            Ok(Prediction {
                ids: vec![0],
                read: PackedRead::start(source, &[0], false, Some(2))?,
            })
        };
        let (unused, records, hits) = guess(&layouts)?.fetch(&layouts, &[], false)?;
        assert!(unused.is_empty() && (records, hits) == (0, 0));
        let (ready, records, hits) = guess(&layouts)?.fetch(&layouts, &[0], false)?;
        assert_eq!((ready.len(), records, hits), (1, 0, 1));
        assert!(ready[0][0].words.to_bytes()? == data[19456..805888]);
        // A bad range fails before submission. A write-only descriptor has
        // valid metadata but its asynchronous pread fails after submission.
        let mut bad = [Layout::new(&checkpoint, prefix).unwrap()];
        bad[0].words.offset = file.metadata()?.len();
        assert!(guess(&bad).is_err());
        bad[0].words.offset = layouts[0].words.offset;
        bad[0].words.file = Arc::new(file.try_clone()?);
        let (retry, records, hits) = guess(&bad)?.fetch(&layouts, &[0], false)?;
        assert_eq!((retry.len(), records, hits), (1, 2, 0));
        assert!(retry[0][1].words.to_bytes()? == data[805888..1199104]);
        assert!(guess(&bad)?.fetch(&bad, &[0], false).is_err());
        let demand = PackedRead::start(&bad, &[0, 0], false, Some(4))?;
        assert!(demand.finish(&bad, &[0, 0]).is_err());
        let (pairs, records) = packed(&layouts, &[0], false)?;
        assert_eq!(records, 2);
        assert_eq!(pairs.len(), 1);
        assert!(packed(&layouts, &[1], true).is_err());
        for (n, expected) in [(0, 0), (1, 3), (2, 6), (3, 6)] {
            let (copies, records) = packed(&layouts, &vec![0; n], true)?;
            assert_eq!((copies.len(), records), (n, expected));
            for [a, b] in copies {
                assert!(a.words.to_bytes()? == data[19456..805888]);
                assert!(b.words.to_bytes()? == data[805888..1199104]);
                assert!(b.svh.to_bytes()? == data[17920..19456]);
            }
        }
        let [a, b] = &pairs[0];
        assert_eq!((a.k, b.k), (2, 1));
        for (array, range) in [
            (&a.suh, 0..1536),
            (&a.svh, 1536..9728),
            (&b.suh, 9728..17920),
            (&b.svh, 17920..19456),
            (&a.words, 19456..805888),
            (&b.words, 805888..1199104),
        ] {
            assert!(array.to_bytes()? == data[range]);
        }
        // A different handle disqualifies coalescing even at an adjacent offset.
        let key = format!("{prefix}.w2.trellis");
        checkpoint.tensors.get_mut(&key).unwrap().payload_offset += 1;
        assert!(Layout::new(&checkpoint, prefix).is_none());
        checkpoint.tensors.get_mut(&key).unwrap().payload_offset -= 1;
        checkpoint.tensors.get_mut(&key).unwrap().handle = Some(Arc::new(File::open(&path)?));
        assert!(Layout::new(&checkpoint, prefix).is_none());
        let fallback = load(&checkpoint, "layers.5", &[0])?;
        assert!(fallback[0][1].words.to_bytes()? == data[805888..1199104]);
        file.set_len(file.metadata()?.len() - 9)?;
        assert!(packed(&layouts, &[0], false).is_err());
        assert!(packed(&layouts, &[0], true).is_err());
        assert!(load(&checkpoint, "layers.5", &[0]).is_err());
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::End(0))?;
        file.write_all(&data[data.len() - 9..])?;
        let (recovered, _) = packed(&layouts, &[0], true)?;
        assert!(recovered[0][1].words.to_bytes()? == data[805888..1199104]);
        Ok(())
    }

    #[test]
    #[ignore = "physical Apple GPU"]
    fn w1_rotation_preserves_finite_results_and_recovers_overflow() -> Result<()> {
        let raw = Array::from_f32(&[800.; 4096], &[1, 4096])?;
        let mut scales = [1.; 4096];
        scales[0] = 0.;
        let scale = Array::from_f32(&scales, &[1, 4096])?.astype(Dtype::Float16)?;
        let old = raw
            .astype(Dtype::Float16)?
            .reshape(&[1, 32, 128])?
            .hadamard_transform(Some(1. / 128f32.sqrt()))?
            .reshape(&[1, 4096])?
            .mul(&scale)?
            .to_f32()?;
        assert!(old.iter().any(|v| !v.is_finite()));
        let result = linear::nemo_w1_output(&raw, &scale)?.to_f32()?;
        assert_eq!(result.len(), 4096);
        for (i, &v) in result.iter().enumerate() {
            let expected = if i != 0 && i % 128 == 0 {
                half::f16::from_f32(800. * 128f32.sqrt()).to_f32()
            } else {
                0.
            };
            assert_eq!(v, expected);
            if old[i].is_finite() {
                assert_eq!(v.to_bits(), old[i].to_bits());
            }
        }
        assert!(linear::nemo_w1_output(&scale, &raw).is_err());
        Ok(())
    }

    #[test]
    fn expert_cache_preserves_cohorts_and_survives_failed_reads() -> Result<()> {
        let mut entries = Vec::new();
        let mut previous = Vec::new();
        for capacity in [TOP, 11, 32, 64, 122, decode_budget::SLOTS] {
            entries.clear();
            previous.clear();
            for step in 0..200 {
                let ids = std::array::from_fn(|i| (step * 7 + i as u32 * 3) % 401);
                let expected: Vec<_> = ids
                    .iter()
                    .copied()
                    .filter(|id| !previous.contains(id))
                    .collect();
                reserve(&mut entries, &ids, capacity, |missing| {
                    assert_eq!(missing, expected);
                    Ok(missing.iter().map(|id| id * 13).collect())
                })?;
                previous = ids
                    .into_iter()
                    .chain(previous.into_iter().filter(|id| !ids.contains(id)))
                    .take(capacity)
                    .collect();
                assert_eq!(
                    entries,
                    previous.iter().map(|&id| (id, id * 13)).collect::<Vec<_>>()
                );
            }
        }
        let old = entries.clone();
        let new = std::array::from_fn(|i| 511 - i as u32);
        let cap = decode_budget::SLOTS;
        assert_eq!(entries.len(), cap);
        assert!(reserve(&mut entries, &new, cap, |_| anyhow::bail!("short read")).is_err());
        assert!(reserve(&mut entries, &new, cap, |_| Ok(vec![1])).is_err());
        assert!(reserve(&mut entries, &new, 162, |_| unreachable!()).is_err());
        for ids in [[0; TOP], [512; TOP]] {
            assert!(reserve(&mut entries, &ids, cap, |_| unreachable!()).is_err());
        }
        assert_eq!(entries, old);
        Ok(())
    }
}
