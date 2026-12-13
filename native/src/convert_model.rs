//! `convert-model`: a dense safetensors checkpoint and its captured calibration rows in,
//! a finished EXL3 bundle out, in one engine process.
//!
//! Discovery, candidate measurement, the budgeted bit allocation, emission and shard
//! packing follow PonyExl3's end-to-end converter (`cli/convert.py` with its per-module
//! `native` search path, plus MLXL3's former `quantize_lfm26.py` adapter for `lfm2`).
//! PonyExl3 is not used here or in the tests: `tests/physical_convert_model.py` checks
//! the bundles against digests frozen from PonyExl3's output.
use crate::{
    checkpoint::{self, TensorInfo},
    codec::Codebook,
    convert_inkling::{ExpertBank, ExpertProjection},
    convert_io::{self, Json},
    convert_module::{self, Request},
    gpu::ldlq::LdlqEngine,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{self, AtomicBool},
};

#[path = "flash_export.rs"]
mod flash_export;

const HAD: usize = 128;
const QWEN_EMBEDDINGS: &str = "model.language_model.embed_tokens.weight";
const MCG_MULTIPLIER: u32 = 0xCBAC_1FED;
const MUL1_MULTIPLIER: u32 = 0x83DC_D12D;
/// The files `direct._copy_model_assets` copies next to the weights.
const ASSETS: [&str; 10] = [
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    /// Original Qwen3.8-Flash-Next BF16 experts, in SSD-readable 2-bit MUL1 records.
    QwenFlash,
    /// PonyExl3's generic `cli/convert.py` rules.
    Generic,
    /// The dense LFM2 adapter: conv/feed-forward projections, `w1/w3` siblings,
    /// codebook marker tensors and the source `LICENSE`.
    Lfm2,
    /// LFM3 (`model_type: lfm3`), which PonyExl3 has no adapter for: the LFM2 rules,
    /// with `sliding_attention` layers counted as attention layers.
    Lfm3,
    /// LFM2 MoE, ported from the former `quantize_lfm25_moe.py`: the LFM2 rules plus
    /// routed experts.
    Lfm2Moe,
    /// Ling (`bailing_hybrid`), ported from the former `quantize_ling.py`: the LFM2 rules
    /// plus routed experts.
    Ling,
    /// Dense Qwen3.5 (`model_type: qwen3_5`, CONVERT-QWEN): the generic rules on the
    /// language model only (the vision tower and MTP head stay as they are or are left
    /// out), codebook marker tensors, and a tied head quantized from the embeddings
    /// as `lm_head`, as ExLlamaV3 stores it.
    Qwen35,
    /// Original Inkling 2 Mini NVFP4/MXFP8 routed experts.
    Inkling,
}

impl Family {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "qwen4_exp" => Self::QwenFlash,
            "generic" => Self::Generic,
            "lfm2" => Self::Lfm2,
            "lfm3" => Self::Lfm3,
            "lfm2_moe" => Self::Lfm2Moe,
            "ling" => Self::Ling,
            "qwen3_5" => Self::Qwen35,
            "inkling2_loop" => Self::Inkling,
            other => bail!("unknown model family {other:?}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::QwenFlash => "qwen4_exp",
            Self::Generic => "generic",
            Self::Lfm2 => "lfm2",
            Self::Lfm3 => "lfm3",
            Self::Lfm2Moe => "lfm2_moe",
            Self::Ling => "ling",
            Self::Qwen35 => "qwen3_5",
            Self::Inkling => "inkling2_loop",
        }
    }

    /// What the former `quantize_lfm26.patch_converter` applied: LFM projections, `w1/w3`, markers.
    fn adapter(self) -> bool {
        matches!(self, Self::Lfm2 | Self::Lfm3 | Self::Lfm2Moe | Self::Ling)
    }

    /// Each quantized module stores its codebook marker (`.mcg` / `.mul1`), which the
    /// engine reads to pick the codebook.
    fn markers(self) -> bool {
        self != Self::Generic
    }

    /// Routed experts, directory calibration, FP32 plain tensors kept and
    /// measurement in groups of 32 modules (`measure_in_groups`).
    fn moe(self) -> bool {
        matches!(self, Self::Lfm2Moe | Self::Ling | Self::Inkling)
    }
}

/// Python truthiness of a JSON value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

pub struct Options {
    pub bits: f64,
    pub head_bits: u32,
    pub codebook: Codebook,
    pub family: Family,
    pub shard_size_gb: f64,
    pub sigma_reg: f64,
    pub buf_rows: usize,
    pub feedback_rows: usize,
    pub scratch_bytes: u64,
    /// Module prefixes kept unquantized (`MLXL3_QUANT_EXCLUDE_PREFIXES`).
    pub exclude: Vec<String>,
}

/// The source checkpoint: the index's tensor list and each listed shard's header.
struct Source {
    dir: PathBuf,
    weight_map: BTreeMap<String, String>,
    shards: BTreeMap<String, BTreeMap<String, TensorInfo>>,
    /// Names listed by [`Source::alias`], views of another stored tensor.
    aliases: BTreeSet<String>,
}

impl Source {
    fn open(dir: &Path, family: Family) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let weight_map: BTreeMap<String, String> = if index.is_file() {
            let value: Value = serde_json::from_slice(&std::fs::read(&index)?)
                .context("invalid model.safetensors.index.json")?;
            serde_json::from_value(value.get("weight_map").cloned().unwrap_or(Value::Null))
                .context("the shard index has no valid weight_map")?
        } else {
            let mut shards = Vec::new();
            for entry in std::fs::read_dir(dir)? {
                let name = entry?.file_name();
                let name = name.to_str().context("non UTF-8 file name")?;
                if name.ends_with(".safetensors")
                    && !(family == Family::Inkling && name == "mtp.safetensors")
                {
                    shards.push(name.to_owned());
                }
            }
            ensure!(
                shards.len() == 1,
                "Multiple Safetensors shards require a shard index"
            );
            let header = checkpoint::read_header(&dir.join(&shards[0]))?;
            header
                .into_keys()
                .map(|key| (key, shards[0].clone()))
                .collect()
        };
        ensure!(
            !weight_map.is_empty(),
            "the source checkpoint has no tensors"
        );
        let mut shards = BTreeMap::new();
        for shard in weight_map.values() {
            ensure!(
                !shard.is_empty() && !shard.contains('/') && shard != "." && shard != "..",
                "shard index names a path outside the checkpoint: {shard}"
            );
            if !shards.contains_key(shard) {
                shards.insert(shard.clone(), checkpoint::read_header(&dir.join(shard))?);
            }
        }
        for (name, shard) in &weight_map {
            ensure!(
                shards[shard].contains_key(name),
                "{name} is missing from {shard}"
            );
            // JSON emitted below must match Python's ASCII-escaped output byte for byte.
            ensure!(
                name.bytes()
                    .all(|b| (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\'),
                "unsupported tensor name {name:?}"
            );
        }
        if family == Family::Inkling {
            // Every non-expert tensor is part of the output. A truncated index must
            // never turn a valid vision, attention, or routing tensor into silent loss.
            for (file, header) in &shards {
                ensure!(
                    file != "mtp.safetensors",
                    "Inkling draft weights must be a separate sidecar"
                );
                for name in header.keys() {
                    ensure!(
                        weight_map.get(name) == Some(file),
                        "{name} in {file} is missing or misplaced in the index"
                    );
                }
            }
            for entry in std::fs::read_dir(dir)? {
                let filename = entry?.file_name();
                let name = filename.to_str().context("non UTF-8 file name")?;
                if name.ends_with(".safetensors") && name != "mtp.safetensors" {
                    ensure!(
                        shards.contains_key(name),
                        "source shard {name} is missing from the index"
                    );
                }
            }
        }
        Ok(Self {
            dir: dir.to_owned(),
            weight_map,
            shards,
            aliases: BTreeSet::new(),
        })
    }

    fn tensor(&self, name: &str) -> &TensorInfo {
        &self.shards[&self.weight_map[name]][name]
    }

    /// Lists `name` as a second view of the stored tensor `target` (a tied head).
    fn alias(&mut self, name: &str, target: &str) -> Result<()> {
        ensure!(
            !self.weight_map.contains_key(name),
            "{name} is already stored in the checkpoint"
        );
        let shard = self
            .weight_map
            .get(target)
            .with_context(|| format!("{target} is missing from the checkpoint"))?
            .clone();
        let info = self.shards[&shard][target].clone();
        self.shards
            .get_mut(&shard)
            .context("shard disappeared")?
            .insert(name.to_owned(), info);
        self.weight_map.insert(name.to_owned(), shard);
        self.aliases.insert(name.to_owned());
        Ok(())
    }
}

fn read_f32(info: &TensorInfo) -> Result<Vec<f32>> {
    let bytes = info.read_bytes()?;
    Ok(match info.dtype.as_str() {
        "BF16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect(),
        "F16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect(),
        "F32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        other => bail!("unsupported floating-point dtype {other}"),
    })
}

/// `read_tensor(key).astype(np.float16)`, little-endian FP16 bytes.
fn plain_f16(info: &TensorInfo) -> Result<Vec<u8>> {
    let bytes = info.read_bytes()?;
    let half = |value: half::f16| value.to_le_bytes();
    let values: Vec<[u8; 2]> = match info.dtype.as_str() {
        "F16" => bytes.as_chunks::<2>().0.to_vec(),
        "BF16" | "F32" => read_f32(info)?
            .into_iter()
            .map(|v| half(half::f16::from_f32(v)))
            .collect(),
        "I32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| half(half::f16::from_f64(f64::from(i32::from_le_bytes(*b)))))
            .collect(),
        "U32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| half(half::f16::from_f64(f64::from(u32::from_le_bytes(*b)))))
            .collect(),
        "I16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half(half::f16::from_f64(f64::from(i16::from_le_bytes(*b)))))
            .collect(),
        "U16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half(half::f16::from_f64(f64::from(u16::from_le_bytes(*b)))))
            .collect(),
        other => bail!("unsupported safetensors dtype {other}"),
    };
    Ok(values.concat())
}

pub fn is_output_head(key: &str) -> bool {
    key == "lm_head" || key == "head" || key.ends_with(".lm_head")
}

/// `discovery._is_exl3_linear_key`.
fn generic_linear(key: &str) -> bool {
    if is_output_head(key) {
        return true;
    }
    if key.contains(".embed_")
        || key.ends_with(".mlp.gate")
        || key.ends_with(".attention.kv_b_proj")
    {
        return false;
    }
    key.contains(".experts.")
        || [".self_attn.", ".attention.", ".mlp.", ".linear_attn."]
            .iter()
            .any(|part| key.contains(part))
}

/// The rest of `text` after one or more ASCII digits.
fn after_digits(text: &str) -> Option<&str> {
    let rest = text.trim_start_matches(|c: char| c.is_ascii_digit());
    (rest.len() < text.len()).then_some(rest)
}

/// `model\.layers\.\d+\.(feed_forward\.w[123]|conv\.(in_proj|out_proj))`.
fn lfm_projection(key: &str) -> bool {
    key.strip_prefix("model.layers.")
        .and_then(after_digits)
        .is_some_and(|rest| {
            [
                ".feed_forward.w1",
                ".feed_forward.w2",
                ".feed_forward.w3",
                ".conv.in_proj",
                ".conv.out_proj",
            ]
            .contains(&rest)
        })
}

/// Qwen3.5 converts the language model and its head; `model.visual.*` stays plain.
fn qwen_language_key(key: &str) -> bool {
    key == "lm_head" || key.starts_with("model.language_model.")
}

/// `_is_excluded_key`: heads such as `mtp` that the base bundle omits entirely.
fn excluded_tensor(name: &str) -> bool {
    name.split('.').any(|part| part == "mtp")
}

/// The fusion sibling group a module's K is tied to, if any.
fn sibling(key: &str, family: Family) -> Option<String> {
    if family == Family::Inkling {
        let (layer, expert_projection) = key.rsplit_once(".experts.")?;
        let (_, projection) = expert_projection.split_once('.')?;
        // The engine stacks every expert in a layer. Gate and up share a bank,
        // while all down projections use an independently packed bank.
        let bank = if projection == "down_proj" {
            "down"
        } else {
            "gate_up"
        };
        return Some(format!("{layer}.experts._{bank}"));
    }
    if family.adapter() {
        // `model\.layers\.\d+\.feed_forward(?:\.experts\.\d+)?\.w[13]`
        let lfm = key
            .strip_prefix("model.layers.")
            .and_then(after_digits)
            .and_then(|rest| rest.strip_prefix(".feed_forward"))
            .map(|rest| {
                rest.strip_prefix(".experts.")
                    .and_then(after_digits)
                    .unwrap_or(rest)
            })
            .is_some_and(|rest| rest == ".w1" || rest == ".w3");
        if lfm {
            let (prefix, _) = key.rsplit_once('.')?;
            return Some(format!("{prefix}._w1w3"));
        }
    }
    let (prefix, suffix) = key.rsplit_once('.')?;
    if prefix.ends_with(".self_attn") && ["q_proj", "k_proj", "v_proj"].contains(&suffix) {
        return Some(format!("{prefix}._qkv"));
    }
    if prefix.ends_with(".linear_attn") && ["in_proj_qkv", "in_proj_z"].contains(&suffix) {
        return Some(format!("{prefix}._in_proj_qkvz"));
    }
    if ["gate_proj", "up_proj"].contains(&suffix)
        && (prefix.ends_with(".mlp") || prefix.contains(".experts."))
    {
        return Some(format!("{prefix}._gate_up"));
    }
    None
}

/// `tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", key))`, then the
/// key itself: Python sorts a sorted-JSON dict stably, so equal tuples keep that order.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    fn parts(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut start = 0;
        let bytes = text.as_bytes();
        while start <= bytes.len() {
            let digits = bytes[start..]
                .iter()
                .position(u8::is_ascii_digit)
                .map_or(bytes.len(), |i| start + i);
            out.push(&text[start..digits]);
            if digits == bytes.len() {
                break;
            }
            let end = bytes[digits..]
                .iter()
                .position(|b| !b.is_ascii_digit())
                .map_or(bytes.len(), |i| digits + i);
            out.push(&text[digits..end]);
            start = end;
        }
        out
    }
    let (left, right) = (parts(a), parts(b));
    for (index, (x, y)) in left.iter().zip(&right).enumerate() {
        let order = if index % 2 == 1 {
            let (x, y) = (x.trim_start_matches('0'), y.trim_start_matches('0'));
            x.len().cmp(&y.len()).then_with(|| x.cmp(y))
        } else {
            x.cmp(y)
        };
        if order != Ordering::Equal {
            return order;
        }
    }
    left.len().cmp(&right.len()).then_with(|| a.cmp(b))
}

/// Python's `sum()` over floats (CPython >= 3.12: Neumaier compensation).
pub fn python_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = 0.0;
    let mut compensation = 0.0;
    for (index, x) in values.into_iter().enumerate() {
        if index == 0 {
            // `0 + x` in the integer start path.
            total = 0.0 + x;
            continue;
        }
        let t = total + x;
        if f64::abs(total) >= f64::abs(x) {
            compensation += (total - t) + x;
        } else {
            compensation += (x - t) + total;
        }
        total = t;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

/// `(ratio, improvement, -cost, -k, signature)` of one sibling-group upgrade.
type UpgradeKey<'a> = (f64, f64, i64, i64, &'a str);

/// `float_a > float_b` on Python tuples: the first non-equal pair decides.
fn tuple_greater(a: &UpgradeKey, b: &UpgradeKey) -> bool {
    if a.0 != b.0 {
        return a.0 > b.0;
    }
    if a.1 != b.1 {
        return a.1 > b.1;
    }
    if a.2 != b.2 {
        return a.2 > b.2;
    }
    if a.3 != b.3 {
        return a.3 > b.3;
    }
    a.4 > b.4
}

/// One measured `(module, K)` candidate.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub module: String,
    pub k: u32,
    pub score: f64,
    pub weight: u64,
}

/// `measure._plan_from_candidates` for one shrinkage (0.0). `candidates` come in the
/// measurement's record order, which fixes the module order of the plan and its sums.
pub fn allocate(
    candidates: &[Candidate],
    target_bpw: f64,
    fixed: &BTreeMap<String, u32>,
    family: Family,
) -> Result<Value> {
    ensure!(target_bpw > 0.0, "target bpw must be positive");
    let mut by_module: BTreeMap<&str, BTreeMap<u32, &Candidate>> = BTreeMap::new();
    let mut order: Vec<&str> = Vec::new();
    for candidate in candidates {
        if !by_module.contains_key(candidate.module.as_str()) {
            order.push(&candidate.module);
        }
        let slot = by_module.entry(&candidate.module).or_default();
        if slot
            .get(&candidate.k)
            .is_none_or(|current| candidate.score < current.score)
        {
            slot.insert(candidate.k, candidate);
        }
    }
    let mut selected: BTreeMap<&str, &Candidate> = BTreeMap::new();
    for module in &order {
        let by_k = &by_module[module];
        let choice = match fixed.get(*module) {
            Some(k) => *by_k.get(k).with_context(|| {
                format!("measurement has no fixed K={k} candidate for {module}")
            })?,
            None => by_k.values().next().context("module without candidates")?,
        };
        selected.insert(*module, choice);
    }
    let baseline = selected.clone();
    let total_weight: u64 = selected.values().map(|c| c.weight).sum();
    ensure!(
        total_weight < 1 << 50,
        "model too large for exact bit accounting"
    );
    let target = (target_bpw * total_weight as f64).round_ties_even() as i64;
    let mut spent: i64 = selected
        .values()
        .map(|c| i64::from(c.k) * c.weight as i64)
        .sum();
    let feasible = spent <= target;
    let mut groups: Vec<(String, Vec<&str>)> = Vec::new();
    for module in &order {
        if fixed.contains_key(*module) {
            continue;
        }
        let signature = sibling(module, family).unwrap_or_else(|| (*module).to_owned());
        match groups.iter_mut().find(|(sig, _)| *sig == signature) {
            Some((_, members)) => members.push(*module),
            None => groups.push((signature, vec![*module])),
        }
    }
    let mut upgrades = Vec::new();
    while spent < target {
        let mut best: Option<(UpgradeKey, usize, u32)> = None;
        for (group, (signature, members)) in groups.iter().enumerate() {
            let current = selected[members[0]].k;
            let mut common: BTreeSet<u32> = by_module[members[0]].keys().copied().collect();
            for member in &members[1..] {
                common.retain(|k| by_module[member].contains_key(k));
            }
            for &k in &common {
                if k <= current {
                    continue;
                }
                let cost: i64 = members
                    .iter()
                    .map(|m| {
                        (i64::from(k) - i64::from(selected[m].k)) * by_module[m][&k].weight as i64
                    })
                    .sum();
                if cost <= 0 || spent + cost > target {
                    continue;
                }
                let improvement = python_sum(members.iter().map(|m| {
                    let next = by_module[m][&k];
                    (selected[m].score - next.score) * next.weight as f64
                }));
                if improvement <= 0.0 {
                    continue;
                }
                let key = (
                    improvement / cost as f64,
                    improvement,
                    -cost,
                    -i64::from(k),
                    signature.as_str(),
                );
                if best
                    .as_ref()
                    .is_none_or(|(old, ..)| tuple_greater(&key, old))
                {
                    best = Some((key, group, k));
                }
            }
        }
        let Some((_, group, k)) = best else {
            break;
        };
        let (signature, members) = &groups[group];
        for module in members {
            let previous = selected[module];
            let next = by_module[module][&k];
            let cost = (i64::from(k) - i64::from(previous.k)) * next.weight as i64;
            selected.insert(*module, next);
            spent += cost;
            upgrades.push(json!({
                "module": module,
                "from_k": previous.k,
                "to_k": next.k,
                "from_score": previous.score,
                "to_score": next.score,
                "weighted_bit_cost": cost,
                "sibling_group": (members.len() > 1).then_some(signature),
            }));
        }
    }
    let objective = |chosen: &BTreeMap<&str, &Candidate>| {
        python_sum(
            order
                .iter()
                .map(|m| chosen[m].score * chosen[m].weight as f64),
        ) / total_weight as f64
    };
    let baseline_bits: i64 = baseline
        .values()
        .map(|c| i64::from(c.k) * c.weight as i64)
        .sum();
    Ok(json!({
        "target_bpw": target_bpw,
        "score_metric": "output_rel_rms",
        "hessian_shrinkage": 0.0,
        "module_count": by_module.len(),
        "candidate_count": candidates.len(),
        "total_weight": total_weight,
        "target_weighted_bits": target,
        "spent_weighted_bits": spent,
        "baseline_weighted_bits": baseline_bits,
        "average_bits": spent as f64 / total_weight as f64,
        "average_bits_delta": spent as f64 / total_weight as f64 - target_bpw,
        "feasible": feasible,
        "objective": objective(&selected),
        "baseline_objective": objective(&baseline),
        "bit_plan": selected.iter().map(|(m, c)| ((*m).to_owned(), json!(c.k))).collect::<Map<_, _>>(),
        "selected": order.iter().map(|m| selected[m]).map(|c| json!({"module": c.module, "k": c.k, "hessian_shrinkage": 0.0, "score": c.score, "weight": c.weight})).collect::<Vec<_>>(),
        "upgrades": upgrades,
    }))
}

/// `_default_candidate_bits`: floor and ceil of the target.
fn candidate_bits(bits: f64) -> Vec<u32> {
    let base = bits.floor().clamp(1.0, 8.0) as u32;
    let mut out = BTreeSet::from([base]);
    if (bits - f64::from(base)).abs() > 1e-9 {
        out.insert(bits.ceil().clamp(1.0, 8.0) as u32);
    }
    out.into_iter().collect()
}

struct Module {
    key: String,
    packed_expert: Option<(std::sync::Arc<ExpertBank>, usize, ExpertProjection)>,
    inputs: usize,
    outputs: usize,
    candidates: Vec<u32>,
}

/// Discovered modules in emission order and the plain tensors in natural order.
fn discover(source: &Source, options: &Options) -> Result<(Vec<Module>, Vec<String>)> {
    if options.family == Family::Inkling {
        return discover_inkling(source, options);
    }
    let excluded = |key: &str| {
        options.exclude.iter().any(|p| {
            key == p
                || key
                    .strip_prefix(p.as_str())
                    .is_some_and(|r| r.starts_with('.'))
        })
    };
    let mut modules = Vec::new();
    for name in source.weight_map.keys() {
        let Some(key) = name.strip_suffix(".weight") else {
            continue;
        };
        if excluded_tensor(name) {
            continue;
        }
        let info = source.tensor(name);
        if info.shape.len() != 2 {
            continue;
        }
        let linear = if options.family.adapter() {
            lfm_projection(key) || generic_linear(key)
        } else if options.family == Family::Qwen35 {
            qwen_language_key(key) && generic_linear(key)
        } else {
            generic_linear(key)
        };
        if !linear || excluded(key) {
            continue;
        }
        let (outputs, inputs) = (info.shape[0], info.shape[1]);
        if !inputs.is_multiple_of(HAD) || !outputs.is_multiple_of(HAD) {
            continue;
        }
        let candidates = if is_output_head(key) {
            vec![options.head_bits]
        } else {
            candidate_bits(options.bits)
        };
        modules.push(Module {
            key: key.to_owned(),
            packed_expert: None,
            inputs,
            outputs,
            candidates,
        });
    }
    ensure!(
        !modules.is_empty(),
        "no quantizable EXL3 modules found under {}",
        source.dir.display()
    );
    modules.sort_by(|a, b| {
        is_output_head(&a.key)
            .cmp(&is_output_head(&b.key))
            .then_with(|| natural_cmp(&a.key, &b.key))
    });
    let quantized: BTreeSet<String> = modules
        .iter()
        .map(|m| format!("{}.weight", m.key))
        .collect();
    let mut plain: Vec<String> = source
        .weight_map
        .keys()
        .filter(|name| !quantized.contains(*name) && !excluded_tensor(name))
        .cloned()
        .collect();
    // An aliased (tied) head is the embedding tensor: never stored twice.
    if source.aliases.contains("lm_head.weight") {
        ensure!(
            !plain.iter().any(|name| name == "lm_head.weight"),
            "a tied head cannot be excluded from quantization (the engine reads the embeddings)"
        );
    }
    plain.sort_by(|a, b| natural_cmp(a, b));
    Ok((modules, plain))
}

fn inkling_widths(
    bits: f64,
    experts: usize,
    top_k: usize,
    hidden: usize,
    intermediate: usize,
) -> Result<Vec<u32>> {
    // Ask the inference path about the actual bank shape and supported widths.
    let (e, k, i, h) = (
        i32::try_from(experts)?,
        i32::try_from(top_k)?,
        i32::try_from(hidden)?,
        i32::try_from(intermediate)?,
    );
    // K7 now decodes through the compatibility kernel. Preserve the existing
    // conversion policy and budgets until that profile is separately qualified.
    let supported: Vec<u32> = (2..=8)
        .filter(|&bits| bits != 7)
        .filter(|&bits| crate::contracts::switch_glu_layout(e, k, i, h, bits as usize).is_some())
        .collect();
    let lower = supported
        .iter()
        .copied()
        .rev()
        .find(|&v| f64::from(v) <= bits)
        .context("unsupported Inkling bank geometry or bit budget")?;
    let upper = supported
        .iter()
        .copied()
        .find(|&v| f64::from(v) >= bits)
        .context("unsupported Inkling bank geometry or bit budget")?;
    Ok(if lower == upper {
        vec![lower]
    } else {
        vec![lower, upper]
    })
}

/// Discover every routed projection by the published stacked-bank layout. Using the
/// config's loop *visits* instead of its physical layers would emit duplicate experts.
fn discover_inkling(source: &Source, options: &Options) -> Result<(Vec<Module>, Vec<String>)> {
    let config: Value = serde_json::from_slice(&std::fs::read(source.dir.join("config.json"))?)?;
    ensure!(
        config["model_type"] == "inkling2_loop",
        "expected the Inkling 2 Mini source"
    );
    let text = &config["text_config"];
    let dimension = |name: &str| -> Result<usize> {
        usize::try_from(
            text[name]
                .as_u64()
                .filter(|&x| x > 0)
                .with_context(|| format!("invalid Inkling text_config.{name}"))?,
        )
        .context("dimension overflow")
    };
    let layers = dimension("num_hidden_layers")?;
    let experts = dimension("n_routed_experts")?;
    let hidden = dimension("hidden_size")?;
    let intermediate = dimension(if text.get("intermediate_size").is_some() {
        "intermediate_size"
    } else {
        "moe_intermediate_size"
    })?;
    let top_k = dimension("num_experts_per_tok")?;
    let widths = inkling_widths(options.bits, experts, top_k, hidden, intermediate)?;
    let tensors: BTreeMap<_, _> = source
        .weight_map
        .keys()
        .map(|name| (name.clone(), source.tensor(name).clone()))
        .collect();
    let mut consumed = BTreeSet::new();
    let mut modules = Vec::new();
    for layer in 0..layers {
        let bank = std::sync::Arc::new(ExpertBank::from_tensors(
            &tensors,
            layer,
            experts,
            hidden,
            intermediate,
        )?);
        let prefix = format!("model.llm.layers.{layer}.mlp.experts");
        for stack in ["w13_weight", "w2_weight"] {
            for suffix in ["", "_scale", "_amax", "_outer_scale_denominator"] {
                consumed.insert(format!("{prefix}.{stack}{suffix}"));
            }
        }
        for expert in 0..experts {
            for projection in [
                ExpertProjection::Gate,
                ExpertProjection::Up,
                ExpertProjection::Down,
            ] {
                let key = format!("{prefix}.{expert}.{}", projection.name());
                ensure!(
                    !excluded_by(&key, &options.exclude),
                    "Inkling runtime requires every routed expert: cannot exclude {key}"
                );
                let (inputs, outputs) = if projection == ExpertProjection::Down {
                    (intermediate, hidden)
                } else {
                    (hidden, intermediate)
                };
                modules.push(Module {
                    key,
                    inputs,
                    outputs,
                    candidates: widths.clone(),
                    packed_expert: Some((bank.clone(), expert, projection)),
                });
            }
        }
    }
    let mut plain = Vec::new();
    for (name, tensor) in &tensors {
        if !consumed.contains(name) {
            ensure!(
                !name.contains(".mlp.experts."),
                "unrecognized packed Inkling expert tensor {name}"
            );
            ensure!(
                matches!(tensor.dtype.as_str(), "BF16" | "F16" | "F32"),
                "unsupported non-expert tensor {name} with dtype {}",
                tensor.dtype
            );
            plain.push(name.clone());
        }
    }
    plain.sort_by(|a, b| natural_cmp(a, b));
    Ok((modules, plain))
}

/// The adapter's checks: a tied LFM2 checkpoint whose projections are all selected.
fn check_lfm2(source: &Source, modules: &[Module], options: &Options) -> Result<()> {
    let config: Value = serde_json::from_slice(&std::fs::read(source.dir.join("config.json"))?)
        .context("invalid config.json")?;
    let tied = config
        .get("tie_word_embeddings")
        .or_else(|| config.get("tie_embedding"));
    let lfm3 = options.family == Family::Lfm3;
    ensure!(
        config.get("model_type") == Some(&json!(if lfm3 { "lfm3" } else { "lfm2" }))
            && truthy(tied),
        "This adapter expects a native {} checkpoint with tied embeddings",
        if lfm3 { "LFM3" } else { "LFM2" }
    );
    let kinds = config
        .get("layer_types")
        .and_then(Value::as_array)
        .context("config.json has no layer_types")?;
    // Attention layers hold q/k/v/o and w1/w2/w3; conv layers in/out and w1/w2/w3.
    // LFM3's per-head `gate_proj` has too few outputs to be quantized.
    let attention =
        |kind: &Value| kind == "full_attention" || (lfm3 && kind == "sliding_attention");
    let mut expected: i64 = kinds
        .iter()
        .map(|kind| if attention(kind) { 7 } else { 5 })
        .sum();
    for name in source.weight_map.keys() {
        // LFM3 counts only the quantized attention projections (not norms or `gate_proj`).
        let attention_linear = |key: &str| {
            if lfm3 {
                [".q_proj", ".k_proj", ".v_proj", ".o_proj"]
                    .iter()
                    .any(|p| key.contains(".self_attn.") && key.ends_with(p))
            } else {
                name.contains(".self_attn.")
            }
        };
        if let Some(key) = name.strip_suffix(".weight")
            && (lfm_projection(key) || attention_linear(key))
            && options.exclude.iter().any(|p| {
                key == p
                    || key
                        .strip_prefix(p.as_str())
                        .is_some_and(|r| r.starts_with('.'))
            })
        {
            expected -= 1;
        }
    }
    ensure!(
        modules.len() as i64 == expected,
        "Incomplete LFM conversion plan: {} linears, expected {expected}",
        modules.len()
    );
    Ok(())
}

/// The `text_config` of a Qwen3.5 checkpoint (or the root config of a text-only one).
fn qwen_text_config(source_dir: &Path) -> Result<Value> {
    let config: Value = serde_json::from_slice(&std::fs::read(source_dir.join("config.json"))?)
        .context("invalid config.json")?;
    ensure!(
        config.get("model_type") == Some(&json!("qwen3_5")),
        "Expected a dense Qwen3.5 checkpoint (model_type qwen3_5)"
    );
    Ok(config.get("text_config").cloned().unwrap_or(config))
}

/// Every Qwen3.5 language-model projection the engine loads, minus exclusions, must be
/// the module set: a partial plan would leave the engine without some quantized layer.
fn check_qwen35(source_dir: &Path, modules: &[Module], options: &Options) -> Result<()> {
    let text = qwen_text_config(source_dir)?;
    let number = |key: &str| {
        text.get(key)
            .and_then(Value::as_u64)
            .with_context(|| format!("config.json has no valid {key}"))
    };
    ensure!(
        text.get("num_experts").and_then(Value::as_u64).unwrap_or(0) == 0,
        "Routed-expert Qwen3.5 checkpoints need the MoE converter"
    );
    let kinds = text
        .get("layer_types")
        .and_then(Value::as_array)
        .context("config.json has no layer_types")?;
    ensure!(
        kinds.len() as u64 == number("num_hidden_layers")? && !kinds.is_empty(),
        "Invalid Qwen3.5 layer configuration"
    );
    // `in_proj_a`/`in_proj_b` have one output per value head; they are quantized only
    // when that count is a multiple of the 128-wide Hadamard block.
    let gates = number("linear_num_value_heads")?.is_multiple_of(HAD as u64);
    let mut expected = BTreeSet::from(["lm_head".to_owned()]);
    for (layer, kind) in kinds.iter().enumerate() {
        let prefix = format!("model.language_model.layers.{layer}.");
        let names: &[&str] = match kind.as_str() {
            Some("linear_attention") if gates => &[
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_a",
                "linear_attn.in_proj_b",
                "linear_attn.out_proj",
            ],
            Some("linear_attention") => &[
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.out_proj",
            ],
            Some("full_attention") => &[
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            ],
            _ => bail!("Unsupported Qwen3.5 layer type: {kind}"),
        };
        expected.extend(names.iter().map(|name| format!("{prefix}{name}")));
        expected.extend(["gate_proj", "up_proj", "down_proj"].map(|w| format!("{prefix}mlp.{w}")));
    }
    expected.retain(|key| !excluded_by(key, &options.exclude));
    let found: BTreeSet<String> = modules.iter().map(|m| m.key.clone()).collect();
    ensure!(
        found == expected,
        "Incomplete Qwen3.5 plan: missing={:?}, extra={:?}",
        expected.difference(&found).take(8).collect::<Vec<_>>(),
        found.difference(&expected).take(8).collect::<Vec<_>>()
    );
    Ok(())
}

/// The former `quantize_lfm25_moe.expected_projections`, minus exclusions, must be the module set.
fn check_lfm2_moe(source: &Source, modules: &[Module], options: &Options) -> Result<()> {
    let config: Value = serde_json::from_slice(&std::fs::read(source.dir.join("config.json"))?)
        .context("invalid config.json")?;
    ensure!(
        config.get("model_type") == Some(&json!("lfm2_moe"))
            && truthy(config.get("tie_word_embeddings")),
        "Expected native lfm2_moe with tied embeddings"
    );
    let number = |key: &str| {
        config
            .get(key)
            .and_then(Value::as_u64)
            .with_context(|| format!("config.json has no valid {key}"))
    };
    let kinds = config
        .get("layer_types")
        .and_then(Value::as_array)
        .context("config.json has no layer_types")?;
    let (layers, dense, experts) = (
        number("num_hidden_layers")?,
        number("num_dense_layers")?,
        number("num_experts")?,
    );
    ensure!(
        kinds.len() as u64 == layers && layers >= 1 && dense <= layers && experts >= 1,
        "Invalid LFM layer/expert configuration"
    );
    let mut expected = BTreeSet::new();
    for (layer, kind) in kinds.iter().enumerate() {
        let prefix = format!("model.layers.{layer}.");
        let names: &[&str] = match kind.as_str() {
            Some("full_attention") => &[
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
            ],
            Some("conv") => &["conv.in_proj", "conv.out_proj"],
            _ => bail!("Unsupported LFM layer type: {kind}"),
        };
        expected.extend(names.iter().map(|name| format!("{prefix}{name}")));
        let mlps: Vec<String> = if (layer as u64) < dense {
            vec![format!("{prefix}feed_forward")]
        } else {
            (0..experts)
                .map(|e| format!("{prefix}feed_forward.experts.{e}"))
                .collect()
        };
        for mlp in mlps {
            expected.extend(["w1", "w2", "w3"].map(|w| format!("{mlp}.{w}")));
        }
    }
    expected.retain(|key| !excluded_by(key, &options.exclude));
    let found: BTreeSet<String> = modules.iter().map(|m| m.key.clone()).collect();
    ensure!(
        found == expected,
        "Incomplete LFM plan: missing={:?}, extra={:?}",
        expected.difference(&found).take(8).collect::<Vec<_>>(),
        found.difference(&expected).take(8).collect::<Vec<_>>()
    );
    Ok(())
}

/// `key == prefix or key.startswith(prefix + ".")` for one of `prefixes`.
fn excluded_by(key: &str, prefixes: &[String]) -> bool {
    prefixes.iter().any(|p| {
        key == p
            || key
                .strip_prefix(p.as_str())
                .is_some_and(|r| r.starts_with('.'))
    })
}

/// Calibration rows: a safetensors map, or a folder of `<module>.npy` files.
enum Calibration {
    File(BTreeMap<String, TensorInfo>),
    Folder(BTreeMap<String, PathBuf>),
}

impl Calibration {
    fn open(path: &Path) -> Result<Self> {
        if !path.is_dir() {
            return calibration(path).map(Self::File);
        }
        let mut files = BTreeMap::new();
        for entry in std::fs::read_dir(path)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "npy") {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .context("non UTF-8 calibration file name")?
                    .to_owned();
                files.insert(stem, path);
            }
        }
        ensure!(
            !files.is_empty(),
            "{} does not contain any calibration activation arrays",
            path.display()
        );
        Ok(Self::Folder(files))
    }

    /// `(rows, features)` of one module's matrix, if present.
    fn shape(&self, key: &str) -> Result<Option<(usize, usize)>> {
        let shape = match self {
            Self::File(map) => map.get(key).map(|info| info.shape.clone()),
            Self::Folder(files) => match files.get(key) {
                Some(path) => Some(crate::convert_io::read_npy_header(path)?.shape),
                None => None,
            },
        };
        let Some(shape) = shape else {
            return Ok(None);
        };
        ensure!(
            shape.len() == 2 && shape[0] > 0,
            "expected 2D calibration activations for {key}, got {shape:?}"
        );
        Ok(Some((shape[0], shape[1])))
    }

    /// The module's rows as FP32, finite.
    fn rows(&self, key: &str) -> Result<Vec<f32>> {
        let values = match self {
            Self::File(map) => read_f32(&map[key])?,
            Self::Folder(files) => crate::convert_io::read_npy_f32(&files[key])?.1,
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "calibration activations contain non-finite values"
        );
        Ok(values)
    }
}

/// One output tensor: name, safetensors dtype, shape and where its bytes come from.
struct Entry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: u64,
    payload: Payload,
}

enum Payload {
    /// A slice of a staged candidate file.
    Staged(PathBuf, u64),
    /// A source tensor converted to FP16.
    Plain(String),
    /// A source tensor copied as is, including BF16 route weights and FP32 controllers.
    Raw(String),
    /// A little-endian 32-bit scalar.
    Scalar(u32),
}

fn numpy_dtype(dtype: &str) -> &'static str {
    match dtype {
        "U16" => "uint16",
        "F16" => "float16",
        "F32" => "float32",
        "BF16" => "bfloat16",
        _ => "int32",
    }
}

/// The safetensors dtype order (`Dtype` enum) that `serialize` sorts by, descending.
fn dtype_rank(dtype: &str) -> u32 {
    match dtype {
        "U16" => 10,
        "F16" => 11,
        "F32" => 15,
        "BF16" => 12,
        _ => 13,
    }
}

/// `safetensors.numpy.save_file` byte layout (0.8.0): no metadata, tensors sorted by
/// dtype (descending) then name, header padded with spaces to 8 bytes.
fn write_shard(path: &Path, entries: &mut [&Entry], source: &Source) -> Result<u64> {
    entries.sort_by(|a, b| {
        dtype_rank(b.dtype)
            .cmp(&dtype_rank(a.dtype))
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut header = String::from("{");
    let mut offset = 0u64;
    for (index, entry) in entries.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        let shape = entry
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header += &format!(
            "{}:{{\"dtype\":\"{}\",\"shape\":[{shape}],\"data_offsets\":[{offset},{}]}}",
            serde_json::to_string(&entry.name)?,
            entry.dtype,
            offset + entry.bytes
        );
        offset += entry.bytes;
    }
    header.push('}');
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut out = BufWriter::new(File::create_new(path)?);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for entry in entries.iter() {
        let data = match &entry.payload {
            Payload::Staged(file, start) => {
                let mut file = File::open(file)?;
                file.seek(SeekFrom::Start(*start))?;
                let mut data = vec![0u8; usize::try_from(entry.bytes)?];
                file.read_exact(&mut data)?;
                data
            }
            Payload::Plain(name) => plain_f16(source.tensor(name))?,
            Payload::Raw(name) => {
                // The original Inkling embedding/head can approach a gigabyte each.
                // Copy in bounded chunks from the inode whose header was inspected.
                use std::os::unix::fs::FileExt;
                let info = source.tensor(name);
                let (file, start) = info.source()?;
                ensure!(
                    info.data_offsets[1] - info.data_offsets[0] == entry.bytes,
                    "invalid raw size for {name}"
                );
                let mut chunk = vec![0u8; 64 * 1024];
                let mut written = 0;
                while written < entry.bytes {
                    let len = (entry.bytes - written).min(chunk.len() as u64) as usize;
                    file.read_exact_at(&mut chunk[..len], start + written)?;
                    out.write_all(&chunk[..len])?;
                    written += len as u64;
                }
                continue;
            }
            Payload::Scalar(value) => value.to_le_bytes().to_vec(),
        };
        ensure!(
            data.len() as u64 == entry.bytes,
            "{} has an unexpected size",
            entry.name
        );
        out.write_all(&data)?;
    }
    let file = out.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;
    Ok(8 + header.len() as u64 + offset)
}

fn codebook_name(codebook: Codebook) -> &'static str {
    match codebook {
        Codebook::Mcg => "mcg",
        Codebook::Mul1 => "mul1",
        Codebook::Default => "3inst",
    }
}

/// `json.dumps(value, indent=2, sort_keys=True)`.
fn python_json(value: &Value) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec_pretty(value)?)
}

/// Calibration rows of every module, validated like `load_calibration_activations_map`.
fn calibration(path: &Path) -> Result<BTreeMap<String, TensorInfo>> {
    let map = checkpoint::read_header(path)?;
    ensure!(
        !map.is_empty(),
        "{} does not contain any calibration activation arrays",
        path.display()
    );
    for (key, info) in &map {
        ensure!(
            !key.is_empty(),
            "calibration map contains an empty module key"
        );
        ensure!(
            info.shape.len() == 2 && info.shape[0] > 0,
            "calibration activations for {key} must be a non-empty matrix"
        );
        ensure!(
            read_f32(info)?.iter().all(|v| v.is_finite()),
            "calibration activations for {key} contain non-finite values"
        );
    }
    Ok(map)
}

/// The source checkpoint, and whether its tied Qwen3.5 head is quantized from the
/// embeddings: then `lm_head.weight` names the embedding tensor for discovery,
/// measurement and the plan, while the embeddings themselves stay a plain tensor.
fn open_source(source_dir: &Path, options: &Options) -> Result<(Source, bool)> {
    let mut source = Source::open(source_dir, options.family)?;
    let tied = options.family == Family::Qwen35
        && truthy(qwen_text_config(source_dir)?.get("tie_word_embeddings"))
        && !source.weight_map.contains_key("lm_head.weight");
    if tied {
        source.alias("lm_head.weight", QWEN_EMBEDDINGS)?;
    }
    Ok((source, tied))
}

/// `convert-model`: publish the bundle at `destination` atomically.
pub fn run(
    source_dir: &Path,
    destination: &Path,
    calibration_path: &Path,
    options: &Options,
) -> Result<()> {
    ensure!(
        options.bits.is_finite() && (2.0..=8.0).contains(&options.bits),
        "--bits must be in [2, 8] (K=1 is not supported)"
    );
    ensure!(
        (2..=8).contains(&options.head_bits),
        "--head-bits must be in [2, 8]"
    );
    ensure!(
        options.shard_size_gb.is_finite() && options.shard_size_gb > 0.0,
        "--shard-size-gb must be positive"
    );
    ensure!(
        !destination.try_exists()?,
        "output directory already exists"
    );
    if options.family == Family::QwenFlash {
        return flash_export::run(source_dir, destination, calibration_path, options);
    }
    let (source, tied_head) = open_source(source_dir, options)?;
    ensure!(
        options.family.moe() || !source.weight_map.keys().any(|k| k.contains(".experts.")),
        "routed experts need a compatible MoE family"
    );
    let (modules, plain) = discover(&source, options)?;
    match options.family {
        Family::Generic | Family::Inkling | Family::QwenFlash => {}
        Family::Qwen35 => check_qwen35(source_dir, &modules, options)?,
        Family::Lfm2 | Family::Lfm3 => check_lfm2(&source, &modules, options)?,
        Family::Lfm2Moe => check_lfm2_moe(&source, &modules, options)?,
        Family::Ling => {
            let config: Value =
                serde_json::from_slice(&std::fs::read(source_dir.join("config.json"))?)?;
            ensure!(
                config.get("model_type") == Some(&json!("bailing_hybrid")),
                "Expected Ling/Bailing hybrid source"
            );
        }
    }
    let activations = Calibration::open(calibration_path)?;
    for module in &modules {
        let (_, features) = activations
            .shape(&module.key)?
            .with_context(|| format!("no calibration activations for {}", module.key))?;
        ensure!(
            features == module.inputs,
            "calibration activations feature dim {features} != expected {} for {}",
            module.inputs,
            module.key
        );
        crate::quantize::ldlq_plan(
            u32::try_from(module.inputs)?,
            u32::try_from(module.outputs)?,
            u32::try_from(options.buf_rows)?,
            u32::try_from(options.feedback_rows)?,
        )
        .with_context(|| format!("{} exceeds the LDLQ limits", module.key))?;
    }
    let heads = modules.iter().any(|m| is_output_head(&m.key));
    let rounded = options.bits.round_ties_even();
    // `_fixed_uniform_bits`: measurement cannot change a strictly uniform plan.
    let fixed_uniform = (options.bits - rounded).abs() <= 1e-9
        && modules
            .iter()
            .filter(|m| !is_output_head(&m.key))
            .all(|m| m.candidates == [rounded as u32])
        && (!heads || options.head_bits == rounded as u32);

    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let work = tempfile::Builder::new()
        .prefix(".mlxl3-convert-work-")
        .tempdir_in(parent)?;
    let (cancelled, signals) = crate::quantize::cancellation_flag()?;
    let measured = objc::rc::autoreleasepool(|| {
        measure(
            &source,
            &modules,
            &activations,
            options,
            fixed_uniform,
            work.path(),
            &cancelled,
        )
    });
    for signal in signals {
        signal_hook::low_level::unregister(signal);
    }
    let (measured, records) = measured?;
    // Record order: sorted by module then K, per group of 32 modules for the MoE adapters.
    let group = if options.family.moe() {
        32
    } else {
        modules.len()
    };
    let mut candidates = Vec::new();
    for chunk in modules.chunks(group) {
        let names: BTreeSet<&str> = chunk.iter().map(|m| m.key.as_str()).collect();
        let mut part: Vec<Candidate> = measured
            .iter()
            .filter(|c| names.contains(c.module.as_str()))
            .cloned()
            .collect();
        part.sort_by(|a, b| a.module.cmp(&b.module).then(a.k.cmp(&b.k)));
        candidates.extend(part);
    }
    let fixed: BTreeMap<String, u32> = modules
        .iter()
        .filter(|m| is_output_head(&m.key))
        .map(|m| (m.key.clone(), options.head_bits))
        .collect();
    let plan = if fixed_uniform {
        json!({
            "mode": "fixed_uniform",
            "average_bits": rounded,
            "bit_plan": modules.iter().map(|m| (m.key.clone(), json!(rounded as u32))).collect::<Map<_, _>>(),
        })
    } else {
        allocate(&candidates, options.bits, &fixed, options.family)?
    };
    let bit_plan: BTreeMap<String, u32> = serde_json::from_value(plan["bit_plan"].clone())?;

    // Output tensors: the winning trellises and scales, markers, then FP16 plain tensors.
    let (mcg, mul1) = match options.codebook {
        Codebook::Mcg => (true, false),
        Codebook::Mul1 => (false, true),
        Codebook::Default => (false, false),
    };
    let mut entries: Vec<Entry> = Vec::new();
    let mut storage = Map::new();
    for (position, module) in modules.iter().enumerate() {
        let k = bit_plan[&module.key] as usize;
        let staged = work.path().join(format!("{position}.k{k}"));
        let words = module.inputs / 16 * (module.outputs / 16) * 16 * k;
        let mut tensors = vec![
            Entry {
                name: format!("{}.trellis", module.key),
                dtype: "U16",
                shape: vec![module.inputs / 16, module.outputs / 16, 16 * k],
                bytes: words as u64 * 2,
                payload: Payload::Staged(staged.clone(), 0),
            },
            Entry {
                name: format!("{}.suh", module.key),
                dtype: "F16",
                shape: vec![module.inputs],
                bytes: module.inputs as u64 * 2,
                payload: Payload::Staged(staged.clone(), words as u64 * 2),
            },
            Entry {
                name: format!("{}.svh", module.key),
                dtype: "F16",
                shape: vec![module.outputs],
                bytes: module.outputs as u64 * 2,
                payload: Payload::Staged(staged, (words + module.inputs) as u64 * 2),
            },
        ];
        if options.family.markers() {
            for (name, enabled, value) in [
                ("mcg", mcg, MCG_MULTIPLIER),
                ("mul1", mul1, MUL1_MULTIPLIER),
            ] {
                if enabled {
                    tensors.push(Entry {
                        name: format!("{}.{name}", module.key),
                        dtype: "I32",
                        shape: Vec::new(),
                        bytes: 4,
                        payload: Payload::Scalar(value),
                    });
                }
            }
        }
        let stored: Map<String, Value> = tensors
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    json!({"dtype": numpy_dtype(t.dtype), "shape": t.shape, "n_bytes": t.bytes}),
                )
            })
            .collect();
        storage.insert(
            module.key.clone(),
            json!({
                "quant_format": "exl3",
                "bits_per_weight": k as f64,
                "mcg_multiplier": mcg,
                "mul1_multiplier": mul1,
                "stored_tensors": stored,
            }),
        );
        entries.extend(tensors);
    }
    for name in &plain {
        let info = source.tensor(name);
        let count: usize = info.shape.iter().product();
        // The MoE adapters keep FP32 source tensors (router, biases) in FP32.
        let dtype = match (info.dtype.as_str(), options.family) {
            ("BF16", Family::Inkling) => "BF16",
            ("F32", family) if family.moe() => "F32",
            _ => "F16",
        };
        let raw = options.family == Family::Inkling || dtype == "F32";
        let entry = Entry {
            name: name.clone(),
            dtype,
            shape: info.shape.clone(),
            bytes: count as u64 * if dtype == "F32" { 4 } else { 2 },
            payload: if raw {
                Payload::Raw(name.clone())
            } else {
                Payload::Plain(name.clone())
            },
        };
        let key = name.strip_suffix(".weight").unwrap_or(name).to_owned();
        ensure!(
            !storage.contains_key(&key),
            "plain tensor {name} collides with storage key {key}"
        );
        storage.insert(
            key,
            json!({"stored_tensors": {name.clone(): {"dtype": numpy_dtype(entry.dtype), "shape": entry.shape, "n_bytes": entry.bytes}}}),
        );
        entries.push(entry);
    }
    let names: BTreeSet<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    ensure!(
        names.len() == entries.len(),
        "duplicate output tensor names"
    );

    // `finalize_bundle`: natural order, greedy size-bounded shards.
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by(|&a, &b| natural_cmp(&entries[a].name, &entries[b].name));
    let max_bytes = (options.shard_size_gb * 1_073_741_824.0) as u64;
    let mut shards: Vec<Vec<usize>> = vec![Vec::new()];
    let mut current = 0u64;
    for index in order {
        let size = entries[index].bytes;
        if !shards.last().is_some_and(Vec::is_empty) && current + size > max_bytes {
            shards.push(Vec::new());
            current = 0;
        }
        shards.last_mut().context("no shard")?.push(index);
        current += size;
    }
    let stage = tempfile::Builder::new()
        .prefix(".mlxl3-convert-")
        .tempdir_in(parent)?;
    let mut weight_map = Map::new();
    let mut total_size = 0u64;
    let mut shard_names = Vec::new();
    for (number, members) in shards.iter().enumerate() {
        let name = format!("model-{:05}-of-{:05}.safetensors", number + 1, shards.len());
        let mut refs: Vec<&Entry> = members.iter().map(|&i| &entries[i]).collect();
        total_size += write_shard(&stage.path().join(&name), &mut refs, &source)?;
        for entry in refs {
            weight_map.insert(entry.name.clone(), json!(name));
        }
        shard_names.push(name);
        ensure!(
            !cancelled.load(atomic::Ordering::Relaxed),
            "conversion cancelled"
        );
    }
    std::fs::write(
        stage.path().join("model.safetensors.index.json"),
        python_json(&json!({"metadata": {"total_size": total_size}, "weight_map": weight_map}))?,
    )?;
    let mut quantization = if options.family == Family::Qwen35 {
        // ExLlamaV3's summary fields, so hubs and loaders can read the format at a glance.
        json!({
            "quant_method": "exl3",
            "bits": options.bits,
            "head_bits": options.head_bits,
            "codebook": codebook_name(options.codebook),
            "converter": "mlxl3 convert-model",
            "tensor_storage": storage,
        })
    } else {
        json!({"quant_method": "exl3", "tensor_storage": storage})
    };
    if options.family == Family::Inkling {
        quantization["bits"] = plan
            .get("average_bits")
            .cloned()
            .unwrap_or(json!(options.bits));
    }
    std::fs::write(
        stage.path().join("quantization_config.json"),
        if options.family == Family::Ling {
            // Ling re-reads the sorted file and appends `bits`, unsorted, with a newline.
            let mut ordered = convert_io::from_value(&quantization);
            if let Json::Object(members) = &mut ordered {
                members.push(("bits".to_owned(), Json::Float(options.bits)));
            }
            (convert_io::python_dumps(&ordered)? + "\n").into_bytes()
        } else {
            python_json(&quantization)?
        },
    )?;
    let mut copied = Vec::new();
    let license = matches!(
        options.family,
        Family::Lfm2 | Family::Lfm3 | Family::Lfm2Moe | Family::Qwen35 | Family::Inkling
    )
    .then_some("LICENSE");
    let inkling_assets: &[&str] = if options.family == Family::Inkling {
        &[
            "mtp.safetensors",
            "processor_config.json",
            "special_tokens_map.json",
        ]
    } else {
        &[]
    };
    for name in ASSETS
        .iter()
        .copied()
        .chain(license)
        .chain(inkling_assets.iter().copied())
    {
        let path = source_dir.join(name);
        if path.is_file() {
            std::fs::copy(&path, stage.path().join(name))?;
            copied.push(name);
        }
    }
    if options.family == Family::Inkling {
        // Keep the architecture and tokenizer configuration; its source ModelOpt
        // recipe no longer describes the exported routed experts.
        let config_path = stage.path().join("config.json");
        let mut config: Value = serde_json::from_slice(&std::fs::read(&config_path)?)?;
        config
            .as_object_mut()
            .context("invalid Inkling config")?
            .remove("quantization_config");
        std::fs::write(config_path, python_json(&config)?)?;
    }
    if options.family == Family::Ling {
        // Native MLX architecture: `config.json` without `auto_map`, in source key order.
        let mut config =
            convert_io::parse_json(&std::fs::read_to_string(source_dir.join("config.json"))?)?;
        let Json::Object(members) = &mut config else {
            bail!("config.json must be an object");
        };
        members.retain(|(key, _)| key != "auto_map");
        std::fs::write(
            stage.path().join("config.json"),
            convert_io::python_dumps(&config)? + "\n",
        )?;
    }
    let report = json!({
        "schema": 1,
        "status": "complete",
        "converter": {
            "name": "mlxl3 convert-model",
            "engine_version": env!("CARGO_PKG_VERSION"),
            "commit": env!("MLXL3_BUILD_REVISION"),
        },
        "family": options.family.name(),
        "bits": options.bits,
        "head_bits": options.head_bits,
        "codebook": options.codebook as u32,
        "sigma_reg": options.sigma_reg,
        "buf_rows": options.buf_rows,
        "feedback_rows": options.feedback_rows,
        "exclude": options.exclude,
        "modules": modules.iter().map(|m| m.key.clone()).collect::<Vec<_>>(),
        "plain_tensors": plain.len(),
        "plan": plan,
        "measurements": records,
        "shards": shard_names,
        "total_size": total_size,
        "assets": copied,
    });
    let mut report = report;
    if options.family == Family::Qwen35 {
        report["tied_head_from_embeddings"] = json!(tied_head);
    }
    std::fs::write(
        stage.path().join("mlxl3_convert_report.json"),
        python_json(&report)?,
    )?;
    crate::quantize::publish_directory(stage.path(), destination)?;
    let _ = stage.keep();
    println!(
        "{}",
        json!({"status": "complete", "modules": modules.len(), "shards": shards.len(), "total_size": total_size, "average_bits": plan.get("average_bits")})
    );
    Ok(())
}

/// A fixed plan intentionally skips measurement. A measured Inkling bank must have
/// a finite error for every member, otherwise comparing its grouped candidates is invalid.
fn candidate_score(stats: &Value, family: Family, measured: bool) -> Result<Option<f64>> {
    if !measured {
        return Ok(None);
    }
    let score = stats["output_rel_rms"]
        .as_f64()
        .filter(|x| x.is_finite() && *x >= 0.0);
    ensure!(
        family != Family::Inkling || score.is_some(),
        "missing or invalid relative RMS measurement"
    );
    Ok(score)
}

/// Quantize every candidate, staging `packed ++ suh ++ svh` per `(module, K)`.
fn measure(
    source: &Source,
    modules: &[Module],
    activations: &Calibration,
    options: &Options,
    fixed_uniform: bool,
    work: &Path,
    cancelled: &AtomicBool,
) -> Result<(Vec<Candidate>, Vec<Value>)> {
    let mut engine = LdlqEngine::new()?;
    let total: usize = if fixed_uniform {
        modules.len()
    } else {
        modules.iter().map(|m| m.candidates.len()).sum()
    };
    let mut candidates = Vec::new();
    let mut records = Vec::new();
    let mut index = 0;
    for (position, module) in modules.iter().enumerate() {
        let weight = match &module.packed_expert {
            Some((bank, expert, projection)) => bank
                .read(*expert, *projection)
                .with_context(|| format!("reading {}", module.key))?,
            None => read_f32(source.tensor(&format!("{}.weight", module.key)))?,
        };
        let (activation_rows, _) = activations
            .shape(&module.key)?
            .context("calibration disappeared")?;
        let rows = activations
            .rows(&module.key)
            .with_context(|| format!("calibration activations for {}", module.key))?;
        let ks = if fixed_uniform {
            vec![options.bits.round_ties_even() as u32]
        } else {
            module.candidates.clone()
        };
        for k in ks {
            index += 1;
            ensure!(
                !cancelled.load(atomic::Ordering::Relaxed),
                "conversion cancelled"
            );
            let result = objc::rc::autoreleasepool(|| {
                convert_module::quantize(
                    &mut engine,
                    &Request {
                        source: &weight,
                        inputs: module.inputs,
                        outputs: module.outputs,
                        activations: &rows,
                        activation_rows,
                        k,
                        codebook: options.codebook,
                        seed: 0,
                        sigma_reg: options.sigma_reg,
                        shrinkage: 0.0,
                        buf_rows: options.buf_rows,
                        feedback_rows: options.feedback_rows,
                        scratch_bytes: options.scratch_bytes,
                        global_scale: true,
                        metrics: !fixed_uniform,
                    },
                    cancelled,
                )
            })
            .with_context(|| format!("quantizing {} at K={k}", module.key))?;
            let mut out = BufWriter::new(File::create_new(work.join(format!("{position}.k{k}")))?);
            for word in &result.packed {
                out.write_all(&word.to_le_bytes())?;
            }
            for value in result.suh.iter().chain(&result.svh) {
                out.write_all(&half::f16::from_f32(*value).to_le_bytes())?;
            }
            out.flush()?;
            let score = candidate_score(&result.report["stats"], options.family, !fixed_uniform)
                .with_context(|| format!("{} K={k}", module.key))?;
            if fixed_uniform {
                eprintln!(
                    "[convert] {index:03}/{total:03} {} K={k} output_rel_rms=not measured",
                    module.key
                );
            } else {
                let score = score.unwrap_or(f64::INFINITY);
                eprintln!(
                    "[convert] {index:03}/{total:03} {} K={k} output_rel_rms={score:.6}",
                    module.key
                );
                candidates.push(Candidate {
                    module: module.key.clone(),
                    k,
                    score,
                    weight: (module.inputs * module.outputs) as u64,
                });
            }
            records.push(
                json!({"module": module.key, "k": k, "score": score, "report": result.report}),
            );
        }
    }
    Ok((candidates, records))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_sum_is_compensated() {
        // Values from CPython 3.12: `sum([1e16, 1.0, -1e16])`, `sum([0.1] * 10)`.
        assert_eq!(python_sum([1e16, 1.0, -1e16]), 1.0);
        assert_eq!(python_sum([0.1; 10]), 1.0);
        assert_eq!(python_sum([-0.0]), 0.0);
        assert!(python_sum([-0.0]).is_sign_positive());
        assert_eq!(python_sum([f64::INFINITY, 1.0]), f64::INFINITY);
        assert_eq!(python_sum(std::iter::empty()), 0.0);
    }

    #[test]
    fn natural_order_matches_python_tuples() {
        let mut names = vec![
            "model.layers.10.mlp.up_proj.weight",
            "model.layers.2.mlp.up_proj.weight",
            "model.layers.2.mlp.down_proj.weight",
            "lm_head.weight",
            "model.layers.02.x",
            "model.layers.2.x",
            "a1",
            "a",
            "1a",
        ];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(
            names,
            [
                "1a",
                "a",
                "a1",
                "lm_head.weight",
                "model.layers.2.mlp.down_proj.weight",
                "model.layers.2.mlp.up_proj.weight",
                // Equal tuples (`02` and `2`) keep the sorted-key order.
                "model.layers.02.x",
                "model.layers.2.x",
                "model.layers.10.mlp.up_proj.weight",
            ]
        );
    }

    #[test]
    fn module_rules_follow_the_converter() {
        assert!(generic_linear("model.layers.0.self_attn.q_proj"));
        assert!(generic_linear("lm_head"));
        assert!(!generic_linear("model.embed_tokens"));
        assert!(!generic_linear("model.layers.0.mlp.gate"));
        assert!(!generic_linear("model.layers.0.conv.in_proj"));
        assert!(lfm_projection("model.layers.12.conv.in_proj"));
        assert!(lfm_projection("model.layers.0.feed_forward.w2"));
        assert!(!lfm_projection("model.layers.x.feed_forward.w2"));
        assert!(!lfm_projection("model.layers.0.feed_forward.w4"));
        assert!(excluded_tensor("model.mtp.fc.weight"));
        assert!(!excluded_tensor("model.mtpx.fc.weight"));
        assert_eq!(
            sibling("model.layers.3.self_attn.k_proj", Family::Generic).as_deref(),
            Some("model.layers.3.self_attn._qkv")
        );
        assert_eq!(
            sibling("model.layers.3.feed_forward.w3", Family::Lfm2).as_deref(),
            Some("model.layers.3.feed_forward._w1w3")
        );
        assert_eq!(
            sibling("model.layers.3.feed_forward.w3", Family::Generic),
            None
        );
        assert_eq!(
            sibling("model.layers.3.feed_forward.w2", Family::Lfm2),
            None
        );
        assert_eq!(candidate_bits(4.5), [4, 5]);
        assert_eq!(candidate_bits(4.0), [4]);
        assert_eq!(candidate_bits(4.000_000_000_1), [4]);
    }

    fn candidate(module: &str, k: u32, score: f64, weight: u64) -> Candidate {
        Candidate {
            module: module.to_owned(),
            k,
            score,
            weight,
        }
    }

    #[test]
    fn allocation_upgrades_siblings_together_within_budget() {
        let mut list = Vec::new();
        for (module, low, high) in [
            ("m.layers.0.self_attn.q_proj", 0.30, 0.10),
            ("m.layers.0.self_attn.k_proj", 0.20, 0.19),
            ("m.layers.0.mlp.down_proj", 0.25, 0.20),
        ] {
            list.push(candidate(module, 4, low, 100));
            list.push(candidate(module, 5, high, 100));
        }
        list.push(candidate("lm_head", 6, 0.05, 100));
        let fixed = BTreeMap::from([("lm_head".to_owned(), 6)]);
        // Budget: 4.75 * 400 = 1900 weighted bits; baseline 4*300 + 600 = 1800.
        let plan = allocate(&list, 4.75, &fixed, Family::Generic).unwrap();
        // q/k cost 200 together (ratio 0.105), down costs 100 (ratio 0.05): only q/k fits?
        // q/k: 1800 + 200 = 2000 > 1900, so the down projection is upgraded instead.
        assert_eq!(plan["bit_plan"]["m.layers.0.mlp.down_proj"], 5);
        assert_eq!(plan["bit_plan"]["m.layers.0.self_attn.q_proj"], 4);
        assert_eq!(plan["bit_plan"]["m.layers.0.self_attn.k_proj"], 4);
        assert_eq!(plan["bit_plan"]["lm_head"], 6);
        assert_eq!(plan["spent_weighted_bits"], 1900);
        let wide = allocate(&list, 5.5, &fixed, Family::Generic).unwrap();
        assert_eq!(wide["spent_weighted_bits"], 2100);
        assert_eq!(wide["bit_plan"]["m.layers.0.self_attn.k_proj"], 5);
        // A fixed head without its candidate is refused.
        let missing = BTreeMap::from([("lm_head".to_owned(), 5)]);
        assert!(allocate(&list, 4.75, &missing, Family::Generic).is_err());
    }

    #[test]
    fn inkling_budget_keeps_each_stacked_bank_uniform() {
        let mut candidates = Vec::new();
        for expert in 0..3 {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("model.llm.layers.0.mlp.experts.{expert}.{proj}");
                // At K4, the single highest-scoring upgrade is an individual gate.
                // The only legal upgrade that fits the budget is every down together.
                let error = if expert == 1 && proj == "gate_proj" {
                    10.
                } else {
                    1.
                };
                candidates.push(candidate(&name, 3, error, 128));
                candidates.push(candidate(&name, 4, 0.1, 128));
            }
        }
        let plan = allocate(&candidates, 10. / 3., &BTreeMap::new(), Family::Inkling).unwrap();
        for expert in 0..3 {
            for (name, k) in [("gate_proj", 3), ("up_proj", 3), ("down_proj", 4)] {
                assert_eq!(
                    plan["bit_plan"][format!("model.llm.layers.0.mlp.experts.{expert}.{name}")],
                    k
                );
            }
        }
        assert_eq!(plan["spent_weighted_bits"], 3840);
    }

    #[test]
    fn missing_inkling_errors_are_allowed_only_when_measurement_was_skipped() {
        for stats in [
            Value::Null,
            json!({"output_rel_rms":f64::NAN}),
            json!({"output_rel_rms":-1}),
            json!({"output_rel_rms":"inf"}),
        ] {
            assert!(candidate_score(&stats, Family::Inkling, true).is_err());
            assert_eq!(
                candidate_score(&stats, Family::Inkling, false).unwrap(),
                None
            );
        }
        assert_eq!(
            candidate_score(&json!({"output_rel_rms":0.0}), Family::Inkling, true).unwrap(),
            Some(0.0)
        );
    }

    #[test]
    fn inkling_candidate_widths_can_always_be_opened_by_the_runtime() {
        for (target, ks) in [
            (2.0, vec![2]),
            (3.33, vec![3, 4]),
            (6.0, vec![6]),
            (6.5, vec![6, 8]),
            (7., vec![6, 8]),
            (7.5, vec![6, 8]),
            (8., vec![8]),
        ] {
            assert_eq!(inkling_widths(target, 128, 8, 2304, 1152).unwrap(), ks);
        }
        assert!(inkling_widths(3., 1, 2, 128, 128).is_err());
        assert!(inkling_widths(3., 2, 2, 64, 128).is_err());
    }

    #[test]
    fn inkling_indexes_cannot_silently_drop_plain_tensors() {
        let root = tempfile::tempdir().unwrap();
        synthetic(
            root.path(),
            json!({}),
            &[("norm.weight", vec![128]), ("gate.bias", vec![2])],
        );
        let index = root.path().join("model.safetensors.index.json");
        std::fs::write(
            &index,
            json!({"weight_map":{"norm.weight":"model.safetensors"}}).to_string(),
        )
        .unwrap();
        assert!(Source::open(root.path(), Family::Inkling).is_err());
        std::fs::write(&index, json!({"weight_map":{"norm.weight":"model.safetensors", "gate.bias":"model.safetensors"}}).to_string()).unwrap();
        assert!(Source::open(root.path(), Family::Inkling).is_ok());
        std::fs::copy(
            root.path().join("model.safetensors"),
            root.path().join("mtp.safetensors"),
        )
        .unwrap();
        assert!(Source::open(root.path(), Family::Inkling).is_ok());
        std::fs::copy(
            root.path().join("model.safetensors"),
            root.path().join("unindexed.safetensors"),
        )
        .unwrap();
        assert!(Source::open(root.path(), Family::Inkling).is_err());
    }

    /// A zero-filled BF16 checkpoint with the given tensor shapes.
    fn synthetic(dir: &Path, config: Value, tensors: &[(&str, Vec<usize>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape) in tensors {
            let bytes = shape.iter().product::<usize>() * 2;
            header.insert(
                (*name).to_owned(),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + bytes]}),
            );
            offset += bytes;
        }
        let mut text = serde_json::to_vec(&header).unwrap();
        while !text.len().is_multiple_of(8) {
            text.push(b' ');
        }
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&text);
        file.resize(file.len() + offset, 0);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    }

    #[test]
    fn lfm3_counts_sliding_attention_and_skips_the_head_gate() {
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = vec![
            ("model.embed_tokens.weight", vec![256, 128]),
            ("model.embedding_norm.weight", vec![128]),
            ("model.layers.0.conv.in_proj.weight", vec![384, 128]),
            ("model.layers.0.conv.out_proj.weight", vec![128, 128]),
            ("model.layers.0.conv.conv.weight", vec![128, 1, 7]),
            ("model.layers.1.self_attn.q_proj.weight", vec![128, 128]),
            ("model.layers.1.self_attn.k_proj.weight", vec![128, 128]),
            ("model.layers.1.self_attn.v_proj.weight", vec![128, 128]),
            ("model.layers.1.self_attn.o_proj.weight", vec![128, 128]),
            ("model.layers.1.self_attn.gate_proj.weight", vec![2, 128]),
            ("model.layers.1.self_attn.q_norm.weight", vec![64]),
            ("model.layers.1.self_attn.k_norm.weight", vec![64]),
        ];
        for layer in ["0", "1"] {
            for (name, shape) in [("w1", [256, 128]), ("w3", [256, 128]), ("w2", [128, 256])] {
                let key: &'static str =
                    format!("model.layers.{layer}.feed_forward.{name}.weight").leak();
                tensors.push((key, shape.to_vec()));
            }
        }
        let config = |model_type: &str| {
            json!({
                "model_type": model_type,
                "tie_word_embeddings": true,
                "layer_types": ["conv", "sliding_attention"],
            })
        };
        synthetic(dir.path(), config("lfm3"), &tensors);
        let source = Source::open(dir.path(), Family::Lfm2).unwrap();
        let options = |family, exclude: &[&str]| Options {
            bits: 4.5,
            head_bits: 6,
            codebook: Codebook::Mcg,
            family,
            shard_size_gb: 5.0,
            sigma_reg: 0.025,
            buf_rows: 128,
            feedback_rows: 16,
            scratch_bytes: 1 << 20,
            exclude: exclude.iter().map(|p| (*p).to_owned()).collect(),
        };
        // Conv layer: in/out + w1/w2/w3; sliding attention layer: q/k/v/o + w1/w2/w3.
        let lfm3 = options(Family::Lfm3, &[]);
        let (modules, _) = discover(&source, &lfm3).unwrap();
        assert_eq!(modules.len(), 12);
        assert!(!modules.iter().any(|m| m.key.ends_with("gate_proj")));
        check_lfm2(&source, &modules, &lfm3).unwrap();
        // Excluding the whole attention block removes four modules, not the gate or norms.
        let excluded = options(Family::Lfm3, &["model.layers.1.self_attn"]);
        let (modules, _) = discover(&source, &excluded).unwrap();
        assert_eq!(modules.len(), 8);
        check_lfm2(&source, &modules, &excluded).unwrap();
        // The LFM2 family still refuses LFM3, and LFM3 refuses LFM2.
        let lfm2 = options(Family::Lfm2, &[]);
        let (modules, _) = discover(&source, &lfm2).unwrap();
        assert!(check_lfm2(&source, &modules, &lfm2).is_err());
        let other = tempfile::tempdir().unwrap();
        synthetic(other.path(), config("lfm2"), &tensors);
        let source = Source::open(other.path(), Family::Lfm3).unwrap();
        let (modules, _) = discover(&source, &lfm3).unwrap();
        assert!(check_lfm2(&source, &modules, &lfm3).is_err());
        assert_eq!(Family::parse("lfm3").unwrap().name(), "lfm3");
    }

    /// A two-layer Qwen3.5 (one Gated DeltaNet, one full attention layer) with a
    /// vision tower and an MTP head, tied or not.
    fn qwen_source(dir: &Path, tied: bool, value_heads: usize) -> Vec<(&'static str, Vec<usize>)> {
        let mut tensors: Vec<(&'static str, Vec<usize>)> = vec![
            ("model.language_model.embed_tokens.weight", vec![512, 128]),
            ("model.language_model.norm.weight", vec![128]),
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                vec![384, 128],
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                vec![128, 128],
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                vec![value_heads, 128],
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                vec![value_heads, 128],
            ),
            (
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                vec![128, 128],
            ),
            (
                "model.language_model.layers.0.linear_attn.conv1d.weight",
                vec![512, 1, 4],
            ),
            (
                "model.language_model.layers.0.linear_attn.A_log",
                vec![value_heads],
            ),
            (
                "model.language_model.layers.1.self_attn.q_proj.weight",
                vec![256, 128],
            ),
            (
                "model.language_model.layers.1.self_attn.k_proj.weight",
                vec![128, 128],
            ),
            (
                "model.language_model.layers.1.self_attn.v_proj.weight",
                vec![128, 128],
            ),
            (
                "model.language_model.layers.1.self_attn.o_proj.weight",
                vec![128, 128],
            ),
            (
                "model.language_model.layers.1.self_attn.q_norm.weight",
                vec![64],
            ),
            (
                "model.visual.blocks.0.mlp.linear_fc1.weight",
                vec![256, 128],
            ),
            ("model.visual.blocks.0.attn.qkv.weight", vec![384, 128]),
            ("mtp.layers.0.mlp.gate_proj.weight", vec![256, 128]),
            ("mtp.fc.weight", vec![128, 256]),
        ];
        for layer in ["0", "1"] {
            for (name, shape) in [
                ("gate_proj", [256, 128]),
                ("up_proj", [256, 128]),
                ("down_proj", [128, 256]),
            ] {
                let key: &'static str =
                    format!("model.language_model.layers.{layer}.mlp.{name}.weight").leak();
                tensors.push((key, shape.to_vec()));
            }
        }
        if !tied {
            tensors.push(("lm_head.weight", vec![512, 128]));
        }
        let config = json!({
            "model_type": "qwen3_5",
            "tie_word_embeddings": tied,
            "text_config": {
                "tie_word_embeddings": tied,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_num_value_heads": value_heads,
            },
        });
        synthetic(dir, config, &tensors);
        tensors
    }

    fn qwen_options(exclude: &[&str]) -> Options {
        Options {
            bits: 4.0,
            head_bits: 6,
            codebook: Codebook::Mcg,
            family: Family::Qwen35,
            shard_size_gb: 5.0,
            sigma_reg: 0.025,
            buf_rows: 128,
            feedback_rows: 16,
            scratch_bytes: 1 << 20,
            exclude: exclude.iter().map(|p| (*p).to_owned()).collect(),
        }
    }

    #[test]
    fn qwen35_converts_the_language_model_and_a_tied_head() {
        let dir = tempfile::tempdir().unwrap();
        qwen_source(dir.path(), true, 16);
        let options = qwen_options(&[]);
        let (source, tied) = open_source(dir.path(), &options).unwrap();
        assert!(tied);
        let (modules, plain) = discover(&source, &options).unwrap();
        let keys: Vec<&str> = modules.iter().map(|m| m.key.as_str()).collect();
        // 3 GDN + 4 attention + 2x3 MLP projections, then the head (emitted last).
        assert_eq!(modules.len(), 14);
        assert_eq!(keys.last(), Some(&"lm_head"));
        assert_eq!(modules.last().unwrap().candidates, [6]);
        assert!(
            !keys
                .iter()
                .any(|k| k.contains("visual") || k.starts_with("mtp"))
        );
        assert!(
            !keys
                .iter()
                .any(|k| k.ends_with("in_proj_a") || k.ends_with("in_proj_b"))
        );
        check_qwen35(dir.path(), &modules, &options).unwrap();
        // The head reads the embedding bytes; the embeddings stay one plain tensor.
        assert_eq!(
            source.tensor("lm_head.weight").data_offsets,
            source.tensor(QWEN_EMBEDDINGS).data_offsets
        );
        assert!(plain.iter().any(|n| n == QWEN_EMBEDDINGS));
        assert!(!plain.iter().any(|n| n == "lm_head.weight"));
        assert!(
            plain
                .iter()
                .any(|n| n == "model.visual.blocks.0.attn.qkv.weight")
        );
        assert!(!plain.iter().any(|n| n.starts_with("mtp.")));
        // Exclusions are honoured by the completeness check.
        let excluded = qwen_options(&["model.language_model.layers.1.self_attn"]);
        let (modules, _) = discover(&source, &excluded).unwrap();
        assert_eq!(modules.len(), 10);
        check_qwen35(dir.path(), &modules, &excluded).unwrap();
        // ... but a module missing from the plan is refused.
        assert!(check_qwen35(dir.path(), &modules, &options).is_err());
        // A tied head cannot be excluded: the engine would read a duplicated table.
        let (source, _) = open_source(dir.path(), &qwen_options(&["lm_head"])).unwrap();
        assert!(discover(&source, &qwen_options(&["lm_head"])).is_err());
        assert_eq!(Family::parse("qwen3_5").unwrap(), Family::Qwen35);
        assert!(Family::Qwen35.markers() && !Family::Qwen35.adapter());
        assert!(!Family::Generic.markers());
    }

    #[test]
    fn qwen35_keeps_a_stored_head_and_quantizes_wide_gates() {
        let dir = tempfile::tempdir().unwrap();
        qwen_source(dir.path(), false, 128);
        let options = qwen_options(&[]);
        let (source, tied) = open_source(dir.path(), &options).unwrap();
        assert!(!tied && source.aliases.is_empty());
        let (modules, plain) = discover(&source, &options).unwrap();
        // in_proj_a/b have 128 outputs here: quantized, and expected by the check.
        assert_eq!(modules.len(), 16);
        check_qwen35(dir.path(), &modules, &options).unwrap();
        assert!(!plain.iter().any(|n| n == "lm_head.weight"));
        // Another architecture or a routed-expert config is refused.
        let other = tempfile::tempdir().unwrap();
        synthetic(
            other.path(),
            json!({"model_type": "qwen3_5_moe", "text_config": {}}),
            &[("model.language_model.embed_tokens.weight", vec![512, 128])],
        );
        assert!(check_qwen35(other.path(), &modules, &options).is_err());
        assert!(open_source(other.path(), &options).is_err());
    }
}
