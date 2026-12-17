//! Header-only checkpoint inspection. Weight payloads are read only on request.
use crate::contracts;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufReader, Read},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
    #[serde(skip)]
    pub file: PathBuf,
    #[serde(skip)]
    pub payload_offset: u64,
    #[serde(skip)]
    pub(crate) handle: Option<Arc<File>>,
    #[serde(skip)]
    pub(crate) fitq: Option<Arc<crate::trellis::fitq::Spec>>,
    #[serde(skip)]
    pub(crate) packed: Option<crate::trellis::Packed>,
    /// Logical input derived from the declared group size. The packed shape
    /// alone can describe multiple bit widths at different input sizes.
    #[serde(skip)]
    pub(crate) affine_input: Option<i32>,
}

pub(crate) fn dtype_size(dtype: &str) -> Result<u64> {
    Ok(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => bail!("unsupported safetensors dtype {dtype}"),
    })
}

/// File names of the shards listed by `model.safetensors.index.json` (empty without an index).
/// Every name must be a plain file name inside the checkpoint directory.
fn indexed_shard_names(path: &Path) -> Result<BTreeSet<String>> {
    let index = path.join("model.safetensors.index.json");
    if !index.exists() {
        return Ok(BTreeSet::new());
    }
    let value: Value = serde_json::from_reader(BufReader::new(File::open(index)?))?;
    let mut names = BTreeSet::new();
    for shard in value["weight_map"]
        .as_object()
        .context("invalid shard index")?
        .values()
    {
        let shard = shard.as_str().context("invalid shard name")?;
        ensure!(
            Path::new(shard).file_name().and_then(|s| s.to_str()) == Some(shard),
            "invalid shard path"
        );
        names.insert(shard.to_owned());
    }
    Ok(names)
}

pub fn read_header(path: &Path) -> Result<BTreeMap<String, TensorInfo>> {
    Ok(read_shard(path)?.1)
}

type Shard = (BTreeMap<String, String>, BTreeMap<String, TensorInfo>);

pub(crate) fn read_shard(path: &Path) -> Result<Shard> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let mut length = [0u8; 8];
    file.read_exact(&mut length)
        .context("missing safetensors header length")?;
    let header_len = u64::from_le_bytes(length);
    ensure!(
        header_len <= 100_000_000 && header_len <= file_len.saturating_sub(8),
        "invalid safetensors header length"
    );
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let mut entries: BTreeMap<String, Value> =
        serde_json::from_slice(&header).context("invalid safetensors header JSON")?;
    let metadata = entries
        .remove("__metadata__")
        .map(serde_json::from_value)
        .transpose()
        .context("invalid safetensors metadata")?
        .unwrap_or_default();
    let payload_offset = header_len + 8;
    // Keep the inspected inode alive: an atomic download replacement must not
    // pair old offsets with a newly opened shard. read_at avoids shared cursors.
    let handle = Arc::new(file);
    let mut tensors = BTreeMap::new();
    let mut ranges = Vec::new();
    for (name, value) in entries {
        let mut info: TensorInfo =
            serde_json::from_value(value).with_context(|| format!("invalid tensor {name}"))?;
        let bytes = contracts::tensor_bytes(&info.shape, dtype_size(&info.dtype)?)
            .context("tensor size overflow")?;
        let [start, end] = info.data_offsets;
        ensure!(
            contracts::valid_data_range(start, end, file_len - payload_offset, bytes),
            "invalid data range for tensor {name}"
        );
        info.file = path.to_owned();
        info.payload_offset = payload_offset;
        info.handle = Some(Arc::clone(&handle));
        ranges.push((start, end));
        tensors.insert(name, info);
    }
    ranges.sort_unstable();
    let mut end = 0;
    for (start, next) in ranges {
        ensure!(
            start == end,
            "safetensors payload has gaps or overlapping tensors"
        );
        end = next;
    }
    ensure!(
        end == file_len - payload_offset,
        "unclaimed safetensors payload"
    );
    Ok((metadata, tensors))
}

impl TensorInfo {
    pub fn source(&self) -> Result<(&File, u64)> {
        let [absolute_start, absolute_end] =
            contracts::absolute_data_range(self.payload_offset, self.data_offsets)
                .context("invalid tensor interval or file offset overflow")?;
        let file = self
            .handle
            .as_deref()
            .context("tensor has no inspected shard handle")?;
        ensure!(
            file.metadata()?.len() >= absolute_end,
            "checkpoint was truncated after inspection"
        );
        Ok((file, absolute_start))
    }

    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        let [start, end] = self.data_offsets;
        let (file, offset) = self.source()?;
        let size = usize::try_from(end - start).context("tensor does not fit address space")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .context("not enough memory for tensor")?;
        bytes.resize(size, 0);
        file.read_exact_at(&mut bytes, offset)?;
        Ok(bytes)
    }

    pub fn read_u16(&self) -> Result<Vec<u16>> {
        ensure!(self.dtype == "U16", "expected U16, got {}", self.dtype);
        Ok(self
            .read_bytes()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    }
}

#[derive(Debug, Serialize)]
pub struct Checkpoint {
    pub path: PathBuf,
    pub model_type: String,
    pub bits: Option<f64>,
    pub size_bytes: u64,
    pub modules: Vec<String>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

#[cfg(any(feature = "mlx", all(target_os = "macos", feature = "direct-metal")))]
pub(crate) fn flash_expert_records(c: &Checkpoint, prefix: &str) -> Result<Vec<TensorInfo>> {
    const H: usize = 2560;
    const I: usize = 640;
    let mut records = Vec::with_capacity(512);
    for expert in 0..512 {
        let p = format!("{prefix}.experts.{expert}");
        let mut start = None;
        let mut cursor = 0;
        let mut file = None;
        for (projection, input, output) in
            [("down_proj", I, H), ("gate_proj", H, I), ("up_proj", H, I)]
        {
            for (part, shape, dtype) in [
                ("suh", vec![input], "F16"),
                ("svh", vec![output], "F16"),
                ("mul1", vec![], "I32"),
                ("trellis", vec![input / 16, output / 16, 32], "I16"),
            ] {
                let name = format!("{p}.{projection}.{part}");
                let tensor = c
                    .tensors
                    .get(&name)
                    .with_context(|| format!("missing {name}"))?;
                ensure!(
                    tensor.shape == shape && tensor.dtype == dtype,
                    "unsupported Flash expert tensor {name}"
                );
                if start.is_none() {
                    start = Some(tensor.clone());
                    cursor = tensor.data_offsets[0];
                    file = Some(tensor.file.clone());
                }
                ensure!(
                    Some(&tensor.file) == file.as_ref() && tensor.data_offsets[0] == cursor,
                    "Flash expert record is not contiguous"
                );
                cursor = tensor.data_offsets[1];
            }
        }
        let first = start.context("empty expert record")?;
        ensure!(
            cursor.checked_sub(first.data_offsets[0]) == Some(crate::flash_support::EXPERT_BYTES),
            "invalid Flash expert record size"
        );
        records.push(first);
    }
    Ok(records)
}

/// The `tensor_storage` of a release that ships no `quantization_config.json`: one EXL3 module
/// per `<prefix>.trellis` tensor. `inspect` then applies to it the checks of a declared module
/// (trellis dtype, rank and width, scales present with the trellis dimensions).
fn derived_storage(tensors: &BTreeMap<String, TensorInfo>) -> serde_json::Map<String, Value> {
    tensors
        .keys()
        .filter_map(|name| name.strip_suffix(".trellis"))
        .map(|prefix| {
            (
                prefix.to_owned(),
                serde_json::json!({"quant_format": "exl3"}),
            )
        })
        .collect()
}

/// A PLE row has one f16 scale followed by `width` values packed at K bits.
/// Inspection and the row reader must accept the same ring sizes.
pub(crate) fn ngram_trellis_bits(words: usize, width: usize) -> Option<usize> {
    let bits = words.checked_sub(1)?.checked_mul(16)?;
    let k = bits.checked_div(width)?;
    ((1..=8).contains(&k) && bits.is_multiple_of(width)).then_some(k)
}

/// Mia v3 repeats each PLE shard as a standalone EXL3 entry. Only treat it
/// as an alias when the table declares the very same tensor. PlainNgrams
/// checks the full table (head ranges, contiguous shards, etc.) at load time.
fn qwen4_ngram_alias(
    prefix: &str,
    storage: &serde_json::Map<String, Value>,
    tensors: &BTreeMap<String, TensorInfo>,
    t: &TensorInfo,
) -> bool {
    let Some((table, index)) = prefix.rsplit_once(".shard_") else {
        return false;
    };
    let Some(layer) = table
        .strip_prefix("model.language_model.layers.")
        .and_then(|s| s.strip_suffix(".ple.ple_embedding.ngram_embedding"))
    else {
        return false;
    };
    let canonical = |s: &str| s.parse::<usize>().is_ok_and(|n| n.to_string() == s);
    if !canonical(layer) || !canonical(index) {
        return false;
    }
    let Some(parent) = storage.get(table) else {
        return false;
    };
    let Some(stored) = storage[prefix]["stored_tensors"].as_object() else {
        return false;
    };
    let name = format!("{prefix}.trellis");
    let Some(spec) = stored.get(&name) else {
        return false;
    };
    let Some(bias) = tensors.get(&format!("{table}.head_bias")) else {
        return false;
    };
    let ([rows, words], [heads, width]) = (t.shape.as_slice(), bias.shape.as_slice()) else {
        return false;
    };
    stored.len() == 1
        && parent["stored_tensors"].get(&name) == Some(spec)
        && matches!(t.dtype.as_str(), "I16" | "U16")
        && bias.dtype == "F16"
        && *rows > 0
        && *heads > 0
        && ngram_trellis_bits(*words, *width).is_some()
}

#[cfg(kani)]
#[kani::proof]
fn qwen4_ngram_row_widths() {
    let words: usize = kani::any();
    let k = ngram_trellis_bits(words, 128);
    kani::cover!(words == 33 && k == Some(4));
    kani::cover!(words == usize::MAX && k.is_none());
    kani::cover!(words == 65 && k == Some(8));
    assert_eq!(
        k.is_some(),
        matches!(words, 9 | 17 | 25 | 33 | 41 | 49 | 57 | 65)
    );
    if let Some(k) = k {
        assert_eq!(1 + 8 * k, words);
    }
    assert_eq!(ngram_trellis_bits(words, 0), None);
}

impl Checkpoint {
    pub(crate) fn packed(&self, prefix: &str) -> Option<&crate::trellis::Packed> {
        self.tensors
            .get(&format!("{prefix}.trellis"))
            .or_else(|| self.tensors.get(&format!("{prefix}.trellis_packed")))?
            .packed
            .as_ref()
    }

    pub(crate) fn fitq(&self, prefix: &str) -> Option<crate::trellis::fitq::Spec> {
        self.tensors
            .get(&format!("{prefix}.fitq_streams"))?
            .fitq
            .as_deref()
            .copied()
    }

    pub fn format_name(&self) -> &'static str {
        if self.model_type == "qwen4_moe" && self.tensors.contains_key("lm_head.q8") {
            return "EXLR8";
        }
        if self.modules.first().and_then(|n| self.fitq(n)).is_some()
            || self.fitq("lm_head").is_some()
        {
            return "FITQ";
        }
        if self.modules.first().is_some_and(|p| {
            self.tensors
                .get(&format!("{p}.weight"))
                .is_some_and(|t| t.affine_input.is_some())
        }) {
            return "MLX affine";
        }
        self.modules
            .first()
            .and_then(|name| self.packed(name))
            .map_or("EXL3", |s| s.family.name())
    }
}

pub(crate) fn is_affine(v: &Value) -> bool {
    v.get("quant_method").is_none_or(|m| m == "affine")
        && v.get("mode").is_none_or(|m| m == "affine")
        && matches!(v["bits"].as_u64(), Some(2 | 3 | 4 | 5 | 6 | 8))
        && matches!(v["group_size"].as_u64(), Some(32 | 64 | 128))
}

pub fn inspect(path: &Path) -> Result<Checkpoint> {
    let path = path
        .canonicalize()
        .with_context(|| format!("model directory {}", path.display()))?;
    let config: Value =
        serde_json::from_reader(BufReader::new(File::open(path.join("config.json"))?))?;
    ensure!(config.is_object(), "model config must be an object");
    let fitq_files = fs::read_dir(&path)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut fitq_files = fitq_files
        .iter()
        .filter(|p| p.extension().is_some_and(|s| s == "fitq") && p.is_file());
    if let Some(file) = fitq_files.next() {
        ensure!(
            fitq_files.next().is_none(),
            "ambiguous model folder: multiple .fitq files"
        );
        ensure!(
            crate::hub::model_type_supported(config["model_type"].as_str()),
            "unsupported FITQ architecture {}",
            config["model_type"]
        );
        return crate::trellis::fitq::container::inspect(&path, file, &config);
    }
    let embedded_fitq = config["quantization_config"]["quant_method"] == "fitq";
    if path.join("dense/exlr8-vocab.safetensors").is_file()
        || path.join("exlr8-vocab.safetensors").is_file()
    {
        return crate::trellis::exlr8::inspect(path, &config);
    }
    let bitshift = config.get("quip_params").is_some()
        || config["quantization_config"]["quant_method"] == "glq";
    // ENGINE-2026-12-06-EXL3-NO-DESCRIPTOR: a release without `quantization_config.json`
    // (Mia-AiLab's Qwen4 builds) is described by its own tensors, see `derived_storage`.
    ensure!(
        !(bitshift && embedded_fitq),
        "conflicting checkpoint quantization descriptors"
    );
    let descriptor = path.join("quantization_config.json");
    let mut fitq = embedded_fitq;
    let mut affine = config
        .get("quantization")
        .filter(|v| is_affine(v))
        .or_else(|| config.get("quantization_config").filter(|v| is_affine(v)))
        .cloned();
    if let Some(layout) = &affine {
        ensure!(
            ["quantization", "quantization_config"]
                .into_iter()
                .all(|key| config.get(key).is_none_or(|v| v.is_null() || v == layout)),
            "conflicting affine quantization descriptors"
        );
        ensure!(
            !bitshift && !fitq,
            "conflicting affine quantization descriptors"
        );
    }
    let quant: Option<Value> = if descriptor.exists() {
        ensure!(!bitshift, "conflicting checkpoint quantization descriptors");
        let quant: Value = serde_json::from_reader(BufReader::new(File::open(descriptor)?))?;
        fitq = quant["quant_method"] == "fitq";
        if is_affine(&quant) {
            ensure!(
                ["quantization", "quantization_config"]
                    .into_iter()
                    .all(|key| config.get(key).is_none_or(|v| v.is_null() || *v == quant)),
                "conflicting affine quantization descriptors"
            );
            affine = Some(quant.clone());
        } else {
            ensure!(
                affine.is_none(),
                "conflicting affine quantization descriptors"
            );
        }
        ensure!(
            !embedded_fitq || fitq,
            "conflicting checkpoint quantization descriptors"
        );
        ensure!(
            fitq || affine.is_some() || quant["quant_method"] == "exl3",
            "expected EXL3, FITQ or an MLX affine descriptor"
        );
        if fitq && let Some(method) = config["quantization_config"].get("quant_method") {
            ensure!(
                method == "fitq",
                "conflicting checkpoint quantization descriptors"
            );
        }
        Some(quant)
    } else {
        // Such releases keep the quantizer's summary inside `config.json`.
        let embedded = config
            .get("quantization_config")
            .filter(|quant| quant.is_object());
        if let Some(embedded) = embedded.filter(|_| !bitshift && !fitq && affine.is_none()) {
            ensure!(
                embedded["quant_method"] == "exl3",
                "expected quant_method='exl3'"
            );
        }
        None
    };
    let mut tensors = BTreeMap::new();
    let mut size_bytes = 0u64;
    let mut tokenizer = false;
    // Shards named by the index whatever their file names (the SourceHat Qwen4 release stores
    // `experts-k2-*`, `native-model-*` and `compact-k8-*` files).
    let indexed_shards = indexed_shard_names(&path)?;
    for entry in fs::read_dir(&path)? {
        let entry = entry?;
        if !entry.path().is_file() {
            continue;
        }
        size_bytes = size_bytes
            .checked_add(entry.metadata()?.len())
            .context("checkpoint size overflow")?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        tokenizer |=
            name.starts_with("tokenizer") || name.ends_with(".model") || name == "vocab.json";
        // Qwen4 checkpoints may keep their n-gram table out of the index (0xzknw's EXL3 builds).
        let flash_sidecar = (config["model_type"] == "qwen4_exp"
            && matches!(
                name.as_ref(),
                "ngram_embedding.safetensors" | "mtp_hyper_connection_mixer_patch.safetensors"
            ))
            || (config["model_type"] == "qwen4_moe" && name == "ngram_embedding.safetensors");
        if (name.starts_with("model") || flash_sidecar || indexed_shards.contains(name.as_ref()))
            && name.ends_with(".safetensors")
        {
            for (name, info) in read_header(&entry.path())? {
                ensure!(
                    tensors.insert(name.clone(), info).is_none(),
                    "duplicate tensor {name}"
                );
            }
        }
    }
    ensure!(!tensors.is_empty(), "checkpoint has no safetensors weights");
    ensure!(
        tokenizer,
        "missing tokenizer files; download the complete checkpoint"
    );
    let model_type = config["model_type"]
        .as_str()
        .unwrap_or("unknown")
        .to_owned();
    let index = path.join("model.safetensors.index.json");
    if index.exists() {
        let value: Value = serde_json::from_reader(BufReader::new(File::open(index)?))?;
        for (name, shard) in value["weight_map"]
            .as_object()
            .context("invalid shard index")?
        {
            let shard = shard.as_str().context("invalid shard name")?;
            ensure!(
                Path::new(shard).file_name().and_then(|s| s.to_str()) == Some(shard),
                "invalid shard path"
            );
            let info = tensors
                .get(name)
                .with_context(|| format!("missing indexed tensor {name}"))?;
            ensure!(
                info.file.file_name().and_then(|s| s.to_str()) == Some(shard),
                "tensor {name} is in the wrong shard"
            );
        }
    }
    if let Some(desc) = affine {
        ensure!(
            crate::hub::model_type_supported(Some(&model_type)),
            "unsupported affine architecture {model_type}"
        );
        let mut layouts = Vec::new();
        for (name, w) in &tensors {
            let Some(p) = name.strip_suffix(".weight").filter(|_| w.dtype == "U32") else {
                continue;
            };
            let scales = tensors
                .get(&format!("{p}.scales"))
                .with_context(|| format!("{p}: missing affine scales"))?;
            let biases = tensors
                .get(&format!("{p}.biases"))
                .with_context(|| format!("{p}: missing affine biases"))?;
            let layout = desc.get(p).unwrap_or(&desc);
            let bits = layout["bits"]
                .as_i64()
                .context("missing affine bit width")?;
            let group = layout["group_size"]
                .as_i64()
                .context("missing affine group size")?;
            ensure!(
                is_affine(layout)
                    && matches!(w.shape.len(), 2 | 3)
                    && w.shape.len() == scales.shape.len()
                    && scales.shape == biases.shape
                    && scales.dtype == biases.dtype
                    && matches!(scales.dtype.as_str(), "F16" | "BF16" | "F32")
                    && !w.shape.contains(&0)
                    && w.shape[..w.shape.len() - 1] == scales.shape[..scales.shape.len() - 1],
                "{p}: invalid affine tensors"
            );
            let groups = i32::try_from(scales.shape[scales.shape.len() - 1])?;
            let group = i32::try_from(group)?;
            let input = groups
                .checked_mul(group)
                .context("affine dimension overflow")?;
            ensure!(
                crate::codec::affine_layout(
                    input,
                    i32::try_from(w.shape[w.shape.len() - 1])?,
                    groups
                ) == Some((group, i32::try_from(bits)?)),
                "{p}: invalid affine dimensions or bit width"
            );
            layouts.push((p.to_owned(), input));
        }
        ensure!(!layouts.is_empty(), "no affine matrices");
        let mut modules = Vec::with_capacity(layouts.len());
        for (p, input) in layouts {
            tensors
                .get_mut(&format!("{p}.weight"))
                .context("missing affine weight")?
                .affine_input = Some(input);
            modules.push(p);
        }
        return Ok(Checkpoint {
            path,
            model_type,
            bits: desc["bits"].as_f64(),
            size_bytes,
            modules,
            tensors,
        });
    }
    if fitq {
        ensure!(
            crate::hub::model_type_supported(Some(&model_type)),
            "unsupported FITQ architecture {model_type}"
        );
        let (modules, bits) = crate::trellis::fitq::safetensors(&mut tensors)?;
        return Ok(Checkpoint {
            path,
            model_type,
            bits,
            size_bytes,
            modules,
            tensors,
        });
    }
    if bitshift {
        ensure!(
            crate::hub::model_type_supported(Some(&model_type)),
            "unsupported bitshift model architecture {model_type}"
        );
        let (modules, bits) = crate::trellis::bitshift_modules(&config, &mut tensors)?;
        return Ok(Checkpoint {
            path,
            model_type,
            bits,
            size_bytes,
            modules,
            tensors,
        });
    }
    let derived;
    let storage = match &quant {
        Some(quant) => quant["tensor_storage"]
            .as_object()
            .context("invalid EXL3 tensor_storage")?,
        None => {
            derived = derived_storage(&tensors);
            &derived
        }
    };
    let mut modules = Vec::new();
    for (prefix, metadata) in storage {
        ensure!(
            metadata.is_object(),
            "invalid tensor_storage entry {prefix}"
        );
        if let Some(stored) = metadata.get("stored_tensors") {
            for (name, spec) in stored.as_object().context("invalid stored_tensors")? {
                let shape: Vec<usize> = serde_json::from_value(spec["shape"].clone())
                    .context("invalid stored tensor shape")?;
                let info = tensors
                    .get(name)
                    .or_else(|| {
                        if model_type == "lfm2_moe"
                            && name.starts_with("model.layers.")
                            && name.ends_with(".feed_forward.gate.expert_bias")
                        {
                            tensors.get(&name.replace(".gate.expert_bias", ".expert_bias"))
                        } else {
                            None
                        }
                    })
                    .with_context(|| format!("missing tensor {name}"))?;
                ensure!(info.shape == shape, "invalid shape for tensor {name}");
            }
        }
        if metadata["quant_format"] != "exl3" {
            continue;
        }
        let t = tensors
            .get(&format!("{prefix}.trellis"))
            .with_context(|| format!("missing trellis {prefix}"))?;
        if model_type == "qwen4_moe"
            && t.shape.len() == 2
            && qwen4_ngram_alias(prefix, storage, &tensors, t)
        {
            continue;
        }
        ensure!(
            matches!(t.dtype.as_str(), "U16" | "I16")
                && t.shape.len() == 3
                && t.shape.iter().all(|&n| n > 0)
                && crate::codec::tile_rate(
                    t.shape[2],
                    if tensors.contains_key(&format!("{prefix}.mul1")) {
                        crate::codec::Codebook::Mul1
                    } else {
                        crate::codec::Codebook::Default
                    }
                )
                .is_some(),
            "invalid EXL3 trellis {prefix}"
        );
        for (axis, primary, legacy) in [(0, "suh", "su"), (1, "svh", "sv")] {
            let scale = tensors
                .get(&format!("{prefix}.{primary}"))
                .or_else(|| tensors.get(&format!("{prefix}.{legacy}")))
                .with_context(|| format!("missing scale {prefix}.{primary}"))?;
            let length = t.shape[axis]
                .checked_mul(16)
                .context("scale length overflow")?;
            ensure!(
                scale.shape == [length],
                "invalid scale shape {prefix}.{primary}"
            );
            ensure!(
                ["F16", "BF16", "F32"].contains(&scale.dtype.as_str()),
                "invalid scale dtype {prefix}.{primary}"
            );
        }
        modules.push(prefix.clone());
    }
    ensure!(!modules.is_empty(), "checkpoint contains no EXL3 modules");
    modules.sort();
    Ok(Checkpoint {
        path,
        model_type,
        bits: quant.as_ref().unwrap_or(&config["quantization_config"])["bits"].as_f64(),
        size_bytes,
        modules,
        tensors,
    })
}

/// An unquantized checkpoint (Hugging Face safetensors, F16/BF16/F32), for models served as
/// they are published, such as the LFM2.5 embedding encoder. No EXL3 module is required and
/// none is recorded: every projection loads as a dense weight.
pub fn inspect_dense(path: &Path) -> Result<Checkpoint> {
    let path = path
        .canonicalize()
        .with_context(|| format!("model directory {}", path.display()))?;
    let config: Value = serde_json::from_reader(BufReader::new(
        File::open(path.join("config.json")).context("missing config.json")?,
    ))?;
    ensure!(config.is_object(), "model config must be an object");
    ensure!(
        !path.join("quantization_config.json").exists(),
        "this checkpoint is quantized; load it as EXL3"
    );
    let mut tensors = BTreeMap::new();
    let mut size_bytes = 0u64;
    for entry in fs::read_dir(&path)? {
        // Hugging Face cache snapshots hold symlinks to blobs: follow them.
        let file = entry?.path();
        let metadata = fs::metadata(&file)?;
        if !metadata.is_file() {
            continue;
        }
        size_bytes = size_bytes
            .checked_add(metadata.len())
            .context("checkpoint size overflow")?;
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        if name.starts_with("model") && name.ends_with(".safetensors") {
            for (name, info) in read_header(&file)? {
                ensure!(
                    tensors.insert(name.clone(), info).is_none(),
                    "duplicate tensor {name}"
                );
            }
        }
    }
    ensure!(!tensors.is_empty(), "checkpoint has no safetensors weights");
    Ok(Checkpoint {
        path,
        model_type: config["model_type"]
            .as_str()
            .unwrap_or("unknown")
            .to_owned(),
        bits: None,
        size_bytes,
        modules: Vec::new(),
        tensors,
    })
}

pub fn artifact_key(path: &std::path::Path) -> Result<String> {
    use std::hash::{Hash, Hasher};
    let mut fingerprint = std::collections::hash_map::DefaultHasher::new();
    path.canonicalize()?.hash(&mut fingerprint);
    let mut files = std::fs::read_dir(path)?.collect::<std::io::Result<Vec<_>>>()?;
    files.sort_by_key(|f| f.file_name());
    for file in files {
        if file
            .path()
            .extension()
            .is_some_and(|e| e == "json" || e == "safetensors" || e == "bin")
        {
            let meta = file.metadata()?;
            file.file_name().hash(&mut fingerprint);
            meta.len().hash(&mut fingerprint);
            meta.modified()?.hash(&mut fingerprint);
        }
    }
    Ok(format!("{:016x}", fingerprint.finish()))
}

#[cfg(test)]
mod dense_tests {
    use super::*;

    /// A one-tensor safetensors file: `name`, F16, shape `[2]`.
    fn safetensors(path: &Path, name: &str) {
        let header = format!(r#"{{"{name}":{{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}}}"#);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0, 60, 0, 60]);
        fs::write(path, bytes).unwrap();
    }

    /// A safetensors file of zeroed tensors `(name, dtype, shape)`.
    fn zeroed(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        let mut entries = Vec::new();
        let mut offset = 0usize;
        for (name, dtype, shape) in tensors {
            let width = if *dtype == "I32" { 4 } else { 2 };
            let bytes = shape.iter().product::<usize>() * width;
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{offset},{}]}}"#,
                offset + bytes
            ));
            offset += bytes;
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + offset, 0);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn qwen4_ngram_aliases_are_table_rows_not_projections() {
        use serde_json::json;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let config = root.join("config.json");
        let descriptor = root.join("quantization_config.json");
        fs::write(&config, r#"{"model_type":"qwen4_moe"}"#).unwrap();
        fs::write(root.join("tokenizer.json"), "{}").unwrap();
        zeroed(
            &root.join("model.safetensors"),
            &[
                ("proj.trellis", "I16", &[1, 2, 32]),
                ("proj.suh", "F16", &[16]),
                ("proj.svh", "F16", &[32]),
            ],
        );
        let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let shard = format!("{table}.shard_0");
        let key = format!("{shard}.trellis");
        let bias = format!("{table}.head_bias");
        let sidecar = root.join("ngram_embedding.safetensors");
        let write_rows = |dtype: &str, width: usize| {
            zeroed(
                &sidecar,
                &[(&key, dtype, &[2, width]), (&bias, "F16", &[16, 128])],
            );
        };
        write_rows("I16", 33);
        let spec = json!({"shape":[2,33],"dtype":"torch.int16","n_bytes":132});
        let mut quant = json!({"quant_method":"exl3","tensor_storage":{
            "proj":{"quant_format":"exl3"},
            (table):{"stored_tensors":{(&key):spec}}
        }});
        let save = |q: &Value| fs::write(&descriptor, q.to_string()).unwrap();
        save(&quant);
        let v2 = inspect(root).unwrap();
        quant["tensor_storage"][&shard] = json!({
            "quant_format":"exl3","stored_tensors":{(&key):spec}
        });
        save(&quant);
        let v3 = inspect(root).unwrap();
        assert_eq!(v3.modules, ["proj"]);
        assert_eq!(v3.modules, v2.modules);
        assert_eq!(v3.tensors[&key].read_bytes().unwrap().len(), 132);
        let registry = dir.path().join("registry.json");
        let entry = crate::registry::register(&registry, "v3", root, false).unwrap();
        assert_eq!(entry.modules, 1);
        assert_eq!(fs::read_to_string(&descriptor).unwrap(), quant.to_string());

        let mut bad = quant.clone();
        bad["tensor_storage"][table]["stored_tensors"][&key]["n_bytes"] = json!(64);
        save(&bad);
        assert!(inspect(root).is_err());
        bad = quant.clone();
        bad["tensor_storage"].as_object_mut().unwrap().remove(table);
        save(&bad);
        assert!(inspect(root).is_err());
        save(&quant);
        write_rows("F16", 33);
        assert!(inspect(root).is_err());
        write_rows("I16", 32);
        assert!(inspect(root).is_err());
        write_rows("I16", 33);
        zeroed(&sidecar, &[(&key, "I16", &[2, 33])]);
        assert!(inspect(root).is_err());
        write_rows("I16", 33);
        fs::write(&config, r#"{"model_type":"qwen4_exp"}"#).unwrap();
        assert!(inspect(root).is_err());
    }

    /// ENGINE-2026-12-06-EXL3-NO-DESCRIPTOR: without `quantization_config.json` the EXL3
    /// modules are the `.trellis` tensors, held to the checks of declared modules.
    #[test]
    fn exl3_checkpoints_without_a_descriptor_are_described_by_their_tensors() {
        let folder = |tensors: &[(&str, &str, &[usize])]| {
            let root = tempfile::tempdir().unwrap();
            fs::write(
                root.path().join("config.json"),
                r#"{"model_type":"qwen4_moe"}"#,
            )
            .unwrap();
            fs::write(root.path().join("tokenizer.json"), "{}").unwrap();
            zeroed(
                &root.path().join("model-00001-of-00001.safetensors"),
                tensors,
            );
            root
        };
        let module: [(&str, &str, &[usize]); 5] = [
            ("a.proj.trellis", "I16", &[8, 16, 32]),
            ("a.proj.suh", "F16", &[128]),
            ("a.proj.svh", "F16", &[256]),
            ("a.proj.mcg", "I32", &[]),
            ("a.norm.weight", "BF16", &[4]),
        ];
        let root = folder(&module);
        let checkpoint = inspect(root.path()).unwrap();
        assert_eq!(checkpoint.model_type, "qwen4_moe");
        assert_eq!(checkpoint.modules, ["a.proj"]);
        assert_eq!(checkpoint.bits, None);
        assert_eq!(checkpoint.tensors.len(), 5);
        // the summary embedded in config.json gives the width, and must be EXL3
        let embedded = |quant: &str| {
            fs::write(
                root.path().join("config.json"),
                format!(r#"{{"model_type":"qwen4_moe","quantization_config":{quant}}}"#),
            )
            .unwrap();
            inspect(root.path())
        };
        assert_eq!(
            embedded(r#"{"quant_method":"exl3","bits":2}"#)
                .unwrap()
                .bits,
            Some(2.0)
        );
        assert!(embedded(r#"{"quant_method":"gptq","bits":4}"#).is_err());
        assert!(embedded(r#"{"bits":4}"#).is_err());
        // a declared descriptor still wins, and a wrong one is still refused
        fs::write(
            root.path().join("quantization_config.json"),
            r#"{"quant_method":"gguf"}"#,
        )
        .unwrap();
        assert!(inspect(root.path()).is_err());
        // a module without its scale, with a scale of the wrong length, or a half-integer
        // width without mul1 is refused as a declared one would be
        assert!(inspect(folder(&[module[0], module[1], module[3]]).path()).is_err());
        assert!(
            inspect(folder(&[module[0], module[1], ("a.proj.svh", "F16", &[128])]).path()).is_err()
        );
        assert!(
            inspect(
                folder(&[
                    ("a.proj.trellis", "I16", &[8, 16, 40]),
                    module[1],
                    module[2],
                    module[3]
                ])
                .path()
            )
            .is_err()
        );
        // no trellis at all: not an EXL3 checkpoint
        assert!(inspect(folder(&[module[4]]).path()).is_err());
    }

    #[test]
    fn dense_checkpoints_follow_snapshot_symlinks_and_refuse_quantized_ones() {
        let blobs = tempfile::tempdir().unwrap();
        let snapshot = tempfile::tempdir().unwrap();
        safetensors(&blobs.path().join("blob-a"), "layers.0.weight");
        fs::write(
            blobs.path().join("blob-c"),
            r#"{"model_type":"lfm2","architectures":["Lfm2BidirectionalModel"]}"#,
        )
        .unwrap();
        std::os::unix::fs::symlink(
            blobs.path().join("blob-a"),
            snapshot.path().join("model.safetensors"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            blobs.path().join("blob-c"),
            snapshot.path().join("config.json"),
        )
        .unwrap();
        let checkpoint = inspect_dense(snapshot.path()).unwrap();
        assert_eq!(checkpoint.model_type, "lfm2");
        assert!(checkpoint.modules.is_empty());
        assert_eq!(checkpoint.bits, None);
        assert_eq!(
            checkpoint.tensors.keys().collect::<Vec<_>>(),
            ["layers.0.weight"]
        );
        // sizes are the blobs', not the links'
        let blob_sizes = fs::metadata(blobs.path().join("blob-a")).unwrap().len()
            + fs::metadata(blobs.path().join("blob-c")).unwrap().len();
        assert_eq!(checkpoint.size_bytes, blob_sizes);
        // a quantized folder belongs to `inspect`
        fs::write(snapshot.path().join("quantization_config.json"), "{}").unwrap();
        assert!(inspect_dense(snapshot.path()).is_err());
        // no weights, no config
        let empty = tempfile::tempdir().unwrap();
        fs::write(empty.path().join("config.json"), "{}").unwrap();
        assert!(inspect_dense(empty.path()).is_err());
        assert!(inspect_dense(&empty.path().join("missing")).is_err());
    }
}
