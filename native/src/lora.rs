//! LoRA adapters applied at run time on top of EXL3 projections.
//!
//! The quantized weights are never touched: an adapted projection computes
//! `y = W_exl3·x + s·(x·A)·B`, with `A` `[inputs, rank]` and `B` `[rank, outputs]` (pre-scaled).
//! Two adapter layouts are read:
//!
//! * PEFT (`adapter_config.json` + `adapter_model.safetensors`): `<module>.lora_A.weight`
//!   `[rank, inputs]` and `<module>.lora_B.weight` `[outputs, rank]`, scale `lora_alpha / r`
//!   (`lora_alpha / √r` with rsLoRA);
//! * mlx-lm (`adapter_config.json` + `adapters.safetensors`): `<module>.lora_a` `[inputs, rank]`
//!   and `<module>.lora_b` `[rank, outputs]`, scale `lora_parameters.scale`.
//!
//! Adapter module names are matched to the checkpoint's EXL3 modules by their longest common
//! dotted suffix (`base_model.model.model.layers.3.self_attn.q_proj` and
//! `model.layers.3.self_attn.q_proj` both find `model.language_model.layers.3.self_attn.q_proj`).
//! Nothing is skipped silently: an unknown or ambiguous name, an unsupported option, a target
//! outside the dense EXL3 projections (routed experts, head, embeddings) or a target the loaded
//! model never built as an [`crate::linear::Exl3Linear`] is a load error.
use crate::checkpoint::{self, Checkpoint, TensorInfo};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Largest rank accepted: a LoRA is low-rank by definition, and this bounds the buffers.
pub const MAX_RANK: usize = 1024;

/// Model types whose dense projections all run through `Exl3Linear`/`Exl3Group`.
/// Flash Next (`qwen4_exp`) keeps direct-Metal and SSD paths that read the trellis itself, and
/// Inkling 2 has no EXL3 projections.
pub const SUPPORTED_MODEL_TYPES: &[&str] = &[
    "qwen3_5",
    "qwen3_5_moe",
    "lfm2",
    "lfm2_moe",
    "lfm3",
    "lfm3_vl",
    "gemma4",
    "bailing_hybrid",
    "minicpm5_moe",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Peft,
    MlxLm,
}

impl Format {
    fn name(self) -> &'static str {
        match self {
            Self::Peft => "peft",
            Self::MlxLm => "mlx-lm",
        }
    }
}

/// The two stored halves of one adapted module.
#[derive(Debug)]
struct Pair {
    a: TensorInfo,
    b: TensorInfo,
}

/// A LoRA adapter read from disk; tensors stay on disk until a projection asks for them.
#[derive(Debug)]
pub struct Adapter {
    pub directory: PathBuf,
    pub format: Format,
    pub rank: usize,
    /// Scale applied to `(x·A)·B`: the adapter's own scale times the user multiplier.
    pub scale: f32,
    modules: BTreeMap<String, Pair>,
}

/// Low-rank factors of one module in the engine's orientation, `A` `[inputs, rank]` and
/// `B` `[rank, outputs]`, with `B` already multiplied by the scale (in F32).
#[derive(Debug, PartialEq)]
pub struct Factors {
    pub inputs: usize,
    pub outputs: usize,
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

fn number(config: &Value, key: &str) -> Result<Option<f64>> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite())
            .map(Some)
            .with_context(|| format!("adapter_config.json: {key} must be a finite number")),
    }
}

fn flag(config: &Value, key: &str) -> Result<bool> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => bail!("adapter_config.json: {key} must be a boolean"),
    }
}

fn empty_or_absent(config: &Value, key: &str) -> bool {
    match config.get(key) {
        None | Some(Value::Null) => true,
        Some(Value::Object(map)) => map.is_empty(),
        Some(Value::Array(list)) => list.is_empty(),
        Some(_) => false,
    }
}

fn rank_of(value: f64, what: &str) -> Result<usize> {
    ensure!(
        value.fract() == 0.0 && value >= 1.0 && value <= MAX_RANK as f64,
        "{what} must be an integer rank between 1 and {MAX_RANK}"
    );
    Ok(value as usize)
}

/// Reads the adapter configuration: format, rank and the adapter's own scale.
pub fn parse_config(config: &Value, format: Format) -> Result<(usize, f64)> {
    ensure!(config.is_object(), "adapter_config.json must be an object");
    match format {
        Format::Peft => {
            if let Some(kind) = config.get("peft_type").and_then(Value::as_str) {
                ensure!(kind == "LORA", "PEFT adapter type {kind} is not LoRA");
            }
            ensure!(
                !flag(config, "use_dora")?,
                "DoRA adapters are not supported"
            );
            ensure!(
                !flag(config, "fan_in_fan_out")?,
                "fan_in_fan_out adapters are not supported"
            );
            match config.get("bias") {
                None | Some(Value::Null) => {}
                Some(Value::String(bias)) if bias == "none" => {}
                Some(other) => bail!("LoRA bias {other} is not supported"),
            }
            for key in ["rank_pattern", "alpha_pattern", "layer_replication"] {
                ensure!(empty_or_absent(config, key), "PEFT {key} is not supported");
            }
            ensure!(
                empty_or_absent(config, "modules_to_save"),
                "PEFT modules_to_save replaces whole modules, which cannot sit on top of EXL3 weights"
            );
            let rank = rank_of(
                number(config, "r")?.context("adapter_config.json: missing r")?,
                "r",
            )?;
            let alpha =
                number(config, "lora_alpha")?.context("adapter_config.json: missing lora_alpha")?;
            let scale = if flag(config, "use_rslora")? {
                alpha / (rank as f64).sqrt()
            } else {
                alpha / rank as f64
            };
            Ok((rank, scale))
        }
        Format::MlxLm => {
            match config.get("fine_tune_type").and_then(Value::as_str) {
                None | Some("lora") => {}
                Some(other) => bail!("mlx-lm fine_tune_type {other:?} is not supported"),
            }
            ensure!(
                !flag(config, "use_dora")?,
                "DoRA adapters are not supported"
            );
            let parameters = config
                .get("lora_parameters")
                .filter(|v| v.is_object())
                .context("adapter_config.json: missing lora_parameters")?;
            let rank = rank_of(
                number(parameters, "rank")?.context("lora_parameters: missing rank")?,
                "lora_parameters.rank",
            )?;
            let scale = number(parameters, "scale")?.context("lora_parameters: missing scale")?;
            Ok((rank, scale))
        }
    }
}

/// Splits a stored tensor name into its module path and half (`true` for `A`).
pub fn split_key(name: &str, format: Format) -> Option<(&str, bool)> {
    let (module, half) = match format {
        Format::Peft => {
            let stem = name.strip_suffix(".weight")?;
            if let Some(module) = stem.strip_suffix(".lora_A") {
                (module, true)
            } else {
                (stem.strip_suffix(".lora_B")?, false)
            }
        }
        Format::MlxLm => {
            if let Some(module) = name.strip_suffix(".lora_a") {
                (module, true)
            } else {
                (name.strip_suffix(".lora_b")?, false)
            }
        }
    };
    (!module.is_empty()).then_some((module, half))
}

fn half_bits_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// Decodes a stored F32, F16 or BF16 matrix and checks that every value is finite.
fn read_matrix(info: &TensorInfo, name: &str) -> Result<Vec<f32>> {
    let bytes = info.read_bytes()?;
    let values: Vec<f32> = match info.dtype.as_str() {
        "F32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        "F16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half_bits_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        "BF16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect(),
        other => bail!("{name}: LoRA tensors must be F32, F16 or BF16, not {other}"),
    };
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "{name}: LoRA tensor contains non-finite values"
    );
    Ok(values)
}

fn matrix_shape(info: &TensorInfo, name: &str) -> Result<[usize; 2]> {
    ensure!(
        info.shape.len() == 2 && info.shape.iter().all(|&n| n > 0),
        "{name}: LoRA tensors must be non-empty matrices"
    );
    Ok([info.shape[0], info.shape[1]])
}

fn transposed(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; values.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = values[r * cols + c];
        }
    }
    out
}

impl Adapter {
    /// Opens a PEFT or mlx-lm adapter folder; `multiplier` scales the adapter's own scale.
    pub fn open(directory: &Path, multiplier: f32) -> Result<Self> {
        ensure!(
            multiplier.is_finite(),
            "the LoRA scale multiplier must be finite"
        );
        let directory = directory
            .canonicalize()
            .with_context(|| format!("LoRA adapter folder {}", directory.display()))?;
        let peft = directory.join("adapter_model.safetensors");
        let mlx = directory.join("adapters.safetensors");
        let (format, weights) = match (peft.is_file(), mlx.is_file()) {
            (true, false) => (Format::Peft, peft),
            (false, true) => (Format::MlxLm, mlx),
            (true, true) => bail!(
                "{}: both adapter_model.safetensors and adapters.safetensors are present",
                directory.display()
            ),
            (false, false) => bail!(
                "{}: no adapter_model.safetensors (PEFT) or adapters.safetensors (mlx-lm); \
                 pickled .bin adapters are not read",
                directory.display()
            ),
        };
        let config: Value = serde_json::from_slice(
            &std::fs::read(directory.join("adapter_config.json"))
                .context("reading adapter_config.json")?,
        )
        .context("adapter_config.json is not valid JSON")?;
        let (rank, own_scale) = parse_config(&config, format)?;
        let scale = (own_scale * f64::from(multiplier)) as f32;
        ensure!(scale.is_finite(), "LoRA scale overflows F32");
        let tensors = checkpoint::read_header(&weights)?;
        let modules = Self::pair(tensors, format, rank)?;
        Ok(Self {
            directory,
            format,
            rank,
            scale,
            modules,
        })
    }

    fn pair(
        tensors: BTreeMap<String, TensorInfo>,
        format: Format,
        rank: usize,
    ) -> Result<BTreeMap<String, Pair>> {
        let mut halves: BTreeMap<String, (Option<TensorInfo>, Option<TensorInfo>)> =
            BTreeMap::new();
        for (name, info) in tensors {
            let (module, is_a) = split_key(&name, format).with_context(|| {
                format!("{name}: not a LoRA factor (DoRA magnitudes, embeddings and saved modules are not supported)")
            })?;
            let [rows, cols] = matrix_shape(&info, &name)?;
            let entry = halves.entry(module.to_owned()).or_default();
            // Stored orientation: PEFT A [r, in], B [out, r]; mlx-lm A [in, r], B [r, out].
            let rank_axis = match (format, is_a) {
                (Format::Peft, true) | (Format::MlxLm, false) => rows,
                (Format::Peft, false) | (Format::MlxLm, true) => cols,
            };
            ensure!(
                rank_axis == rank,
                "{name}: rank {rank_axis} differs from the configured rank {rank}"
            );
            let slot = if is_a { &mut entry.0 } else { &mut entry.1 };
            ensure!(slot.is_none(), "{name}: duplicate LoRA factor");
            *slot = Some(info);
        }
        ensure!(!halves.is_empty(), "the adapter contains no LoRA factor");
        halves
            .into_iter()
            .map(|(module, pair)| match pair {
                (Some(a), Some(b)) => Ok((module, Pair { a, b })),
                _ => bail!("{module}: LoRA A and B factors must both be present"),
            })
            .collect()
    }

    pub fn module_names(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    /// Reads the module's factors in engine orientation, `B` pre-scaled.
    pub fn factors(&self, module: &str) -> Result<Factors> {
        let pair = self
            .modules
            .get(module)
            .with_context(|| format!("adapter has no module {module}"))?;
        let [a_rows, a_cols] = matrix_shape(&pair.a, module)?;
        let [b_rows, b_cols] = matrix_shape(&pair.b, module)?;
        let a = read_matrix(&pair.a, module)?;
        let b = read_matrix(&pair.b, module)?;
        let (inputs, outputs, a, mut b) = match self.format {
            Format::Peft => (
                a_cols,
                b_rows,
                transposed(&a, a_rows, a_cols),
                transposed(&b, b_rows, b_cols),
            ),
            Format::MlxLm => (a_rows, b_cols, a, b),
        };
        for value in &mut b {
            *value *= self.scale;
        }
        ensure!(
            b.iter().all(|v| v.is_finite()),
            "{module}: scaled LoRA B overflows F32"
        );
        Ok(Factors {
            inputs,
            outputs,
            rank: self.rank,
            a,
            b,
        })
    }
}

fn is_unsupported_target(module: &str) -> Option<&'static str> {
    let parts: Vec<&str> = module.split('.').collect();
    if parts.contains(&"experts") {
        Some("routed experts")
    } else if parts.last() == Some(&"lm_head") {
        Some("the output head")
    } else if parts.iter().any(|p| p.contains("embed")) {
        Some("embeddings")
    } else {
        None
    }
}

/// Maps every adapter module to the single checkpoint module sharing its longest dotted suffix.
pub fn resolve<'a>(
    adapter_modules: impl IntoIterator<Item = &'a str>,
    checkpoint_modules: &[String],
) -> Result<BTreeMap<String, String>> {
    let mut resolved = BTreeMap::new();
    let mut owners: BTreeMap<String, String> = BTreeMap::new();
    for path in adapter_modules {
        let parts: Vec<&str> = path.split('.').collect();
        // A suffix keeps the first numbered component and the name before it (`layers.7`), so
        // `model.layers.7.self_attn.q_proj` can never fall back to another layer's `q_proj`.
        let last_start = parts
            .iter()
            .position(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
            .map_or(parts.len().saturating_sub(1), |index| index.saturating_sub(1));
        let mut found = None;
        for start in 0..=last_start {
            let tail = parts[start..].join(".");
            let dotted = format!(".{tail}");
            let candidates: Vec<&String> = checkpoint_modules
                .iter()
                .filter(|m| **m == tail || m.ends_with(&dotted))
                .collect();
            match candidates.as_slice() {
                [] => continue,
                [only] => {
                    found = Some((*only).clone());
                    break;
                }
                many => bail!(
                    "LoRA module {path} is ambiguous: {} EXL3 modules end with {tail}",
                    many.len()
                ),
            }
        }
        let module = found.with_context(|| {
            format!("LoRA module {path} matches no EXL3 projection of the model")
        })?;
        if let Some(what) = is_unsupported_target(&module) {
            bail!("LoRA module {path} targets {what} ({module}), which are not supported");
        }
        if let Some(previous) = owners.insert(module.clone(), path.to_owned()) {
            bail!("LoRA modules {previous} and {path} both target {module}");
        }
        resolved.insert(module, path.to_owned());
    }
    Ok(resolved)
}

/// The adapter installed for one model folder, and what the load attached.
struct Active {
    adapter: Adapter,
    base: PathBuf,
    /// Checkpoint module → adapter module, filled on the first projection of `base`.
    resolved: Option<BTreeMap<String, String>>,
    attached: BTreeSet<String>,
}

static ACTIVE: std::sync::Mutex<Option<Active>> = std::sync::Mutex::new(None);

fn active() -> Result<std::sync::MutexGuard<'static, Option<Active>>> {
    ACTIVE
        .lock()
        .map_err(|_| anyhow::anyhow!("LoRA state lock poisoned"))
}

/// Installs `adapter` for the model folder `base`: every later EXL3 projection loaded from that
/// folder picks up its factors. Other checkpoints (drafters, MTP heads) are left untouched.
pub fn install(adapter: Adapter, base: &Path) -> Result<()> {
    let base = base
        .canonicalize()
        .with_context(|| format!("model directory {}", base.display()))?;
    *active()? = Some(Active {
        adapter,
        base,
        resolved: None,
        attached: BTreeSet::new(),
    });
    Ok(())
}

/// Removes the installed adapter (tests and model switches).
pub fn uninstall() -> Result<()> {
    *active()? = None;
    Ok(())
}

pub fn installed() -> Result<bool> {
    Ok(active()?.is_some())
}

/// What a finished load attached, for the bridge's ready event.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Summary {
    pub directory: PathBuf,
    pub format: &'static str,
    pub rank: usize,
    pub scale: f32,
    pub modules: usize,
}

/// Factors for the checkpoint projection `prefix` (padded to `rows`×`cols`), or `None` when no
/// adapter is installed for this checkpoint or it does not touch `prefix`.
pub fn factors_for(
    checkpoint: &Checkpoint,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<Factors>> {
    let mut guard = active()?;
    let Some(active) = guard.as_mut() else {
        return Ok(None);
    };
    if checkpoint.path != active.base {
        return Ok(None);
    }
    if active.resolved.is_none() {
        ensure!(
            SUPPORTED_MODEL_TYPES.contains(&checkpoint.model_type.as_str()),
            "LoRA adapters are not supported on model type {:?}",
            checkpoint.model_type
        );
        active.resolved = Some(resolve(active.adapter.module_names(), &checkpoint.modules)?);
    }
    let Some(module) = active
        .resolved
        .as_ref()
        .and_then(|resolved| resolved.get(prefix))
        .cloned()
    else {
        return Ok(None);
    };
    let factors = active.adapter.factors(&module)?;
    ensure!(
        factors.inputs <= rows
            && rows - factors.inputs < 128
            && factors.outputs <= cols
            && cols - factors.outputs < 128,
        "LoRA module {module} is {}x{} but {prefix} is {rows}x{cols}",
        factors.inputs,
        factors.outputs
    );
    active.attached.insert(prefix.to_owned());
    Ok(Some(pad(factors, rows, cols)))
}

/// Zero-extends `A` rows and `B` columns to the projection's 128-aligned EXL3 dimensions.
pub fn pad(factors: Factors, rows: usize, cols: usize) -> Factors {
    let rank = factors.rank;
    let mut a = factors.a;
    a.resize(rows * rank, 0.0);
    let mut b = vec![0.0; rank * cols];
    for r in 0..rank {
        b[r * cols..r * cols + factors.outputs]
            .copy_from_slice(&factors.b[r * factors.outputs..(r + 1) * factors.outputs]);
    }
    Factors {
        inputs: rows,
        outputs: cols,
        rank,
        a,
        b,
    }
}

/// Checks after a model load that every adapter module reached a projection of `checkpoint`.
pub fn verify_attached(path: &Path, model_type: &str) -> Result<Option<Summary>> {
    let guard = active()?;
    let Some(active) = guard.as_ref() else {
        return Ok(None);
    };
    let path = path
        .canonicalize()
        .with_context(|| format!("model directory {}", path.display()))?;
    ensure!(
        path == active.base,
        "the LoRA adapter was installed for {}, not {}",
        active.base.display(),
        path.display()
    );
    let resolved = active.resolved.as_ref().with_context(|| {
        format!(
            "model type {model_type:?} loaded no EXL3 projection the LoRA adapter could attach to"
        )
    })?;
    let missing: Vec<&String> = resolved
        .keys()
        .filter(|module| !active.attached.contains(*module))
        .collect();
    ensure!(
        missing.is_empty(),
        "LoRA modules never reached an EXL3 projection of this model: {}",
        missing
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(Some(Summary {
        directory: active.adapter.directory.clone(),
        format: active.adapter.format.name(),
        rank: active.adapter.rank,
        scale: active.adapter.scale,
        modules: resolved.len(),
    }))
}

impl Summary {
    /// Identity folded into persisted tuning keys, so adapted runs never reuse base calibrations.
    pub fn key(&self) -> String {
        format!(
            "lora={}:{}:{}",
            self.directory.display(),
            self.rank,
            self.scale.to_bits()
        )
    }
}

/// Factors resident on the GPU in F16, ready for `y + (x·A)·B`.
#[cfg(feature = "mlx")]
pub struct Delta {
    a: crate::array::Array,
    b: crate::array::Array,
}

#[cfg(feature = "mlx")]
impl Delta {
    pub fn new(factors: &Factors) -> Result<Self> {
        use crate::array::{Array, Dtype};
        let rank = i32::try_from(factors.rank)?;
        let a = Array::from_f32(&factors.a, &[i32::try_from(factors.inputs)?, rank])?
            .astype(Dtype::Float16)?;
        let b = Array::from_f32(&factors.b, &[rank, i32::try_from(factors.outputs)?])?
            .astype(Dtype::Float16)?;
        Array::eval_many(&[&a, &b])?;
        Ok(Self { a, b })
    }

    /// `base + (x·A)·B`, in F16, cast to the base's dtype.
    pub fn apply(
        &self,
        x: &crate::array::Array,
        base: crate::array::Array,
    ) -> Result<crate::array::Array> {
        use crate::array::Dtype;
        let input = if x.dtype() == Dtype::Float16 {
            x.matmul(&self.a)?
        } else {
            x.astype(Dtype::Float16)?.matmul(&self.a)?
        };
        let delta = input.matmul(&self.b)?;
        let delta = if base.dtype() == Dtype::Float16 {
            delta
        } else {
            delta.astype(base.dtype())?
        };
        base.add(&delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn modules(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| (*s).to_owned()).collect()
    }

    /// Writes a safetensors file of F32 matrices.
    pub(crate) fn write_f32(path: &Path, tensors: &[(&str, [usize; 2], Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, values) in tensors {
            assert_eq!(values.len(), shape[0] * shape[1]);
            let start = payload.len();
            for v in values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                (*name).to_owned(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).unwrap();
    }

    /// Installation, attachment and the post-load check, on a fake checkpoint (no GPU).
    #[test]
    fn attachment_is_scoped_to_the_model_and_checked_after_load() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model");
        let other = dir.path().join("draft");
        std::fs::create_dir(&model).unwrap();
        std::fs::create_dir(&other).unwrap();
        let adapter_dir = dir.path().join("adapter");
        std::fs::create_dir(&adapter_dir).unwrap();
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            json!({"fine_tune_type": "lora", "lora_parameters": {"rank": 1, "scale": 2.0}})
                .to_string(),
        )
        .unwrap();
        write_f32(
            &adapter_dir.join("adapters.safetensors"),
            &[
                (
                    "model.layers.0.self_attn.q_proj.lora_a",
                    [2, 1],
                    vec![1.0, 2.0],
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_b",
                    [1, 3],
                    vec![1.0, 2.0, 3.0],
                ),
                (
                    "model.layers.0.self_attn.k_proj.lora_a",
                    [2, 1],
                    vec![1.0, 1.0],
                ),
                (
                    "model.layers.0.self_attn.k_proj.lora_b",
                    [1, 3],
                    vec![1.0, 1.0, 1.0],
                ),
            ],
        );
        let checkpoint = |path: &Path, model_type: &str| Checkpoint {
            path: path.canonicalize().unwrap(),
            model_type: model_type.into(),
            bits: None,
            size_bytes: 0,
            modules: modules(&[
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.k_proj",
            ]),
            tensors: BTreeMap::new(),
        };
        let (target, draft) = (
            checkpoint(&model, "qwen3_5_moe"),
            checkpoint(&other, "qwen3_5_moe"),
        );
        let q = "model.language_model.layers.0.self_attn.q_proj";
        let k = "model.language_model.layers.0.self_attn.k_proj";

        uninstall().unwrap();
        assert!(factors_for(&target, q, 128, 128).unwrap().is_none());
        assert!(verify_attached(&model, "qwen3_5_moe").unwrap().is_none());

        install(Adapter::open(&adapter_dir, 1.0).unwrap(), &model).unwrap();
        // Another checkpoint with the same module names (a drafter) is untouched.
        assert!(factors_for(&draft, q, 128, 128).unwrap().is_none());
        let factors = factors_for(&target, q, 128, 128).unwrap().unwrap();
        assert_eq!(
            (factors.inputs, factors.outputs, factors.rank),
            (128, 128, 1)
        );
        assert_eq!(&factors.a[..3], [1.0, 2.0, 0.0]);
        assert_eq!(&factors.b[..4], [2.0, 4.0, 6.0, 0.0]);
        // k_proj was never built: the load check names it.
        let message = verify_attached(&model, "qwen3_5_moe")
            .unwrap_err()
            .to_string();
        assert!(message.contains(k) && !message.contains(q), "{message}");
        assert!(factors_for(&target, k, 128, 128).unwrap().is_some());
        let summary = verify_attached(&model, "qwen3_5_moe").unwrap().unwrap();
        assert_eq!(
            (summary.format, summary.rank, summary.scale, summary.modules),
            ("mlx-lm", 1, 2.0, 2)
        );
        assert!(verify_attached(&other, "qwen3_5_moe").is_err());
        // Projections smaller than the adapter, or more than 127 padded columns away, are refused.
        assert!(factors_for(&target, q, 1, 128).is_err());
        assert!(factors_for(&target, q, 128, 256).is_err());

        // Unsupported model types and unattachable loads are errors, not silent no-ops.
        install(Adapter::open(&adapter_dir, 1.0).unwrap(), &model).unwrap();
        assert!(factors_for(&checkpoint(&model, "qwen4_exp"), q, 128, 128).is_err());
        install(Adapter::open(&adapter_dir, 1.0).unwrap(), &model).unwrap();
        assert!(
            verify_attached(&model, "inkling2_loop")
                .unwrap_err()
                .to_string()
                .contains("no EXL3")
        );
        uninstall().unwrap();
    }

    /// Physical check on a real EXL3 projection (`MLXL3_QWEN_TEST_MODEL`, a Qwen 3.5/3.6 folder):
    /// single and grouped projections at 1, 5 and 30 rows (decode, small batch and the ≥24-row
    /// split path) against an independent F64 CPU delta; a zero-B adapter must be bit-identical
    /// to the quantized path.
    #[cfg(feature = "mlx")]
    #[test]
    #[ignore = "needs Apple GPU and MLXL3_QWEN_TEST_MODEL"]
    fn physical_exl3_projection_adds_exactly_one_lora_delta() -> Result<()> {
        use crate::array::{Array, Dtype};
        use crate::linear::{Exl3Group, Exl3Linear};
        let model = PathBuf::from(std::env::var("MLXL3_QWEN_TEST_MODEL")?);
        let checkpoint = crate::checkpoint::inspect(&model)?;
        let k_proj = checkpoint
            .modules
            .iter()
            .find(|m| m.ends_with("self_attn.k_proj"))
            .context("no self_attn.k_proj")?
            .clone();
        let v_proj = k_proj.replace("k_proj", "v_proj");
        let layer_tail = |m: &str| m[m.find("layers.").unwrap()..].to_owned();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        uninstall()?;
        let base = Exl3Linear::from_checkpoint(&checkpoint, &k_proj)?;
        let (rows, cols) = (base.input_dims() as usize, base.output_dims() as usize);
        let rank = 8;
        let scale = 0.75f32;
        let a: Vec<f32> = (0..rows * rank).map(|_| next() * 0.05).collect();
        let b: Vec<f32> = (0..rank * cols).map(|_| next() * 0.05).collect();
        let dir = tempfile::tempdir()?;
        let write = |name: &str, b_values: &[f32]| -> Result<PathBuf> {
            let path = dir.path().join(name);
            std::fs::create_dir(&path)?;
            std::fs::write(
                path.join("adapter_config.json"),
                json!({"fine_tune_type": "lora", "lora_parameters": {"rank": rank, "scale": scale}}).to_string(),
            )?;
            write_f32(
                &path.join("adapters.safetensors"),
                &[
                    (
                        &format!("model.{}.lora_a", layer_tail(&k_proj)),
                        [rows, rank],
                        a.clone(),
                    ),
                    (
                        &format!("model.{}.lora_b", layer_tail(&k_proj)),
                        [rank, cols],
                        b_values.to_vec(),
                    ),
                ],
            );
            Ok(path)
        };
        let adapted = write("adapted", &b)?;
        let zero = write("zero", &vec![0.0; rank * cols])?;

        let base_group = Exl3Group::new(vec![
            Exl3Linear::from_checkpoint(&checkpoint, &k_proj)?,
            Exl3Linear::from_checkpoint(&checkpoint, &v_proj)?,
        ])?;
        let load = |adapter: &Path| -> Result<(Exl3Linear, Exl3Group)> {
            install(Adapter::open(adapter, 1.0)?, &model)?;
            let linear = Exl3Linear::from_checkpoint(&checkpoint, &k_proj)?;
            let group = Exl3Group::new(vec![
                Exl3Linear::from_checkpoint(&checkpoint, &k_proj)?,
                Exl3Linear::from_checkpoint(&checkpoint, &v_proj)?,
            ])?;
            ensure!(verify_attached(&model, &checkpoint.model_type)?.is_some());
            uninstall()?;
            Ok((linear, group))
        };
        let (lora_linear, lora_group) = load(&adapted)?;
        let (zero_linear, zero_group) = load(&zero)?;

        // The engine rounds A and s·B to F16 once; the oracle starts from those rounded values.
        let f16 = |v: f32| half::f16::from_f32(v).to_f32() as f64;
        let a16: Vec<f64> = a.iter().map(|&v| f16(v)).collect();
        let b16: Vec<f64> = b.iter().map(|&v| f16(v * scale)).collect();
        let mut worst = 0.0f64;
        for tokens in [1usize, 5, 30] {
            let x_values: Vec<f32> = (0..tokens * rows).map(|_| next()).collect();
            let x = Array::from_f32(&x_values, &[1, tokens as i32, rows as i32])?
                .astype(Dtype::Float16)?;
            let x16: Vec<f64> = x
                .astype(Dtype::Float32)?
                .to_f32()?
                .iter()
                .map(|&v| v as f64)
                .collect();
            let bits = |y: &Array| -> Result<Vec<u32>> {
                Ok(y.astype(Dtype::Float32)?
                    .to_f32()?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect())
            };
            let y_base = base.forward(&x)?.astype(Dtype::Float32)?.to_f32()?;
            let y_lora = lora_linear.forward(&x)?.astype(Dtype::Float32)?.to_f32()?;
            ensure!(y_base.len() == tokens * cols && y_lora.len() == y_base.len());
            ensure!(y_lora.iter().all(|v| v.is_finite()));
            ensure!(
                bits(&zero_linear.forward(&x)?)? == bits(&base.forward(&x)?)?,
                "zero-B adapter changed the output at {tokens} rows"
            );
            let group_base = base_group.forward(&x)?;
            let group_lora = lora_group.forward(&x)?;
            let group_zero = zero_group.forward(&x)?;
            ensure!(group_base.len() == 2 && group_lora.len() == 2 && group_zero.len() == 2);
            // v_proj has no adapter: identical bits in the adapted group.
            ensure!(
                bits(&group_lora[1])? == bits(&group_base[1])?,
                "unadapted group member changed"
            );
            ensure!(
                bits(&group_zero[0])? == bits(&group_base[0])?,
                "zero-B group member changed"
            );
            let g_base = group_base[0].astype(Dtype::Float32)?.to_f32()?;
            let g_lora = group_lora[0].astype(Dtype::Float32)?.to_f32()?;
            let mut nonzero = 0usize;
            for t in 0..tokens {
                let hidden: Vec<f64> = (0..rank)
                    .map(|r| {
                        (0..rows)
                            .map(|i| x16[t * rows + i] * a16[i * rank + r])
                            .sum()
                    })
                    .collect();
                for c in 0..cols {
                    let delta: f64 = (0..rank).map(|r| hidden[r] * b16[r * cols + c]).sum();
                    for (y0, y1) in [(&y_base, &y_lora), (&g_base, &g_lora)] {
                        let (y0, y1) = (y0[t * cols + c] as f64, y1[t * cols + c] as f64);
                        let error = (y1 - y0 - delta).abs();
                        // F16 rounding of x·A, of the delta and of the sum, with F32 accumulation.
                        let bound = 4e-3 * (y1.abs() + delta.abs() + 1.0) + 2e-3;
                        ensure!(
                            error <= bound,
                            "{tokens} rows, column {c}: error {error} > {bound} (delta {delta})"
                        );
                        worst = worst.max(error / bound);
                        nonzero += usize::from(delta.abs() > 1e-3);
                    }
                }
            }
            ensure!(nonzero > tokens * cols, "the oracle delta is degenerate");
        }
        eprintln!("worst error / bound: {worst:.4}");
        Ok(())
    }

    #[test]
    fn peft_scale_follows_alpha_rank_and_rslora() {
        let base = json!({"peft_type": "LORA", "r": 8, "lora_alpha": 16});
        assert_eq!(parse_config(&base, Format::Peft).unwrap(), (8, 2.0));
        let mut rs = base.clone();
        rs["use_rslora"] = json!(true);
        let (_, scale) = parse_config(&rs, Format::Peft).unwrap();
        assert!((scale - 16.0 / 8f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn unsupported_peft_options_are_refused() {
        let base = json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8});
        for (key, value) in [
            ("use_dora", json!(true)),
            ("fan_in_fan_out", json!(true)),
            ("bias", json!("all")),
            ("rank_pattern", json!({"q_proj": 16})),
            ("alpha_pattern", json!({"q_proj": 16})),
            ("modules_to_save", json!(["lm_head"])),
            ("peft_type", json!("IA3")),
            ("r", json!(0)),
            ("r", json!(2.5)),
            ("r", json!(MAX_RANK + 1)),
            ("lora_alpha", json!("x")),
        ] {
            let mut config = base.clone();
            config[key] = value.clone();
            assert!(
                parse_config(&config, Format::Peft).is_err(),
                "{key}={value} must be refused"
            );
        }
        // Empty patterns and an explicit "none" bias are the PEFT defaults.
        let mut defaults = base.clone();
        defaults["rank_pattern"] = json!({});
        defaults["modules_to_save"] = Value::Null;
        defaults["bias"] = json!("none");
        assert!(parse_config(&defaults, Format::Peft).is_ok());
    }

    #[test]
    fn mlx_lm_config_reads_rank_and_scale_and_refuses_dora() {
        let config = json!({"fine_tune_type": "lora", "lora_parameters": {"rank": 16, "scale": 20.0, "dropout": 0.0}});
        assert_eq!(parse_config(&config, Format::MlxLm).unwrap(), (16, 20.0));
        let dora =
            json!({"fine_tune_type": "dora", "lora_parameters": {"rank": 16, "scale": 20.0}});
        assert!(parse_config(&dora, Format::MlxLm).is_err());
        assert!(parse_config(&json!({"fine_tune_type": "lora"}), Format::MlxLm).is_err());
    }

    #[test]
    fn keys_split_by_format() {
        assert_eq!(
            split_key(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                Format::Peft
            ),
            Some(("base_model.model.model.layers.0.self_attn.q_proj", true))
        );
        assert_eq!(
            split_key("m.lora_B.weight", Format::Peft),
            Some(("m", false))
        );
        assert_eq!(split_key("m.lora_magnitude_vector", Format::Peft), None);
        assert_eq!(split_key("m.lora_a", Format::Peft), None);
        assert_eq!(
            split_key("model.layers.3.mlp.down_proj.lora_b", Format::MlxLm),
            Some(("model.layers.3.mlp.down_proj", false))
        );
        assert_eq!(split_key(".lora_a", Format::MlxLm), None);
    }

    #[test]
    fn names_resolve_by_longest_unique_suffix() {
        let checkpoint = modules(&[
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.1.self_attn.q_proj",
            "model.language_model.layers.10.self_attn.q_proj",
            "model.language_model.layers.0.mlp.experts.3.up_proj",
            "model.language_model.layers.0.mlp.shared_expert.up_proj",
            "lm_head",
        ]);
        let resolved = resolve(
            [
                "base_model.model.model.language_model.layers.0.self_attn.q_proj",
                "model.layers.1.self_attn.q_proj",
                "layers.10.self_attn.q_proj",
                "model.layers.0.mlp.shared_expert.up_proj",
            ],
            &checkpoint,
        )
        .unwrap();
        assert_eq!(
            resolved.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "model.language_model.layers.0.mlp.shared_expert.up_proj",
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.1.self_attn.q_proj",
                "model.language_model.layers.10.self_attn.q_proj",
            ]
        );
        // "layers.1.self_attn.q_proj" must not match "layers.10…" or "layers.11…".
        assert_eq!(
            resolved["model.language_model.layers.1.self_attn.q_proj"],
            "model.layers.1.self_attn.q_proj"
        );
    }

    #[test]
    fn resolution_errors_are_explicit() {
        let checkpoint = modules(&[
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.mlp.experts.3.up_proj",
            "model.visual.blocks.0.attn.q_proj",
            "lm_head",
            "model.embed_tokens",
        ]);
        for (adapter, error) in [
            // Regression: the unique suffix `self_attn.q_proj` once mapped layer 7 onto layer 0.
            ("model.layers.7.self_attn.q_proj", "matches no EXL3"),
            ("blocks.7.attn.q_proj", "matches no EXL3"),
            ("q_proj", "ambiguous"),
            ("model.layers.0.mlp.experts.3.up_proj", "routed experts"),
            ("base_model.model.lm_head", "output head"),
            ("model.embed_tokens", "embeddings"),
        ] {
            let message = resolve([adapter], &checkpoint).unwrap_err().to_string();
            assert!(message.contains(error), "{adapter}: {message}");
        }
        let message = resolve(
            [
                "model.layers.0.self_attn.q_proj",
                "x.model.layers.0.self_attn.q_proj",
            ],
            &checkpoint,
        )
        .unwrap_err()
        .to_string();
        assert!(message.contains("both target"), "{message}");
    }

    #[test]
    fn padding_zero_extends_inputs_and_outputs() {
        let factors = Factors {
            inputs: 2,
            outputs: 3,
            rank: 2,
            a: vec![1.0, 2.0, 3.0, 4.0],
            b: vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        };
        let padded = pad(factors, 4, 5);
        assert_eq!(padded.a, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            padded.b,
            [5.0, 6.0, 7.0, 0.0, 0.0, 8.0, 9.0, 10.0, 0.0, 0.0]
        );
    }

    /// Both stored layouts give the same engine-oriented factors, scale applied to B only.
    #[test]
    fn peft_and_mlx_lm_layouts_agree() {
        let dir = tempfile::tempdir().unwrap();
        // A_engine [in=3, r=2], B_engine [r=2, out=4].
        let a_engine = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_engine = vec![0.5, -1.0, 1.5, -2.0, 2.5, -3.0, 3.5, -4.0];
        let peft = dir.path().join("peft");
        std::fs::create_dir(&peft).unwrap();
        std::fs::write(
            peft.join("adapter_config.json"),
            json!({"peft_type": "LORA", "r": 2, "lora_alpha": 6}).to_string(),
        )
        .unwrap();
        write_f32(
            &peft.join("adapter_model.safetensors"),
            &[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    [2, 3],
                    transposed(&a_engine, 3, 2),
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    [4, 2],
                    transposed(&b_engine, 2, 4),
                ),
            ],
        );
        let mlx = dir.path().join("mlx");
        std::fs::create_dir(&mlx).unwrap();
        std::fs::write(
            mlx.join("adapter_config.json"),
            json!({"fine_tune_type": "lora", "lora_parameters": {"rank": 2, "scale": 3.0}})
                .to_string(),
        )
        .unwrap();
        write_f32(
            &mlx.join("adapters.safetensors"),
            &[
                (
                    "model.layers.0.self_attn.q_proj.lora_a",
                    [3, 2],
                    a_engine.clone(),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_b",
                    [2, 4],
                    b_engine.clone(),
                ),
            ],
        );
        let from_peft = Adapter::open(&peft, 1.0).unwrap();
        let from_mlx = Adapter::open(&mlx, 1.0).unwrap();
        let expected = Factors {
            inputs: 3,
            outputs: 4,
            rank: 2,
            a: a_engine,
            b: b_engine.iter().map(|v| v * 3.0).collect(),
        };
        assert_eq!(
            from_peft
                .factors("base_model.model.model.layers.0.self_attn.q_proj")
                .unwrap(),
            expected
        );
        assert_eq!(
            from_mlx.factors("model.layers.0.self_attn.q_proj").unwrap(),
            expected
        );
        // The user multiplier scales the adapter's own scale.
        assert_eq!(Adapter::open(&mlx, 0.5).unwrap().scale, 1.5);
    }

    #[test]
    fn malformed_adapters_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let config =
            json!({"fine_tune_type": "lora", "lora_parameters": {"rank": 2, "scale": 1.0}})
                .to_string();
        let case = |name: &str, tensors: &[(&str, [usize; 2], Vec<f32>)]| {
            let path = dir.path().join(name);
            std::fs::create_dir(&path).unwrap();
            std::fs::write(path.join("adapter_config.json"), &config).unwrap();
            write_f32(&path.join("adapters.safetensors"), tensors);
            Adapter::open(&path, 1.0).unwrap_err().to_string()
        };
        assert!(case("half", &[("m.lora_a", [3, 2], vec![0.0; 6])]).contains("both be present"));
        assert!(
            case(
                "rank",
                &[
                    ("m.lora_a", [3, 4], vec![0.0; 12]),
                    ("m.lora_b", [4, 2], vec![0.0; 8])
                ]
            )
            .contains("rank")
        );
        assert!(
            case("other", &[("m.magnitude", [1, 2], vec![0.0; 2])]).contains("not a LoRA factor")
        );
        // Values are read lazily: a non-finite factor fails when the projection asks for it.
        let nan = dir.path().join("nan");
        std::fs::create_dir(&nan).unwrap();
        std::fs::write(nan.join("adapter_config.json"), &config).unwrap();
        write_f32(
            &nan.join("adapters.safetensors"),
            &[
                ("m.lora_a", [1, 2], vec![f32::NAN, 0.0]),
                ("m.lora_b", [2, 1], vec![0.0; 2]),
            ],
        );
        let adapter = Adapter::open(&nan, 1.0).unwrap();
        assert!(
            adapter
                .factors("m")
                .unwrap_err()
                .to_string()
                .contains("non-finite")
        );
        // An overflowing scale is refused too.
        let huge = Adapter::open(&nan, f32::MAX);
        assert!(huge.is_ok(), "scale 1·MAX is finite");
        std::fs::write(
            nan.join("adapter_config.json"),
            json!({"fine_tune_type": "lora", "lora_parameters": {"rank": 2, "scale": 1e30}})
                .to_string(),
        )
        .unwrap();
        assert!(
            Adapter::open(&nan, 1e30)
                .unwrap_err()
                .to_string()
                .contains("overflows")
        );

        let missing = dir.path().join("missing");
        std::fs::create_dir(&missing).unwrap();
        assert!(
            Adapter::open(&missing, 1.0)
                .unwrap_err()
                .to_string()
                .contains("no adapter_model")
        );
        std::fs::write(missing.join("adapter_model.safetensors"), b"").unwrap();
        std::fs::write(missing.join("adapters.safetensors"), b"").unwrap();
        assert!(
            Adapter::open(&missing, 1.0)
                .unwrap_err()
                .to_string()
                .contains("both")
        );
        assert!(Adapter::open(&nan, f32::NAN).is_err());
    }
}
