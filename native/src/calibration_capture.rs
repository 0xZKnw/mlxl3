//! Calibration capture through the engine's own forward pass (CONVERT-RUST C4a).
//!
//! The input rows of every named projection are collected while a source (BF16)
//! checkpoint runs one sequence at a time, as PonyExl3's
//! `capture_calibration_activations` does through `mlx_lm`. The engine computes
//! in F16, not BF16, so the rows are close to, never bit-identical with, PonyExl3's.
// Without `chat` only the `observe` hook (always a no-op there) is reachable.
#![cfg_attr(not(feature = "chat"), allow(dead_code))]
use crate::array::Array;
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use std::collections::BTreeMap;

thread_local! {
    static ACTIVE: RefCell<Option<Collector>> = const { RefCell::new(None) };
}

/// Up to `rows` input rows per module key, in forward order.
struct Collector {
    rows: usize,
    counts: BTreeMap<String, usize>,
    widths: BTreeMap<String, usize>,
    pending: Vec<(String, Array)>,
    /// F16 little-endian rows per key.
    data: BTreeMap<String, Vec<u8>>,
}

impl Collector {
    fn new(rows: usize) -> Self {
        Self {
            rows,
            counts: BTreeMap::new(),
            widths: BTreeMap::new(),
            pending: Vec::new(),
            data: BTreeMap::new(),
        }
    }

    /// `_ActivationCollector.add`: the first rows still needed, flattened to `[N, width]`.
    fn add(&mut self, key: &str, x: &Array) -> Result<()> {
        let count = self.counts.get(key).copied().unwrap_or(0);
        let need = self.rows.saturating_sub(count);
        if need == 0 {
            return Ok(());
        }
        let shape = x.shape();
        let width = *shape.last().context("captured input has no rank")?;
        ensure!(width > 0, "{key}: empty captured width");
        let flat_rows = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .context("captured row count overflow")?;
        let width_usize = usize::try_from(width)?;
        match self.widths.get(key) {
            Some(&known) => ensure!(known == width_usize, "{key}: captured width changed"),
            None => {
                self.widths.insert(key.to_owned(), width_usize);
            }
        }
        let take = flat_rows.min(need);
        self.counts.insert(key.to_owned(), count + take);
        if take == 0 {
            return Ok(());
        }
        let flat = x.reshape(&[i32::try_from(flat_rows)?, width])?;
        let rows = flat
            .slice(0, 0, i32::try_from(take)?)?
            .astype(crate::array::Dtype::Float16)?;
        self.pending.push((key.to_owned(), rows));
        Ok(())
    }

    /// Evaluates the pending rows and moves them to host memory.
    fn flush(&mut self) -> Result<()> {
        for (key, rows) in self.pending.drain(..) {
            rows.eval()?;
            let bytes = rows.to_bytes()?;
            self.data.entry(key).or_default().extend_from_slice(&bytes);
        }
        Ok(())
    }

    fn complete(&self) -> bool {
        !self.counts.is_empty() && self.counts.values().all(|&n| n >= self.rows)
    }
}

/// Records `x` as an input of projection `key` while a capture is active.
pub(crate) fn observe(key: &str, x: &Array) -> Result<()> {
    ACTIVE.with(|active| match active.borrow_mut().as_mut() {
        Some(collector) => collector.add(key, x),
        None => Ok(()),
    })
}

#[cfg(feature = "chat")]
thread_local! {
    static INKLING: RefCell<Option<crate::inkling_calibration::CaptureFile>> = const { RefCell::new(None) };
}

/// Only the source expert path calls this hook. The teacher follows the same
/// forward but does not transfer activations to the host.
#[cfg(feature = "chat")]
pub(crate) fn observe_expert(
    layer: usize,
    expert: usize,
    inputs: &Array,
    down_inputs: &Array,
) -> Result<()> {
    INKLING.with(|state| {
        let mut state = state.borrow_mut();
        let Some(capture) = state.as_mut() else {
            return Ok(());
        };
        let f16 = |rows: &Array| rows.astype(crate::array::Dtype::Float16)?.to_bytes();
        capture.record(layer, expert, &f16(inputs)?, &f16(down_inputs)?)
    })
}

#[cfg(not(feature = "chat"))]
pub(crate) fn observe_expert(_: usize, _: usize, _: &Array, _: &Array) -> Result<()> {
    Ok(())
}

#[cfg(feature = "chat")]
fn run_inkling(
    checkpoint: &crate::checkpoint::Checkpoint,
    output: &std::path::Path,
    text_path: &std::path::Path,
    options: &Options,
) -> Result<serde_json::Value> {
    use crate::inkling_calibration::{CaptureFile, Layout};
    use sha2::{Digest, Sha256};
    let started = std::time::Instant::now();
    ensure!(
        options.rows > 0 && options.seq_len > 0 && options.max_seqs != Some(0),
        "rows, sequence length and sequence count must be positive"
    );
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(checkpoint.path.join("config.json"))?)?;
    let layout: Layout = serde_json::from_value(config["text_config"].clone())?;
    let tokenizer = tokenizers::Tokenizer::from_file(checkpoint.path.join("tokenizer.json"))
        .map_err(|error| anyhow::anyhow!("loading tokenizer.json: {error}"))?;
    let text = std::fs::read_to_string(text_path)?;
    let encoded = tokenizer
        .encode(text.as_str(), true)
        .map_err(|error| anyhow::anyhow!("tokenizing calibration: {error}"))?;
    let ids = encoded.get_ids();
    ensure!(!ids.is_empty(), "the calibration text produced no tokens");
    let mut model = crate::inkling2::Inkling2::from_source(checkpoint)?;
    let file = CaptureFile::create(output, layout, options.rows)?;
    // Remove the unpublished file and the thread-local observer even on a forward error.
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            INKLING.with(|s| s.borrow_mut().take());
        }
    }
    INKLING.with(|cell| {
        let mut state = cell.borrow_mut();
        ensure!(
            state.is_none(),
            "an Inkling calibration capture is already active"
        );
        *state = Some(file);
        Ok(())
    })?;
    let _scope = Scope;
    let mut seqs = 0;
    let mut processed = 0;
    let mut digest = Sha256::new();
    let max_seqs = options
        .max_seqs
        .unwrap_or(ids.len().div_ceil(options.seq_len));
    for sequence in ids.chunks(options.seq_len).take(max_seqs) {
        model.reset();
        for chunk in sequence.chunks(128) {
            let logits = model.forward_tokens(chunk)?;
            ensure!(
                logits.shape() == [1, 1, model.unpadded_vocab()]
                    && logits.to_f32()?.iter().all(|v| v.is_finite()),
                "invalid Inkling calibration logits"
            );
            for token in chunk {
                digest.update(token.to_le_bytes());
            }
            processed += chunk.len();
        }
        seqs += 1;
        crate::array::clear_cache()?;
        eprintln!("capture: Inkling sequence {seqs}/{max_seqs}, {processed} tokens");
        if INKLING.with(|s| s.borrow().as_ref().is_some_and(CaptureFile::complete)) {
            break;
        }
    }
    let file = INKLING
        .with(|cell| cell.borrow_mut().take())
        .context("Inkling capture ended")?;
    let (keys, minimum) = file.finish(output)?;
    Ok(serde_json::json!({
        "output":output, "source_dir":checkpoint.path, "model_type":checkpoint.model_type,
        "captured_count":keys.len(), "modules":keys, "rows":options.rows, "seq_len":options.seq_len,
        "seqs_run":seqs, "dtype":"float16", "encoded_tokens":ids.len(), "tokens":processed,
        "token_sha256":format!("{:x}", digest.finalize()), "missing":[], "expert_fallback":[],
        "minimum_routed_rows":minimum, "seconds":started.elapsed().as_secs_f64()
    }))
}

/// Installs a collector for the current thread and removes it on drop.
struct Session;

impl Session {
    fn start(rows: usize) -> Result<Self> {
        ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            ensure!(active.is_none(), "a calibration capture is already active");
            *active = Some(Collector::new(rows));
            Ok(())
        })?;
        Ok(Self)
    }

    fn with<T>(&self, f: impl FnOnce(&mut Collector) -> Result<T>) -> Result<T> {
        ACTIVE.with(|active| f(active.borrow_mut().as_mut().context("capture ended")?))
    }

    fn finish(self) -> Result<Collector> {
        ACTIVE
            .with(|active| active.borrow_mut().take())
            .context("capture ended")
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.borrow_mut().take());
    }
}

/// `_load_text_tokens`: the corpus doubled until it holds `min_tokens`.
pub fn repeat_tokens(mut ids: Vec<u32>, min_tokens: usize) -> Result<Vec<u32>> {
    ensure!(!ids.is_empty(), "the calibration text produced no tokens");
    while ids.len() < min_tokens {
        let copy = ids.clone();
        ids.extend_from_slice(&copy);
    }
    Ok(ids)
}

/// The capture schedule of `capture_calibration_activations`: minimum token count
/// and the number of sequences to run.
pub fn schedule(rows: usize, seq_len: usize, max_seqs: Option<usize>) -> Result<(usize, usize)> {
    ensure!(rows > 0, "rows must be positive");
    ensure!(seq_len > 0, "seq_len must be positive");
    let min_tokens = match max_seqs {
        None => seq_len,
        Some(n) => seq_len
            .checked_mul(n.max(1))
            .context("token count overflow")?,
    }
    .max(rows);
    let max_seqs = max_seqs.unwrap_or_else(|| rows.div_ceil(seq_len).max(1));
    Ok((min_tokens, max_seqs))
}

/// One F16 safetensors file, tensors sorted by name, with string metadata.
fn write_safetensors(
    path: &std::path::Path,
    tensors: &BTreeMap<String, (usize, usize, Vec<u8>)>,
    metadata: &BTreeMap<&str, String>,
) -> Result<()> {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), serde_json::to_value(metadata)?);
    let mut offset = 0usize;
    for (name, (rows, width, bytes)) in tensors {
        ensure!(bytes.len() == rows * width * 2, "{name}: wrong byte count");
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F16",
                "shape": [rows, width],
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        offset += bytes.len();
    }
    let mut text = serde_json::to_vec(&header)?;
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }
    let directory = path.parent().context("output has no parent")?;
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(&(text.len() as u64).to_le_bytes())?;
    file.write_all(&text)?;
    for (_, _, bytes) in tensors.values() {
        file.write_all(bytes)?;
    }
    file.as_file().sync_all()?;
    file.persist_noclobber(path)
        .map_err(|error| error.error)
        .with_context(|| format!("cannot publish {}", path.display()))?;
    Ok(())
}

/// A source (unquantized) checkpoint: `config.json`, `tokenizer.json` and
/// safetensors weights, read through their headers.
fn source_checkpoint(dir: &std::path::Path) -> Result<crate::checkpoint::Checkpoint> {
    let path = dir
        .canonicalize()
        .with_context(|| format!("model directory {}", dir.display()))?;
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
    ensure!(
        path.join("tokenizer.json").is_file(),
        "missing tokenizer.json in {}",
        path.display()
    );
    let mut tensors = BTreeMap::new();
    let mut size_bytes = 0u64;
    let mut files: Vec<_> = std::fs::read_dir(&path)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    files.sort();
    for file in files {
        let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !(name.starts_with("model") && name.ends_with(".safetensors")) {
            continue;
        }
        size_bytes += file.metadata()?.len();
        for (tensor, info) in crate::checkpoint::read_header(&file)? {
            ensure!(
                tensors.insert(tensor.clone(), info).is_none(),
                "duplicate tensor {tensor}"
            );
        }
    }
    ensure!(!tensors.is_empty(), "checkpoint has no safetensors weights");
    Ok(crate::checkpoint::Checkpoint {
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

/// The source architectures whose forward pass can capture calibration rows.
#[cfg(feature = "chat")]
enum Source {
    /// Dense LFM2 and LFM3 text checkpoints.
    Lfm2(Box<crate::lfm2::Lfm2>),
    /// Dense Qwen3.5 text checkpoints (CONVERT-QWEN).
    Qwen(Box<crate::qwen35::Qwen35Moe>),
}

/// Model types `capture-calibration` and `teacher-logits` accept.
pub const CAPTURE_MODEL_TYPES: [&str; 3] = ["lfm2", "lfm3", "qwen3_5"];

/// Batched prefill slice of the Qwen calibration pass (positions are unchanged).
const QWEN_SLICE: usize = 512;

#[cfg(feature = "chat")]
impl Source {
    fn load(checkpoint: &crate::checkpoint::Checkpoint) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(checkpoint.path.join("config.json"))?)?;
        match checkpoint.model_type.as_str() {
            "lfm2" | "lfm3" => {
                let model = crate::lfm2::Lfm2::from_config(
                    checkpoint,
                    serde_json::from_value(config)?,
                    "model",
                )?;
                ensure!(
                    model.supports_batched_prefill(),
                    "calibration needs dense feed-forward layers"
                );
                Ok(Self::Lfm2(Box::new(model)))
            }
            "qwen3_5" => {
                let text = config.get("text_config").unwrap_or(&config);
                ensure!(
                    text.get("num_experts")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0)
                        == 0,
                    "Qwen calibration supports dense checkpoints (routed experts are not captured)"
                );
                Ok(Self::Qwen(Box::new(
                    crate::qwen35::Qwen35Moe::from_checkpoint(checkpoint)?,
                )))
            }
            other => anyhow::bail!(
                "calibration supports dense LFM2/LFM3/Qwen3.5 text checkpoints, not {other:?}"
            ),
        }
    }

    /// Final-norm hidden states of every position, `[1, T, hidden]`.
    fn hidden(&mut self, tokens: &[u32]) -> Result<Array> {
        match self {
            Self::Lfm2(model) => model.calibration_hidden(tokens),
            Self::Qwen(model) => model.calibration_hidden(tokens, QWEN_SLICE),
        }
    }

    fn project_rows(&self, rows: &Array) -> Result<Array> {
        match self {
            Self::Lfm2(model) => model.project_rows(rows),
            Self::Qwen(model) => model.project_rows(rows),
        }
    }

    /// Whether the output head is converted as an `lm_head` module: always for Qwen
    /// (a tied head is quantized from the embeddings), when stored for LFM.
    fn captures_head(&self, checkpoint: &crate::checkpoint::Checkpoint) -> bool {
        match self {
            Self::Lfm2(_) => checkpoint.tensors.contains_key("lm_head.weight"),
            Self::Qwen(_) => true,
        }
    }
}

#[cfg(feature = "chat")]
pub struct Options {
    pub rows: usize,
    pub seq_len: usize,
    pub max_seqs: Option<usize>,
}

#[cfg(feature = "chat")]
fn capture_flash(
    checkpoint: crate::checkpoint::Checkpoint,
    output: &std::path::Path,
    text_path: &std::path::Path,
    options: &Options,
) -> Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    let tokenizer = tokenizers::Tokenizer::from_file(checkpoint.path.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
    let text = std::fs::read_to_string(text_path)?;
    let tokens = tokenizer
        .encode(text.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenizing calibration: {e}"))?
        .get_ids()
        .to_vec();
    ensure!(
        !tokens.is_empty() && options.rows > 0,
        "empty Flash calibration"
    );
    let mut model = crate::qwen4::StreamingFlash::from_checkpoint(checkpoint)?;
    let mut file =
        crate::flash_calibration::CaptureFile::create(output, model.layout(), options.rows)?;
    let limit = options
        .max_seqs
        .unwrap_or(tokens.len().div_ceil(options.seq_len));
    let mut seqs = 0;
    let mut processed = 0;
    let mut digest = Sha256::new();
    for sequence in tokens.chunks(options.seq_len).take(limit) {
        model.capture(sequence, &mut file)?;
        for token in sequence {
            digest.update(token.to_le_bytes());
        }
        seqs += 1;
        processed += sequence.len();
        eprintln!("capture: sequence {seqs}/{limit}, {processed} Flash source tokens");
        crate::array::clear_cache()?;
        if file.complete() {
            break;
        }
    }
    let (keys, minimum) = file.finish(output)?;
    Ok(
        serde_json::json!({"output":output,"model_type":"qwen4_exp","captured_count":keys.len(),"modules":keys,"rows":options.rows,"seq_len":options.seq_len,"seqs_run":seqs,"tokens":processed,"encoded_tokens":tokens.len(),"token_sha256":format!("{:x}",digest.finalize()),"min_seen":minimum,"dtype":"float16","missing":[],"expert_fallback":[]}),
    )
}

/// `capture-calibration`: runs the source checkpoint over the text and writes the
/// per-module input rows (F16) to `output`. Returns a JSON summary.
#[cfg(feature = "chat")]
pub fn run(
    source: &std::path::Path,
    output: &std::path::Path,
    text_path: &std::path::Path,
    options: &Options,
) -> Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    ensure!(
        !output.exists(),
        "{} already exists; choose a new output",
        output.display()
    );
    ensure!(
        output.extension().and_then(|e| e.to_str()) == Some("safetensors"),
        "the output must be a .safetensors file"
    );
    let started = std::time::Instant::now();
    let checkpoint = source_checkpoint(source)?;
    if checkpoint.model_type == "inkling2_loop" {
        return run_inkling(&checkpoint, output, text_path, options);
    }
    ensure!(
        options.seq_len >= 24,
        "seq_len must be at least 24 (batched prefill)"
    );
    let (min_tokens, max_seqs) = schedule(options.rows, options.seq_len, options.max_seqs)?;
    if checkpoint.model_type == "qwen4_exp" {
        return capture_flash(checkpoint, output, text_path, options);
    }
    ensure!(
        CAPTURE_MODEL_TYPES.contains(&checkpoint.model_type.as_str()),
        "calibration capture supports dense LFM2/LFM3/Qwen3.5 and Inkling 2 Mini text checkpoints, not {:?}",
        checkpoint.model_type
    );
    let tokenizer = tokenizers::Tokenizer::from_file(checkpoint.path.join("tokenizer.json"))
        .map_err(|error| anyhow::anyhow!("loading tokenizer.json: {error}"))?;
    let text = std::fs::read_to_string(text_path)
        .with_context(|| format!("reading {}", text_path.display()))?;
    let ids = tokenizer
        .encode(text.as_str(), true)
        .map_err(|error| anyhow::anyhow!("tokenizing the calibration text: {error}"))?
        .get_ids()
        .to_vec();
    let encoded = ids.len();
    let tokens = repeat_tokens(ids, min_tokens)?;
    let mut digest = Sha256::new();
    for id in &tokens {
        digest.update(id.to_le_bytes());
    }
    let token_sha256 = format!("{:x}", digest.finalize());
    crate::array::set_default_cache_limit(512 << 20)?;
    let mut model = Source::load(&checkpoint)?;
    let head = model.captures_head(&checkpoint);
    let session = Session::start(options.rows)?;
    let mut seqs_run = 0usize;
    for chunk in tokens.chunks(options.seq_len) {
        if seqs_run >= max_seqs || session.with(|c| Ok(c.complete()))? {
            break;
        }
        if chunk.len() < options.seq_len {
            break;
        }
        let hidden = model.hidden(chunk)?;
        session.with(|collector| {
            if head {
                collector.add("lm_head", &hidden)?;
            }
            collector.flush()
        })?;
        seqs_run += 1;
        crate::array::clear_cache()?;
        eprintln!(
            "capture: sequence {seqs_run}/{max_seqs}, {} modules",
            session.with(|c| Ok(c.counts.len()))?
        );
    }
    let collector = session.finish()?;
    let mut missing = Vec::new();
    let mut tensors = BTreeMap::new();
    for (key, count) in &collector.counts {
        if *count < collector.rows {
            missing.push(key.clone());
            continue;
        }
        let width = collector.widths[key];
        let bytes = collector.data.get(key).cloned().unwrap_or_default();
        ensure!(
            bytes.len() == collector.rows * width * 2,
            "{key}: captured {} bytes, expected {}",
            bytes.len(),
            collector.rows * width * 2
        );
        let finite = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| half::f16::from_le_bytes(*b).is_finite());
        ensure!(finite, "{key}: captured rows are not finite");
        tensors.insert(key.clone(), (collector.rows, width, bytes));
    }
    ensure!(
        missing.is_empty(),
        "too few rows for {} modules (first {:?}); lengthen the text or raise --max-seqs",
        missing.len(),
        missing.first()
    );
    ensure!(!tensors.is_empty(), "no projection was captured");
    let metadata = BTreeMap::from([
        ("source_dir", checkpoint.path.display().to_string()),
        ("text_path", text_path.display().to_string()),
        ("rows", options.rows.to_string()),
        ("seq_len", options.seq_len.to_string()),
        ("seqs_run", seqs_run.to_string()),
        ("dtype", "float16".to_owned()),
        ("engine", "mlxl3 capture-calibration".to_owned()),
    ]);
    write_safetensors(output, &tensors, &metadata)?;
    Ok(serde_json::json!({
        "output": output.display().to_string(),
        "source_dir": checkpoint.path.display().to_string(),
        "model_type": checkpoint.model_type,
        "captured_count": tensors.len(),
        "modules": tensors.keys().collect::<Vec<_>>(),
        "rows": options.rows,
        "seq_len": options.seq_len,
        "seqs_run": seqs_run,
        "dtype": "float16",
        "encoded_tokens": encoded,
        "tokens": tokens.len(),
        "token_sha256": token_sha256,
        "missing": missing,
        "expert_fallback": Vec::<String>::new(),
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

/// A little-endian FP32 `.npy` (format 1.0) of shape `[rows, cols]`.
pub fn npy_f32(rows: usize, cols: usize, values: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        rows.checked_mul(cols) == Some(values.len()),
        "npy shape does not match its values"
    );
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    // Magic (6) + version (2) + length (2) + header + newline, aligned to 64 bytes.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + values.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&u16::try_from(header.len())?.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

/// `teacher-logits`: the source checkpoint's next-token logits for the first
/// `max_tokens` tokens of `text` (inputs are all tokens but the last), as FP32
/// `[tokens - 1, vocab]` `.npy`. Returns the tokens and shape.
#[cfg(feature = "chat")]
pub fn teacher_logits(
    source: &std::path::Path,
    text_path: &std::path::Path,
    max_tokens: usize,
    output: &std::path::Path,
) -> Result<serde_json::Value> {
    use std::io::Write;
    ensure!(
        !output.exists(),
        "{} already exists; choose a new output",
        output.display()
    );
    let checkpoint = source_checkpoint(source)?;
    ensure!(
        CAPTURE_MODEL_TYPES.contains(&checkpoint.model_type.as_str())
            || matches!(
                checkpoint.model_type.as_str(),
                "inkling2_loop" | "qwen4_exp"
            ),
        "teacher logits support dense LFM2/LFM3/Qwen3.5, Inkling 2 Mini and Qwen3.8 Flash Next text checkpoints, not {:?}",
        checkpoint.model_type
    );
    let tokenizer = tokenizers::Tokenizer::from_file(checkpoint.path.join("tokenizer.json"))
        .map_err(|error| anyhow::anyhow!("loading tokenizer.json: {error}"))?;
    let text = std::fs::read_to_string(text_path)
        .with_context(|| format!("reading {}", text_path.display()))?;
    let mut tokens = tokenizer
        .encode(text.as_str(), true)
        .map_err(|error| anyhow::anyhow!("tokenizing the validation text: {error}"))?
        .get_ids()
        .to_vec();
    tokens.truncate(max_tokens);
    ensure!(
        tokens.len() >= 25,
        "validation needs at least 25 tokens, the text gives {}",
        tokens.len()
    );
    let inputs = &tokens[..tokens.len() - 1];
    let rows = i32::try_from(inputs.len())?;
    crate::array::set_default_cache_limit(512 << 20)?;
    let logits = if checkpoint.model_type == "inkling2_loop" {
        let mut model = crate::inkling2::Inkling2::from_source(&checkpoint)?;
        let mut parts = Vec::new();
        for chunk in inputs.chunks(128) {
            let part = model.forward_all(chunk)?;
            parts.push(part.reshape(&[i32::try_from(chunk.len())?, model.unpadded_vocab()])?);
        }
        Array::concatenate(&parts.iter().collect::<Vec<_>>(), 0)?
    } else if checkpoint.model_type == "qwen4_exp" {
        crate::qwen4::StreamingFlash::from_checkpoint(checkpoint)?.logits(inputs)?
    } else {
        let mut model = Source::load(&checkpoint)?;
        let hidden = model.hidden(inputs)?;
        let width = *hidden
            .shape()
            .last()
            .context("hidden states have no rank")?;
        model
            .project_rows(&hidden.reshape(&[rows, width])?)?
            .astype(crate::array::Dtype::Float32)?
    };
    logits.eval()?;
    let shape = logits.shape().to_vec();
    ensure!(
        shape.len() == 2 && shape[0] == rows,
        "unexpected teacher logits shape {shape:?}"
    );
    let values = logits.to_f32()?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "teacher logits are not finite"
    );
    let cols = usize::try_from(shape[1])?;
    let bytes = npy_f32(inputs.len(), cols, &values)?;
    let directory = output.parent().context("output has no parent")?;
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(&bytes)?;
    file.as_file().sync_all()?;
    file.persist_noclobber(output)
        .map_err(|error| error.error)
        .with_context(|| format!("cannot publish {}", output.display()))?;
    Ok(serde_json::json!({
        "output": output.display().to_string(),
        "tokens": tokens,
        "positions": inputs.len(),
        "vocab": cols,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_ponyexl3() {
        // rows 250, seq 2048, no limit: one sequence of at least 2048 tokens.
        assert_eq!(schedule(250, 2048, None).unwrap(), (2048, 1));
        // More rows than one sequence holds.
        assert_eq!(schedule(5000, 2048, None).unwrap(), (5000, 3));
        assert_eq!(schedule(250, 2048, Some(4)).unwrap(), (8192, 4));
        assert_eq!(schedule(250, 2048, Some(0)).unwrap(), (2048, 0));
        assert!(schedule(0, 2048, None).is_err());
        assert!(schedule(1, 0, None).is_err());
    }

    #[test]
    fn tokens_double_until_long_enough() {
        assert_eq!(repeat_tokens(vec![1, 2, 3], 2).unwrap(), vec![1, 2, 3]);
        assert_eq!(
            repeat_tokens(vec![1, 2, 3], 7).unwrap(),
            vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]
        );
        assert!(repeat_tokens(Vec::new(), 1).is_err());
    }

    #[test]
    fn npy_header_is_aligned_and_numpy_shaped() {
        let bytes = npy_f32(2, 3, &[0.0, 1.0, 2.0, 3.0, 4.0, -1.5]).unwrap();
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let length = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + length) % 64, 0);
        let header = std::str::from_utf8(&bytes[10..10 + length]).unwrap();
        assert!(header.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"));
        assert!(header.ends_with('\n'));
        let parsed = crate::convert_io::parse_npy_header(&bytes).unwrap();
        assert_eq!(parsed.shape, vec![2, 3]);
        assert_eq!(bytes.len(), 10 + length + 24);
        assert_eq!(&bytes[bytes.len() - 4..], &(-1.5f32).to_le_bytes());
        assert!(npy_f32(2, 2, &[0.0]).is_err());
    }
}
