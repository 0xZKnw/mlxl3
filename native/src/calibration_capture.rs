//! Calibration capture through the engine's own forward pass (CONVERT-RUST C4a).
//!
//! The input rows of every named projection are collected while a source (BF16)
//! checkpoint runs one sequence at a time, as PonyExl3's
//! `capture_calibration_activations` does through `mlx_lm`. The engine computes
//! in F16, not BF16, so the rows are close to, never bit-identical with, PonyExl3's.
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

#[cfg(feature = "chat")]
pub struct Options {
    pub rows: usize,
    pub seq_len: usize,
    pub max_seqs: Option<usize>,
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
    ensure!(
        options.seq_len >= 24,
        "seq_len must be at least 24 (batched prefill)"
    );
    let (min_tokens, max_seqs) = schedule(options.rows, options.seq_len, options.max_seqs)?;
    let started = std::time::Instant::now();
    let checkpoint = source_checkpoint(source)?;
    ensure!(
        matches!(checkpoint.model_type.as_str(), "lfm2" | "lfm3"),
        "calibration capture supports dense LFM2/LFM3 text checkpoints, not {:?}",
        checkpoint.model_type
    );
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(checkpoint.path.join("config.json"))?)?;
    let head = checkpoint.tensors.contains_key("lm_head.weight");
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
    let mut model =
        crate::lfm2::Lfm2::from_config(&checkpoint, serde_json::from_value(config)?, "model")?;
    ensure!(
        model.supports_batched_prefill(),
        "calibration capture needs dense feed-forward layers"
    );
    let session = Session::start(options.rows)?;
    let mut seqs_run = 0usize;
    for chunk in tokens.chunks(options.seq_len) {
        if seqs_run >= max_seqs || session.with(|c| Ok(c.complete()))? {
            break;
        }
        if chunk.len() < options.seq_len {
            break;
        }
        let hidden = model.calibration_hidden(chunk)?;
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
}
