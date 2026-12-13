//! Kindling EXLR8 v2/v4 dense text shards. A manifest selects the stored width of each matrix.
use super::{Book, Family, Layout, Packed, Tensors};
use crate::checkpoint::{Checkpoint, TensorInfo, read_shard};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

mod checksums;
mod qwen4;
#[cfg(feature = "mlx")]
pub(crate) use checksums::{load_q8_head, valid_q8_values, verify_q8};
#[cfg(feature = "mlx")]
mod experts;
#[cfg(feature = "mlx")]
pub(crate) use experts::Experts;

fn width(text: &str) -> Option<u32> {
    let s = text.strip_prefix('k')?;
    let (n, half) = s.strip_suffix("p5").map_or((s, 0), |n| (n, 1));
    let rate = n.parse::<u32>().ok()?.checked_mul(2)?.checked_add(half)?;
    (1..=12).contains(&rate).then_some(rate)
}

fn codebook(name: &str, twice_rate: u32) -> Result<(Book, u32, bool)> {
    let e4m3 = !name.ends_with("-f16");
    let (book, vector) = match name.strip_suffix("-f16").unwrap_or(name) {
        "mcg" => (Book::Mcg, 1),
        "mul1" => (Book::Mul1, 1),
        "pmcgx" => (Book::Pmcgx, 2),
        "pmul1x" => (Book::Pmul1x, 2),
        _ => bail!("unsupported EXLR8 codebook {name}"),
    };
    ensure!(
        (1..=if e4m3 { 10 } else { 12 }).contains(&twice_rate)
            && (vector == 2 || twice_rate.is_multiple_of(2)),
        "unsupported EXLR8 width for {name}"
    );
    Ok((book, vector, e4m3))
}

fn manifest(root: &Path) -> Result<Value> {
    let dir = root.join("manifests");
    let mut files = Vec::new();
    for entry in fs::read_dir(if dir.exists() { dir.as_path() } else { root })? {
        let p = entry?.path();
        if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            n.starts_with("exlr8-manifest-")
                && (n.ends_with(".json") || n.ends_with(".safetensors"))
        }) {
            files.push(p);
        }
    }
    if files.is_empty() {
        return Ok(Value::Null);
    }
    if files.len() > 1 {
        files.retain(|p| p.file_stem().is_some_and(|n| n == "exlr8-manifest-home"));
        ensure!(
            files.len() == 1,
            "ambiguous EXLR8 manifest: place the selected manifest alone in manifests/"
        );
    }
    let p = &files[0];
    let m: Value = if p.extension().is_some_and(|e| e == "json") {
        serde_json::from_reader(fs::File::open(p)?)?
    } else {
        let (meta, tensors) = read_shard(p)?;
        ensure!(
            tensors.is_empty(),
            "EXLR8 manifest tensor overrides and precomputed slices are unsupported"
        );
        serde_json::from_str(
            meta.get("manifest")
                .context("missing EXLR8 manifest metadata")?,
        )?
    };
    ensure!(
        matches!(
            m["format"].as_str(),
            Some("exlr8-v4-manifest" | "exlr8-v2-manifest")
        ),
        "unsupported EXLR8 manifest format"
    );
    ensure!(
        (m["layers"].is_null() || m["layers"].as_object().is_some_and(|v| v.is_empty()))
            && m.get("qheal").is_none(),
        "EXLR8 routed experts and qheal overlays are unsupported"
    );
    if let Some(req) = m.get("requires") {
        let req = req.as_object().context("invalid manifest requires")?;
        ensure!(
            req.keys()
                .all(|s| matches!(s.as_str(), "mixing" | "stores" | "trellis"))
                && req
                    .get("mixing")
                    .is_none_or(|v| v == "none" || v == "width")
                && req
                    .get("stores")
                    .is_none_or(|v| v.as_array().is_some_and(Vec::is_empty)),
            "unsupported EXLR8 manifest requirements"
        );
        if let Some(list) = req.get("trellis") {
            for s in list.as_array().context("invalid required trellis list")? {
                let (k, b) = s
                    .as_str()
                    .and_then(|t| t.split_once(' '))
                    .context("invalid required codebook")?;
                codebook(b, width(k).context("invalid required width")?)?;
            }
        }
    }
    Ok(m)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    format: String,
    side: String,
    unit: Option<i64>,
    rotation: Option<String>,
    solve: String,
}

fn record(t: &TensorInfo, desc: Option<&Description>, rotations: &str) -> Result<[i64; 8]> {
    ensure!(
        t.dtype == "I64" && t.shape == [8],
        "invalid EXLR8 matrix record"
    );
    let bytes = t.read_bytes()?;
    let mut r = [0i64; 8];
    for (out, word) in r.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *out = i64::from_le_bytes(*word);
    }
    if let Some(d) = desc {
        let (kind, rate) = if let Some(k) = d.format.strip_prefix("trellis ") {
            let v = i64::from(width(k).context("invalid EXLR8 width")?);
            (1, if v % 2 == 0 { v / 2 } else { -v })
        } else {
            match d.format.as_str() {
                "bf16" => (6, 0),
                "fp32" => (7, 0),
                f => bail!("unsupported EXLR8 dense format {f}"),
            }
        };
        let side = match d.side.as_str() {
            "replicated" => 0,
            "out" => 1,
            "in" => 2,
            _ => bail!("unknown EXLR8 side"),
        };
        let rot = d.rotation.as_deref().unwrap_or("own");
        let rot_index = if rot == "own" {
            Some(0)
        } else {
            rotations
                .split(',')
                .position(|s| s.trim() == rot)
                .map(|p| p as i64 + 1)
        };
        ensure!(
            rot_index.is_some() && (r[6] == 0 || Some(r[6]) == rot_index),
            "conflicting EXLR8 rotation"
        );
        let solve = match d.solve.as_str() {
            "copy" | "rtn" => 0,
            "hessian" => 1,
            _ => bail!("unknown EXLR8 solve"),
        };
        for (i, want) in [
            (0, kind),
            (3, rate),
            (4, side),
            (5, d.unit.unwrap_or(0)),
            (7, solve),
        ] {
            ensure!(
                r[i] == 0 || r[i] == want,
                "conflicting EXLR8 record field {i}"
            );
            r[i] = want;
        }
    }
    ensure!(
        (0..=2).contains(&r[4])
            && matches!((r[4], r[5]), (0, 0) | (1 | 2, 128))
            && (0..=1).contains(&r[7]),
        "invalid EXLR8 record side/unit/solve"
    );
    Ok(r)
}

fn insert(out: &mut Tensors, name: String, t: TensorInfo) -> Result<()> {
    ensure!(
        out.insert(name.clone(), t).is_none(),
        "duplicate EXLR8 tensor {name}"
    );
    Ok(())
}

fn load_shard(
    path: &Path,
    layer: Option<usize>,
    choices: &Value,
    out: &mut Tensors,
    modules: &mut Vec<String>,
) -> Result<()> {
    let (meta, mut tensors) = read_shard(path)?;
    let v4 = meta.get("format").is_some_and(|s| s == "exlr8-v4");
    ensure!(
        v4 || meta.get("format").is_some_and(|s| s == "exlr8-v2"),
        "invalid EXLR8 shard version"
    );
    let descriptions = meta
        .get("matrices")
        .map(|s| serde_json::from_str::<BTreeMap<String, Description>>(s))
        .transpose()?;
    ensure!(
        v4 || descriptions.is_none(),
        "v4 descriptions in EXLR8 v2 file"
    );
    let prefix = match layer {
        Some(i) => {
            ensure!(
                meta.get("layer").and_then(|v| v.parse::<usize>().ok()) == Some(i),
                "wrong EXLR8 layer number"
            );
            meta.get("hf_prefix").cloned().unwrap_or_else(|| {
                format!(
                    "{}{i}.",
                    meta.get("tensor_prefix")
                        .map_or("model.layers.", String::as_str)
                )
            })
        }
        None => String::new(),
    };
    let names: BTreeMap<String, String> = meta
        .get("hf_names")
        .map(|v| serde_json::from_str(v))
        .transpose()?
        .unwrap_or_default();
    let records: BTreeSet<String> = tensors
        .keys()
        .filter_map(|n| n.strip_suffix(".record").map(str::to_owned))
        .collect();
    ensure!(
        descriptions
            .as_ref()
            .is_none_or(|d| d.keys().eq(records.iter())),
        "EXLR8 descriptions and records disagree"
    );
    let mut declared = BTreeSet::new();
    if let Some(text) = meta.get("codebooks") {
        for entry in text.split(';') {
            let entry = entry.trim().to_ascii_lowercase();
            let name = entry
                .split([',', ' '])
                .next()
                .context("empty codebook declaration")?;
            let constants: &[&str] = match name.trim_end_matches("-f16") {
                "pmcgx" => &["0xcbac1fed", "0xbca14c51"],
                "pmul1x" => &["0x13755ec1", "0xf8d9b559"],
                "mcg" => &["0xcbac1fed"],
                "mul1" => &["0x83dcd12d"],
                _ => bail!("unknown EXLR8 codebook {name}"),
            };
            ensure!(
                constants.iter().all(|c| entry.contains(c)) && declared.insert(name.to_owned()),
                "invalid EXLR8 codebook declaration {name}"
            );
        }
    }
    let mut selected = BTreeSet::new();
    for base in &records {
        let r = record(
            &tensors.remove(&format!("{base}.record")).unwrap(),
            descriptions.as_ref().and_then(|d| d.get(base)),
            meta.get("rotations")
                .map_or("attn_in,q_resid,mlp_in", String::as_str),
        )?;
        let output = usize::try_from(r[1])?;
        let input = usize::try_from(r[2])?;
        ensure!(input > 0 && output > 0, "empty EXLR8 projection");
        let named = base
            .rsplit_once('.')
            .and_then(|(p, k)| width(k).map(|w| (p, w)));
        let (logical, keep) = if let Some((p, w)) = named {
            // A single available width is unambiguous in a manifest-free checkpoint.
            // The selected set below rejects a second width for the same projection.
            let wanted = if choices.is_null() {
                f64::from(w) / 2.
            } else {
                choices
                    .get(p)
                    .and_then(Value::as_f64)
                    .with_context(|| format!("EXLR8 manifest has no width for {p}"))?
            };
            ensure!(
                r[0] == 1
                    && i64::from(w)
                        == if r[3] < 0 {
                            r[3].checked_neg().context("invalid EXLR8 width")?
                        } else {
                            r[3].checked_mul(2).context("invalid EXLR8 width")?
                        },
                "EXLR8 filename width conflicts with record"
            );
            (p, wanted * 2.0 == f64::from(w))
        } else {
            (base.as_str(), true)
        };
        let target = format!(
            "{prefix}{}",
            names.get(logical).map(String::as_str).unwrap_or(logical)
        );
        let unit_axis = if r[4] == 2 { input } else { output };
        let check = tensors
            .remove(&format!("{base}.checksum"))
            .context("missing EXLR8 checksum")?;
        ensure!(
            check.dtype == "U64" && check.shape == [unit_axis.div_ceil(128)],
            "invalid EXLR8 checksum geometry"
        );
        if keep {
            ensure!(
                selected.insert(logical.to_owned()),
                "ambiguous EXLR8 matrix {logical}"
            );
        }
        match r[0] {
            1 => {
                let rate = u32::try_from(
                    if r[3] < 0 {
                        r[3].checked_neg()
                    } else {
                        r[3].checked_mul(2)
                    }
                    .context("invalid EXLR8 width")?,
                )?;
                let raw = format!("{base}.trellis");
                let candidates: Vec<_> = tensors
                    .range(raw.clone()..)
                    .map(|(k, _)| k)
                    .take_while(|k| k.starts_with(&raw))
                    .filter(|k| {
                        *k == &raw || k.strip_prefix(&raw).is_some_and(|s| s.starts_with('.'))
                    })
                    .cloned()
                    .collect();
                ensure!(
                    candidates.len() == 1,
                    "ambiguous or missing EXLR8 codebook for {base}"
                );
                let name = candidates[0]
                    .strip_prefix(&format!("{raw}."))
                    .unwrap_or("mcg");
                let (book, vector, e4m3) = codebook(name, rate)?;
                ensure!(
                    declared.contains(name) || (declared.is_empty() && name == "mcg"),
                    "missing EXLR8 codebook declaration {name}"
                );
                ensure!(
                    v4 || (rate.is_multiple_of(2)
                        && (4..=8).contains(&rate)
                        && e4m3
                        && book != Book::Pmul1x),
                    "v4-only EXLR8 codebook or width in v2 file"
                );
                let spec = Packed {
                    family: Family::Exlr8,
                    layout: if r[4] == 2 {
                        Layout::Exlr8In
                    } else {
                        Layout::Exlr8Out
                    },
                    book,
                    twice_rate: rate,
                    state_bits: if vector == 2 { 20 } else { 16 },
                    vector,
                    lut_bits: 0,
                    e4m3,
                    input,
                    output,
                };
                let bytes = spec.size().context("invalid EXLR8 projection dimensions")?;
                let entries = unit_axis / 128;
                let mut data = tensors.remove(&candidates[0]).unwrap();
                ensure!(
                    data.dtype == "U8" && data.shape == [entries, bytes / entries],
                    "invalid EXLR8 packed size at {base}"
                );
                data.packed = Some(spec);
                for (s, n) in [("suh", input), ("svh", output)] {
                    let t = tensors
                        .remove(&format!("{base}.{s}"))
                        .context("missing EXLR8 scale")?;
                    ensure!(t.shape == [n] && t.dtype == "F16", "invalid EXLR8 scale");
                    if keep {
                        insert(out, format!("{target}.{s}"), t)?;
                    }
                }
                if keep {
                    insert(out, format!("{target}.trellis"), data)?;
                    modules.push(target);
                }
            }
            6 | 7 => {
                let (suffix, dtype) = if r[0] == 6 {
                    ("bf16", "BF16")
                } else {
                    ("fp32", "F32")
                };
                let t = tensors
                    .remove(&format!("{base}.{suffix}"))
                    .context("missing EXLR8 dense matrix")?;
                ensure!(
                    t.shape == [output, input] && t.dtype == dtype,
                    "invalid EXLR8 dense matrix"
                );
                if keep {
                    insert(out, format!("{target}.weight"), t)?;
                }
            }
            other => bail!("unsupported EXLR8 matrix format {other} at {base}"),
        }
    }
    if let Some(choices) = choices.as_object() {
        ensure!(
            choices.keys().all(|n| selected.contains(n)),
            "EXLR8 manifest selects missing matrix width"
        );
    }
    for (k, t) in tensors {
        if k.starts_with("__pad.") {
            continue;
        }
        ensure!(
            matches!(t.dtype.as_str(), "F16" | "BF16" | "F32"),
            "unclaimed EXLR8 tensor {k}"
        );
        insert(out, format!("{prefix}{}", names.get(&k).unwrap_or(&k)), t)?;
    }
    Ok(())
}

pub(crate) fn inspect(path: PathBuf, config: &Value) -> Result<Checkpoint> {
    let family = config["model_type"]
        .as_str()
        .context("missing architecture")?;
    if family == "qwen4_moe" && path.join("experts").is_dir() {
        return qwen4::inspect(path, config);
    }
    ensure!(
        crate::hub::model_type_supported(Some(family)),
        "unsupported EXLR8 text architecture {family}"
    );
    ensure!(
        !path.join("experts").is_dir()
            && !path.join("quantization_config.json").exists()
            && config.get("quip_params").is_none(),
        "unsupported EXLR8 expert or mixed checkpoint"
    );
    let m = manifest(&path)?;
    let n = config.get("text_config").unwrap_or(config)["num_hidden_layers"]
        .as_u64()
        .context("missing EXLR8 layer count")?;
    ensure!((1..=4096).contains(&n), "invalid EXLR8 layer count");
    let dir = if path.join("dense").is_dir() {
        path.join("dense")
    } else {
        path.clone()
    };
    let mut tensors = Tensors::new();
    let mut modules = vec![];
    let mut size_bytes = 0u64;
    for i in 0..=n {
        let layer = (i < n).then_some(i as usize);
        let file = dir.join(layer.map_or_else(
            || "exlr8-vocab.safetensors".into(),
            |l| format!("exlr8-dense-{l:03}.safetensors"),
        ));
        size_bytes = size_bytes
            .checked_add(
                file.metadata()
                    .with_context(|| format!("missing {}", file.display()))?
                    .len(),
            )
            .context("checkpoint size overflow")?;
        let choices = layer.map_or(&m["vocab"], |l| &m["dense"][l.to_string()]);
        load_shard(&file, layer, choices, &mut tensors, &mut modules)
            .with_context(|| format!("reading {}", file.display()))?;
    }
    ensure!(
        !modules.is_empty(),
        "EXLR8 checkpoint has no trellis matrices"
    );
    ensure!(
        path.join("tokenizer.json").is_file(),
        "missing tokenizer.json"
    );
    modules.sort();
    Ok(Checkpoint {
        path,
        model_type: family.into(),
        bits: None,
        size_bytes,
        modules,
        tensors,
    })
}
