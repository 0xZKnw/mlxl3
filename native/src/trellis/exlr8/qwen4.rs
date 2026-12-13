//! Kindling's Qwen4 fileset has a monolithic Q8 trunk and a qheal overlay.
use super::{Description, Tensors, insert};
use crate::checkpoint::{Checkpoint, TensorInfo, read_shard};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

// The qheal overlay is calibrated for this Kindling base set.
const KINDLING_SET: &str = "bcad26f975881afb9e438126cd3b5e1391ce5234f37d795a91529f7975149771";
pub(super) const H: usize = 2048;
pub(super) const I: usize = 512;
pub(super) const E: usize = 256;
pub(super) const U: usize = I / 128;
pub(super) const B: usize = H * 128 / 4;
const LAYERS: usize = 40;
pub(super) const PROJS: [&str; 3] = ["gate", "up", "down"];

pub(super) fn take(
    tensors: &mut Tensors,
    name: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<TensorInfo> {
    let t = tensors
        .remove(name)
        .with_context(|| format!("missing EXLR8 tensor {name}"))?;
    ensure!(
        t.dtype == dtype && t.shape == shape,
        "invalid EXLR8 tensor {name}: {} {:?}",
        t.dtype,
        t.shape
    );
    Ok(t)
}

// Twice the bits per coefficient. Width is constant inside a projection,
// but down can differ from gate/up (notably the bit250 manifest).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Rate {
    K2 = 4,
    K3 = 6,
    K4 = 8,
    K45 = 9,
}
impl Rate {
    pub(super) const ALL: [Self; 4] = [Self::K2, Self::K3, Self::K4, Self::K45];
    pub(super) fn key(self) -> &'static str {
        match self {
            Self::K2 => "k2",
            Self::K3 => "k3",
            Self::K4 => "k4",
            Self::K45 => "k4p5",
        }
    }
    pub(super) fn bytes(self) -> usize {
        B * (self as usize) / 4
    }
    pub(super) fn paired(self) -> bool {
        matches!(self, Self::K4 | Self::K45)
    }
    fn codec(self) -> &'static str {
        if self.paired() { "pmul1x-f16" } else { "mul1" }
    }
    fn parse(value: &Value, axes: &[usize]) -> Option<Self> {
        if let Some(k) = value.as_f64() {
            return Self::ALL
                .into_iter()
                .find(|rate| k == *rate as u32 as f64 / 2.);
        }
        let (&len, rest) = axes.split_first()?;
        let arr = value.as_array()?;
        if arr.len() != len {
            return None;
        }
        let first = Self::parse(arr.first()?, rest)?;
        arr.iter()
            .skip(1)
            .all(|v| Self::parse(v, rest) == Some(first))
            .then_some(first)
    }
}
struct Manifest {
    path: PathBuf,
    overlay: Tensors,
    rates: Vec<[Rate; 3]>,
    bits: f64,
}

fn selected_manifest(root: &Path) -> Result<Manifest> {
    let dir = root.join("manifests");
    let mut selected = None;
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("exlr8-manifest-")
            && (name.ends_with(".safetensors") || name.ends_with(".json"))
        {
            ensure!(
                name.ends_with(".safetensors") && selected.is_none(),
                "select a single EXLR8 Qwen4 safetensors manifest"
            );
            selected = Some(entry.path());
        }
    }
    let path = selected.context("missing EXLR8 Qwen4 manifest")?;
    let (meta, overlay) = read_shard(&path)?;
    let m: Value = serde_json::from_str(
        meta.get("manifest")
            .context("missing EXLR8 manifest JSON")?,
    )?;
    let name = m["name"].as_str().context("missing EXLR8 name")?;
    ensure!(
        meta.get("format").is_some_and(|s| s == "exlr8-v4-manifest")
            && meta.get("name").is_some_and(|n| n == name)
            && path.file_name().and_then(|f| f.to_str())
                == Some(format!("exlr8-manifest-{name}.safetensors").as_str())
            && m["set_id"] == KINDLING_SET
            && meta.get("set_id").is_some_and(|s| s == KINDLING_SET)
            && m.get("dense")
                .is_none_or(|v| v.as_object().is_some_and(|d| d.is_empty()))
            && m["format"] == "exlr8-v4-manifest"
            && m["model"] == "Qwen4MoeForConditionalGeneration"
            && m["num_experts"] == E
            && m["hidden_size"] == H
            && m["moe_intermediate_size"] == I
            && m["nh"] == U,
        "unsupported EXLR8 Qwen4 manifest"
    );
    let layers = m["layers"].as_object().context("missing EXLR8 layers")?;
    ensure!(layers.len() == LAYERS, "wrong EXLR8 layer count");
    let mut rates = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    let mut total = 0;
    for l in 0..LAYERS {
        let layer = layers
            .get(&l.to_string())
            .and_then(Value::as_object)
            .context("missing EXLR8 layer")?;
        ensure!(layer.len() == 3, "invalid EXLR8 projections");
        let mut row = [Rate::K2; 3];
        for (i, p) in PROJS.iter().enumerate() {
            row[i] = layer
                .get(*p)
                .and_then(|v| Rate::parse(v, if *p == "down" { &[E] } else { &[E, U] }))
                .with_context(|| format!("inconsistent EXLR8 widths in layer {l} {p}"))?;
            used.insert(row[i]);
            total += row[i] as usize;
        }
        ensure!(
            row[0] == row[1],
            "inconsistent EXLR8 gate/up widths at layer {l}"
        );
        rates.push(row);
    }
    let trellis: Vec<_> = used
        .iter()
        .map(|r| format!("{} {}", r.key(), r.codec()))
        .collect();
    let bits = total as f64 / (6 * LAYERS) as f64;
    let expected = if used.len() == 1 {
        format!("k{bits}")
    } else {
        format!("bit{}", bits * 100.)
    };
    ensure!(
        name == expected
            && m["requires"] == serde_json::json!({"trellis":trellis,"stores":[],"mixing":"none"}),
        "EXLR8 manifest conflicts with layer widths"
    );
    Ok(Manifest {
        path,
        overlay,
        rates,
        bits,
    })
}

fn dense(file: &Path, contents: &str, out: &mut Tensors, modules: &mut Vec<String>) -> Result<()> {
    let (meta, mut data) = read_shard(file)?;
    ensure!(
        meta.get("format").map(String::as_str) == Some("exlr8-v2")
            && meta.get("contents").is_some_and(|s| s == contents)
            && meta.get("model_type").is_some_and(|s| s == "qwen4_moe"),
        "unsupported EXLR8 {contents} shard"
    );
    let matrices: BTreeMap<String, Description> = serde_json::from_str(
        meta.get("matrices")
            .context("missing EXLR8 matrix formats")?,
    )?;
    for (name, desc) in matrices {
        ensure!(
            desc.format == "int8 g32"
                && desc.side == "replicated"
                && desc.solve == "rtn"
                && desc.unit.is_none()
                && desc.rotation.is_none(),
            "unsupported Qwen4 EXLR8 matrix {name}"
        );
        let raw = take(&mut data, &format!("{name}.record"), "I64", &[8])?.read_bytes()?;
        let words: Vec<i64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        let [0, rows, cols, 0, 0, 0, 0, 0] = words.as_slice() else {
            anyhow::bail!("conflicting Q8 record at {name}")
        };
        let (r, c) = (usize::try_from(*rows)?, usize::try_from(*cols)?);
        ensure!(
            r > 0
                && c > 0
                && r <= i32::MAX as usize
                && c <= i32::MAX as usize
                && c.is_multiple_of(32),
            "invalid Q8 shape at {name}"
        );
        for (suffix, dtype, shape) in [
            ("q8", "I8", vec![r, c]),
            ("s8", "F16", vec![r, c / 32]),
            ("checksum", "U64", vec![r.div_ceil(128)]),
        ] {
            let key = format!("{name}.{suffix}");
            let value = take(&mut data, &key, dtype, &shape)?;
            insert(out, key, value)?;
        }
        modules.push(name);
    }
    for (name, t) in data {
        if name.starts_with("__pad.") {
            continue;
        }
        let ple_width = name
            .strip_prefix("model.language_model.layers.1.ple.ple_embedding.")
            .and_then(|leaf| match leaf {
                "layer_multipliers" => Some(3),
                "ngram_heads_offsets" | "ngram_heads_vocab_sizes" => Some(16),
                _ => None,
            });
        ensure!(
            if let Some(width) = ple_width {
                t.dtype == "I64" && t.shape == [width]
            } else {
                matches!(t.dtype.as_str(), "BF16" | "F16" | "F32")
            },
            "unclaimed Qwen4 EXLR8 tensor {name}"
        );
        insert(out, name, t)?;
    }
    Ok(())
}

// Offset in the shard file specified by the width index, not relative to the tensor's payload.
fn unit_offset(start: u64, expert: usize, unit: usize, rate: Rate) -> Option<u64> {
    if expert >= E || unit >= U {
        return None;
    }
    start.checked_add(((expert * U + unit) * rate.bytes()) as u64)
}

#[cfg(any(feature = "mlx", test, kani))]
pub(super) fn route_tiles(routes: i32, grouped: bool) -> Option<i32> {
    let width = if grouped { 4 } else { 1 };
    (routes > 0).then(|| 1 + (routes - 1) / width)
}

fn finite(t: &TensorInfo) -> Result<()> {
    let mask = if t.dtype == "F16" { 0x7c00 } else { 0x7f80 };
    ensure!(
        t.read_bytes()?
            .as_chunks::<2>()
            .0
            .iter()
            .all(|v| u16::from_le_bytes(*v) & mask != mask),
        "nonfinite EXLR8 overlay in {}",
        t.file.display()
    );
    Ok(())
}

fn layer(
    dir: &Path,
    l: usize,
    rates: [Rate; 3],
    overlay: &mut Tensors,
    out: &mut Tensors,
) -> Result<u64> {
    let stem = format!("exlr8-layer-{l:03}");
    let ipath = dir.join(format!("{stem}.index.safetensors"));
    let (im, mut index) = read_shard(&ipath)?;
    let valid = |md: &BTreeMap<String, String>, kind: &str| {
        md.get("layer").and_then(|v| v.parse::<usize>().ok()) == Some(l)
            && md.get("contents").is_some_and(|s| s == kind)
            && md.get("gate_up_order").is_some_and(|s| s == "grouped")
            && md.get("down_order").is_some_and(|s| s == "item128")
            && md.get("pad_halves").is_some_and(|s| s == "false")
    };
    ensure!(
        valid(&im, "index")
            && im.get("format").is_some_and(|s| s == "exlr8-v2")
            && im.get("scheme").is_some_and(|s| s == "exlr8-e4m3-v2"),
        "invalid EXLR8 index {l}"
    );
    let mut size = ipath.metadata()?.len();
    let prefix = format!("model.language_model.layers.{l}.mlp.experts");
    for rate in Rate::ALL.into_iter().filter(|r| rates.contains(r)) {
        let k = rate.key();
        let wpath = dir.join(format!("{stem}.{k}.safetensors"));
        let (wm, mut weights) = read_shard(&wpath)?;
        let (version, scheme, book) = if rate.paired() {
            (
                "exlr8-v4",
                "exlr8-trellis-v4",
                "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16",
            )
        } else {
            (
                "exlr8-v2",
                "exlr8-e4m3-v2",
                "mul1 0x83DCD12D, every value rounded to E4M3 inside the search (round to nearest even, saturating finite)",
            )
        };
        ensure!(
            valid(&wm, "trellis")
                && wm.get("format").is_some_and(|s| s == version)
                && wm.get("scheme").is_some_and(|s| s == scheme)
                && wm
                    .get("k")
                    .is_some_and(|s| s == &(rate as u32 as f64 / 2.).to_string())
                && wm.get("codebook").is_some_and(|s| s == book)
                && wm
                    .get("index_file")
                    .is_some_and(|s| s == &format!("{stem}.index.safetensors")),
            "invalid EXLR8 codec in layer {l} {k}"
        );
        size = size
            .checked_add(wpath.metadata()?.len())
            .context("EXLR8 size overflow")?;
        let offsets =
            take(&mut index, &format!("{k}.index"), "I64", &[E, 3, U, 2])?.read_bytes()?;
        let checksum = take(&mut index, &format!("{k}.checksum"), "U64", &[E, 3, U])?;
        for (proj, p) in PROJS.iter().enumerate() {
            let key = format!("trellis.{p}.{}", rate.codec());
            let t = take(&mut weights, &key, "U8", &[E * U * rate.bytes()])?;
            if rates[proj] != rate {
                continue;
            }
            let start = t.source()?.1;
            for e in 0..E {
                for h in 0..U {
                    let i = ((e * 3 + proj) * U + h) * 16;
                    let off = u64::from_le_bytes(offsets[i..i + 8].try_into()?);
                    let len = u64::from_le_bytes(offsets[i + 8..i + 16].try_into()?);
                    ensure!(
                        unit_offset(start, e, h, rate) == Some(off) && len == rate.bytes() as u64,
                        "invalid EXLR8 index {l}/{e}/{p}/{h}"
                    );
                }
            }
            insert(out, format!("{prefix}.trellis.{p}.codes"), t)?;
            insert(out, format!("{prefix}.{p}.checksum"), checksum.clone())?;
            let (block, channel) = if *p == "down" {
                ("sv_block", "suh")
            } else {
                ("su_block", "svh")
            };
            for (suffix, len) in [(block, H / 128), (channel, I)] {
                let key = format!("{k}.{p}.{suffix}");
                let t = take(&mut index, &key, "F16", &[E, len])?;
                let ov = take(overlay, &format!("experts.L{l:03}.{key}"), "F16", &[E, len])?;
                finite(&ov)?;
                insert(out, format!("{prefix}.{p}.{suffix}.base"), t)?;
                insert(out, format!("{prefix}.{p}.{suffix}"), ov)?;
            }
        }
        ensure!(
            weights.keys().all(|k| k.starts_with("__pad.")),
            "unexpected EXLR8 weights"
        );
    }
    for name in ["signs.in", "signs.out"] {
        let t = take(&mut index, name, "I8", &[H])?;
        ensure!(
            t.read_bytes()?.iter().all(|&v| v == 1 || v == 255),
            "invalid EXLR8 sign in {name}"
        );
        insert(out, format!("{prefix}.{name}"), t)?;
    }
    for name in [
        "attn_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
    ] {
        let key = format!("model.language_model.layers.{l}.{name}");
        let dst = out
            .get_mut(&key)
            .with_context(|| format!("missing EXLR8 base {key}"))?;
        let ov = take(
            overlay,
            &format!("dense.L{l:03}.{name}"),
            "BF16",
            &dst.shape,
        )?;
        ensure!(ov.dtype == dst.dtype, "conflicting EXLR8 qheal dtype {key}");
        finite(&ov)?;
        *dst = ov;
    }
    Ok(size)
}

pub(super) fn inspect(path: PathBuf, config: &Value) -> Result<Checkpoint> {
    let cfg = &config["text_config"];
    ensure!(
        cfg["hidden_size"] == H
            && cfg["moe_intermediate_size"] == I
            && cfg["num_experts"] == E
            && cfg["num_experts_per_tok"] == 8
            && cfg["num_hidden_layers"] == LAYERS
            && !path.join("quantization_config.json").exists(),
        "unsupported Qwen4 EXLR8 configuration"
    );
    let Manifest {
        path: manifest,
        mut overlay,
        rates,
        bits,
    } = selected_manifest(&path)?;
    let mut tensors = Tensors::new();
    let mut modules = Vec::new();
    let mut size_bytes = manifest.metadata()?.len();
    for kind in ["dense", "vocab"] {
        let file = path.join(format!("dense/exlr8-{kind}.safetensors"));
        dense(&file, kind, &mut tensors, &mut modules)?;
        size_bytes = size_bytes
            .checked_add(file.metadata()?.len())
            .context("EXLR8 size overflow")?;
    }
    let experts = path.join("experts");
    for (l, row) in rates.into_iter().enumerate() {
        size_bytes = size_bytes
            .checked_add(layer(&experts, l, row, &mut overlay, &mut tensors)?)
            .context("EXLR8 size overflow")?;
    }
    ensure!(overlay.is_empty(), "unclaimed EXLR8 qheal tensors");
    for extension in ["bin", "json"] {
        let file = path.join(format!("ple/exlr8-ple-L001.{extension}"));
        let meta = file
            .metadata()
            .with_context(|| format!("missing {}", file.display()))?;
        ensure!(meta.is_file(), "invalid EXLR8 PLE payload");
        size_bytes = size_bytes
            .checked_add(meta.len())
            .context("EXLR8 size overflow")?;
    }
    modules.sort();
    Ok(Checkpoint {
        path,
        model_type: "qwen4_moe".into(),
        bits: Some(bits),
        size_bytes,
        modules,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn manifest_rejects_incompatible_overlays_and_ambiguous_sets() -> Result<()> {
        use serde_json::json;
        let root = tempfile::tempdir()?;
        let dir = root.path().join("manifests");
        fs::create_dir(&dir)?;
        let layers = (0..LAYERS)
            .map(|l| (l.to_string(), json!({"gate":2,"up":2,"down":2})))
            .collect::<serde_json::Map<_, _>>();
        let mut m = json!({"format":"exlr8-v4-manifest","model":"Qwen4MoeForConditionalGeneration","name":"k2","set_id":KINDLING_SET,"hidden_size":H,"moe_intermediate_size":I,"nh":U,"num_experts":E,"requires":{"trellis":["k2 mul1"],"stores":[],"mixing":"none"},"layers":layers});
        let read = |manifest: &Value| {
            crate::trellis::tests::shard(
                &dir.join("exlr8-manifest-k2.safetensors"),
                json!({"format":"exlr8-v4-manifest","name":"k2","set_id":manifest["set_id"],"manifest":manifest.to_string()}),
                vec![],
            );
            selected_manifest(root.path())
        };
        read(&m)?;
        m["set_id"] = json!("a".repeat(64));
        assert!(read(&m).is_err());
        m["set_id"] = json!(KINDLING_SET);
        m["dense"] = json!({"unknown":1});
        assert!(read(&m).is_err());
        m["dense"] = json!({});
        read(&m)?;
        fs::write(dir.join("exlr8-manifest-k3.json"), "{}")?;
        assert!(read(&m).is_err());
        Ok(())
    }

    #[test]
    fn bit250_selects_separate_down_shards_and_rejects_conflicting_headers() -> Result<()> {
        use serde_json::json;
        let root = tempfile::tempdir()?;
        let dir = root.path().join("manifests");
        fs::create_dir(&dir)?;
        let layers = (0..LAYERS)
            .map(|l| {
                let gu = if l < 30 { 2 } else { 3 };
                (l.to_string(), json!({"gate":gu,"up":gu,"down":3}))
            })
            .collect::<serde_json::Map<_, _>>();
        let mut m = json!({"format":"exlr8-v4-manifest","name":"bit250","model":"Qwen4MoeForConditionalGeneration","set_id":KINDLING_SET,"hidden_size":H,"moe_intermediate_size":I,"num_experts":E,"nh":U,"layers":layers,"requires":{"trellis":["k2 mul1","k3 mul1"],"stores":[],"mixing":"none"}});
        let read = |m: &Value| {
            crate::trellis::tests::shard(
                &dir.join("exlr8-manifest-bit250.safetensors"),
                json!({"format":"exlr8-v4-manifest","name":"bit250","set_id":KINDLING_SET,"manifest":m.to_string()}),
                vec![],
            );
            selected_manifest(root.path())
        };
        let parsed = read(&m)?;
        assert_eq!(parsed.bits, 2.5);
        assert_eq!(parsed.rates[0], [Rate::K2, Rate::K2, Rate::K3]);
        assert_eq!(parsed.rates[39], [Rate::K3; 3]);
        m["layers"]["0"]["up"] = json!(3);
        assert!(read(&m).is_err());
        m["layers"]["0"]["gate"] = json!(3);
        assert!(read(&m).is_err());
        Ok(())
    }
    #[test]
    fn width_validation_rejects_lost_units_and_mixed_widths() {
        for rate in Rate::ALL {
            let k = rate as u32 as f64 / 2.;
            assert_eq!(
                Rate::parse(&serde_json::json!([[k, k], [k, k]]), &[2, 2]),
                Some(rate)
            );
            assert_eq!(Rate::parse(&serde_json::json!(k), &[2, 2]), Some(rate));
        }
        for v in [
            serde_json::json!([[2, 3], [2, 2]]),
            serde_json::json!([[2], [2, 2]]),
            serde_json::json!([]),
            serde_json::json!(3.5),
        ] {
            assert!(Rate::parse(&v, &[2, 2]).is_none());
        }
    }
    #[test]
    fn unit_interval_starts_after_header_and_ends_at_bank_boundary() {
        assert_eq!(unit_offset(65536, 0, 0, Rate::K2), Some(65536));
        assert_eq!(unit_offset(65536, 255, 3, Rate::K2), Some(67108864));
        assert_eq!(unit_offset(0, 0, 4, Rate::K2), None);
        assert_eq!(unit_offset(0, 256, 0, Rate::K2), None);
        assert_eq!(unit_offset(u64::MAX, 0, 1, Rate::K2), None);
    }

    #[test]
    fn route_tiles_cover_partial_and_whole_groups() {
        assert_eq!(route_tiles(0, true), None);
        assert_eq!(route_tiles(4, true), Some(1));
        assert_eq!(route_tiles(5, true), Some(2));
        assert_eq!(route_tiles(5, false), Some(5));
        assert_eq!(route_tiles(i32::MAX, true), Some(536870912));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;
    #[kani::proof]
    fn exlr8_grouped_routes_cover_the_tail() {
        let (n, g): (i32, bool) = kani::any();
        let tiles = route_tiles(n, g);
        assert_eq!(tiles.is_some(), n > 0);
        if let Some(t) = tiles {
            let k = if g { 4i64 } else { 1 };
            assert!(
                t > 0 && i64::from(t - 1) * k < i64::from(n) && i64::from(n) <= i64::from(t) * k
            );
            kani::cover!(g && n % 4 != 0, "partial group");
            kani::cover!(g && n % 4 == 0, "whole group");
            kani::cover!(!g, "scalar group");
        }
        kani::cover!(n <= 0, "invalid route count");
    }
    #[kani::proof]
    fn exlr8_k2_unit_offset_is_bounded_and_injective() {
        let (start, e, h): (u64, usize, usize) = kani::any();
        let rate = Rate::ALL[usize::from(kani::any::<u8>() % 4)];
        let bytes = rate.bytes();
        let off = unit_offset(start, e, h, rate);
        if e < E && h < U {
            let delta = off.map(|o| o - start);
            assert_eq!(
                delta.is_some(),
                start <= u64::MAX - ((e * U + h) * bytes) as u64
            );
            if let Some(d) = delta {
                assert!(d + bytes as u64 <= (E * U * bytes) as u64);
                assert_eq!((d as usize / bytes / U, d as usize / bytes % U), (e, h));
            }
        } else {
            assert!(off.is_none());
        }
        kani::cover!(off.is_some() && e == E - 1 && h == U - 1, "last unit");
        kani::cover!(off.is_none() && e < E && h < U, "file offset overflow");
        kani::cover!(e >= E || h >= U, "invalid unit");
    }
}
