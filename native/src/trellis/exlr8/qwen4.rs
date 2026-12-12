//! Kindling's Qwen4 K2 fileset has a monolithic Q8 trunk and a qheal overlay.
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
const K2_SET: &str = "bcad26f975881afb9e438126cd3b5e1391ce5234f37d795a91529f7975149771";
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

fn k2(value: &Value, axes: &[usize]) -> bool {
    if let Some(k) = value.as_f64() {
        return k == 2.;
    }
    let Some((&axis, rest)) = axes.split_first() else {
        return false;
    };
    value
        .as_array()
        .is_some_and(|v| v.len() == axis && v.iter().all(|item| k2(item, rest)))
}

fn selected_manifest(path: &Path) -> Result<(PathBuf, Tensors)> {
    let dir = path.join("manifests");
    for entry in fs::read_dir(&dir)? {
        let name = entry?.file_name();
        let name = name.to_string_lossy();
        ensure!(
            !name.starts_with("exlr8-manifest-")
                || !(name.ends_with(".safetensors") || name.ends_with(".json"))
                || name == "exlr8-manifest-k2.safetensors",
            "select the single EXLR8 Qwen4 k2 manifest"
        );
    }
    let path = dir.join("exlr8-manifest-k2.safetensors");
    let (meta, tensors) = read_shard(&path)?;
    let m: Value = serde_json::from_str(
        meta.get("manifest")
            .context("missing EXLR8 manifest JSON")?,
    )?;
    let id = m["set_id"].as_str().context("missing EXLR8 set_id")?;
    ensure!(
        meta.get("format").map(String::as_str) == Some("exlr8-v4-manifest")
            && meta.get("name").map(String::as_str) == Some("k2")
            && id == K2_SET
            && m.get("dense")
                .is_none_or(|v| v.as_object().is_some_and(|d| d.is_empty()))
            && meta.get("set_id").is_some_and(|s| s == id)
            && m["format"] == "exlr8-v4-manifest"
            && m["name"] == "k2"
            && m["model"] == "Qwen4MoeForConditionalGeneration"
            && m["num_experts"] == E
            && m["hidden_size"] == H
            && m["moe_intermediate_size"] == I
            && m["nh"] == U
            && m["requires"]
                == serde_json::json!({"trellis":["k2 mul1"],"stores":[],"mixing":"none"}),
        "unsupported EXLR8 Qwen4 manifest"
    );
    let layers = m["layers"].as_object().context("missing EXLR8 layers")?;
    ensure!(layers.len() == LAYERS, "wrong EXLR8 layer count");
    for l in 0..LAYERS {
        let layer = layers
            .get(&l.to_string())
            .and_then(Value::as_object)
            .context("missing EXLR8 layer")?;
        ensure!(
            layer.len() == 3
                && PROJS.iter().all(|&p| {
                    layer
                        .get(p)
                        .is_some_and(|v| k2(v, if p == "down" { &[E] } else { &[E, U] }))
                }),
            "unsupported widths for EXLR8 layer {l}"
        );
    }
    Ok((path, tensors))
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

// Offset in the shard file specified by k2.index, not relative to the tensor's payload.
fn unit_offset(start: u64, expert: usize, unit: usize) -> Option<u64> {
    if expert >= E || unit >= U {
        return None;
    }
    start.checked_add(((expert * U + unit) * B) as u64)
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

fn layer(dir: &Path, l: usize, overlay: &mut Tensors, out: &mut Tensors) -> Result<u64> {
    let stem = format!("exlr8-layer-{l:03}");
    let ipath = dir.join(format!("{stem}.index.safetensors"));
    let wpath = dir.join(format!("{stem}.k2.safetensors"));
    let (im, mut index) = read_shard(&ipath)?;
    let (wm, mut weights) = read_shard(&wpath)?;
    for (md, kind) in [(&im, "index"), (&wm, "trellis")] {
        ensure!(
            md.get("layer").and_then(|v| v.parse::<usize>().ok()) == Some(l)
                && md.get("format").is_some_and(|s| s == "exlr8-v2")
                && md.get("scheme").is_some_and(|s| s == "exlr8-e4m3-v2")
                && md.get("contents").is_some_and(|s| s == kind)
                && md.get("gate_up_order").is_some_and(|s| s == "grouped")
                && md.get("down_order").is_some_and(|s| s == "item128")
                && md.get("pad_halves").is_some_and(|s| s == "false"),
            "invalid EXLR8 {kind} layer {l}"
        );
    }
    ensure!(
        wm.get("k").is_some_and(|v| v == "2")
            && wm.get("codebook").is_some_and(
                |v| v.split(',').next() == Some("mul1 0x83DCD12D") && v.contains("E4M3")
            )
            && wm
                .get("index_file")
                .is_some_and(|v| v == &format!("{stem}.index.safetensors")),
        "unsupported EXLR8 codec in layer {l}"
    );
    let offsets = take(&mut index, "k2.index", "I64", &[E, 3, U, 2])?.read_bytes()?;
    let prefix = format!("model.language_model.layers.{l}.mlp.experts");
    insert(
        out,
        format!("{prefix}.checksum"),
        take(&mut index, "k2.checksum", "U64", &[E, 3, U])?,
    )?;
    for (proj, p) in PROJS.iter().enumerate() {
        let key = format!("trellis.{p}.mul1");
        let t = take(&mut weights, &key, "U8", &[E * U * B])?;
        let start = t.source()?.1;
        for e in 0..E {
            for h in 0..U {
                let i = ((e * 3 + proj) * U + h) * 16;
                let off = u64::from_le_bytes(offsets[i..i + 8].try_into()?);
                let size = u64::from_le_bytes(offsets[i + 8..i + 16].try_into()?);
                ensure!(
                    unit_offset(start, e, h) == Some(off) && size == B as u64,
                    "invalid EXLR8 index {l}/{e}/{p}/{h}"
                );
            }
        }
        insert(out, format!("{prefix}.{key}"), t)?;
        let (block, channel) = if *p == "down" {
            ("sv_block", "suh")
        } else {
            ("su_block", "svh")
        };
        for (suffix, len) in [(block, H / 128), (channel, I)] {
            let key = format!("k2.{p}.{suffix}");
            let t = take(&mut index, &key, "F16", &[E, len])?;
            let ov = take(overlay, &format!("experts.L{l:03}.{key}"), "F16", &[E, len])?;
            finite(&ov)?;
            insert(out, format!("{prefix}.{key}.base"), t)?;
            insert(out, format!("{prefix}.{key}"), ov)?;
        }
    }
    for name in ["signs.in", "signs.out"] {
        let t = take(&mut index, name, "I8", &[H])?;
        ensure!(
            t.read_bytes()?.iter().all(|&v| v == 1 || v == 255),
            "invalid EXLR8 sign in {name}"
        );
        insert(out, format!("{prefix}.{name}"), t)?;
    }
    ensure!(
        weights.keys().all(|k| k.starts_with("__pad.")),
        "unexpected EXLR8 K2 weights"
    );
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
    ipath
        .metadata()?
        .len()
        .checked_add(wpath.metadata()?.len())
        .context("EXLR8 size overflow")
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
    let (manifest, mut overlay) = selected_manifest(&path)?;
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
    for l in 0..LAYERS {
        size_bytes = size_bytes
            .checked_add(layer(&experts, l, &mut overlay, &mut tensors)?)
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
        bits: Some(2.),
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
        let mut m = json!({"format":"exlr8-v4-manifest","model":"Qwen4MoeForConditionalGeneration","name":"k2","set_id":K2_SET,"hidden_size":H,"moe_intermediate_size":I,"nh":U,"num_experts":E,"requires":{"trellis":["k2 mul1"],"stores":[],"mixing":"none"},"layers":layers});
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
        m["set_id"] = json!(K2_SET);
        m["dense"] = json!({"unknown":1});
        assert!(read(&m).is_err());
        m["dense"] = json!({});
        read(&m)?;
        fs::write(dir.join("exlr8-manifest-k3.json"), "{}")?;
        assert!(read(&m).is_err());
        Ok(())
    }

    #[test]
    fn k2_width_validation_rejects_lost_units_and_mixed_widths() {
        assert!(k2(&serde_json::json!([[2, 2], [2, 2]]), &[2, 2]));
        assert!(k2(&serde_json::json!(2), &[2, 2]));
        assert!(!k2(&serde_json::json!([[2, 3], [2, 2]]), &[2, 2]));
        assert!(!k2(&serde_json::json!([[2], [2, 2]]), &[2, 2]));
        assert!(!k2(&serde_json::json!([]), &[]));
    }
    #[test]
    fn unit_interval_starts_after_header_and_ends_at_bank_boundary() {
        assert_eq!(unit_offset(65536, 0, 0), Some(65536));
        assert_eq!(unit_offset(65536, 255, 3), Some(67108864));
        assert_eq!(unit_offset(0, 0, 4), None);
        assert_eq!(unit_offset(0, 256, 0), None);
        assert_eq!(unit_offset(u64::MAX, 0, 1), None);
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
        let off = unit_offset(start, e, h);
        if e < E && h < U {
            let delta = off.map(|o| o - start);
            assert_eq!(
                delta.is_some(),
                start <= u64::MAX - ((e * U + h) * B) as u64
            );
            if let Some(d) = delta {
                assert!(d + B as u64 <= (E * U * B) as u64);
                assert_eq!((d as usize / B / U, d as usize / B % U), (e, h));
            }
        } else {
            assert!(off.is_none());
        }
        kani::cover!(off.is_some() && e == E - 1 && h == U - 1, "last unit");
        kani::cover!(off.is_none() && e < E && h < U, "file offset overflow");
        kani::cover!(e >= E || h >= U, "invalid unit");
    }
}
