//! Open a FITQ file in place. Offsets below point into the original file, including for shared signs.
use super::{CENTRES, CODES, Kind, RATES, Spec, data_sidecar};
use crate::checkpoint::{Checkpoint, TensorInfo, dtype_size};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read},
    os::unix::fs::FileExt,
    path::Path,
    sync::Arc,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header<'a> {
    format: String,
    version: u32,
    #[serde(borrow)]
    meta: &'a RawValue,
    #[serde(borrow)]
    tensors: &'a RawValue,
}
#[derive(Deserialize)]
struct Integrity<'a> {
    #[serde(borrow)]
    tensor_sha256: &'a RawValue,
    signature: &'a str,
    weights_sha256: &'a str,
    names: BTreeMap<String, String>,
    source_files: Option<BTreeMap<String, Source>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    bytes: u64,
    sha256: String,
}

fn hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn int(v: &Value, key: &str) -> Result<usize> {
    usize::try_from(
        v[key]
            .as_u64()
            .with_context(|| format!("missing integer {key}"))?,
    )
    .context("integer overflow")
}

/// Canonical objects have strictly increasing decoded keys. Inspect the raw values recursively to
/// preserve the exact spelling of numbers when verifying header hashes and to reject duplicate names.
fn ordered(raw: &RawValue, depth: u32) -> Result<()> {
    ensure!(depth < 128, "FITQ JSON nesting limit");
    let s = raw.get();
    match s.as_bytes()[0] {
        b'{' => {
            use serde::de::{MapAccess, Visitor};
            struct Keys(u32);
            impl<'de> Visitor<'de> for Keys {
                type Value = ();
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("canonical FITQ object")
                }
                fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<(), M::Error> {
                    let mut last = None;
                    while let Some((k, v)) = m.next_entry::<String, &'de RawValue>()? {
                        if last.as_ref().is_some_and(|old: &String| old >= &k) {
                            return Err(serde::de::Error::custom(
                                "duplicate or out-of-order FITQ key",
                            ));
                        }
                        ordered(v, self.0 + 1).map_err(serde::de::Error::custom)?;
                        last = Some(k);
                    }
                    Ok(())
                }
            }
            use serde::Deserializer;
            serde_json::Deserializer::from_str(s).deserialize_map(Keys(depth))?;
        }
        b'[' => {
            for v in serde_json::from_str::<Vec<&RawValue>>(s)? {
                ordered(v, depth + 1)?;
            }
        }
        _ => (),
    }
    Ok(())
}

type Records = BTreeMap<String, Value>;
type Hashes = BTreeMap<String, String>;

fn check_header(text: &str, root: &Path) -> Result<(Value, Records, Hashes)> {
    let raw: &RawValue = serde_json::from_str(text)?;
    ordered(raw, 0)?;
    let mut quoted = false;
    let mut escape = false;
    for c in text.bytes() {
        ensure!(
            c.is_ascii() && (quoted || !c.is_ascii_whitespace()),
            "non-canonical FITQ header"
        );
        if escape {
            escape = false;
        } else if c == b'\\' && quoted {
            escape = true;
        } else if c == b'"' {
            quoted = !quoted;
        }
    }
    let h: Header<'_> = serde_json::from_str(text)?;
    ensure!(
        h.format == "FITQ" && h.version == 1,
        "unsupported FITQ format or version"
    );
    let m: Integrity<'_> = serde_json::from_str(h.meta.get())?;
    ensure!(
        m.names.len() == 4
            && ["embedding", "experts", "head", "layers"]
                .iter()
                .all(|k| m.names.get(*k).is_some_and(|v| !v.is_empty())),
        "invalid FITQ meta.names"
    );
    ensure!(
        hex(m.signature) && hex(m.weights_sha256),
        "invalid FITQ header digests"
    );
    let start = m.signature.as_ptr() as usize - text.as_ptr() as usize;
    let mut sha = Sha256::new();
    sha.update(&text.as_bytes()[..start]);
    sha.update([b'0'; 64]);
    sha.update(&text.as_bytes()[start + 64..]);
    ensure!(
        format!("{:x}", sha.finalize()) == m.signature,
        "FITQ meta.signature mismatch"
    );
    let mut sha = Sha256::new();
    sha.update(b"{\"tensor_sha256\":");
    sha.update(m.tensor_sha256.get());
    sha.update(b",\"tensors\":");
    sha.update(h.tensors.get());
    sha.update(b"}");
    ensure!(
        format!("{:x}", sha.finalize()) == m.weights_sha256,
        "FITQ weights_sha256 mismatch"
    );
    let meta: Value = serde_json::from_str(h.meta.get())?;
    ensure!(
        meta.get("sizes").is_none() && meta.get("stats").is_none(),
        "invalid FITQ meta.sizes/stats"
    );
    if let Some(files) = m.source_files {
        // Qwen4 publishes its native mergeable-ranks tokenizer as a tiktoken model.
        let tokenizer = if meta
            .pointer("/model/config/model_type")
            .and_then(Value::as_str)
            == Some("qwen4_moe")
            && !files.contains_key("tokenizer.json")
        {
            "tiktoken.model"
        } else {
            "tokenizer.json"
        };
        for required in ["config.json", tokenizer, "tokenizer_config.json"] {
            ensure!(
                files.contains_key(required),
                "FITQ missing source_files.{required}"
            );
        }
        for (name, src) in files {
            ensure!(
                !name.is_empty()
                    && name != "."
                    && name != ".."
                    && !name.ends_with(".fitq")
                    && name
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
                    && hex(&src.sha256),
                "invalid FITQ source_files entry {name}"
            );
            // The engine consumes data sidecars, never executes checkpoint code.
            if !data_sidecar(&name) {
                continue;
            }
            let mut f = File::open(root.join(&name))
                .with_context(|| format!("FITQ source_files.{name}"))?;
            ensure!(
                f.metadata()?.len() == src.bytes,
                "FITQ {name} size mismatch"
            );
            let mut hash = Sha256::new();
            std::io::copy(&mut f, &mut hash)?;
            ensure!(
                format!("{:x}", hash.finalize()) == src.sha256,
                "FITQ {name} sha256 mismatch"
            );
        }
    }
    let records: BTreeMap<String, Value> = serde_json::from_str(h.tensors.get())?;
    let hashes: BTreeMap<String, String> = serde_json::from_str(m.tensor_sha256.get())?;
    ensure!(
        !records.is_empty() && hashes.keys().eq(records.keys()) && hashes.values().all(|h| hex(h)),
        "invalid FITQ tensor_sha256"
    );
    Ok((meta, records, hashes))
}

type Parts = BTreeMap<String, TensorInfo>;
fn part(parts: &Parts, key: &str, dtype: &str, shape: &[usize]) -> Result<TensorInfo> {
    let mut t = parts
        .get(key)
        .with_context(|| format!("missing FITQ part {key}"))?
        .clone();
    let need = shape
        .iter()
        .try_fold(dtype_size(dtype)?, |v, &x| v.checked_mul(x as u64))
        .context("FITQ shape overflow")?;
    ensure!(
        t.data_offsets[1] - t.data_offsets[0] == need,
        "invalid FITQ part {key} size"
    );
    t.dtype = dtype.into();
    t.shape = shape.to_vec();
    Ok(t)
}
fn add(out: &mut Parts, name: String, t: TensorInfo) -> Result<()> {
    ensure!(
        out.insert(name.clone(), t).is_none(),
        "duplicate normalized FITQ name {name}"
    );
    Ok(())
}

fn keys(v: &Value, extra: &[&str]) -> Result<()> {
    let obj = v.as_object().context("invalid FITQ record")?;
    let common = ["kind", "role", "layer", "shape", "parts"];
    ensure!(
        obj.len() == common.len() + extra.len()
            && common.iter().chain(extra).all(|s| obj.contains_key(*s))
            && v["role"].is_string()
            && v["layer"].is_i64(),
        "unknown or missing FITQ record field"
    );
    Ok(())
}

fn matrix_spec(v: &Value, shape: &[usize], a8: bool) -> Result<Spec> {
    let kind = match v["kind"].as_str() {
        Some("packed") => Kind::Packed,
        Some("plain8") => Kind::Plain8,
        Some("int8row") => Kind::Int8Row,
        Some("packedrow") => Kind::PackedRow,
        _ => bail!("unknown FITQ storage kind {}", v["kind"]),
    };
    let packed = matches!(kind, Kind::Packed | Kind::PackedRow);
    let matrix = matches!(kind, Kind::Packed | Kind::Plain8);
    let mut fields = Vec::new();
    if packed {
        fields.extend(["L", "V", "centre", "code", "effort", "kS", "unit"])
    }
    if matrix {
        fields.extend(["rot_in", "rot_out", "sign_in"])
    }
    keys(v, &fields)?;
    let mut code = 0;
    let mut unit = 1.;
    if packed {
        code = CODES
            .iter()
            .position(|c| v["code"] == *c)
            .context("unknown FITQ code")?;
        let u = v["unit"].as_f64().context("missing FITQ unit")?;
        unit = u as f32;
        ensure!(
            v["unit"].is_f64() && f64::from(unit) == u,
            "FITQ unit must be an exact F32 value"
        );
        ensure!(
            v["centre"].is_f64()
                && v["centre"].as_f64() == Some(f64::from(CENTRES[code]) / 256.)
                && int(v, "L")? == if code == 3 { 24 } else { 32 }
                && int(v, "V")? == 4
                && int(v, "kS")? == RATES[code] * 2
                && v["effort"].is_string(),
            "FITQ code metadata disagrees with {}",
            CODES[code]
        );
    }
    ensure!(shape.len() == 2, "invalid FITQ matrix rank");
    let rot_in = if matrix { int(v, "rot_in")? } else { 1 };
    let s = Spec {
        kind,
        code,
        input: shape[1],
        output: shape[0],
        rot_in,
        rot_out: if matrix { int(v, "rot_out")? } else { 1 },
        unit,
        a8: a8 && rot_in > 1,
    };
    ensure!(s.valid(), "invalid FITQ shape, rotation or unit");
    Ok(s)
}

fn check_signs(t: &TensorInfo, n: usize) -> Result<()> {
    if !n.is_multiple_of(32) {
        let (f, off) = t.source()?;
        let mut last = [0u8; 4];
        f.read_exact_at(&mut last, off + (n / 32 * 4) as u64)?;
        ensure!(
            u32::from_le_bytes(last) >> (n % 32) == 0,
            "nonzero FITQ sign padding"
        );
    }
    Ok(())
}

fn check_row_padding(stream: &TensorInfo, spec: Spec) -> Result<()> {
    let Some((word, mask)) = spec.padding_word() else {
        return Ok(());
    };
    let stride = spec.row_words().context("FITQ row size")? as u64 * 4;
    let (file, base) = stream.source()?;
    let mut bytes = [0; 4];
    for row in 0..spec.output as u64 {
        file.read_exact_at(&mut bytes, base + row * stride + word as u64 * 4)?;
        ensure!(
            u32::from_le_bytes(bytes) & mask == 0,
            "nonzero FITQ packed row padding"
        );
    }
    Ok(())
}

pub(crate) fn inspect(root: &Path, path: &Path, config: &Value) -> Result<Checkpoint> {
    let file = Arc::new(File::open(path)?);
    let size = file.metadata()?.len();
    let mut reader = BufReader::new(file.try_clone()?);
    let mut pre = [0u8; 16];
    reader.read_exact(&mut pre)?;
    ensure!(
        &pre[..4] == b"FITQ" && pre[4..8] == 1u32.to_le_bytes(),
        "invalid FITQ magic or container version"
    );
    let h = u64::from_le_bytes(pre[8..16].try_into()?);
    let payload = h.checked_add(16).context("FITQ header overflow")?;
    ensure!(
        payload.is_multiple_of(64) && payload <= size && h <= 256 << 20,
        "invalid FITQ header length"
    );
    let mut bytes = vec![0; h as usize];
    reader.read_exact(&mut bytes)?;
    let text = std::str::from_utf8(&bytes)?.trim_end_matches(' ');
    ensure!(h as usize - text.len() < 64, "invalid FITQ header padding");
    let (meta, records, hashes) = check_header(text, root)?;
    ensure!(
        meta["partial"].is_null(),
        "a partial FITQ file cannot be opened as a complete model"
    );
    if let Some(c) = meta.pointer("/model/config") {
        ensure!(c == config, "FITQ embedded model config mismatch");
    }
    let mut all = BTreeMap::new();
    let mut pos = 0u64;
    let mut buffer = vec![0u8; 1 << 18];
    for (name, v) in &records {
        let parts = v["parts"].as_object().context("invalid FITQ parts")?;
        ensure!(!parts.is_empty(), "empty FITQ parts for {name}");
        let mut mapped = Parts::new();
        let mut sha = Sha256::new();
        for (p, interval) in parts {
            let [off, len]: [u64; 2] = serde_json::from_value(interval.clone())?;
            let end = off.checked_add(len).context("FITQ part overflow")?;
            ensure!(
                len > 0
                    && Some(off) == pos.checked_add(63).map(|s| s & !63)
                    && end <= size - payload,
                "FITQ part {name}.{p} outside canonical layout"
            );
            let gap = (off - pos) as usize;
            reader.read_exact(&mut buffer[..gap])?;
            ensure!(
                buffer[..gap].iter().all(|&b| b == 0),
                "nonzero FITQ part padding"
            );
            let mut left = len;
            while left > 0 {
                let chunk = left.min(buffer.len() as u64) as usize;
                reader.read_exact(&mut buffer[..chunk])?;
                sha.update(&buffer[..chunk]);
                left -= chunk as u64;
            }
            pos = end;
            mapped.insert(
                p.clone(),
                TensorInfo {
                    dtype: "U8".into(),
                    shape: vec![len as usize],
                    data_offsets: [off, end],
                    file: path.to_owned(),
                    payload_offset: payload,
                    handle: Some(Arc::clone(&file)),
                    packed: None,
                    affine_input: None,
                    fitq: None,
                },
            );
        }
        ensure!(
            format!("{:x}", sha.finalize()) == hashes[name],
            "FITQ tensor_sha256 mismatch for {name}"
        );
        all.insert(name.clone(), mapped);
    }
    ensure!(pos == size - payload, "trailing FITQ payload");
    let mut tensors = Parts::new();
    let mut modules = Vec::new();
    let mut bit_sum = 0.;
    let mut weights = 0.;
    for (name, v) in &records {
        let shape: Vec<usize> = serde_json::from_value(v["shape"].clone())?;
        let p = &all[name];
        let result: Result<()> = (|| {
            match v["kind"].as_str() {
                Some("exact") => {
                    keys(v, &["dtype"])?;
                    ensure!(p.len() == 1, "extra FITQ exact part");
                    let t = part(
                        p,
                        "data",
                        v["dtype"].as_str().context("invalid FITQ dtype")?,
                        &shape,
                    )?;
                    if t.dtype == "BOOL" {
                        ensure!(
                            t.read_bytes()?.iter().all(|&b| b <= 1),
                            "invalid FITQ BOOL value"
                        );
                    }
                    add(&mut tensors, name.clone(), t)?;
                }
                Some("signs") => {
                    keys(v, &["n", "block"])?;
                    let n = int(v, "n")?;
                    let b = int(v, "block")?;
                    ensure!(
                        p.len() == 1
                            && n > 0
                            && shape == [n]
                            && b.is_power_of_two()
                            && n.is_multiple_of(b),
                        "invalid FITQ signs geometry"
                    );
                    check_signs(&part(p, "bits", "U32", &[n.div_ceil(32)])?, n)?;
                }
                _ => {
                    let spec = matrix_spec(v, &shape, meta["activation_route"] == "a8")?;
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    let table = matches!(spec.kind, Kind::Int8Row | Kind::PackedRow);
                    let scale = part(
                        p,
                        if table { "scale" } else { "s_row" },
                        "F16",
                        &[spec.output],
                    )?;
                    ensure!(
                        scale.read_bytes()?.as_chunks::<2>().0.iter().all(|b| {
                            let v = half::f16::from_le_bytes([b[0], b[1]]);
                            v.is_finite() && v.to_f32() != 0.
                        }),
                        "invalid FITQ row scale"
                    );
                    ensure!(
                        p.len() == 2 + usize::from(spec.rot_out > 1),
                        "unexpected FITQ matrix part"
                    );
                    let mut stream = match spec.kind {
                        Kind::Packed => part(
                            p,
                            "streams",
                            "U32",
                            &[
                                (spec.input / 16)
                                    .checked_mul(spec.output / 16)
                                    .context("FITQ tile overflow")?,
                                spec.words(),
                            ],
                        )?,
                        Kind::PackedRow => part(
                            p,
                            "streams",
                            "U32",
                            &[spec.output, spec.row_words().context("FITQ row overflow")?],
                        )?,
                        _ => part(p, "u8", "U8", &shape)?,
                    };
                    check_row_padding(&stream, spec)?;
                    stream.fitq = Some(spec.into());
                    if table {
                        add(&mut tensors, name.clone(), stream.clone())?;
                    }
                    if !table {
                        ensure!(
                            v["sign_in"].is_null() == (spec.rot_in == 1),
                            "invalid FITQ sign_in"
                        );
                    }
                    if spec.rot_in > 1 {
                        let k = v["sign_in"].as_str().context("invalid FITQ sign_in")?;
                        let d = records.get(k).context("missing shared FITQ signs")?;
                        ensure!(
                            d["kind"] == "signs"
                                && int(d, "n")? == spec.input
                                && int(d, "block")? == spec.rot_in,
                            "incompatible shared FITQ signs"
                        );
                        add(
                            &mut tensors,
                            format!("{prefix}.fitq_sign_in"),
                            part(&all[k], "bits", "U32", &[spec.input.div_ceil(32)])?,
                        )?;
                    }
                    if spec.rot_out > 1 {
                        let t = part(p, "out_signs", "U32", &[spec.output.div_ceil(32)])?;
                        check_signs(&t, spec.output)?;
                        add(&mut tensors, format!("{prefix}.fitq_sign_out"), t)?;
                    }
                    add(&mut tensors, format!("{prefix}.fitq_s_row"), scale)?;
                    add(&mut tensors, format!("{prefix}.fitq_streams"), stream)?;
                    if !table {
                        modules.push(prefix.to_owned());
                        let n = spec.input as f64 * spec.output as f64;
                        weights += n;
                        bit_sum += n * if spec.kind == Kind::Plain8 {
                            8.
                        } else {
                            RATES[spec.code] as f64 / 2.
                        };
                    }
                }
            }
            Ok(())
        })();
        result.with_context(|| format!("FITQ tensor {name}"))?;
    }
    ensure!(
        !modules.is_empty(),
        "FITQ checkpoint has no linear projections"
    );
    let model_type = config["model_type"]
        .as_str()
        .context("missing model type")?
        .to_owned();
    Ok(Checkpoint {
        path: root.to_owned(),
        model_type,
        bits: Some(bit_sum / weights),
        size_bytes: size,
        modules,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn partial_row_padding_is_checked_at_the_coarse_word_of_each_row() -> Result<()> {
        for (code, tail_word) in [(1, 22), (3, 29)] {
            let spec = Spec {
                kind: Kind::PackedRow,
                code,
                input: 288,
                output: 3,
                rot_in: 1,
                rot_out: 1,
                unit: 1.,
                a8: false,
            };
            let stride = spec.row_words().unwrap();
            let mut file = tempfile::tempfile()?;
            file.write_all(&vec![0u8; spec.output * stride * 4])?;
            let t = TensorInfo {
                file: Default::default(),
                handle: Some(Arc::new(file)),
                dtype: "U32".into(),
                shape: vec![spec.output, stride],
                data_offsets: [0, (spec.output * stride * 4) as u64],
                payload_offset: 0,
                packed: None,
                affine_input: None,
                fitq: None,
            };
            check_row_padding(&t, spec)?;
            let last_row_word = (2 * stride + tail_word) as u64 * 4;
            let (f, _) = t.source()?;
            f.write_all_at(&0xffff0000u32.to_le_bytes(), last_row_word)?;
            check_row_padding(&t, spec)?;
            f.write_all_at(&1u32.to_le_bytes(), last_row_word)?;
            assert!(check_row_padding(&t, spec).is_err());
        }
        Ok(())
    }
}
