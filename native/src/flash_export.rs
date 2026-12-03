//! Native Flash exports use one uniform EXL3 width. K2 retains the historical
//! contiguous SSD record. All widths stream directly into the final staged
//! shards, including protected weights such as the lexical embeddings.
use super::{
    ASSETS, Calibration, LdlqEngine, MUL1_MULTIPLIER, Options, Request, Source, convert_module,
};
use crate::{
    codec::Codebook,
    convert_qwen_flash::{ExpertBank, ExpertProjection, uniform_bits},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufWriter, Write},
    ops::Range,
    os::unix::fs::FileExt,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

struct Bank {
    prefix: String,
    weights: ExpertBank,
}
enum Group {
    Expert(usize, usize),
    Raw(String),
}
struct Plan {
    bits: u32,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    banks: Vec<Bank>,
    groups: Vec<Group>,
    shards: Vec<Range<usize>>,
    bytes: u64,
}
struct Field {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: u64,
}

fn positive(v: &Value, key: &str) -> Result<usize> {
    let n = usize::try_from(
        v[key]
            .as_u64()
            .with_context(|| format!("invalid Flash {key}"))?,
    )?;
    ensure!(n > 0, "empty Flash {key}");
    Ok(n)
}

fn projection_fields(key: &str, inputs: usize, outputs: usize, bits: u32) -> Result<[Field; 4]> {
    let field = |name: &str, dtype: &str, shape: Vec<usize>, width: u64| -> Result<_> {
        let bytes = shape
            .iter()
            .try_fold(width, |n, &d| n.checked_mul(d as u64))
            .context("Flash record size overflow")?;
        Ok(Field {
            name: format!("{key}.{name}"),
            dtype: dtype.into(),
            shape,
            bytes,
        })
    };
    Ok([
        field("suh", "F16", vec![inputs], 2)?,
        field("svh", "F16", vec![outputs], 2)?,
        field("mul1", "I32", vec![], 4)?,
        field(
            "trellis",
            "I16",
            vec![inputs / 16, outputs / 16, 16 * bits as usize],
            2,
        )?,
    ])
}

/// Every component retained as dense must exist in the source. It is emitted
/// with its original dtype, shape and bytes, including vision and MTP weights.
fn check_protected(
    source: &Source,
    all: &BTreeMap<String, crate::checkpoint::TensorInfo>,
    text: &Value,
    mtp: usize,
) -> Result<()> {
    let require = |prefix: &str, suffix: &str| -> Result<()> {
        let name = format!("{prefix}.{suffix}");
        let t = source
            .weight_map
            .get(&name)
            .map(|_| source.tensor(&name))
            .with_context(|| format!("missing protected Flash tensor {name}"))?;
        ensure!(
            matches!(t.dtype.as_str(), "BF16" | "F32" | "F16")
                && !t.shape.is_empty()
                && t.shape.iter().all(|&d| d > 0),
            "invalid protected Flash tensor {name}"
        );
        Ok(())
    };
    let hc = |prefix: &str, inject: bool| -> Result<()> {
        for suffix in [
            "hc_norm.weight",
            "input_mix_weight_down.weight",
            "input_mix_weight_up.weight",
        ] {
            require(prefix, suffix)?;
        }
        if inject {
            require(prefix, "block_inject_weight.weight")?;
        }
        Ok(())
    };
    hc("model.language_model.hyper_connection_mixer", false)?;
    let kinds = text["layer_types"]
        .as_array()
        .context("missing Flash layer_types")?;
    let ple = text["ple_layer_ids"]
        .as_array()
        .context("missing Flash ple_layer_ids")?;
    for (i, (prefix, kind)) in kinds
        .iter()
        .enumerate()
        .map(|(i, k)| {
            (
                i,
                (
                    format!("model.language_model.layers.{i}"),
                    k.as_str().unwrap_or(""),
                ),
            )
        })
        .chain((0..mtp).map(|i| (kinds.len(), (format!("mtp.layers.{i}"), "full_attention"))))
    {
        hc(&format!("{prefix}.attn_hyper_connection"), true)?;
        hc(&format!("{prefix}.mlp_hyper_connection"), true)?;
        for suffix in [
            "mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert_gate.weight",
        ] {
            require(&prefix, suffix)?;
        }
        let (part, suffixes): (&str, &[&str]) = match kind {
            "linear_attention" => (
                "linear_attn",
                &[
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "in_proj_a.weight",
                    "in_proj_b.weight",
                    "conv1d.weight",
                    "A_log",
                    "dt_bias",
                    "norm.weight",
                    "out_proj.weight",
                ],
            ),
            "full_attention" => (
                "self_attn",
                &[
                    "q_proj.weight",
                    "k_proj.weight",
                    "v_proj.weight",
                    "o_proj.weight",
                    "q_norm.weight",
                    "k_norm.weight",
                    "indexer.index_qk_proj.weight",
                    "indexer.q_layernorm.weight",
                    "indexer.k_layernorm.weight",
                ],
            ),
            _ => anyhow::bail!("unsupported Flash layer kind {kind}"),
        };
        let attention = format!("{prefix}.{part}");
        for suffix in suffixes {
            require(&attention, suffix)?;
        }
        if i < kinds.len() && ple.iter().any(|id| id.as_u64() == Some(i as u64 + 1)) {
            let p = format!("{prefix}.ple");
            for suffix in [
                "key_proj.weight",
                "value_proj.weight",
                "norm_key.weight",
                "norm_query.weight",
                "norm_conv.weight",
                "conv1d.weight",
            ] {
                require(&p, suffix)?;
            }
            let p = format!("{p}.ple_embedding");
            let shard_prefix = format!("{p}.ngram_embedding.shard_");
            let parts = positive(text, "split_ngram_parts")?;
            ensure!(
                all.range(shard_prefix.clone()..)
                    .take_while(|(k, _)| k.starts_with(&shard_prefix))
                    .count()
                    == parts,
                "wrong Flash PLE shard count"
            );
            crate::convert_qwen_flash::PlainNgrams::from_tensors(
                all,
                &format!("{p}.ngram_embedding"),
                u32::try_from(text["eos_token_id"].as_u64().context("missing Flash EOS")?)?,
                positive(text, "heads_per_ngram")?,
                positive(text, "ple_embed_dim")?,
            )?;
        }
    }
    if mtp > 0 {
        hc("mtp.hyper_connection_mixer", false)?;
        for suffix in [
            "fc_embedding.weight",
            "fc_hidden.weight",
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
        ] {
            require("mtp", suffix)?;
        }
    }
    Ok(())
}

impl Plan {
    fn new(source: &Source, max_bytes: u64, bits: u32) -> Result<Self> {
        let root: Value = serde_json::from_reader(File::open(source.dir.join("config.json"))?)?;
        ensure!(root["model_type"] == "qwen4_exp", "expected qwen4_exp");
        let text = &root["text_config"];
        let hidden = positive(text, "hidden_size")?;
        let intermediate = positive(text, "moe_intermediate_size")?;
        let layers = positive(text, "num_hidden_layers")?;
        let experts = positive(text, "num_experts")?;
        let top_k = positive(text, "num_experts_per_tok")?;
        ensure!(
            top_k <= experts && hidden.is_multiple_of(128) && intermediate.is_multiple_of(128),
            "unsupported Flash expert shape or routing"
        );
        ensure!(
            text["layer_types"]
                .as_array()
                .is_some_and(|t| t.len() == layers),
            "wrong Flash layer count"
        );
        let mtp = crate::convert_qwen_flash::mtp_layers(text)?;
        let vocab = positive(text, "vocab_size")?;
        let all: BTreeMap<_, _> = source
            .weight_map
            .keys()
            .map(|name| (name.clone(), source.tensor(name).clone()))
            .collect();
        check_protected(source, &all, text, mtp)?;
        for (file, header) in &source.shards {
            ensure!(
                header
                    .keys()
                    .all(|k| source.weight_map.get(k) == Some(file)),
                "unindexed Flash weights in {file}"
            );
        }
        for key in ["model.language_model.embed_tokens.weight", "lm_head.weight"] {
            ensure!(
                all.get(key)
                    .is_some_and(|t| t.dtype == "BF16" && t.shape == [vocab, hidden]),
                "missing or invalid Flash BF16 {key}"
            );
        }
        ensure!(
            source.dir.join("tokenizer.json").is_file(),
            "missing tokenizer.json"
        );
        ensure!(
            layers <= all.len() / 2,
            "Flash config declares unrepresented layers"
        );
        let mut banks = Vec::new();
        let mut replaced = BTreeSet::new();
        for base in (0..layers)
            .map(|i| format!("model.language_model.layers.{i}"))
            .chain((0..mtp).map(|i| format!("mtp.layers.{i}")))
        {
            let prefix = format!("{base}.mlp.experts");
            let weights = ExpertBank::from_tensors(&all, &prefix, experts, hidden, intermediate)?;
            ensure!(
                all.get(&format!("{base}.mlp.gate.weight"))
                    .is_some_and(|t| t.shape == [experts, hidden] && t.dtype == "BF16"),
                "invalid router for {base}"
            );
            replaced
                .extend(["gate_up_proj", "down_proj"].map(|suffix| format!("{prefix}.{suffix}")));
            banks.push(Bank { prefix, weights });
        }
        let mut groups = Vec::new();
        for i in 0..banks.len() {
            for e in 0..experts {
                groups.push(Group::Expert(i, e));
            }
        }
        for name in all.keys().filter(|n| !replaced.contains(*n)) {
            ensure!(
                !name.contains(".mlp.experts."),
                "unknown or already converted Flash expert tensor {name}"
            );
            groups.push(Group::Raw(name.clone()));
        }
        let mut plan = Self {
            bits,
            hidden,
            intermediate,
            experts,
            banks,
            groups,
            shards: Vec::new(),
            bytes: 0,
        };
        let mut start = 0;
        let mut size = 0u64;
        for (i, g) in plan.groups.iter().enumerate() {
            let bytes = plan
                .fields(source, g)?
                .iter()
                .try_fold(0u64, |sum, f| sum.checked_add(f.bytes))
                .context("Flash record too large")?;
            if i > start && size.saturating_add(bytes) > max_bytes {
                plan.shards.push(start..i);
                start = i;
                size = 0;
            }
            size = size
                .checked_add(bytes)
                .context("Flash shard size overflow")?;
            plan.bytes = plan
                .bytes
                .checked_add(bytes)
                .context("Flash checkpoint size overflow")?;
        }
        plan.shards.push(start..plan.groups.len());
        Ok(plan)
    }

    fn key(&self, bank: usize, expert: usize, projection: ExpertProjection) -> String {
        format!("{}.{expert}.{}", self.banks[bank].prefix, projection.name())
    }
    fn fields(&self, source: &Source, group: &Group) -> Result<Vec<Field>> {
        match group {
            Group::Raw(name) => {
                let t = source.tensor(name);
                Ok(vec![Field {
                    name: name.clone(),
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    bytes: t.data_offsets[1] - t.data_offsets[0],
                }])
            }
            Group::Expert(b, e) => {
                let mut fields = Vec::with_capacity(12);
                for role in ExpertProjection::ORDER {
                    let [outputs, inputs] = role.shape(self.hidden, self.intermediate);
                    fields.extend(projection_fields(
                        &self.key(*b, *e, role),
                        inputs,
                        outputs,
                        self.bits,
                    )?);
                }
                Ok(fields)
            }
        }
    }
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<()> {
    ensure!(!cancelled.load(Ordering::Relaxed), "conversion cancelled");
    Ok(())
}

fn write_field<W: Write, T: Serialize>(
    out: &mut W,
    first: &mut bool,
    key: &str,
    value: &T,
) -> Result<()> {
    if !*first {
        out.write_all(b",")?;
    }
    *first = false;
    serde_json::to_writer(&mut *out, key)?;
    out.write_all(b":")?;
    serde_json::to_writer(out, value)?;
    Ok(())
}

fn write_plain(
    source: &Source,
    name: &str,
    out: &mut impl Write,
    buf: &mut [u8],
    cancelled: &AtomicBool,
) -> Result<()> {
    let t = source.tensor(name);
    let (file, start) = t.source()?;
    let size = t.data_offsets[1] - t.data_offsets[0];
    let mut copied = 0u64;
    while copied < size {
        check_cancelled(cancelled)?;
        let n = (size - copied).min(buf.len() as u64) as usize;
        file.read_exact_at(
            &mut buf[..n],
            start
                .checked_add(copied)
                .context("source offset overflow")?,
        )?;
        out.write_all(&buf[..n])?;
        copied += n as u64;
    }
    Ok(())
}

fn write_projection(
    out: &mut impl Write,
    data: convert_module::Module,
    inputs: usize,
    outputs: usize,
    bits: u32,
) -> Result<()> {
    let words = inputs
        .checked_mul(outputs)
        .and_then(|n| crate::contracts::packed_words(n, bits as usize))
        .context("invalid Flash trellis dimensions")?;
    ensure!(
        data.suh.len() == inputs && data.svh.len() == outputs && data.packed.len() == words,
        "incorrect Flash projection geometry"
    );
    for &value in data.suh.iter().chain(&data.svh) {
        let half = half::f16::from_f32(value);
        ensure!(half.is_finite(), "nonfinite Flash projection scale");
        out.write_all(&half.to_le_bytes())?;
    }
    out.write_all(&MUL1_MULTIPLIER.to_le_bytes())?;
    for chunk in data.packed.chunks(8192) {
        let mut bytes = [0u8; 16384];
        for (word, part) in chunk.iter().zip(bytes.as_chunks_mut::<2>().0) {
            part.copy_from_slice(&word.to_le_bytes());
        }
        out.write_all(&bytes[..2 * chunk.len()])?;
    }
    Ok(())
}

fn shard_name(number: usize, total: usize) -> String {
    format!("model-{:05}-of-{total:05}.safetensors", number + 1)
}

fn export(
    stage: &Path,
    source: &Source,
    plan: &Plan,
    activations: &Calibration,
    options: &Options,
    cancelled: &AtomicBool,
) -> Result<()> {
    let mut engine = LdlqEngine::new()?;
    let mut scratch = vec![0u8; 1 << 20];
    let new_file =
        |name: &str| -> Result<_> { Ok(BufWriter::new(File::create_new(stage.join(name))?)) };
    let mut index = new_file("model.safetensors.index.json")?;
    write!(
        index,
        "{{\"metadata\":{{\"total_size\":{}}},\"weight_map\":{{",
        plan.bytes
    )?;
    let mut storage = new_file("quantization_config.json")?;
    write!(
        storage,
        "{{\"quant_method\":\"exl3\",\"bits\":{}.0,\"codebook\":\"mul1\",\"tensor_storage\":{{",
        plan.bits
    )?;
    let (mut index_first, mut storage_first) = (true, true);
    let mut processed = 0;
    for (number, groups) in plan.shards.iter().enumerate() {
        check_cancelled(cancelled)?;
        let filename = shard_name(number, plan.shards.len());
        let mut out = new_file(&filename)?;
        let mut head = vec![b'{'];
        let mut first = true;
        let mut offset = 0u64;
        for group in &plan.groups[groups.clone()] {
            for f in plan.fields(source, group)? {
                let end = offset
                    .checked_add(f.bytes)
                    .context("invalid Flash shard offset")?;
                write_field(
                    &mut head,
                    &mut first,
                    &f.name,
                    &json!({"dtype":f.dtype,"shape":f.shape,"data_offsets":[offset,end]}),
                )?;
                write_field(&mut index, &mut index_first, &f.name, &filename)?;
                offset = end;
            }
        }
        head.push(b'}');
        while !head.len().is_multiple_of(8) {
            head.push(b' ');
        }
        ensure!(
            head.len() <= 100_000_000,
            "Flash shard header exceeds safetensors parser limit; reduce --shard-size-gb"
        );
        out.write_all(&(head.len() as u64).to_le_bytes())?;
        out.write_all(&head)?;
        for group in &plan.groups[groups.clone()] {
            check_cancelled(cancelled)?;
            match group {
                Group::Raw(name) => {
                    write_plain(source, name, &mut out, &mut scratch, cancelled)?;
                    let tensor = source.tensor(name);
                    let dtype = match tensor.dtype.as_str() {
                        "BF16" => "bfloat16",
                        "F16" => "float16",
                        "F32" => "float32",
                        "I64" => "int64",
                        "I32" => "int32",
                        "I16" => "int16",
                        "U8" => "uint8",
                        other => other,
                    };
                    let key = name.strip_suffix(".weight").unwrap_or(name);
                    write_field(
                        &mut storage,
                        &mut storage_first,
                        key,
                        &json!({
                            "stored_tensors":{name:{"dtype":dtype,"shape":tensor.shape,"n_bytes":tensor.data_offsets[1]-tensor.data_offsets[0]}}
                        }),
                    )?;
                }
                Group::Expert(b, e) => {
                    for role in ExpertProjection::ORDER {
                        let key = plan.key(*b, *e, role);
                        let [outputs, inputs] = role.shape(plan.hidden, plan.intermediate);
                        let (activation_rows, _) = activations
                            .shape(&key)?
                            .context("missing Flash calibration")?;
                        let weight = plan.banks[*b].weights.read(*e, role)?;
                        let rows = activations.rows(&key)?;
                        let result = objc::rc::autoreleasepool(|| {
                            convert_module::quantize(
                                &mut engine,
                                &Request {
                                    source: &weight,
                                    inputs,
                                    outputs,
                                    activations: &rows,
                                    activation_rows,
                                    k: plan.bits,
                                    codebook: Codebook::Mul1,
                                    seed: 0,
                                    sigma_reg: options.sigma_reg,
                                    shrinkage: 0.0,
                                    buf_rows: options.buf_rows,
                                    feedback_rows: options.feedback_rows,
                                    scratch_bytes: options.scratch_bytes,
                                    global_scale: true,
                                    metrics: false,
                                },
                                cancelled,
                            )
                        })
                        .with_context(|| format!("quantizing Flash projection {key}"))?;
                        write_projection(&mut out, result, inputs, outputs, plan.bits)?;
                        let mut parts = serde_json::Map::new();
                        for f in projection_fields(&key, inputs, outputs, plan.bits)? {
                            let dtype = match f.dtype.as_str() {
                                "I16" => "int16",
                                "I32" => "int32",
                                _ => "float16",
                            };
                            parts.insert(
                                f.name,
                                json!({"shape":f.shape,"dtype":dtype,"n_bytes":f.bytes}),
                            );
                        }
                        write_field(
                            &mut storage,
                            &mut storage_first,
                            &key,
                            &json!({"quant_format":"exl3","bits_per_weight":f64::from(plan.bits),"mcg_multiplier":false,"mul1_multiplier":true,"stored_tensors":parts}),
                        )?;
                        processed += 1;
                        eprintln!(
                            "[convert] {processed}/{} {key} K={} MUL1",
                            plan.experts * plan.banks.len() * 3,
                            plan.bits
                        );
                    }
                }
            }
        }
        out.flush()?;
        ensure!(
            out.get_ref().metadata()?.len() == 8 + head.len() as u64 + offset,
            "Flash shard size mismatch"
        );
        out.get_ref().sync_all()?;
    }
    for f in [&mut index, &mut storage] {
        f.write_all(b"}}\n")?;
        f.flush()?;
        f.get_ref().sync_all()?;
    }
    Ok(())
}

pub(super) fn run(
    source_dir: &Path,
    destination: &Path,
    capture: &Path,
    options: &Options,
) -> Result<()> {
    let bits = uniform_bits(options.bits)
        .context("Flash routed experts require 2, 4 or 6 uniform bits")?;
    ensure!(
        options.codebook == Codebook::Mul1 && options.exclude.is_empty(),
        "Flash conversion requires MUL1 and all routed experts"
    );
    let source = Source::open(source_dir, super::Family::QwenFlash)?;
    let limit = (options.shard_size_gb * 1_073_741_824.) as u64;
    ensure!(limit > 0, "invalid Flash shard limit");
    let plan = Plan::new(&source, limit, bits)?;
    let activations = Calibration::open(capture)?;
    for role in ExpertProjection::ORDER {
        let [outputs, inputs] = role.shape(plan.hidden, plan.intermediate);
        crate::quantize::ldlq_plan(
            u32::try_from(inputs)?,
            u32::try_from(outputs)?,
            u32::try_from(options.buf_rows)?,
            u32::try_from(options.feedback_rows)?,
        )
        .context("Flash matrix exceeds LDLQ limits")?;
        for b in 0..plan.banks.len() {
            for e in 0..plan.experts {
                let key = plan.key(b, e, role);
                ensure!(
                    activations
                        .shape(&key)?
                        .is_some_and(|(r, w)| r > 0 && w == inputs),
                    "missing or mismatched Flash calibration for {key}"
                );
            }
        }
    }
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure!(
        fs2::available_space(parent)? >= plan.bytes,
        "insufficient disk space for {} bytes of Flash tensor data",
        plan.bytes
    );
    let stage = tempfile::Builder::new()
        .prefix(".mlxl3-flash-convert-")
        .tempdir_in(parent)?;
    let (cancelled, signals) = crate::quantize::cancellation_flag()?;
    let result = (|| -> Result<()> {
        export(
            stage.path(),
            &source,
            &plan,
            &activations,
            options,
            &cancelled,
        )?;
        for name in ASSETS.iter().copied().chain([
            "LICENSE",
            "LICENSE.txt",
            "processor_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ]) {
            if name == "config.json" {
                let mut config: Value =
                    serde_json::from_reader(File::open(source.dir.join(name))?)?;
                config
                    .as_object_mut()
                    .context("invalid Flash config")?
                    .insert(
                        "mlxl3_text_runtime".into(),
                        crate::convert_qwen_flash::TEXT_RUNTIME.into(),
                    );
                std::fs::write(stage.path().join(name), serde_json::to_vec_pretty(&config)?)?;
                continue;
            }
            let path = source.dir.join(name);
            if path.is_file() {
                std::fs::copy(path, stage.path().join(name))?;
            }
        }
        let report = json!({"status":"complete","family":"qwen4_exp","modules":plan.banks.len()*plan.experts*3,
            "bits":bits,"average_bits":bits,"codebook":"mul1","shards":plan.shards.len(),"tensor_bytes":plan.bytes,
            "protected_tensors":plan.groups.iter().filter(|g|matches!(g,Group::Raw(_))).count()});
        std::fs::write(
            stage.path().join("mlxl3_convert_report.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        check_cancelled(&cancelled)?;
        crate::quantize::publish_directory(stage.path(), destination)?;
        let _ = stage.keep();
        println!("{report}");
        Ok(())
    })();
    for signal in signals {
        signal_hook::low_level::unregister(signal);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protected_tensor_copy_bounds_every_read_and_preserves_partial_words() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let text = serde_json::json!({
            "before":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},
            "weights":{"dtype":"BF16","shape":[2,2],"data_offsets":[2,10]},
            "after":{"dtype":"U8","shape":[1],"data_offsets":[10,11]}
        })
        .to_string();
        let data = [1, 2, 0x24, 0xff, 0x12, 0x34, 0, 0x80, 0x80, 0x7f, 3];
        let mut f = File::create(&path)?;
        f.write_all(&(text.len() as u64).to_le_bytes())?;
        f.write_all(text.as_bytes())?;
        f.write_all(&data)?;
        drop(f);
        let source = Source::open(dir.path(), crate::convert_model::Family::QwenFlash)?;
        // Three bytes forces both an odd BF16 split and a short final read.
        let mut buf = [0; 3];
        let mut out = Vec::new();
        write_plain(
            &source,
            "weights",
            &mut out,
            &mut buf,
            &AtomicBool::new(false),
        )?;
        assert_eq!(out, data[2..10]);
        let mut other = Vec::new();
        assert!(
            write_plain(
                &source,
                "weights",
                &mut other,
                &mut buf,
                &AtomicBool::new(true)
            )
            .is_err()
        );
        assert!(other.is_empty());
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)?
            .set_len(0)?;
        assert!(
            write_plain(
                &source,
                "weights",
                &mut other,
                &mut buf,
                &AtomicBool::new(false)
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn header_offsets_match_the_physical_flash_ssd_reader() -> Result<()> {
        let mut cursor = 0;
        for (i, p) in ExpertProjection::ORDER.iter().enumerate() {
            let [output, input] = p.shape(2560, 640);
            let fields = projection_fields(p.name(), input, output, 2)?;
            let offsets = crate::flash_support::record_offsets(i).unwrap();
            assert_eq!(cursor, offsets.suh);
            assert_eq!(cursor + fields[0].bytes, offsets.svh);
            assert_eq!(
                cursor + fields[..3].iter().map(|f| f.bytes).sum::<u64>(),
                offsets.trellis
            );
            assert_eq!(
                fields.iter().map(|f| f.dtype.as_str()).collect::<Vec<_>>(),
                ["F16", "F16", "I32", "I16"]
            );
            assert_eq!(fields[3].shape, [input / 16, output / 16, 32]);
            cursor += fields.iter().map(|f| f.bytes).sum::<u64>();
        }
        assert_eq!(cursor, crate::flash_support::EXPERT_BYTES);
        Ok(())
    }

    #[test]
    fn records_store_the_signed_trellis_bit_pattern_after_the_mul1_marker() -> Result<()> {
        let mk = |words| convert_module::Module {
            suh: vec![0.5; 128],
            svh: vec![-2.; 256],
            packed: vec![0xfedc; words],
            reconstructed: vec![],
            report: Value::Null,
        };
        for (bits, tile_words, packed_bytes) in [(2, 32, 8192), (4, 64, 16384), (6, 96, 24576)] {
            let fields = projection_fields("proj", 128, 256, bits)?;
            assert_eq!(fields[3].shape, [8, 16, tile_words]);
            assert_eq!(fields[3].bytes, packed_bytes);
            let words = packed_bytes as usize / 2;
            let mut bytes = Vec::new();
            write_projection(&mut bytes, mk(words), 128, 256, bits)?;
            assert_eq!(&bytes[..2], &half::f16::from_f32(0.5).to_le_bytes());
            assert_eq!(&bytes[256..258], &half::f16::from_f32(-2.).to_le_bytes());
            assert_eq!(&bytes[768..772], &0x83dc_d12du32.to_le_bytes());
            assert!(
                bytes[772..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|p| *p == [0xdc, 0xfe])
            );
            assert_eq!(bytes.len(), 772 + packed_bytes as usize);
            assert!(write_projection(&mut Vec::new(), mk(words - 1), 128, 256, bits).is_err());
            let mut bad = mk(words);
            bad.suh[0] = f32::INFINITY;
            assert!(write_projection(&mut Vec::new(), bad, 128, 256, bits).is_err());
        }
        Ok(())
    }
}
