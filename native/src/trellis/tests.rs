use super::{Book, Family, Layout};
use crate::checkpoint;
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path};

pub(super) fn shard(path: &Path, metadata: Value, entries: Vec<(&str, &str, Vec<usize>, Vec<u8>)>) {
    let mut header = json!({"__metadata__":metadata});
    let mut payload = Vec::new();
    for (key, dtype, shape, bytes) in entries {
        let start = payload.len();
        payload.extend(bytes);
        header[key] = json!({"dtype":dtype,"shape":shape,"data_offsets":[start,payload.len()]});
    }
    let raw = serde_json::to_vec(&header).unwrap();
    let mut f = fs::File::create(path).unwrap();
    f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&raw).unwrap();
    f.write_all(&payload).unwrap();
}
fn write_json(path: &Path, value: Value) {
    fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
}
// This checks format admission, independently of model-specific layer names.
fn check_families(root: &Path, expected: &str) {
    let path = root.join("config.json");
    let original: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for family in [
        "llama",
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_moe",
        "lfm2",
        "lfm2_moe",
        "lfm3",
        "lfm3_vl",
        "lfm3_omni",
        "gemma4",
        "bailing_hybrid",
        "inkling2_loop",
        "minicpm5_moe",
        "unknown",
    ] {
        let mut cfg = original.clone();
        cfg["model_type"] = json!(family);
        write_json(&path, cfg);
        let result = checkpoint::inspect(root);
        if family == "unknown" {
            assert!(result.is_err());
        } else {
            let cp = result.unwrap();
            assert_eq!(cp.model_type, family);
            assert_eq!(cp.format_name(), expected);
        }
    }
    write_json(&path, original);
}
fn qtip() -> Value {
    json!({"model_type":"llama","quip_params":{"K":2,"L":16,"V":2,"tlut_bits":9,"td_x":16,"td_y":16,"codebook":"bitshift","codebook_version":0,"decode_mode":"quantlut_sym"}})
}
fn floats(n: usize) -> Vec<u8> {
    vec![0; 2 * n]
}

#[test]
fn qtip_metadata_rotation_and_format_conflicts() {
    let root = tempfile::tempdir().unwrap();
    let p = root.path();
    write_json(&p.join("config.json"), qtip());
    write_json(&p.join("tokenizer.json"), json!({}));
    let write = |rank: i64, words: usize| {
        shard(
            &p.join("model.safetensors"),
            json!({}),
            vec![
                ("a.trellis", "I16", vec![4, words], vec![0; 8 * words]),
                ("a.SU", "F16", vec![32], floats(32)),
                ("a.SV", "F16", vec![32], floats(32)),
                ("a.tlut", "F16", vec![512, 2], floats(1024)),
                ("a.rcp", "I64", vec![], 1i64.to_le_bytes().to_vec()),
                ("a.tp_rank", "I64", vec![], rank.to_le_bytes().to_vec()),
            ],
        );
    };
    write(2, 32);
    let cp = checkpoint::inspect(p).unwrap();
    assert_eq!(cp.format_name(), "QTIP");
    check_families(p, "QTIP");
    let spec = cp.packed("a").unwrap();
    assert_eq!(
        (spec.layout, spec.book, spec.size()),
        (Layout::Mma, Book::Sym, Some(256))
    );
    assert_eq!(
        super::rotation_widths(&cp.tensors, "a", 32, 32).unwrap(),
        (16, 32)
    );
    write(3, 32);
    assert!(checkpoint::inspect(p).is_err());
    write(2, 31);
    assert!(checkpoint::inspect(p).is_err());
    write(2, 32);
    write_json(
        &p.join("quantization_config.json"),
        json!({"quant_method":"exl3"}),
    );
    assert!(checkpoint::inspect(p).is_err());
}
#[test]
fn glq_residual_rate_and_shared_table() {
    let root = tempfile::tempdir().unwrap();
    let p = root.path();
    write_json(&p.join("tokenizer.json"), json!({}));
    let cfg = |bpw| json!({"model_type":"llama","quantization_config":{"quant_method":"glq","bpw":bpw,"codebook":"trellis","variant":"hyb","block_diagonal":true,"codesz":16}});
    write_json(&p.join("config.json"), cfg(5));
    shard(
        &p.join("model.safetensors"),
        json!({}),
        vec![
            ("a.trellis_packed", "I16", vec![4, 64], vec![0; 512]),
            ("a.trellis_packed2", "I16", vec![4, 16], vec![0; 128]),
            ("a.SU", "F16", vec![32], floats(32)),
            ("a.SV", "F16", vec![32], floats(32)),
            ("a.tlut", "F16", vec![512, 2], floats(1024)),
            ("a.Wscale", "F32", vec![], 1f32.to_le_bytes().to_vec()),
            (
                "a.inv_resid_scale2",
                "F32",
                vec![],
                0.25f32.to_le_bytes().to_vec(),
            ),
        ],
    );
    let cp = checkpoint::inspect(p).unwrap();
    assert_eq!(cp.format_name(), "GLQ");
    check_families(p, "GLQ");
    assert_eq!(cp.bits, Some(5.));
    assert_eq!(
        cp.tensors["a.trellis_packed2"].packed.unwrap().twice_rate,
        2
    );
    for wrong in [4, 6] {
        write_json(&p.join("config.json"), cfg(wrong));
        assert!(checkpoint::inspect(p).is_err());
    }
}
#[test]
fn exlr8_manifest_and_dense_unit_geometry() {
    let root = tempfile::tempdir().unwrap();
    let p = root.path();
    let d = p.join("dense");
    fs::create_dir(&d).unwrap();
    write_json(
        &p.join("config.json"),
        json!({"model_type":"llama","num_hidden_layers":1}),
    );
    write_json(&p.join("tokenizer.json"), json!({}));
    shard(
        &d.join("exlr8-vocab.safetensors"),
        json!({"format":"exlr8-v4"}),
        vec![],
    );
    let write = |width: i64, books: &str| {
        let record: [i64; 8] = [1, 128, 256, width, 2, 128, 0, 1];
        shard(
            &d.join("exlr8-dense-000.safetensors"),
            json!({"format":"exlr8-v4","codebooks":books,"layer":"0"}),
            vec![
                (
                    "q.k2p5.record",
                    "I64",
                    vec![8],
                    record.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
                ("q.k2p5.trellis.pmcgx", "U8", vec![2, 5120], vec![0; 10240]),
                ("q.k2p5.suh", "F16", vec![256], floats(256)),
                ("q.k2p5.svh", "F16", vec![128], floats(128)),
                ("q.k2p5.checksum", "U64", vec![2], vec![0; 16]),
            ],
        );
    };
    let desc = "pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding";
    write(-5, desc);
    let manifest = json!({"format":"exlr8-v4-manifest","dense":{"0":{"q":2.5}},"requires":{"trellis":["k2p5 pmcgx"],"mixing":"none","stores":[]}});
    let mf = p.join("exlr8-manifest-test.json");
    write_json(&mf, manifest.clone());
    let cp = checkpoint::inspect(p).unwrap();
    assert_eq!(cp.modules, ["model.layers.0.q"]);
    assert_eq!(cp.format_name(), "EXLR8");
    check_families(p, "EXLR8");
    let spec = cp.packed(&cp.modules[0]).unwrap();
    assert_eq!(
        (spec.family, spec.layout, spec.twice_rate),
        (Family::Exlr8, Layout::Exlr8In, 5)
    );
    let mut wrong = manifest.clone();
    wrong["dense"]["0"]["q"] = json!(3);
    write_json(&mf, wrong);
    assert!(checkpoint::inspect(p).is_err());
    write_json(&mf, manifest.clone());
    write(-5, "pmcgx unknown");
    assert!(checkpoint::inspect(p).is_err());
    write(2, desc);
    assert!(checkpoint::inspect(p).is_err());
    write(-5, desc);
    fs::remove_file(&mf).unwrap();
    assert_eq!(checkpoint::inspect(p).unwrap().format_name(), "EXLR8");
    fs::create_dir(p.join("experts")).unwrap();
    assert!(checkpoint::inspect(p).is_err());
}

#[test]
fn fitq_container_detects_corruption_and_ambiguity() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    write_json(&p.join("config.json"), json!({"model_type":"lfm3"}));
    let bytes = include_bytes!("../../tests/fixtures/fitq-ends.fitq");
    let path = p.join("model.fitq");
    fs::write(&path, bytes).unwrap();
    let cp = checkpoint::inspect(p).unwrap();
    assert_eq!(cp.format_name(), "FITQ");
    assert_eq!(cp.modules.len(), 5);
    let spec = cp.fitq("mtp.fc").unwrap();
    assert_eq!((spec.input, spec.output, spec.code), (256, 64, 1));
    let header_length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut corrupt = bytes.to_vec();
    corrupt[16 + header_length] ^= 1;
    fs::write(&path, &corrupt).unwrap();
    let failure = checkpoint::inspect(p).unwrap_err();
    assert!(failure.to_string().contains("tensor_sha256"), "{failure}");
    fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(checkpoint::inspect(p).is_err());
    let mut bad_header = bytes.to_vec();
    let sig = bad_header
        .windows(13)
        .position(|s| s == b"\"signature\":\"")
        .unwrap()
        + 13;
    bad_header[sig] = if bytes[sig] == b'0' { b'1' } else { b'0' };
    fs::write(&path, bad_header).unwrap();
    assert!(
        checkpoint::inspect(p)
            .unwrap_err()
            .to_string()
            .contains("signature")
    );
    fs::write(&path, bytes).unwrap();
    fs::write(p.join("other.fitq"), bytes).unwrap();
    assert!(
        checkpoint::inspect(p)
            .unwrap_err()
            .to_string()
            .contains("ambiguous")
    );
}

#[test]
fn fitq_safetensors_checks_rates_scales_and_descriptors() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let cfg = json!({"model_type":"llama","quantization_config":{"quant_method":"fitq"}});
    write_json(&p.join("config.json"), cfg);
    write_json(&p.join("tokenizer.json"), json!({}));
    let write = |code: u32, width: usize, scale: u16, rotation: u32| {
        let meta: Vec<_> = [code, rotation, 16u32, 1f32.to_bits()]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        shard(
            &p.join("model.safetensors"),
            json!({}),
            vec![
                (
                    "proj.fitq_streams",
                    "I32",
                    vec![2, width],
                    vec![0; 8 * width],
                ),
                ("proj.fitq_meta", "I32", vec![4], meta),
                (
                    "proj.fitq_s_row",
                    "I16",
                    vec![16],
                    scale.to_le_bytes().repeat(16),
                ),
                ("proj.fitq_sign_in", "I32", vec![1], vec![0; 4]),
                ("proj.fitq_sign_out", "I32", vec![1], vec![0; 4]),
            ],
        );
    };
    for code in 0..7 {
        write(code, 4 * super::fitq::RATES[code as usize], 0x3c00, 32);
        let cp = checkpoint::inspect(p).unwrap();
        let spec = cp.fitq("proj").unwrap();
        check_families(p, "FITQ");
        assert_eq!(cp.format_name(), "FITQ");
        assert_eq!(
            (spec.code, spec.input, spec.output),
            (code as usize, 32, 16)
        );
    }
    for (code, width, scale, rot) in [
        (7, 16, 0x3c00, 32),
        (1, 16, 0x3c00, 32),
        (0, 16, 0x7e00, 32),
        (0, 16, 0x3c00, 64),
    ] {
        write(code, width, scale, rot);
        assert!(checkpoint::inspect(p).is_err());
    }
    write(0, 16, 0x3c00, 32);
    write_json(
        &p.join("quantization_config.json"),
        json!({"quant_method":"exl3"}),
    );
    assert!(checkpoint::inspect(p).is_err());
    write_json(
        &p.join("quantization_config.json"),
        json!({"quant_method":"fitq"}),
    );
    write_json(&p.join("config.json"), json!({"model_type":"llama"}));
    assert_eq!(checkpoint::inspect(p).unwrap().format_name(), "FITQ");
}

#[test]
fn affine_metadata_is_per_matrix_and_rejects_bad_descriptors() {
    let root = tempfile::tempdir().unwrap();
    let p = root.path();
    write_json(&p.join("tokenizer.json"), json!({}));
    let cfg = json!({"model_type":"llama","quantization":{"bits":3,"group_size":32,"b":{"bits":6,"group_size":64}}});
    write_json(&p.join("config.json"), cfg.clone());
    shard(
        &p.join("model.safetensors"),
        json!({}),
        vec![
            ("a.weight", "U32", vec![2, 6], vec![0; 48]),
            ("a.scales", "F16", vec![2, 2], floats(4)),
            ("a.biases", "F16", vec![2, 2], floats(4)),
            ("b.weight", "U32", vec![2, 12], vec![0; 96]),
            ("b.scales", "F16", vec![2, 1], floats(2)),
            ("b.biases", "F16", vec![2, 1], floats(2)),
        ],
    );
    check_families(p, "MLX affine");
    write_json(
        &p.join("quantization_config.json"),
        json!({"bits":4,"group_size":64}),
    );
    assert!(checkpoint::inspect(p).is_err());
    fs::remove_file(p.join("quantization_config.json")).unwrap();
    for invalid in [
        json!({"bits":3,"group_size":32}),
        json!({"bits":7,"group_size":32}),
        json!({"bits":3,"group_size":32,"mode":"mxfp4"}),
        json!({"bits":3,"group_size":32,"b":{"bits":6,"group_size":32}}),
    ] {
        write_json(
            &p.join("config.json"),
            json!({"model_type":"llama","quantization":invalid}),
        );
        assert!(checkpoint::inspect(p).is_err());
    }
}

#[cfg(feature = "mlx")]
#[test]
#[ignore = "physical Apple GPU"]
fn general_affine_dense_and_gather() -> anyhow::Result<()> {
    use crate::array::{Array, Dtype};
    let data: Vec<_> = (0..128 * 128)
        .map(|i| ((i * 73 % 137) as f32 - 68.) / 128.)
        .collect();
    let w = Array::from_f32(&data, &[128, 128])?.astype(Dtype::Float16)?;
    let x = Array::from_f32(&data[..256], &[2, 128])?.astype(Dtype::Float16)?;
    let ids = Array::from_u32(&[1, 0, 0, 1], &[2, 2])?;
    for group in [32, 64, 128] {
        for bits in [2, 3, 4, 5, 6, 8] {
            let (q, s, b) = w.quantize_affine(group, bits)?;
            let deq = Array::dequantize_affine(&q, &s, &b, group, bits)?.astype(Dtype::Float32)?;
            let expected = x
                .astype(Dtype::Float32)?
                .matmul(&deq.transpose(&[1, 0])?)?
                .to_f32()?;
            let actual = x.affine(&q, &s, &b, None)?.to_f32()?;
            let stack = |v: &Array| v.reshape(&[2, 64, -1]);
            let gathered = x
                .reshape(&[2, 1, 1, 128])?
                .affine(&stack(&q)?, &stack(&s)?, &stack(&b)?, Some(&ids))?
                .to_f32()?;
            assert_eq!(expected.len(), 256);
            assert_eq!(actual.len(), 256);
            assert_eq!(gathered.len(), 256);
            for (i, &v) in expected.iter().enumerate() {
                for a in [actual[i], gathered[if i < 128 { i ^ 64 } else { i }]] {
                    assert!(
                        v.is_finite() && a.is_finite() && (a - v).abs() < 0.015 + 0.002 * v.abs(),
                        "group {group}, {bits} bits, {i}: {a} vs {v}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "mlx")]
#[test]
#[ignore = "physical Apple GPU"]
fn general_affine_model_and_routed_experts() -> anyhow::Result<()> {
    use crate::{
        array::{Array, Dtype},
        inkling2::write_safetensors,
        moe::{ExpertBank, GluActivation},
    };
    let dir = tempfile::tempdir()?;
    let p = dir.path();
    let mut cfg = json!({"model_type":"llama","hidden_size":128,"intermediate_size":128,"num_attention_heads":2,"num_hidden_layers":1,"max_position_embeddings":32,"vocab_size":128,"rms_norm_eps":1e-5,"hidden_act":"silu","quantization":{"bits":4,"group_size":64}});
    write_json(&p.join("tokenizer.json"), json!({}));
    let mut packed = Vec::new();
    let mut plain = Vec::new();
    for prefix in [
        "model.norm",
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
    ] {
        let norm = Array::from_f16_bits(&[0x3c00; 128], &[128])?;
        packed.push((format!("{prefix}.weight"), norm.try_clone()?));
        plain.push((format!("{prefix}.weight"), norm));
    }
    let mut names = vec!["model.embed_tokens".to_owned(), "lm_head".to_owned()];
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        names.push(format!("model.layers.0.{role}"));
    }
    for e in 0..3 {
        for role in ["gate_proj", "up_proj", "down_proj"] {
            names.push(format!("experts.{e}.{role}"));
        }
    }
    for (i, prefix) in names.iter().enumerate() {
        let group = [32, 64, 128][i % 3];
        let bits = [2, 3, 4, 5, 6, 8][i % 6];
        cfg["quantization"][prefix] = json!({"bits":bits,"group_size":group});
        let mut state = i as u32 + 1;
        let values: Vec<_> = (0..128 * 128)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) as f32 - 32768.) / 524288.
            })
            .collect();
        let w = Array::from_f32(&values, &[128, 128])?.astype(Dtype::Float16)?;
        let (q, s, b) = w.quantize_affine(group, bits)?;
        plain.push((
            format!("{prefix}.weight"),
            Array::dequantize_affine(&q, &s, &b, group, bits)?,
        ));
        for (role, t) in [("weight", q), ("scales", s), ("biases", b)] {
            packed.push((format!("{prefix}.{role}"), t));
        }
    }
    // Also store a stacked bank, all three entries equal to expert 0.
    for role in ["gate_proj", "up_proj", "down_proj"] {
        let prefix = format!("experts.0.{role}");
        cfg["quantization"][format!("stacked.{role}")] = cfg["quantization"][&prefix].clone();
        for suffix in ["weight", "scales", "biases"] {
            let t = &packed
                .iter()
                .find(|(name, _)| name == &format!("{prefix}.{suffix}"))
                .unwrap()
                .1;
            let stack = Array::concatenate(&[t, t, t], 0)?.reshape(&[3, 128, -1])?;
            packed.push((format!("stacked.{role}.{suffix}"), stack));
        }
    }
    let save = |name: &str, v: &[(String, Array)]| {
        write_safetensors(
            &p.join(name),
            &v.iter().map(|(n, a)| (n.clone(), a)).collect::<Vec<_>>(),
        )
    };
    save("model.safetensors", &packed)?;
    save("reference.safetensors", &plain)?;
    write_json(&p.join("config.json"), cfg);
    let cp = checkpoint::inspect(p)?;
    assert!(crate::affine::AffineLinear::load(&cp, "lm_head", 64, 128, None).is_err());
    let mut dense = checkpoint::inspect(p)?;
    dense.tensors = checkpoint::read_header(&p.join("reference.safetensors"))?;
    dense.modules.clear();
    let mut model = super::llama::Llama::from_checkpoint(&cp)?;
    let mut reference = super::llama::Llama::from_checkpoint(&dense)?;
    let compare = |a: Array, b: Array, n: usize| -> anyhow::Result<()> {
        let a = a.to_f32()?;
        let b = b.to_f32()?;
        assert_eq!((a.len(), b.len()), (n, n));
        assert!(a.iter().chain(&b).all(|x| x.is_finite()));
        let norm = b.iter().map(|x| x.abs()).fold(0., f32::max);
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        assert!(norm > 0. && err < 0.02 * norm, "error {err} vs peak {norm}");
        Ok(())
    };
    for tokens in [&[1, 2, 7][..], &[8], &[11]] {
        compare(
            model.forward_tokens(tokens)?,
            reference.forward_tokens(tokens)?,
            128,
        )?;
    }
    let x = Array::from_f32(
        &(0..384)
            .map(|i| (i % 31) as f32 / 32. - 0.5)
            .collect::<Vec<_>>(),
        &[3, 128],
    )?
    .astype(Dtype::Float16)?;
    let bundle = crate::qwen35::ProjectionBundle::load(
        &cp,
        128,
        vec![
            ("lm_head".to_owned(), 128),
            ("model.layers.0.mlp.up_proj".to_owned(), 128),
        ],
    )?;
    let outputs = bundle.forward(&x)?;
    assert_eq!(outputs.len(), 2);
    compare(
        outputs[0].try_clone()?,
        crate::lfm2::Projection::load(&dense, "lm_head", 128, 128, false)?.forward(&x)?,
        384,
    )?;
    let scores = Array::from_f32(&[0.2, 0.8, 0.7, 0.3, 0.5, 0.5], &[3, 2])?;
    let ids = Array::from_u32(&[2, 0, 1, 1, 0, 2], &[3, 2])?;
    for act in [
        GluActivation::Silu,
        GluActivation::Gelu,
        GluActivation::SoftcapSilu {
            gate_cap: 1.,
            up_cap: 2.,
        },
    ] {
        let load = |c| ExpertBank::load(c, "experts", [3, 2, 128, 128], act);
        let bank = load(&cp)?;
        let y = bank.forward(&x, &ids, &scores)?;
        let stacked = ExpertBank::load(&cp, "stacked", [3, 2, 128, 128], act)?;
        compare(
            stacked.forward(&x, &ids, &scores)?,
            bank.forward(&x, &Array::from_u32(&[0; 6], &[3, 2])?, &scores)?,
            384,
        )?;
        let mut pieces = Vec::new();
        for (row, [a, b]) in [[2, 0], [1, 1], [0, 2]].into_iter().enumerate() {
            let row = row as i32;
            let v = x.slice(0, row, row + 1)?;
            let project = |id, name, x: &Array| {
                crate::lfm2::Projection::load(
                    &dense,
                    &format!("experts.{id}.{name}_proj"),
                    128,
                    128,
                    false,
                )?
                .forward(x)
            };
            let one = |id| -> anyhow::Result<Array> {
                let g = project(id, "gate", &v)?.astype(Dtype::Float32)?;
                let u = project(id, "up", &v)?.astype(Dtype::Float32)?;
                let h = match act {
                    GluActivation::Silu => g.silu()?.mul(&u)?,
                    GluActivation::Gelu => g.geglu(&u)?,
                    GluActivation::SoftcapSilu { .. } => g
                        .tanh()?
                        .mul(&g.sigmoid()?)?
                        .mul(&u.scalar_mul(0.5)?.tanh()?.scalar_mul(2.)?)?,
                };
                project(id, "down", &h.astype(Dtype::Float16)?)?.astype(Dtype::Float32)
            };
            let w = scores.slice(0, row, row + 1)?;
            pieces.push(
                one(a)?
                    .mul(&w.slice(1, 0, 1)?)?
                    .add(&one(b)?.mul(&w.slice(1, 1, 2)?)?)?,
            );
        }
        compare(
            y,
            Array::concatenate(&pieces.iter().collect::<Vec<_>>(), 0)?,
            384,
        )?;
        assert!(
            bank.forward(&x, &Array::from_u32(&[0, 0, 0, 3, 0, 0], &[3, 2])?, &scores)
                .is_err()
        );
    }
    Ok(())
}

#[cfg(feature = "mlx")]
#[test]
#[ignore = "physical Apple GPU"]
fn general_packed_experts_restore_route_order() -> anyhow::Result<()> {
    use crate::{
        array::{Array, Dtype},
        lfm2::Projection,
        moe::{ExpertBank, GluActivation},
    };
    for format in ["FITQ", "GLQ", "QTIP"] {
        let root = tempfile::tempdir()?;
        let p = root.path();
        let mut cfg = match format {
            "QTIP" => qtip(),
            "GLQ" => {
                json!({"quantization_config":{"quant_method":"glq","bpw":4,"codebook":"trellis","variant":"3inst","block_diagonal":true,"codesz":16}})
            }
            _ => json!({"quantization_config":{"quant_method":"fitq"}}),
        };
        cfg["model_type"] = json!("qwen3_5_moe");
        let mut entries = Vec::new();
        let mut seed = 741u32;
        let mut noise = |n| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect::<Vec<_>>()
        };
        let mut put =
            |name: &str, dtype, shape, data| entries.push((name.to_owned(), dtype, shape, data));
        for e in 0..3 {
            for (j, role) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let id = e * 3 + j;
                let fused = format == "FITQ" && e == 0;
                let role = match (fused, j) {
                    (true, 0) => "gate_up",
                    (true, 1) => continue,
                    (true, 2) => "down",
                    _ => role,
                };
                let n = format!("experts.{e}.{role}");
                let mut add = |suffix: &str, dtype, shape, data| {
                    put(&format!("{n}.{suffix}"), dtype, shape, data)
                };
                if format == "FITQ" {
                    let code = id % 7;
                    let width = 4 * super::fitq::RATES[code];
                    let out = if role == "gate_up" { 64 } else { 32 };
                    let tiles = out / 8;
                    add(
                        "fitq_streams",
                        "I32",
                        vec![tiles, width],
                        noise(tiles * width * 4),
                    );
                    add(
                        "fitq_meta",
                        "I32",
                        vec![4],
                        [code as u32, 32, 32, 0.125f32.to_bits()]
                            .into_iter()
                            .flat_map(u32::to_le_bytes)
                            .collect(),
                    );
                    add(
                        "fitq_s_row",
                        "F16",
                        vec![out],
                        0x3800u16.to_le_bytes().repeat(out),
                    );
                    add("fitq_sign_in", "I32", vec![1], noise(4));
                    add("fitq_sign_out", "I32", vec![out / 32], noise(out / 8));
                } else {
                    for key in ["SU", "SV"] {
                        add(key, "F16", vec![32], 0x3800u16.to_le_bytes().repeat(32));
                    }
                    if format == "GLQ" {
                        let rate = 2 + id % 7;
                        cfg["quantization_config"]["layer_bpw"][&n] = json!(rate);
                        let width = 16 * rate.min(4);
                        add("trellis_packed", "I16", vec![4, width], noise(8 * width));
                        add("Wscale", "F32", vec![], 0.125f32.to_le_bytes().to_vec());
                        if rate > 4 {
                            let residual = 16 * (rate - 4);
                            add(
                                "trellis_packed2",
                                "I16",
                                vec![4, residual],
                                noise(8 * residual),
                            );
                            add(
                                "inv_resid_scale2",
                                "F32",
                                vec![],
                                0.25f32.to_le_bytes().to_vec(),
                            );
                        }
                    } else {
                        add("trellis", "I16", vec![4, 32], noise(256));
                        add(
                            "tlut",
                            "F16",
                            vec![512, 2],
                            (0..1024)
                                .flat_map(|i| {
                                    half::f16::from_f32(((i * 17 % 113) as f32 - 56.) / 128.)
                                        .to_le_bytes()
                                })
                                .collect(),
                        );
                    }
                }
            }
        }
        write_json(&p.join("config.json"), cfg);
        write_json(&p.join("tokenizer.json"), json!({}));
        shard(
            &p.join("model.safetensors"),
            json!({}),
            entries
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
                .collect(),
        );
        let cp = checkpoint::inspect(p)?;
        let bank = ExpertBank::load(&cp, "experts", [3, 1, 32, 32], GluActivation::Silu)?;
        let x = Array::from_f32(
            &(0..128)
                .map(|i| (i % 29) as f32 / 32. - 0.5)
                .collect::<Vec<_>>(),
            &[4, 32],
        )?
        .astype(Dtype::Float16)?;
        let ids = [2, 0, 1, 2];
        let y = bank
            .forward(
                &x,
                &Array::from_u32(&ids, &[4, 1])?,
                &Array::from_f32(&[1.; 4], &[4, 1])?,
            )?
            .to_f32()?;
        assert_eq!(y.len(), 128);
        for (r, id) in ids.into_iter().enumerate() {
            let v = x.slice(0, r as i32, r as i32 + 1)?;
            let project = |role, output, x: &Array| {
                Projection::load(&cp, &format!("experts.{id}.{role}"), 32, output, false)?
                    .forward(x)
            };
            let (g, u, d) = if format == "FITQ" && id == 0 {
                let both = project("gate_up", 64, &v)?;
                (both.slice(1, 0, 32)?, both.slice(1, 32, 64)?, "down")
            } else {
                (
                    project("gate_proj", 32, &v)?,
                    project("up_proj", 32, &v)?,
                    "down_proj",
                )
            };
            let h = g
                .astype(Dtype::Float32)?
                .silu()?
                .mul(&u.astype(Dtype::Float32)?)?
                .astype(Dtype::Float16)?;
            let expected = project(d, 32, &h)?.to_f32()?;
            assert_eq!(expected.len(), 32);
            assert!(
                expected.iter().any(|a| a.abs() > 0.),
                "{format} zero response"
            );
            for (a, b) in y[r * 32..][..32].iter().zip(expected) {
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 0.002 * b.abs() + 1e-6,
                    "{format} {a} vs {b}"
                );
            }
        }
    }
    Ok(())
}
