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
