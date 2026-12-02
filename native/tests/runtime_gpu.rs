#![cfg(feature = "mlx")]
use anyhow::{Context, Result, ensure};
use half::f16;
use mlxl3_native::{
    array::Array,
    codec::Codebook,
    linear::{Exl3Group, Exl3Linear},
};

#[test]
#[ignore = "physical GPU and fixture from scripts/check-mtp-reference.py"]
fn native_mtp_head_matches_independent_mlx_reference() -> Result<()> {
    use mlxl3_native::{mtp::Head, qwen35::Qwen35Moe};
    let fixture = std::env::var("MLXL3_MTP_REFERENCE")?;
    let data: serde_json::Value = serde_json::from_slice(&std::fs::read(fixture)?)?;
    let target = std::env::var("MLXL3_MTP_TEST_MODEL")
        .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-EXL3-2.49bpw".into());
    let head_path = std::env::var("MLXL3_MTP_TEST_HEAD")
        .unwrap_or_else(|_| "models/Qwen3.6-35B-A3B-MTP-4bit".into());
    let model = Qwen35Moe::load(std::path::Path::new(&target))?;
    let mut head = Head::load(std::path::Path::new(&head_path), &model)?;
    let steps = data["steps"]
        .as_array()
        .context("missing MTP reference steps")?;
    ensure!(!steps.is_empty(), "empty MTP reference");
    for step in steps {
        let tokens: Vec<u32> = serde_json::from_value(step["tokens"].clone())?;
        let hidden: Vec<u16> = serde_json::from_value(step["hidden"].clone())?;
        let recursive = step.get("residual").is_some();
        let expected: Vec<u16> = serde_json::from_value(
            step[if recursive { "residual" } else { "normalized" }].clone(),
        )?;
        ensure!(
            !tokens.is_empty()
                && expected.len() == tokens.len() * model.mtp_layout().hidden_size as usize,
            "invalid MTP reference dimensions"
        );
        ensure!(
            expected
                .iter()
                .all(|&bits| f16::from_bits(bits).is_finite()),
            "nonfinite MTP reference"
        );
        let hidden = Array::from_f16_bits(
            &hidden,
            &[1, tokens.len() as i32, model.mtp_layout().hidden_size],
        )?;
        let actual = if recursive {
            head.draft_residual(&model, &hidden, &tokens)?
        } else {
            head.hidden(&model, &hidden, &tokens)?
        }
        .to_f16_bits()?;
        ensure!(
            actual.len() == expected.len()
                && actual.iter().all(|&bits| f16::from_bits(bits).is_finite()),
            "invalid native MTP output"
        );
        let mismatches = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
        let maximum_error = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (f16::from_bits(*a).to_f32() - f16::from_bits(*b).to_f32()).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "MTP reference time={} mismatches={} max_abs={}",
            tokens.len(),
            mismatches,
            maximum_error
        );
        assert_eq!(
            actual,
            expected,
            "MTP head differs from independent MLX at time={}",
            tokens.len()
        );
        let (keys, values) = head.cache_bytes()?;
        for (name, actual) in [("keys", keys), ("values", values)] {
            let expected: Vec<u16> = serde_json::from_value(step[name].clone())?;
            ensure!(
                !expected.is_empty() && expected.iter().all(|&b| f16::from_bits(b).is_finite()),
                "invalid independent MTP cache"
            );
            let expected: Vec<u8> = expected.into_iter().flat_map(u16::to_le_bytes).collect();
            assert_eq!(actual, expected, "independent MTP {name} differs");
        }
    }
    Ok(())
}

fn linear(k: usize, width: i32) -> Result<Exl3Linear> {
    let data = (0..8 * (width / 16) * 16 * k as i32)
        .map(|i| (i as u16).wrapping_mul(1777))
        .collect::<Vec<_>>();
    Exl3Linear::new(
        Array::from_u16(&data, &[8, width / 16, 16 * k as i32])?,
        Array::from_f16_bits(&vec![f16::ONE.to_bits(); 128], &[128])?,
        Array::from_f16_bits(&vec![f16::ONE.to_bits(); width as usize], &[width])?,
        None,
        k,
        Codebook::Default,
    )
}

#[test]
#[ignore = "physical Apple GPU; run with MLXL3_DISABLE_TENSOR_OPS=1"]
fn portable_exl3_prefill_matches_independent_single_rows() -> Result<()> {
    ensure!(
        std::env::var_os("MLXL3_DISABLE_TENSOR_OPS").is_some(),
        "this check must exercise the non-TensorOps path"
    );
    for k in 1..=8 {
        let layer = linear(k, 128)?;
        for rows in [1, 2, 3, 4, 5, 6, 7, 8, 23, 24, 25, 46, 47, 256, 513] {
            let input = (0..rows * 128)
                .map(|i| f16::from_f32(((i % 251) as f32 - 125.) / 128.).to_bits())
                .collect::<Vec<_>>();
            let x = Array::from_f16_bits(&input, &[1, rows, 128])?;
            let expected = (0..rows)
                .map(|row| layer.forward(&x.slice(1, row, row + 1)?))
                .collect::<Result<Vec<_>>>()?;
            let expected =
                Array::concatenate(&expected.iter().collect::<Vec<_>>(), 1)?.to_f16_bits()?;
            assert_eq!(
                layer.forward(&x)?.to_f16_bits()?,
                expected,
                "portable K={k}, rows={rows}"
            );
        }
        if k == 7 {
            continue;
        }
        let group = Exl3Group::new(vec![linear(k, 128)?, linear(k, 256)?])?;
        for rows in [2, 3, 4, 5, 6, 7, 8, 23, 24, 25, 46, 47, 256] {
            let x = Array::from_f16_bits(
                &vec![f16::from_f32(0.125).to_bits(); rows as usize * 128],
                &[rows, 128],
            )?;
            let actual = group.forward(&x)?;
            for (index, width) in [128, 256].into_iter().enumerate() {
                let separate = linear(k, width)?;
                assert_eq!(
                    actual[index].to_f16_bits()?,
                    separate.forward(&x)?.to_f16_bits()?,
                    "portable grouped K={k}, rows={rows}, width={width}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "direct-metal"))]
#[test]
#[ignore = "physical GPU; launched by tests/physical_flash_projection.py"]
fn flash_projection_stock_oracle() -> Result<()> {
    use mlxl3_native::{
        checkpoint,
        gpu::{FlashExpert, FlashProjection, Metal},
    };
    use serde::Deserialize;
    use std::{fs, path::PathBuf};
    #[derive(Deserialize)]
    struct Case {
        op: String,
        path: PathBuf,
        prefix: String,
        x: Vec<u16>,
    }
    let dir = PathBuf::from(
        std::env::var_os("MLXL3_PROJECTION_FIXTURES").context("fixture directory required")?,
    );
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(dir.join("cases.json"))?)?;
    ensure!(!cases.is_empty());
    let mut expected = Vec::new();
    let mut last = None;
    let mut expert_lifetime_checked = false;
    let mut generic_lifetime_checked = false;
    for case in cases {
        if last.as_ref().is_none_or(|(path, _)| path != &case.path) {
            last = Some((case.path.clone(), checkpoint::inspect(&case.path)?));
        }
        let checkpoint = &last.as_ref().unwrap().1;
        let expert = case.op == "metal-checkpoint-expert";
        let load = |name: &str| Exl3Linear::from_checkpoint(checkpoint, name);
        let (stock, tail) = if expert {
            (
                load(&format!("{}.gate_proj", case.prefix))?,
                Some((
                    load(&format!("{}.up_proj", case.prefix))?,
                    load(&format!("{}.down_proj", case.prefix))?,
                )),
            )
        } else {
            (load(&case.prefix)?, None)
        };
        let cols = tail
            .as_ref()
            .map_or(stock.output_dims(), |(_, down)| down.output_dims());
        let width = stock.input_dims() as usize;
        ensure!(!case.x.is_empty() && case.x.len().is_multiple_of(width));
        let mut bits = Vec::new();
        for row in case.x.chunks_exact(width) {
            let x = Array::from_f16_bits(row, &[1, width as i32])?;
            let mut output = stock.forward(&x)?;
            if let Some((up, down)) = &tail {
                output = down.forward(&output.swiglu(&up.forward(&x)?)?)?;
            }
            ensure!(output.shape() == [1, cols]);
            bits.extend(output.to_f16_bits()?);
        }
        ensure!(
            bits.len() == case.x.len() / width * cols as usize
                && bits.iter().all(|&v| f16::from_bits(v).is_finite())
        );
        if expert && !expert_lifetime_checked {
            let (first, second) = {
                let gpu = Metal::new()?;
                let layer = FlashExpert::load(&gpu, checkpoint, &case.prefix)?;
                let first = layer.submit(&case.x)?;
                ensure!(layer.submit(&[]).is_err());
                let second = layer.submit(&case.x)?;
                drop(layer.submit(&case.x)?);
                (first, second)
            };
            ensure!(
                second.read()? == bits && first.read()? == bits,
                "early expert drop or reverse read changed output"
            );
            expert_lifetime_checked = true;
        } else if (expected.is_empty()
            || case.op == "metal-exl3-linear" && !generic_lifetime_checked)
            && !expert
        {
            let (first, second) = {
                let device = Metal::new()?;
                let load = if case.op == "metal-exl3-linear" {
                    FlashProjection::load_exl3
                } else {
                    FlashProjection::load
                };
                let layer = load(&device, checkpoint, &case.prefix)?;
                let first = layer.submit(&case.x)?;
                ensure!(layer.submit(&[]).is_err() && layer.submit(&case.x[1..]).is_err());
                let second = layer.submit(&case.x)?;
                drop(layer.submit(&case.x)?);
                (first, second)
            };
            ensure!(
                second.read()? == bits && first.read()? == bits,
                "early drop or reverse read changed output"
            );
            generic_lifetime_checked |= case.op == "metal-exl3-linear";
        }
        expected.push(bits);
    }
    serde_json::to_writer(fs::File::create_new(dir.join("stock.json"))?, &expected)?;
    Ok(())
}

#[test]
#[cfg(feature = "mlx")]
#[ignore = "physical Apple GPU; LFM3 image primitives"]
fn lfm3_vision_primitives_match_scalar_oracles() -> Result<()> {
    let values = [-3., -1., 0., 1., 3.];
    let gelu = Array::from_f32(&values, &[5])?.gelu()?.to_f32()?;
    for (actual, expected) in gelu
        .iter()
        .zip([-0.004049694, -0.15865526, 0., 0.8413447, 2.9959502])
    {
        assert!((actual - expected).abs() < 2e-6);
    }
    let norm = Array::from_f32(&[1., 2., 3., 4., 4., 4.], &[2, 3])?
        .layer_norm_without_weight(1e-6)?
        .to_f32()?;
    let scale = (2f32 / 3. + 1e-6).sqrt();
    for (actual, expected) in norm.iter().zip([-1. / scale, 0., 1. / scale, 0., 0., 0.]) {
        assert!((actual - expected).abs() < 2e-6);
    }
    let pixels = (0..24).map(|i| i as f32 / 10.).collect::<Vec<_>>();
    let weights = (0..18).map(|i| (i as f32 - 8.) / 10.).collect::<Vec<_>>();
    let x = Array::from_f32(&pixels, &[1, 3, 4, 2])?;
    let w = Array::from_f32(&weights, &[2, 3, 3, 1])?;
    let actual = x.conv2d_depthwise(&w)?.to_f32()?;
    for row in 0..3i32 {
        for col in 0..4i32 {
            for ch in 0..2 {
                let mut expected = 0.;
                for dy in 0..3 {
                    for dx in 0..3 {
                        let (r, c) = (row + dy - 1, col + dx - 1);
                        if (0..3).contains(&r) && (0..4).contains(&c) {
                            expected += pixels[((r * 4 + c) * 2 + ch) as usize]
                                * weights[(ch * 9 + dy * 3 + dx) as usize];
                        }
                    }
                }
                assert!((actual[((row * 4 + col) * 2 + ch) as usize] - expected).abs() < 2e-5);
            }
        }
    }
    assert!(x.conv2d_depthwise(&Array::zeros(&[2, 2, 3, 1])?).is_err());
    Ok(())
}

#[cfg(feature = "chat")]
#[test]
#[cfg(feature = "mlx")]
#[ignore = "physical Apple GPU and MLXL3_LFM3_REFERENCE from independent ExLlamaV3 fixtures"]
fn lfm3_real_checkpoints_match_independent_reference() -> Result<()> {
    use anyhow::Context;
    use mlxl3_native::{checkpoint, lfm3::Lfm3, vision_input};
    let fixture = std::env::var("MLXL3_LFM3_REFERENCE")?;
    let data: serde_json::Value = serde_json::from_slice(&std::fs::read(fixture)?)?;
    let cases = data["cases"].as_array().context("missing LFM3 cases")?;
    ensure!(
        cases.len() >= 4,
        "fixture must exercise text/vision at 4/8 bpw"
    );
    for case in cases {
        let cp = checkpoint::inspect(std::path::Path::new(case["model"].as_str().unwrap()))?;
        let mut model = Lfm3::from_checkpoint(&cp)?;
        let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone())?;
        ensure!(!tokens.is_empty(), "empty oracle tokens");
        let images = if let Some(path) = case["image"].as_str() {
            vec![vision_input::decode_image(&vision_input::file_data_url(
                std::path::Path::new(path),
            )?)?]
        } else {
            Vec::new()
        };
        if !images.is_empty() {
            let expected: Vec<f32> = serde_json::from_value(case["features"].clone())?;
            let actual = model.image_features(&images[0])?.to_f32()?;
            ensure!(
                !actual.is_empty()
                    && actual.len() == expected.len()
                    && actual.iter().chain(&expected).all(|v| v.is_finite()),
                "invalid image feature oracle"
            );
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                .sqrt()
                / expected
                    .iter()
                    .map(|x| f64::from(*x).powi(2))
                    .sum::<f64>()
                    .sqrt();
            eprintln!("{} image feature relative L2={error}", cp.path.display());
            assert!(
                error < 0.01,
                "native image features differ from independent runtime: {error}"
            );
        }
        let expected: Vec<f32> = serde_json::from_value(case["logits"].clone())?;
        let mut reference_bits = None;
        for replay in 0..2 {
            model.reset();
            assert!(model.state_arrays().is_empty());
            if !images.is_empty() {
                model.prepare_images(&tokens, &images)?;
            }
            let mut logits = None;
            for chunk in tokens.chunks(256) {
                if chunk.len() == 1 || chunk.len() >= 24 {
                    logits = Some(model.forward(chunk)?);
                } else {
                    for token in chunk {
                        logits = Some(model.forward(&[*token])?);
                    }
                }
                for (_, state) in model.state_arrays() {
                    state.eval()?;
                }
            }
            let logits = logits.context("missing native logits")?;
            ensure!(logits.shape() == [1, 1, 128000], "wrong native logit shape");
            let actual = logits.to_f32()?;
            ensure!(
                actual.len() == expected.len()
                    && actual.iter().chain(&expected).all(|v| v.is_finite()),
                "invalid logit oracle"
            );
            let log_z = |v: &[f32]| {
                let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                max + v
                    .iter()
                    .map(|x| (f64::from(*x) - max).exp())
                    .sum::<f64>()
                    .ln()
            };
            let (za, ze) = (log_z(&actual), log_z(&expected));
            let kl = expected
                .iter()
                .zip(&actual)
                .map(|(e, a)| {
                    (f64::from(*e) - ze).exp() * (f64::from(*e) - ze - f64::from(*a) + za)
                })
                .sum::<f64>();
            let max = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            eprintln!(
                "{} replay={replay} native/exl KL={kl}, max_abs={max}",
                cp.path.display()
            );
            assert!(
                kl < 0.002 && max < 0.5,
                "native LFM3 logit divergence: KL={kl}, max_abs={max}"
            );
            if let Some(previous) = &reference_bits {
                assert_eq!(&logits.to_f16_bits()?, previous, "reset/replay differs");
            } else {
                reference_bits = Some(logits.to_f16_bits()?);
            }
        }
        assert!(model.forward(&[]).is_err());
        assert!(model.forward(&[128000]).is_err());
    }
    Ok(())
}

/// name -> (dtype, shape, little-endian bytes).
type FixtureTensors = std::collections::BTreeMap<String, (String, Vec<i32>, Vec<u8>)>;

/// Minimal safetensors reader for test fixtures: name -> (dtype, shape, bytes).
fn read_fixture_tensors(path: &std::path::Path) -> Result<FixtureTensors> {
    let data = std::fs::read(path)?;
    ensure!(data.len() >= 8, "fixture too short");
    let header_len = u64::from_le_bytes(data[..8].try_into()?) as usize;
    ensure!(8 + header_len <= data.len(), "invalid fixture header");
    let header: serde_json::Value = serde_json::from_slice(&data[8..8 + header_len])?;
    let body = &data[8 + header_len..];
    let mut out = std::collections::BTreeMap::new();
    for (name, spec) in header.as_object().context("invalid fixture header")? {
        if name == "__metadata__" {
            continue;
        }
        let dtype = spec["dtype"].as_str().context("dtype")?.to_owned();
        let shape: Vec<i32> = serde_json::from_value(spec["shape"].clone())?;
        let offsets: [usize; 2] = serde_json::from_value(spec["data_offsets"].clone())?;
        ensure!(
            offsets[0] <= offsets[1] && offsets[1] <= body.len(),
            "invalid offsets for {name}"
        );
        out.insert(
            name.clone(),
            (dtype, shape, body[offsets[0]..offsets[1]].to_vec()),
        );
    }
    Ok(out)
}

/// KL(reference || test) in nats per row of f32 logits, and whether the argmaxes agree.
fn kl_rows(reference: &[f32], test: &[f32], vocab: usize) -> Vec<(f64, bool)> {
    reference
        .chunks_exact(vocab)
        .zip(test.chunks_exact(vocab))
        .map(|(r, t)| {
            let log_softmax = |x: &[f32]| {
                let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum = x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln() + max;
                x.iter().map(|&v| v as f64 - sum).collect::<Vec<_>>()
            };
            let (lr, lt) = (log_softmax(r), log_softmax(t));
            let kl = lr
                .iter()
                .zip(&lt)
                .map(|(&a, &b)| a.exp() * (a - b))
                .sum::<f64>();
            let argmax = |x: &[f64]| {
                x.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(usize::MAX)
            };
            (kl, argmax(&lr) == argmax(&lt))
        })
        .collect()
}

#[test]
#[ignore = "physical GPU, MLXL3_USVG_MODEL (EXL3 checkpoint) and MLXL3_USVG_REFDUMP (refdump.safetensors)"]
fn unlimited_svg_language_model_matches_exllamav3_and_official() -> Result<()> {
    use mlxl3_native::{array::Dtype, unlimited_svg::UnlimitedSvg};
    let model_dir = std::env::var("MLXL3_USVG_MODEL")?;
    let fixture =
        read_fixture_tensors(std::path::Path::new(&std::env::var("MLXL3_USVG_REFDUMP")?))?;
    let mut model = UnlimitedSvg::load(std::path::Path::new(&model_dir))?;
    let vocab = model.vocab_size() as usize;
    let prefix = 1060usize;
    let mut summary = Vec::new();
    for image in ["svgstack-eval-000", "chart-eval-000"] {
        let get = |suffix: &str| {
            fixture
                .get(&format!("{image}.{suffix}"))
                .context(format!("{image}.{suffix}"))
        };
        let (dtype, shape, bytes) = get("ids")?;
        ensure!(dtype == "I32" && shape.len() == 1, "ids must be int32");
        let ids = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as u32)
            .collect::<Vec<_>>();
        let (dtype, shape, bytes) = get("features_bf16_autocast")?;
        ensure!(
            dtype == "BF16" && shape == &[1057, model.hidden_size()],
            "features shape"
        );
        let features = Array::from_bytes(bytes, shape, Dtype::BFloat16)?;
        let decode = |suffix: &str| -> Result<(Vec<f32>, usize)> {
            let (dtype, shape, bytes) = get(suffix)?;
            ensure!(
                dtype == "F16" && shape.len() == 2 && shape[1] as usize == vocab,
                "{suffix} shape"
            );
            let values = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f32())
                .collect::<Vec<_>>();
            Ok((values, shape[0] as usize))
        };
        let (official, rows) = decode("official_fp32_logits")?;
        let (exl3, rows_exl3) = decode("exl3_v1_logits")?;
        ensure!(
            rows == rows_exl3 && rows > 0 && ids.len() == prefix + rows,
            "fixture row counts"
        );
        model.reset();
        let hidden = model.embed_with_image(&ids, &features)?;
        let logits = model.forward_embeddings(&hidden, true)?;
        ensure!(
            logits.shape() == [1, ids.len() as i32, vocab as i32],
            "logits shape"
        );
        let test = logits
            .slice(1, prefix as i32 - 1, (prefix + rows) as i32 - 1)?
            .astype(Dtype::Float32)?
            .to_f32()?;
        ensure!(
            test.len() == rows * vocab && test.iter().all(|v| v.is_finite()),
            "non-finite logits"
        );
        for (name, reference) in [("exllamav3_v1", &exl3), ("official_fp32", &official)] {
            let rows_kl = kl_rows(reference, &test, vocab);
            let mean = rows_kl.iter().map(|r| r.0).sum::<f64>() / rows_kl.len() as f64;
            let max = rows_kl.iter().map(|r| r.0).fold(0.0, f64::max);
            let top1 = rows_kl.iter().filter(|r| r.1).count() as f64 / rows_kl.len() as f64;
            println!(
                "USVG_PARITY {image} vs {name}: positions {} kl_mean {mean:.3e} kl_max {max:.3e} top1 {top1:.4}",
                rows_kl.len()
            );
            summary.push((name, mean, top1));
        }
        // Reference: ExLlamaV3 itself against the official FP32 model on the same positions
        let ref_kl = kl_rows(&official, &exl3, vocab);
        println!(
            "USVG_PARITY {image} exllamav3_v1 vs official_fp32: kl_mean {:.3e} top1 {:.4}",
            ref_kl.iter().map(|r| r.0).sum::<f64>() / ref_kl.len() as f64,
            ref_kl.iter().filter(|r| r.1).count() as f64 / ref_kl.len() as f64
        );
    }
    // Same quantized weights: the native path must reproduce ExLlamaV3 (gate preregistered in opti.md)
    for (name, mean, top1) in summary {
        if name == "exllamav3_v1" {
            ensure!(
                mean <= 2e-3 && top1 >= 0.99,
                "native vs ExLlamaV3: kl_mean {mean:.3e}, top1 {top1:.4}"
            );
        }
    }
    Ok(())
}

fn fixture_f32(entry: &(String, Vec<i32>, Vec<u8>)) -> Result<Vec<f32>> {
    let (dtype, _, bytes) = entry;
    Ok(match dtype.as_str() {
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
            .map(|b| f16::from_le_bytes(*b).to_f32())
            .collect(),
        "BF16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect(),
        other => anyhow::bail!("unsupported fixture dtype {other}"),
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32> {
    ensure!(
        a.len() == b.len() && !a.is_empty(),
        "length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    ensure!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "non-finite values"
    );
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max))
}

#[test]
#[ignore = "MLXL3_USVG_MODEL and MLXL3_USVG_INTERP (torch CPU oracle, make_interp_fixture.py); CPU only"]
fn unlimited_svg_position_tables_match_torch_interpolation() -> Result<()> {
    use mlxl3_native::unlimited_svg_vision::{resize_grid_bicubic_aa, resize_rows_linear};
    let model = std::path::PathBuf::from(std::env::var("MLXL3_USVG_MODEL")?);
    let weights = read_fixture_tensors(&model.join("model-vision.safetensors"))?;
    let oracle = read_fixture_tensors(std::path::Path::new(&std::env::var("MLXL3_USVG_INTERP")?))?;
    let get = |map: &std::collections::BTreeMap<String, (String, Vec<i32>, Vec<u8>)>,
               name: &str| {
        map.get(name).context(name.to_owned()).and_then(fixture_f32)
    };
    let sam = get(&weights, "model.sam_model.pos_embed")?;
    let ours = resize_grid_bicubic_aa(&sam, 64, 768, 128);
    let diff = max_abs_diff(&ours, &get(&oracle, "sam_pos_128")?)?;
    println!("USVG_INTERP sam_pos 64->128 max_abs {diff:.3e}");
    ensure!(
        diff <= 1e-5,
        "SAM position table differs from torch: {diff}"
    );
    let clip = get(
        &weights,
        "model.vision_model.embeddings.position_embedding.weight",
    )?;
    let ours = resize_grid_bicubic_aa(&clip[1024..], 16, 1024, 32);
    let diff = max_abs_diff(&ours, &get(&oracle, "clip_pos_32")?)?;
    println!("USVG_INTERP clip_pos 16->32 max_abs {diff:.3e}");
    ensure!(
        diff <= 1e-5,
        "CLIP position table differs from torch: {diff}"
    );
    let rel = get(&weights, "model.sam_model.blocks.2.attn.rel_pos_h")?;
    let ours = resize_rows_linear(&rel, 127, 64, 255);
    let diff = max_abs_diff(&ours, &get(&oracle, "rel_pos_h_2_255")?)?;
    println!("USVG_INTERP rel_pos 127->255 max_abs {diff:.3e}");
    ensure!(
        diff <= 1e-6,
        "relative position table differs from torch: {diff}"
    );
    Ok(())
}

#[test]
#[ignore = "MLXL3_USVG_REF directory with pad-src*.png / pad-official*.png (PIL oracle, make_pad_fixture.py); CPU only"]
fn unlimited_svg_preprocessing_matches_pil_pad() -> Result<()> {
    use mlxl3_native::unlimited_svg_vision::padded_rgb;
    let dir = std::path::PathBuf::from(std::env::var("MLXL3_USVG_REF")?);
    for (source, official) in [
        ("pad-src.png", "pad-official.png"),
        ("pad-src-tall.png", "pad-official-tall.png"),
    ] {
        let ours = padded_rgb(&dir.join(source))?;
        let expected = image::open(dir.join(official))?.to_rgb8().into_raw();
        ensure!(ours.len() == expected.len(), "{source}: size");
        let differing = ours.iter().zip(&expected).filter(|(a, b)| a != b).count();
        let max = ours
            .iter()
            .zip(&expected)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        println!(
            "USVG_PAD {source}: differing bytes {differing} / {} max_abs {max}",
            ours.len()
        );
        ensure!(
            differing == 0,
            "{source}: {differing} bytes differ from PIL (max {max})"
        );
    }
    Ok(())
}

#[test]
#[ignore = "physical GPU, MLXL3_USVG_MODEL and MLXL3_USVG_REFDUMP"]
fn unlimited_svg_vision_matches_reference_pipeline() -> Result<()> {
    use mlxl3_native::{array::Dtype, checkpoint, unlimited_svg_vision::VisionEncoder};
    let model = std::env::var("MLXL3_USVG_MODEL")?;
    let fixture =
        read_fixture_tensors(std::path::Path::new(&std::env::var("MLXL3_USVG_REFDUMP")?))?;
    let checkpoint = checkpoint::inspect(std::path::Path::new(&model))?;
    let encoder = VisionEncoder::from_checkpoint(&checkpoint, 1280)?;
    for image in ["svgstack-eval-000", "chart-eval-000"] {
        let get = |suffix: &str| {
            fixture
                .get(&format!("{image}.{suffix}"))
                .context(format!("{image}.{suffix}"))
        };
        let pixel = fixture_f32(get("pixel")?)?;
        ensure!(get("pixel")?.1 == [1, 3, 2048, 2048], "pixel shape");
        let pixel = Array::from_f32(&pixel, &[1, 3, 2048, 2048])?.transpose(&[0, 2, 3, 1])?;
        let start = std::time::Instant::now();
        let trace = encoder.trace(&pixel)?;
        let seconds = start.elapsed().as_secs_f64();
        let compare = |name: &str, ours: &Array, reference: &[f32]| -> Result<(f32, f32)> {
            let ours = ours.astype(Dtype::Float32)?.to_f32()?;
            let diff = max_abs_diff(&ours, reference)?;
            let scale = reference.iter().map(|v| v.abs()).fold(0.0, f32::max);
            let num = ours
                .iter()
                .zip(reference)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>();
            let den = reference.iter().map(|b| (*b as f64).powi(2)).sum::<f64>();
            let rel = (num / den).sqrt() as f32;
            println!(
                "USVG_VISION {image} {name}: max_abs {diff:.3e} (ref max {scale:.3e}) rel_l2 {rel:.3e}"
            );
            Ok((diff, rel))
        };
        // SAM reference is NCHW (1, 1024, 32, 32); ours is NHWC
        let sam = trace.sam.transpose(&[0, 3, 1, 2])?;
        let (_, sam_rel) = compare("sam_fp32", &sam, &fixture_f32(get("sam_fp32")?)?)?;
        let (_, clip_rel) = compare("clip_fp32", &trace.clip, &fixture_f32(get("clip_fp32")?)?)?;
        // CLIP alone on the reference SAM output separates CLIP errors from SAM differences
        let reference_sam = Array::from_f32(&fixture_f32(get("sam_fp32")?)?, &[1, 1024, 32, 32])?
            .transpose(&[0, 2, 3, 1])?;
        let (_, clip_only_rel) = compare(
            "clip_on_reference_sam",
            &encoder.clip_from_sam(&reference_sam)?,
            &fixture_f32(get("clip_fp32")?)?,
        )?;
        let (_, proj_rel) = compare(
            "projector_fp32",
            &trace.projected,
            &fixture_f32(get("projector_fp32")?)?,
        )?;
        let (_, feat_rel) = compare(
            "features_vs_bf16_autocast",
            &trace.features,
            &fixture_f32(get("features_bf16_autocast")?)?,
        )?;
        println!("USVG_VISION {image} encode seconds {seconds:.2}");
        // MLX FP32 GEMM on M5 GPUs runs at reduced (TF32-like) precision: the bar is the official BF16 pipeline's own
        // distance to its FP32 reference on the same image (see opti.md FEAT-2026-12-02-USVG-NATIVE)
        let official = fixture_f32(get("features_bf16_autocast")?)?;
        let projector = fixture_f32(get("projector_fp32")?)?;
        let rows = (0..32usize)
            .flat_map(|r| {
                (0..32usize).flat_map(move |c| (0..1280usize).map(move |d| (r * 33 + c) * 1280 + d))
            })
            .map(|i| official[i])
            .collect::<Vec<_>>();
        let bf16_rel = {
            let num = rows
                .iter()
                .zip(&projector)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>();
            let den = projector.iter().map(|b| (*b as f64).powi(2)).sum::<f64>();
            (num / den).sqrt() as f32
        };
        println!(
            "USVG_VISION {image} official_bf16_vs_fp32 projector rel_l2 {bf16_rel:.3e} (native {proj_rel:.3e}, features {feat_rel:.3e})"
        );
        ensure!(
            sam_rel <= 1e-2
                && clip_only_rel <= 2e-2
                && proj_rel <= 0.5 * bf16_rel
                && clip_rel.is_finite(),
            "{image}: vision differs from the reference pipeline"
        );
    }
    Ok(())
}

#[test]
#[ignore = "physical GPU, MLXL3_USVG_MODEL and MLXL3_USVG_REFDUMP"]
fn unlimited_svg_end_to_end_matches_official() -> Result<()> {
    use mlxl3_native::{
        array::Dtype, checkpoint, unlimited_svg::UnlimitedSvg, unlimited_svg_vision::VisionEncoder,
    };
    let model_dir = std::env::var("MLXL3_USVG_MODEL")?;
    let fixture =
        read_fixture_tensors(std::path::Path::new(&std::env::var("MLXL3_USVG_REFDUMP")?))?;
    let checkpoint = checkpoint::inspect(std::path::Path::new(&model_dir))?;
    let mut model = UnlimitedSvg::from_checkpoint(&checkpoint)?;
    let encoder = VisionEncoder::from_checkpoint(&checkpoint, model.hidden_size())?;
    let vocab = model.vocab_size() as usize;
    let prefix = 1060usize;
    for image in ["svgstack-eval-000", "chart-eval-000"] {
        let get = |suffix: &str| {
            fixture
                .get(&format!("{image}.{suffix}"))
                .context(format!("{image}.{suffix}"))
        };
        let (_, _, bytes) = get("ids")?;
        let ids = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as u32)
            .collect::<Vec<_>>();
        let official = fixture_f32(get("official_fp32_logits")?)?;
        let rows = official.len() / vocab;
        ensure!(ids.len() == prefix + rows, "fixture rows");
        let pixel = Array::from_f32(&fixture_f32(get("pixel")?)?, &[1, 3, 2048, 2048])?
            .transpose(&[0, 2, 3, 1])?;
        let native_features = encoder.encode(&pixel)?;
        let official_features =
            Array::from_f32(&fixture_f32(get("features_bf16_autocast")?)?, &[1057, 1280])?;
        let mut results = Vec::new();
        for (name, features) in [
            ("native_vision", &native_features),
            ("official_bf16_features", &official_features),
        ] {
            model.reset();
            let logits =
                model.forward_embeddings(&model.embed_with_image(&ids, features)?, true)?;
            let test = logits
                .slice(1, prefix as i32 - 1, (prefix + rows) as i32 - 1)?
                .astype(Dtype::Float32)?
                .to_f32()?;
            ensure!(test.iter().all(|v| v.is_finite()), "non-finite logits");
            let kl = kl_rows(&official, &test, vocab);
            let mean = kl.iter().map(|r| r.0).sum::<f64>() / kl.len() as f64;
            let top1 = kl.iter().filter(|r| r.1).count() as f64 / kl.len() as f64;
            println!("USVG_E2E {image} {name} vs official_fp32: kl_mean {mean:.3e} top1 {top1:.4}");
            results.push((name, mean, top1));
        }
        let (_, mean, top1) = results[0];
        ensure!(
            mean <= 0.01 && top1 >= 0.98,
            "{image}: end to end kl_mean {mean:.3e} top1 {top1:.4}"
        );
    }
    Ok(())
}
