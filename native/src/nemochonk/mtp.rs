//! One-step Mistral 5 draft layer. The Shelf codebook, tile permutation and
//! packing are distinct from the MCG projections in the target checkpoint.
use super::*;

type Tensors = BTreeMap<String, TensorInfo>;

fn tensor(t: &Tensors, key: &str, shape: &[i32], dtype: Dtype) -> Result<Array> {
    let info = t
        .get(key)
        .with_context(|| format!("missing MTP tensor {key}"))?;
    ensure!(
        checkpoint_dtype(&info.dtype, key)? == dtype
            && info
                .shape
                .iter()
                .copied()
                .eq(shape.iter().map(|&v| v as usize)),
        "invalid MTP tensor {key}"
    );
    let (file, offset) = info.source()?;
    Array::from_file(file, offset, shape, dtype)
}

struct Linear {
    packed: Array,
    su: Array,
    sv: Array,
    rate: i32,
}

impl Linear {
    fn load(t: &Tensors, name: &str, rows: i32, cols: i32, rate: i32) -> Result<Self> {
        let marker = t
            .get(&format!("{name}.mul1"))
            .context("missing Shelf multiplier")?;
        ensure!(
            marker.dtype == "I32"
                && marker.shape.is_empty()
                && marker.read_bytes()? == 0xdcd12du32.to_le_bytes(),
            "invalid Shelf multiplier: {name}"
        );
        let packed = tensor(
            t,
            &format!("{name}.trellis"),
            &[rows / 16, cols / 16, 8 * rate],
            Dtype::Int16,
        )?
        .view(Dtype::UInt32)?;
        packed.eval()?;
        Ok(Self {
            packed,
            su: tensor(t, &format!("{name}.suh"), &[rows], Dtype::Float16)?.astype(Float32)?,
            sv: tensor(t, &format!("{name}.svh"), &[cols], Dtype::Float16)?.astype(Float32)?,
            rate,
        })
    }

    fn inner(&self, x: &Array) -> Result<Array> {
        let rows = self.su.shape()[0];
        let cols = self.sv.shape()[0];
        let rate = self.rate;
        ensure!(
            x.shape() == [1, rows]
                && x.dtype() == Float32
                && self.packed.shape() == [rows / 16, cols / 16, 4 * rate]
                && self.packed.dtype() == Dtype::UInt32
                && matches!(rate, 6 | 7 | 12)
                && rows % 128 == 0
                && cols % 128 == 0,
            "invalid Shelf matrix"
        );
        let mut key = [0; 16];
        key[..3].copy_from_slice(&[rows.into(), cols.into(), rate.into()]);
        let kernel = array::prepared_kernel("nemo_shelf", key, || {
            array::PreparedKernel::new(
                &format!("nemo_shelf_{rows}_{cols}_{rate}"),
                &["x", "packed"],
                &["y"],
                &format!("#define ROWS {rows}u\n#define COLS {cols}u\n#define RATE {rate}u\n"),
                include_str!("../../shaders/nemo_shelf.metal"),
            )
        })?;
        kernel
            .run(
                &[x, &self.packed],
                &[&[1, cols]],
                &[Float32],
                [cols * 32, 1, 1],
                [128, 1, 1],
            )?
            .pop()
            .context("missing Shelf output")
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let rotate = |a: Array| {
            a.reshape(&[-1, 128])?
                .hadamard_transform(Some(1. / 128f32.sqrt()))?
                .reshape(&[1, -1])
        };
        let h = rotate(x.mul(&self.su)?)?;
        rotate(self.inner(&h)?)?.mul(&self.sv)
    }
}

struct Ffn(Linear, Linear);

impl Ffn {
    fn load(t: &Tensors, key: &str, routed: bool) -> Result<Self> {
        let (width, a, b) = if routed { (768, 6, 7) } else { (3072, 12, 12) };
        Ok(Self(
            Linear::load(t, &format!("{key}.w1"), width, 4096, a)?,
            Linear::load(t, &format!("{key}.w2"), 4096, width, b)?,
        ))
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        self.1.forward(&relu2(&self.0.forward(x)?, false)?)
    }
}

pub(super) struct Head {
    ne: Array,
    nh: Array,
    norm: Array,
    join: Linear,
    na: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    nf: Array,
    shared: Ffn,
    shortcut: Array,
    gate: Array,
    bias: Vec<f32>,
    down: Array,
    latent: Array,
    up: Array,
    experts: Vec<Ffn>,
}

impl Head {
    pub(super) fn load(path: &Path, params: &Value) -> Result<Self> {
        let p = &params["mtp"];
        ensure!(
            p["n_layers"] == 1
                && p["norm_strategy"] == "megatron"
                && p["target_activation_layers"] == "-1"
                && p["shortcut_moe"] == true
                && p["is_moe"] == true
                && p["nope"] == "nope"
                && p["dsa"]["topk"] == 2048,
            "incompatible NemoChonk MTP configuration"
        );
        let t = read_header(path).context("opening Shelf MTP head")?;
        ensure!(t.len() == 4142, "expected the 4142-tensor Shelf MTP head");
        let bf = |k: &str, shape: &[i32]| tensor(&t, k, shape, Dtype::BFloat16)?.astype(Float32);
        let layer = |k: &str, shape: &[i32]| bf(&format!("mtp_layers.0.{k}.weight"), shape);
        let att = |k: &str, rows, cols| {
            Linear::load(&t, &format!("mtp_layers.0.attention.{k}"), rows, cols, 12)
        };
        Ok(Self {
            ne: bf("mtp_norm_e.weight", &[3072])?,
            nh: bf("mtp_norm_h.weight", &[3072])?,
            norm: bf("mtp_norm.weight", &[3072])?,
            join: Linear::load(&t, "mtp_linear", 6144, 3072, 12)?,
            na: layer("attention_norm", &[3072])?,
            q: att("wq", 3072, 4096)?,
            k: att("wk", 3072, 256)?,
            v: att("wv", 3072, 256)?,
            o: att("wo", 4096, 3072)?,
            nf: layer("ffn_norm", &[3072])?,
            shared: Ffn::load(&t, "mtp_layers.0.shared_experts", false)?,
            shortcut: layer("shortcut_moe_pre_norm", &[3072])?,
            gate: layer("gate", &[512, 3072])?.transpose(&[1, 0])?,
            bias: tensor(&t, "mtp_layers.0.router_biases", &[512], Float32)?.to_f32()?,
            down: layer("routed_expert_down_proj", &[768, 3072])?.transpose(&[1, 0])?,
            latent: layer("routed_expert_norm", &[768])?,
            up: layer("routed_expert_up_proj", &[3072, 768])?.transpose(&[1, 0])?,
            experts: (0..EXPERTS)
                .map(|i| Ffn::load(&t, &format!("mtp_layers.0.experts.{i}"), true))
                .collect::<Result<_>>()?,
        })
    }
}

// Only committed pairs (target hidden at t, embedding at t+1) enter this KV.
// The verifier keeps any unconfirmed target state separate.
#[derive(Default)]
pub(super) struct State {
    kv: Option<(Array, Array)>,
    blocks: DraftBlocks,
}

impl State {
    pub(super) fn advance(
        &mut self,
        h: &Head,
        w: &Weights,
        hidden: &Array,
        next: usize,
    ) -> Result<()> {
        self.append(h, w, hidden, next)?;
        Ok(())
    }
    fn append(
        &mut self,
        h: &Head,
        w: &Weights,
        hidden: &Array,
        next: usize,
    ) -> Result<(Array, Array)> {
        let embedding = w.embedding(next)?;
        if w.draft_plan.is_some() {
            self.blocks.observe(next);
        }
        let e = embedding.rms_norm(&h.ne, 1e-5)?;
        let x = hidden.rms_norm(&h.nh, 1e-5)?;
        let input = h.join.forward(&Array::concatenate(&[&e, &x], 1)?)?;
        let a = input.rms_norm(&h.na, 1e-5)?;
        let mut k = h.k.forward(&a)?;
        let mut v = h.v.forward(&a)?;
        if let Some((pk, pv)) = &self.kv {
            ensure!(pk.shape()[0] < 2048, "MTP context exhausted");
            k = Array::concatenate(&[pk, &k], 0)?;
            v = Array::concatenate(&[pv, &v], 0)?;
        }
        self.kv = Some((k, v));
        Ok((input, a))
    }

    pub(super) fn prime(
        &mut self,
        h: &Head,
        w: &Weights,
        streams: &Array,
        next: usize,
    ) -> Result<()> {
        // Prefill needs the last dense block for the shifted hidden state, but
        // no vocabulary projection and no MTP FFN for historical positions.
        let mut hidden = readout(w, streams, false)?;
        if !hidden.to_f32()?.iter().all(|v| v.is_finite()) {
            hidden = readout(w, streams, true)?;
            ensure!(
                hidden.to_f32()?.iter().all(|v| v.is_finite()),
                "invalid MTP prefill state"
            );
        }
        self.append(h, w, &hidden, next)?;
        let (k, v) = self.kv.as_ref().context("missing MTP KV")?;
        Array::eval_many(&[k, v])
    }

    pub(super) fn draft(
        &mut self,
        h: &Head,
        w: &Weights,
        hidden: &Array,
        next: usize,
    ) -> Result<usize> {
        let (input, a) = self.append(h, w, hidden, next)?;
        let (k, v) = self.kv.as_ref().context("missing MTP KV")?;
        let shortcut = input.rms_norm(&h.shortcut, 1e-5)?;
        let scores = shortcut.matmul(&h.gate)?.sigmoid()?;
        Array::async_eval_all(&[&scores])?;
        let weights =
            h.q.forward(&a)?
                .reshape(&[16, 256])?
                .matmul(&k.transpose(&[1, 0])?)?
                .scalar_mul(1. / 16.)?
                .softmax_precise()?;
        let residual = input.add(&h.o.forward(&weights.matmul(v)?.reshape(&[1, 4096])?)?)?;
        let shared = h.shared.forward(&residual.rms_norm(&h.nf, 1e-5)?)?;
        let z = shortcut.matmul(&h.down)?;
        Array::async_eval_all(&[&shared, &z])?;
        let (ids, mix) = route(&scores.to_f32()?, &h.bias)?;
        let outputs = ids
            .iter()
            .map(|&id| h.experts[id as usize].forward(&z))
            .collect::<Result<Vec<_>>>()?;
        let routed = Array::from_f32(&mix, &[1, TOP as i32])?
            .matmul(&Array::concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?)?
            .rms_norm(&h.latent, 1e-5)?
            .matmul(&h.up)?;
        let draft = residual
            .add(&shared.add(&routed)?)?
            .rms_norm(&h.norm, 1e-5)?;
        if let Some(plan) = &w.draft_plan {
            let blocks = self.blocks.sorted();
            let scores = plan.forward_draft(&draft, &blocks)?.to_f32()?;
            ensure!(
                scores.len() == DRAFT_BLOCKS * 128,
                "incomplete draft logits"
            );
            let slot = verify_draft(&scores, 0).context("invalid compact draft scores")?;
            return draft_token(blocks[slot / 128], slot).context("invalid draft token");
        }
        let scores = w.project("output", &draft)?.to_f32()?;
        let id = greedy(&scores)?;
        #[cfg(test)]
        acceptance::record(k.shape()[0], next, scores);
        Ok(id)
    }
}

#[test]
#[ignore = "physical M5, pinned Henk0o + Shelf, compact draft"]
fn compact_projection_matches_full_blocks() -> Result<()> {
    let path = std::env::var("NEMO_TEST_SNAPSHOT")?;
    let model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
    let w = &model.weights;
    let plan = w.draft_plan.as_ref().context("requires compact draft")?;
    let mut recent = DraftBlocks::default();
    for seed in 0..3 {
        if seed > 0 {
            for i in 0..seed * 64 {
                recent.observe((i * 1937 + seed * 65536) % 262144);
            }
            recent.observe(262143);
        }
        let blocks = recent.sorted();
        let x = w.embedding([34, 3988, 131071][seed])?;
        let full = project(&w.projections["output"], &x)?.to_f32()?;
        assert_eq!(full.len(), 262144);
        assert!(full.iter().all(|v| v.is_finite()));
        let actual = plan.forward_draft(&x, &blocks)?.to_f32()?;
        assert_eq!(actual.len(), 40960);
        for (&b, values) in blocks.iter().zip(actual.as_chunks::<128>().0) {
            let offset = b as usize * 128;
            assert!(
                values
                    .iter()
                    .zip(&full[offset..offset + 128])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        if seed > 0 {
            assert_ne!(
                actual,
                &full[..40960],
                "oracle missed a contiguous-prefix mutation"
            );
        }
        let mut invalid = blocks;
        invalid[0] = invalid[1];
        assert!(plan.forward_draft(&x, &invalid).is_err());
        invalid = blocks;
        invalid[DRAFT_BLOCKS - 1] = 2048;
        assert!(plan.forward_draft(&x, &invalid).is_err());
        assert!(plan.forward(&x).is_err());
        assert!(w.plans["output"].forward_draft(&x, &blocks).is_err());
    }
    Ok(())
}

#[cfg(test)]
mod acceptance {
    use super::*;
    use std::{cell::RefCell, sync::atomic::AtomicBool};

    struct Proposal {
        previous: usize,
        scores: Vec<f32>,
    }

    type Trace = BTreeMap<usize, Proposal>;
    thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }

    pub(super) fn record(length: i32, previous: usize, scores: Vec<f32>) {
        TRACE.with_borrow_mut(|slot| {
            if let Some(trace) = slot {
                let old = trace.insert(length as usize, Proposal { previous, scores });
                assert!(old.is_none(), "draft KV position reused");
            }
        });
    }

    fn capture(model: &TextModel, ids: &[usize], limit: usize) -> Result<(Value, Trace)> {
        TRACE.set(Some(Trace::new()));
        let result = model.decode_mtp(ids, limit, &AtomicBool::new(false), |_| Ok(()));
        let trace = TRACE.take().unwrap();
        let stats = result?;
        assert!(!trace.is_empty());
        assert_eq!(stats["mtp_proposed"], trace.len());
        Ok((stats, trace))
    }

    // Independent rank oracle: count strictly better scores and earlier ties.
    fn rank(scores: &[f32], id: usize) -> usize {
        1 + scores
            .iter()
            .enumerate()
            .filter(|&(i, &v)| v > scores[id] || (v == scores[id] && i < id))
            .count()
    }

    #[test]
    fn rank_includes_lower_ids_on_ties() {
        let scores = [2., -0., 2., 0., 3.];
        assert_eq!([0, 1, 2, 3, 4].map(|i| rank(&scores, i)), [2, 4, 3, 5, 1]);
    }

    #[test]
    #[ignore = "physical M5, pinned Henk0o + Shelf, scheduled window 2"]
    fn shelf_matches_serial_on_every_proposed_position() -> Result<()> {
        let path = std::env::var("NEMO_TEST_SNAPSHOT")?;
        let mut model = TextModel::load(checkpoint::inspect(Path::new(&path))?)?;
        assert!(!model.weights.window.is_empty() && !model.adaptive_mtp);
        for (name, prompt, limit) in [
            (
                "fr",
                "Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel.",
                64,
            ),
            (
                "count",
                "List the numbers from 1 to 30, separated by commas.",
                24,
            ),
            (
                "fr2",
                "Explique en deux paragraphes pourquoi les feuilles changent de couleur en automne.",
                64,
            ),
            (
                "en",
                "Explain in English, in three detailed paragraphs, how a rainbow forms.",
                64,
            ),
            (
                "code",
                "Write a Python function that merges two sorted lists. Include a short example.",
                64,
            ),
            (
                "copy",
                "Recopie exactement cinq fois cette ligne : La petite barque bleue traverse le lac au lever du soleil.",
                64,
            ),
        ] {
            let mut ids = model.tokenizer.encode(prompt, false)?;
            ids.extend([34, 35]);
            let (window, paired) = capture(&model, &ids, limit)?;
            let plans = std::mem::take(&mut model.weights.window);
            let (serial, all) = capture(&model, &ids, limit)?;
            model.weights.window = plans;
            assert_eq!(serial["mtp_windows"], 0);
            assert_eq!(
                all.len(),
                paired.len() + window["mtp_bonus"].as_u64().unwrap() as usize
            );
            for (position, row) in &paired {
                let reference = &all[position];
                assert_eq!(row.previous, reference.previous);
                assert_eq!(row.scores.len(), 262144);
                assert!(
                    row.scores
                        .iter()
                        .zip(&reference.scores)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "draft logits at {name} KV length {position}"
                );
            }
            let mut choices = Vec::new();
            let mut accepted = [0usize; 2];
            let mut shifted = 0;
            let target = model.decode(&ids, limit, &AtomicBool::new(false), |values| {
                let winner = greedy(&values)?;
                if let Some(&previous) = choices.last() {
                    let position = ids.len()+choices.len()-1;
                    let row = &all[&position];
                    assert_eq!(row.previous, previous);
                    let draft = greedy(&row.scores)?;
                    let used = paired.contains_key(&position);
                    let hit = draft == winner;
                    accepted[0] += usize::from(hit);
                    accepted[1] += usize::from(hit && used);
                    shifted += usize::from(draft == previous);
                    let mass: f64 = row.scores.iter().map(|&v| f64::from(v-row.scores[draft]).exp()).sum();
                    let confidence = 1. / mass;
                    assert!(confidence.is_finite() && confidence > 0. && confidence <= 1.);
                    let rank_d = rank(&row.scores,winner);
                    let rank_t = rank(&values,draft);
                    assert_eq!(rank_d==1,hit);
                    assert_eq!(rank_t==1,hit);
                    eprintln!("proposal {}",json!({"task":name,"position":choices.len(),"used":used,
                        "draft":draft,"winner":winner,"rank_d":rank_d,"rank_t":rank_t,"confidence":confidence,
                        "gap_d":row.scores[draft]-row.scores[winner],"gap_t":values[winner]-values[draft]}));
                }
                choices.push(winner);
                Ok(winner)
            }, |_| Ok(()))?;
            assert_eq!(choices.len(), all.len() + 1);
            for (stats, hits) in [(&serial, accepted[0]), (&window, accepted[1])] {
                assert_eq!(stats["mtp_accepted"], hits);
                for key in ["ids", "eos", "readout_retries", "expert_hits", "kv_bytes"] {
                    assert_eq!(stats[key], target[key], "{name} {key}");
                }
            }
            if name == "fr" {
                assert_eq!((all.len(), paired.len(), accepted), (63, 42, [29, 21]));
                assert!(shifted < accepted[0]);
            } else if name == "count" {
                assert_eq!((all.len(), paired.len(), accepted), (23, 12, [22, 11]));
            }
            eprintln!(
                "acceptance {name} {accepted:?} of {}/{} shifted={shifted} peak={}",
                all.len(),
                paired.len(),
                target["memory"]["process_lifetime_peak_bytes"]
            );
        }
        Ok(())
    }
}

#[test]
#[ignore = "physical Apple GPU"]
fn shelf_matches_cpu_windows() -> Result<()> {
    // Independent CPU tile unpackers and integer dot products. The inputs
    // bound all partial sums below 2^24, so equality is exact in FP32.
    for rate in [6, 7, 12] {
        let mut seed = 0x64281739u32;
        let words: Vec<_> = (0..(24 * 8 * 8 * rate))
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as u16
            })
            .collect();
        let states = if rate == 7 {
            crate::codec::unpack_half(&words, 3)?
        } else {
            crate::codec::unpack(&words, rate as usize / 2)?
        };
        assert_eq!(states.len(), 384 * 128);
        let x: Vec<_> = (0..384).map(|i| (i % 11 - 5) as f32).collect();
        let mut expected = [0i32; 128];
        for (i, &s) in states.iter().enumerate() {
            let tile = i / 256;
            let lane = (i % 256) / 8;
            let row = tile / 8 * 16 + lane / 16 * 8 + i % 8;
            let col = tile % 8 * 16 + lane % 16;
            let bytes = u32::from(s).wrapping_mul(14471469).to_le_bytes();
            let sum = bytes.into_iter().map(i32::from).sum::<i32>();
            expected[col] += x[row] as i32 * (sum - 509).div_euclid(4);
        }
        let l = Linear {
            packed: Array::from_u16(&words, &[24, 8, 8 * rate])?.view(Dtype::UInt32)?,
            su: Array::from_f32(&[1.; 384], &[384])?,
            sv: Array::from_f32(&[1.; 128], &[128])?,
            rate,
        };
        let got = l.inner(&Array::from_f32(&x, &[1, 384])?)?.to_f32()?;
        assert_eq!(got, expected.map(|v| v as f32 * (887. / 32768.)));
        assert!(l.inner(&Array::from_f32(&x, &[3, 128])?).is_err());
    }
    Ok(())
}
