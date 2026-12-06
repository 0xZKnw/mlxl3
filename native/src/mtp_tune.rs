//! Resident-model tuner. No chat history, tools or reusable prompt cache.
use super::*;
use mlxl3_native::{
    mtp::{Head, Session},
    tokenizer::ChatTokenizer,
};

pub(super) use mlxl3_native::checkpoint::artifact_key;

pub(super) fn runtime_key(path: &std::path::Path, context: usize) -> Result<String> {
    runtime_key_with_options(
        path,
        context,
        std::env::var_os("MLXL3_EXPERIMENTAL_DENSE_MLP_BATCH").is_none_or(|value| value == "1"),
        std::env::var("MLXL3_EXPERIMENTAL_GROUPED_MB3").as_deref() == Ok("1"),
        allocator_cache_mib()?,
        mlxl3_native::exl3_lane_order_enabled(
            std::env::var_os("MLXL3_EXL3_LANE_ORDER")
                .as_deref()
                .map(|value| value.to_str().unwrap_or("")),
        ),
        q36_head_lane()?,
        mtp_post_norm()?,
        mtp_evict()?,
    )
}

/// Post-norm MTP wiring changes every proposal, so its calibrations stay separate.
fn mtp_post_norm() -> Result<bool> {
    const MESSAGE: &str = "MLXL3_MTP_POST_NORM must be 0 or 1";
    let value = match std::env::var("MLXL3_MTP_POST_NORM") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error).context(MESSAGE),
    };
    mlxl3_native::mtp_post_norm_setting(value.as_deref()).context(MESSAGE)
}

/// EVICT changes every verify width, so its calibrations stay separate (Q36-MTP-EVICT-T3B).
fn mtp_evict() -> Result<bool> {
    const MESSAGE: &str = "MLXL3_MTP_EVICT must be 0 or 1";
    let value = match std::env::var("MLXL3_MTP_EVICT") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error).context(MESSAGE),
    };
    mlxl3_native::mtp_evict_setting(value.as_deref()).context(MESSAGE)
}

/// Calibrations under the Q36 head lane rollback switch stay separate from the default.
fn q36_head_lane() -> Result<bool> {
    const MESSAGE: &str = "MLXL3_Q36_HEAD_LANE must be 0 or 1";
    let value = match std::env::var("MLXL3_Q36_HEAD_LANE") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error).context(MESSAGE),
    };
    mlxl3_native::q36_head_lane_setting(value.as_deref()).context(MESSAGE)
}

fn allocator_cache_mib() -> Result<Option<usize>> {
    match std::env::var("MLXL3_ALLOCATOR_CACHE_MIB") {
        Ok(value) => Ok(Some(
            value.parse().context("invalid allocator cache limit")?,
        )),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn runtime_key_with_options(
    path: &std::path::Path,
    context: usize,
    dense_batch: bool,
    grouped_mb3: bool,
    allocator_mib: Option<usize>,
    lane_order: bool,
    head_lane: bool,
    post_norm: bool,
    evict: bool,
) -> Result<String> {
    let allocator_key = mlxl3_native::memory_policy::allocator_cache_key(allocator_mib)
        .context("MLXL3_ALLOCATOR_CACHE_MIB must be an integer in 0..4096")?;
    let hardware = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| std::env::consts::ARCH.to_owned());
    let pipeline = mlxl3_native::qwen_pipeline_key(
        mlxl3_native::qwen_pipeline(
            std::env::var("MLXL3_QWEN_PIPELINE").ok().as_deref(),
            std::env::var("MLXL3_QWEN_PIPELINE_STRIDE").ok().as_deref(),
        )
        .context("MLXL3_QWEN_PIPELINE_STRIDE must be a decimal integer in 1..=64")?,
    );
    Ok(format!(
        "{}:{}:{}:{}:{}:{}:{context}:pipeline={pipeline}:adaptive={}:embedding-pack={}:allocator-cache-v1={allocator_key}:lookup={}:mtppostnorm-v1={}:mtpevict-v1={}:q36headlane-v1={}:lanelayout-v1={}:smallm-v2={}",
        artifact_key(path)?,
        env!("CARGO_PKG_VERSION"),
        env!("MLXL3_BUILD_REVISION"),
        env!("MLXL3_BUILD_PROFILE"),
        env!("MLXL3_MLX_VERSION"),
        hardware,
        u8::from(std::env::var("MLXL3_MTP_ADAPTIVE").as_deref() == Ok("1")),
        u8::from(std::env::var("MLXL3_EMBEDDINGS_PACKED").as_deref() == Ok("1")),
        u8::from(std::env::var("MLXL3_MTP_LOOKUP").as_deref() == Ok("1")),
        u8::from(post_norm),
        u8::from(evict),
        u8::from(head_lane),
        mlxl3_native::exl3_lane_order_key(lane_order),
        mlxl3_native::smallm_kernel_key(dense_batch, grouped_mb3)
    ))
}

enum Draft<'a> {
    Mtp(&'a mut Head),
    /// PRODUCT-2026-12-06-QWEN4-MTP-TUNE: the head stored in a Qwen4-MoE checkpoint.
    Qwen4(&'a mut mlxl3_native::qwen4_moe::Qwen4MtpHead),
    DFlash(&'a mlxl3_native::dflash::DFlashWeights),
}
impl Draft<'_> {
    fn event_prefix(&self) -> &'static str {
        match self {
            Self::Mtp(_) | Self::Qwen4(_) => "mtp",
            Self::DFlash(_) => "dflash",
        }
    }
}

fn tuning_prompts(dflash: bool) -> [&'static str; 2] {
    [
        "Write a Python function for multiplying two matrices, with detailed comments and a complete worked example. Continue until the example is complete.",
        if dflash {
            "Explique en français, en trois points concis, pourquoi le ciel est bleu."
        } else {
            "Explain how to implement a least recently used cache. Give complete Python code with detailed comments and examples, then discuss its complexity."
        },
    ]
}

#[test]
fn runtime_key_distinguishes_smallm_options() -> Result<()> {
    let directory = tempfile::tempdir()?;
    std::fs::write(directory.path().join("config.json"), "{}")?;
    let mut keys = std::collections::HashSet::new();
    for (post_norm, evict) in [(false, false), (true, false), (false, true), (true, true)] {
        for head_lane in [false, true] {
            for lane_order in [false, true] {
                for (dense, mb3, suffix) in [
                    (false, false, "0"),
                    (true, false, "1"),
                    (false, true, "2"),
                    (true, true, "3"),
                ] {
                    let key = runtime_key_with_options(
                        directory.path(),
                        4096,
                        dense,
                        mb3,
                        allocator_cache_mib()?,
                        lane_order,
                        head_lane,
                        post_norm,
                        evict,
                    )?;
                    anyhow::ensure!(key.ends_with(&format!(":smallm-v2={suffix}")));
                    anyhow::ensure!(key.contains(&format!(
                        ":mtppostnorm-v1={}:mtpevict-v1={}:q36headlane-v1={}:lanelayout-v1={}:smallm-v2=",
                        u8::from(post_norm),
                        u8::from(evict),
                        u8::from(head_lane),
                        u8::from(lane_order),
                    )));
                    anyhow::ensure!(keys.insert(key), "kernel calibration key collision");
                }
            }
        }
    }
    anyhow::ensure!(keys.len() == 64);
    let production = runtime_key(directory.path(), 4096)?;
    anyhow::ensure!(keys.contains(&production), "production key not recognized");
    Ok(())
}

#[test]
fn runtime_key_separates_allocator_policies_and_rejects_invalid_limits() -> Result<()> {
    let directory = tempfile::tempdir()?;
    std::fs::write(directory.path().join("config.json"), "{}")?;
    let mut keys = std::collections::HashSet::new();
    for limit in [None, Some(0), Some(256), Some(4096)] {
        let key = runtime_key_with_options(
            directory.path(),
            4096,
            false,
            false,
            limit,
            false,
            true,
            false,
            false,
        )?;
        anyhow::ensure!(keys.insert(key), "allocator calibration key collision");
    }
    for invalid in [4097, usize::MAX] {
        anyhow::ensure!(
            runtime_key_with_options(
                directory.path(),
                4096,
                false,
                false,
                Some(invalid),
                false,
                true,
                false,
                false,
            )
            .is_err()
        );
    }
    Ok(())
}

/// PRODUCT-TUNE-NEAR-TIE: largest |log p(baseline token) − log p(candidate token)|, after the
/// shared prefix, for a divergence to count as a near tie (twice the largest tree/chain gap
/// measured in Q27D-37, 0.047).
const NEAR_TIE_GAP: f32 = 0.10;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Agreement {
    Exact,
    NearTie { index: usize, gap: f32 },
    Mismatch { index: usize },
}

impl Agreement {
    fn tolerated(self) -> bool {
        !matches!(self, Self::Mismatch { .. })
    }
}

/// First position where two greedy outputs differ (a shorter output differs where it stops).
fn first_divergence(baseline: &[u32], candidate: &[u32]) -> Option<usize> {
    (baseline != candidate).then(|| {
        baseline
            .iter()
            .zip(candidate)
            .take_while(|(a, b)| a == b)
            .count()
    })
}

/// `gap(index, baseline token, candidate token)` is evaluated only at the first divergence.
/// An output that stops (EOS) while the other continues is not a tolerated divergence.
fn agreement(
    baseline: &[u32],
    candidate: &[u32],
    gap: impl FnOnce(usize, u32, u32) -> Result<f32>,
) -> Result<Agreement> {
    let Some(index) = first_divergence(baseline, candidate) else {
        return Ok(Agreement::Exact);
    };
    let (Some(&expected), Some(&other)) = (baseline.get(index), candidate.get(index)) else {
        return Ok(Agreement::Mismatch { index });
    };
    let gap = gap(index, expected, other)?;
    anyhow::ensure!(gap.is_finite(), "Tune near-tie gap is not finite");
    Ok(if gap.abs() <= NEAR_TIE_GAP {
        Agreement::NearTie { index, gap }
    } else {
        Agreement::Mismatch { index }
    })
}

/// Outside the timed runs: log p(expected) − log p(other) after `prompt` + `prefix`.
fn divergence_gap(
    model: &mut NativeChatModel,
    tokenizer: &ChatTokenizer,
    prompt: &str,
    prefix: &[u32],
    (expected, other): (u32, u32),
    cancelled: &AtomicBool,
) -> Result<f32> {
    let rendered =
        tokenizer.render_values(&json!([{"role":"user","content":prompt}]), Some(&[]))?;
    let mut input = tokenizer.encode(&rendered)?;
    input.extend_from_slice(prefix);
    let mut cache = None;
    let (logits, _, _) = prefill_round(
        model,
        &input,
        &[],
        None,
        &mut cache,
        "tune-near-tie",
        false,
        cancelled,
    )?;
    let width = usize::try_from(*logits.shape().last().context("empty Tune logits")?)?;
    let values = logits
        .astype(mlxl3_native::array::Dtype::Float32)?
        .log_probs()?
        .to_f32()?;
    anyhow::ensure!(values.len() >= width && width > 0, "short Tune logits");
    let row = &values[values.len() - width..];
    let (expected, other) = (usize::try_from(expected)?, usize::try_from(other)?);
    anyhow::ensure!(
        expected < width && other < width,
        "Tune token outside the vocabulary"
    );
    Ok(row[expected] - row[other])
}

struct Sample {
    tokens: Vec<u32>,
    seconds: f64,
    accepted: usize,
    proposed: usize,
    lookup_blocks: usize,
}

#[allow(clippy::too_many_arguments)]
fn sample(
    model: &mut NativeChatModel,
    draft: &mut Draft<'_>,
    tokenizer: &ChatTokenizer,
    prompt: &str,
    depth: usize,
    budget: usize,
    context: usize,
    cancelled: &AtomicBool,
    sampling: Option<(mlxl3_native::sampling::Sampler, u64)>,
) -> Result<Sample> {
    let rendered =
        tokenizer.render_values(&json!([{"role":"user","content":prompt}]), Some(&[]))?;
    let input = tokenizer.encode(&rendered)?;
    anyhow::ensure!(
        input.len() + budget <= context,
        "Tune MTP needs at least {} context tokens",
        input.len() + budget
    );
    let mut cache = None;
    let (logits, mut dflash, _) = match draft {
        Draft::Mtp(head) if depth > 0 => prefill_mtp(
            model, head, &input, &mut cache, "mtp-tune", false, cancelled,
        )?,
        Draft::Qwen4(head) if depth > 0 => prefill_qwen4_mtp(
            model,
            head,
            &input,
            &[],
            &mut cache,
            "mtp-tune",
            false,
            cancelled,
        )?,
        Draft::DFlash(weights) if depth > 0 => prefill_round(
            model,
            &input,
            &[],
            Some(weights),
            &mut cache,
            "dflash-tune",
            false,
            cancelled,
        )?,
        _ => prefill_round(
            model,
            &input,
            &[],
            None,
            &mut cache,
            "tune",
            false,
            cancelled,
        )?,
    };
    // PRODUCT-DFLASH-SAMPLING: a non-greedy Tune samples like chat, from a fixed seed.
    let sampler = sampling
        .map(|(sampler, _)| sampler)
        .filter(|s| !s.is_greedy());
    let mut random = sampling.map_or(1, |(_, seed)| seed | 1);
    let mut history = mlxl3_native::sampling::History::default();
    let mut next = match &sampler {
        Some(sampler) => select_token(&logits, &history, sampler, &mut random)?,
        None => logits.chat_greedy_ids()?[0],
    };
    if let (Some(session), Draft::DFlash(weights)) = (&mut dflash, &*draft) {
        session.configure(depth, weights.family, &input);
    }
    let mut session = (depth > 0 && matches!(draft, Draft::Mtp(_)))
        .then(|| Session::new(depth))
        .transpose()?;
    if std::env::var("MLXL3_MTP_LOOKUP").as_deref() == Ok("1")
        && let Some(session) = &mut session
    {
        session.enable_prompt_lookup(&input);
    }
    let mut qwen4 = (depth > 0 && matches!(draft, Draft::Qwen4(_)))
        .then(|| mlxl3_native::qwen4_moe::Qwen4MtpSession::new(depth))
        .transpose()?;
    // Same switch as chat (Q4M-LOOKUP).
    if std::env::var("MLXL3_MTP_LOOKUP").as_deref() == Ok("1")
        && let Some(session) = &mut qwen4
    {
        session.enable_prompt_lookup(&input);
    }
    let mut tokens = Vec::with_capacity(budget);
    // Same denominator as chat: the first token was computed by prefill.
    let started = Instant::now();
    while tokens.len() < budget {
        anyhow::ensure!(!cancelled.load(Ordering::Relaxed), "MTP tuning cancelled");
        if tokenizer.eos_ids().contains(&next) {
            break;
        }
        tokens.push(next);
        history.push(next);
        if tokens.len() == budget {
            break;
        }
        next = if let Some(session) = &mut session {
            let NativeChatModel::Qwen(target) = model else {
                bail!("MTP requires Qwen3.5/3.6");
            };
            let Draft::Mtp(head) = draft else {
                unreachable!()
            };
            let draw = sampler.map(|sampler| mlxl3_native::sampling::Draw {
                sampler,
                history: &history,
                random: &mut random,
            });
            session.advance_sampled(
                target,
                head,
                next,
                context,
                budget - tokens.len(),
                |ids| {
                    tokenizer
                        .tokenizer()
                        .decode(ids, false)
                        .is_ok_and(|s| s.contains('\n'))
                },
                draw,
            )?
        } else if let Some(session) = &mut qwen4 {
            let NativeChatModel::Qwen4(target) = model else {
                bail!("Qwen4 MTP requires a Qwen4-MoE target");
            };
            let Draft::Qwen4(head) = draft else {
                unreachable!()
            };
            let draw = sampler.map(|sampler| mlxl3_native::sampling::Draw {
                sampler,
                history: &history,
                random: &mut random,
            });
            session.advance_sampled(
                target,
                head,
                next,
                context,
                budget - tokens.len(),
                |ids| {
                    tokenizer
                        .tokenizer()
                        .decode(ids, false)
                        .is_ok_and(|s| s.contains('\n'))
                },
                draw,
            )?
        } else if let (Some(session), Draft::DFlash(weights)) = (&mut dflash, &mut *draft) {
            let NativeChatModel::Qwen(target) = model else {
                bail!("DFlash requires Qwen");
            };
            let draw = sampler.map(|sampler| mlxl3_native::sampling::Draw {
                sampler,
                history: &history,
                random: &mut random,
            });
            session.advance_sampled(target, weights, next, context, budget - tokens.len(), draw)?
        } else {
            let logits = model.forward(next)?;
            match &sampler {
                Some(sampler) => select_token(&logits, &history, sampler, &mut random)?,
                None => logits.chat_greedy_ids()?[0],
            }
        };
    }
    let seconds = started.elapsed().as_secs_f64();
    let (accepted, proposed, lookup_blocks) = if let Some(s) = &session {
        (s.accepted, s.proposed, s.lookup_blocks)
    } else if let Some(s) = &qwen4 {
        (s.accepted, s.proposed, s.lookup_blocks)
    } else {
        dflash
            .as_ref()
            .map_or((0, 0, 0), |s| (s.accepted, s.proposed, s.lookup_blocks))
    };
    Ok(Sample {
        tokens,
        seconds,
        accepted,
        proposed,
        lookup_blocks,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    model: &mut NativeChatModel,
    head: &mut Head,
    tokenizer: &ChatTokenizer,
    request: &str,
    key: &str,
    context: usize,
    cancelled: &AtomicBool,
    sampler: mlxl3_native::sampling::Sampler,
) -> Result<()> {
    run_modes(
        model,
        &mut Draft::Mtp(head),
        tokenizer,
        request,
        key,
        context,
        cancelled,
        sampler,
    )
}

/// PRODUCT-2026-12-06-QWEN4-MTP-TUNE: the same comparison for a Qwen4-MoE target and the head
/// of its own checkpoint.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_qwen4(
    model: &mut NativeChatModel,
    head: &mut mlxl3_native::qwen4_moe::Qwen4MtpHead,
    tokenizer: &ChatTokenizer,
    request: &str,
    key: &str,
    context: usize,
    cancelled: &AtomicBool,
    sampler: mlxl3_native::sampling::Sampler,
) -> Result<()> {
    run_modes(
        model,
        &mut Draft::Qwen4(head),
        tokenizer,
        request,
        key,
        context,
        cancelled,
        sampler,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_dflash(
    model: &mut NativeChatModel,
    weights: &mlxl3_native::dflash::DFlashWeights,
    tokenizer: &ChatTokenizer,
    request: &str,
    key: &str,
    context: usize,
    cancelled: &AtomicBool,
    sampler: mlxl3_native::sampling::Sampler,
) -> Result<()> {
    run_modes(
        model,
        &mut Draft::DFlash(weights),
        tokenizer,
        request,
        key,
        context,
        cancelled,
        sampler,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_modes(
    model: &mut NativeChatModel,
    draft: &mut Draft<'_>,
    tokenizer: &ChatTokenizer,
    request: &str,
    key: &str,
    context: usize,
    cancelled: &AtomicBool,
    sampler: mlxl3_native::sampling::Sampler,
) -> Result<()> {
    // The warmup stays greedy: it checks the verification itself (near ties tolerated).
    let sampled = !sampler.is_greedy();
    let prompts = tuning_prompts(matches!(draft, Draft::DFlash(_)));
    let prefix = draft.event_prefix();
    let mut completed = 0;
    let mut warmup_tokens: Option<Vec<u32>> = None;
    let progress = |depth, phase, completed| {
        emit_event(
            json!({"type":format!("{prefix}_tune_progress"), "request_id":request,
        "depth":depth, "phase":phase, "completed":completed, "total":12}),
        )
    };
    for depth in 0..=3 {
        progress(depth, "warmup", completed)?;
        let warm = sample(
            model, draft, tokenizer, prompts[0], depth, 32, context, cancelled, None,
        )?;
        anyhow::ensure!(!warm.tokens.is_empty(), "Tune produced an empty warmup");
        if let Some(baseline) = &warmup_tokens {
            let agreed = agreement(baseline, &warm.tokens, |index, expected, other| {
                divergence_gap(
                    model,
                    tokenizer,
                    prompts[0],
                    &baseline[..index],
                    (expected, other),
                    cancelled,
                )
            })?;
            anyhow::ensure!(agreed.tolerated(), "Tune warmup differs from the target");
        } else {
            warmup_tokens = Some(warm.tokens);
        }
        completed += 1;
    }
    let mut samples: [Vec<Sample>; 4] = std::array::from_fn(|_| Vec::new());
    // Reverse the second pass: each candidate has the same average position.
    for (pass, prompt) in prompts.into_iter().enumerate() {
        let order = if pass == 0 {
            [0, 1, 2, 3]
        } else {
            [3, 2, 1, 0]
        };
        for depth in order {
            progress(depth, "measure", completed)?;
            // Same seed for every mode of one prompt.
            let seed = 0x9E37_79B9_7F4A_7C15 ^ (pass as u64 + 1);
            samples[depth].push(sample(
                model,
                draft,
                tokenizer,
                prompt,
                depth,
                96,
                context,
                cancelled,
                sampled.then_some((sampler, seed)),
            )?);
            completed += 1;
            progress(depth, "measured", completed)?;
        }
    }
    // Pass k of every mode ran prompts[k]; compare each with the baseline run of that prompt.
    // Sampled outputs are random draws of the same distribution: no token comparison.
    let mut agreements = vec![vec![Agreement::Exact; prompts.len()]; 4];
    for depth in (1..=3).filter(|_| !sampled) {
        for (pass, prompt) in prompts.iter().enumerate() {
            let baseline = &samples[0][pass].tokens;
            agreements[depth][pass] = agreement(
                baseline,
                &samples[depth][pass].tokens,
                |index, expected, other| {
                    divergence_gap(
                        model,
                        tokenizer,
                        prompt,
                        &baseline[..index],
                        (expected, other),
                        cancelled,
                    )
                },
            )?;
        }
    }
    let mut scores = [None; 4];
    let mut rows = Vec::new();
    for depth in 0..=3 {
        let runs = &samples[depth];
        let parity = agreements[depth].iter().all(|a| a.tolerated());
        let near_ties = agreements[depth]
            .iter()
            .enumerate()
            .filter_map(|(pass, a)| match *a {
                Agreement::NearTie { index, gap } => {
                    Some(json!({"prompt": pass, "position": index, "gap": gap}))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        let enough = runs.iter().all(|s| s.tokens.len() >= 32);
        let tokens = runs
            .iter()
            .map(|s| s.tokens.len().saturating_sub(1))
            .sum::<usize>();
        let seconds = runs.iter().map(|s| s.seconds).sum::<f64>();
        let accepted = runs.iter().map(|s| s.accepted).sum::<usize>();
        let proposed = runs.iter().map(|s| s.proposed).sum::<usize>();
        let lookup_blocks = runs.iter().map(|s| s.lookup_blocks).sum::<usize>();
        let tps = tokens as f64 / seconds;
        scores[depth] = mlxl3_native::speculative::mtp_tuning_score(
            depth,
            tps,
            parity && enough,
            accepted,
            proposed,
        );
        rows.push(json!({"depth":depth,"decode_tps":tps,"decode_tokens":tokens,"decode_seconds":seconds,
            "accepted_tokens":accepted,"proposed_tokens":proposed,"lookup_blocks":lookup_blocks,"eligible":scores[depth].is_some(),
            "reason":if !parity { Some("target_mismatch") } else if !enough { Some("too_few_tokens") }
                else if depth > 0 && accepted == 0 { Some("zero_acceptance") } else { None },
            "near_ties":near_ties, "sampled":sampled,
            "token_hashes":runs.iter().map(|s| token_hash(&s.tokens)).collect::<Vec<_>>() }));
    }
    let best = mlxl3_native::speculative::best_mtp_depth(scores)
        .context("Tune MTP did not produce a valid baseline; previous setting preserved")?;
    anyhow::ensure!(!cancelled.load(Ordering::Relaxed), "MTP tuning cancelled");
    emit_event(
        json!({"type":format!("{prefix}_tune_complete"),"request_id":request,"tuning_key":key,
        "best_depth":best,"rows":rows,"noise_margin_percent":3,"sample_tokens":96,"samples":2,
        "sampled":sampled}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Qwen/DFlash checkpoints, MLXL3_DFLASH_CONTEXT_COPY=1 and Apple GPU"]
    fn dflash_copy_tune_uses_the_chat_policy() -> Result<()> {
        anyhow::ensure!(
            dflash_context_copy_enabled(Some(mlxl3_native::dflash::Family::Qwen36Moe)),
            "run with MLXL3_DFLASH_CONTEXT_COPY=1"
        );
        let path = std::path::Path::new("models/Qwen3.6-35B-A3B-EXL3-2.49bpw");
        let mut model = NativeChatModel::load(path)?;
        let tokenizer = ChatTokenizer::load(path)?;
        let weights = mlxl3_native::dflash::DFlashWeights::load(&mlxl3_native::dflash::inspect(
            "models/Qwen3.6-35B-A3B-DFlash2",
        )?)?;
        let code = "def normalize_name(value):\n    return value.strip().casefold()\n\ndef average(values):\n    return sum(values) / len(values) if values else 0\n\n";
        let prompt = format!(
            "Recopie exactement le code suivant, sans commentaire ni changement :\n```python\n{}```",
            code.repeat(8)
        );
        let cancelled = AtomicBool::new(false);
        let mut draft = Draft::DFlash(&weights);
        let reference = sample(
            &mut model, &mut draft, &tokenizer, &prompt, 0, 256, 4096, &cancelled, None,
        )?;
        assert!(!reference.tokens.is_empty());
        for mode in 1..=3 {
            let actual = sample(
                &mut model, &mut draft, &tokenizer, &prompt, mode, 256, 4096, &cancelled, None,
            )?;
            assert_eq!(actual.tokens, reference.tokens);
            if mode == 1 {
                assert!(actual.lookup_blocks > 0);
            } else {
                assert_eq!(actual.lookup_blocks, 0);
            }
        }
        eprintln!(
            "4 Tune samples: exact nonempty tokens, copy exercised in Auto and absent from fixed modes"
        );
        Ok(())
    }

    #[test]
    fn tune_tolerates_only_near_tie_divergences() -> Result<()> {
        let never =
            |_: usize, _: u32, _: u32| -> Result<f32> { bail!("gap read for equal outputs") };
        assert_eq!(agreement(&[1, 2, 3], &[1, 2, 3], never)?, Agreement::Exact);
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 9, 3]), Some(1));
        assert_eq!(first_divergence(&[1, 2, 3], &[1, 2]), Some(2));
        assert_eq!(first_divergence(&[], &[4]), Some(0));
        // The gap is read at the first divergence, with the baseline and candidate tokens.
        let near = agreement(&[1, 2, 3, 4], &[1, 2, 7, 8], |index, expected, other| {
            assert_eq!((index, expected, other), (2, 3, 7));
            Ok(0.06)
        })?;
        assert_eq!(
            near,
            Agreement::NearTie {
                index: 2,
                gap: 0.06
            }
        );
        assert!(near.tolerated());
        for (gap, tolerated) in [
            (0.0, true),
            (0.1, true),
            (-0.04, true),
            (0.1001, false),
            (0.5, false),
            (-0.2, false),
        ] {
            let result = agreement(&[5, 6], &[5, 9], |_, _, _| Ok(gap))?;
            assert_eq!(result.tolerated(), tolerated, "gap {gap}");
        }
        // EOS on one side only: no candidate token to weigh, never tolerated.
        assert_eq!(
            agreement(&[1, 2, 3], &[1, 2], never)?,
            Agreement::Mismatch { index: 2 }
        );
        assert_eq!(
            agreement(&[1, 2], &[1, 2, 3], never)?,
            Agreement::Mismatch { index: 2 }
        );
        assert!(agreement(&[1, 2], &[1, 3], |_, _, _| Ok(f32::NAN)).is_err());
        assert!(agreement(&[1, 2], &[1, 3], |_, _, _| Ok(f32::INFINITY)).is_err());
        Ok(())
    }

    #[test]
    fn dflash_tune_measures_code_and_french_while_mtp_keeps_its_prompts() {
        let mtp = tuning_prompts(false);
        let dflash = tuning_prompts(true);
        assert_eq!(dflash[0], mtp[0]);
        assert!(dflash[0].contains("multiplying two matrices"));
        assert!(mtp[1].contains("least recently used cache"));
        assert_eq!(
            dflash[1],
            "Explique en français, en trois points concis, pourquoi le ciel est bleu."
        );
    }
}
