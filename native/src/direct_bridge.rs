//! Resident Flash bridge over the native Metal session.
use super::*;
use mlxl3_native::{
    gpu::{FlashMtpHead, Metal, QwenMtpHead},
    tokenizer::ChatTokenizer,
};
use std::path::Path;

pub(super) enum ChatMtpHead<'a> {
    Flash(Box<FlashMtpHead<'a>>),
    Qwen(Box<QwenMtpHead>),
}

impl<'a> ChatMtpHead<'a> {
    fn as_flash(&self) -> Option<&FlashMtpHead<'a>> {
        match self {
            Self::Flash(head) => Some(head),
            Self::Qwen(_) => None,
        }
    }
    fn reset(&mut self) {
        if let Self::Flash(head) = self {
            head.reset();
        }
    }
}
#[path = "direct_model.rs"]
mod model;
#[path = "native_prompt_cache.rs"]
mod prefix;
pub(super) use model::{NativeChatModel, PromptCache, admit_request, prefill};

pub(super) fn select(
    model: &NativeChatModel,
    logits: &[u16],
    history: &mlxl3_native::sampling::History,
    sampler: &mlxl3_native::sampling::Sampler,
    random: &mut u64,
) -> Result<u32> {
    let values = model.log_probs(logits)?;
    if sampler.is_greedy() {
        mlxl3_native::speculative::greedy_log_prob_id(&values)
            .context("invalid Flash log probabilities")
    } else {
        sample_values(values, history, sampler, random)
    }
}

fn prepare_head<'a>(
    requested: &str,
    c: &checkpoint::Checkpoint,
    model: &NativeChatModel<'a>,
    head: &mut Option<(String, ChatMtpHead<'a>)>,
) -> Result<bool> {
    anyhow::ensure!(
        !requested.trim().is_empty(),
        "MTP head folder is not configured"
    );
    let path = registry::expand_home(Path::new(requested))?.canonicalize()?;
    if let NativeChatModel::Flash(model) = model {
        anyhow::ensure!(
            model.speculation_permitted(),
            "Flash request memory budget supports AR only"
        );
        anyhow::ensure!(path == c.path, "Flash MTP requires the target checkpoint");
    }
    let revision = checkpoint::artifact_key(&path)?;
    if head.as_ref().is_some_and(|(key, _)| *key == revision) {
        return Ok(false);
    }
    *head = None;
    let loaded = match model {
        NativeChatModel::Flash(model) => {
            ChatMtpHead::Flash(Box::new(FlashMtpHead::load(c, model)?))
        }
        NativeChatModel::Qwen(model) => {
            ChatMtpHead::Qwen(Box::new(QwenMtpHead::load(&path, model)?))
        }
    };
    *head = Some((revision, loaded));
    Ok(true)
}

fn prepare_draft(
    request: &BridgeRequest,
    model: &NativeChatModel,
    slot: &mut Option<(String, usize, RoundDraft)>,
) -> Result<bool> {
    let model = model.flash()?;
    anyhow::ensure!(
        mlxl3_native::flash_memory::native_speculation_permitted(model.request_memory_limit()),
        "Flash request memory budget supports AR only"
    );
    let path = registry::expand_home(Path::new(&request.dflash_draft_path))?.canonicalize()?;
    let revision = checkpoint::artifact_key(&path)?;
    if slot
        .as_ref()
        .is_some_and(|(key, mode, _)| *key == revision && *mode == request.dflash_mode)
    {
        return Ok(false);
    }
    *slot = None;
    *slot = Some((
        revision,
        request.dflash_mode,
        RoundDraft::load(&path, request.dflash_mode, model)?,
    ));
    Ok(true)
}

pub(super) fn run(registry_path: Option<&Path>, name: &str, requested: i32) -> Result<()> {
    let registry_path = registry_path
        .map(Path::to_path_buf)
        .map(Ok)
        .unwrap_or_else(registry::default_path)?;
    let path = resolve_model_path(Some(&registry_path), name)?.canonicalize()?;
    let c = checkpoint::inspect(&path)?;
    emit_event(json!({"type":"loading","model":name}))?;
    let started = Instant::now();
    let tokenizer = ChatTokenizer::load(&path)?;
    let gpu = Metal::new()?;
    let mut model = NativeChatModel::load(&gpu, &c, 0)?;
    let limit = model.context_limit();
    let speculative = model.is_flash()
        && mlxl3_native::flash_memory::native_speculation_permitted(model.request_memory_limit());
    let mtp_max_depth = match &model {
        NativeChatModel::Flash(model) => usize::from(model.speculation_permitted()),
        NativeChatModel::Qwen(q) if q.mtp_available()? => 3,
        NativeChatModel::Qwen(_) => 0,
    };
    anyhow::ensure!(
        requested >= 0 && requested as u32 <= limit,
        "invalid requested context length"
    );
    let context = if requested == 0 {
        limit
    } else {
        requested as u32
    } as usize;
    let (
        qwen_device_kv,
        qwen_prefill_last_head,
        qwen_group_expert_qmv,
        qwen_group_expert_stages,
        qwen_device_greedy,
        context_memory_profile,
    ) = match &model {
        NativeChatModel::Qwen(q) => {
            let device_kv = q.device_kv_enabled();
            let (bytes, step) = if device_kv { (61440, 64) } else { (20480, 1) };
            (
                Some(device_kv),
                Some(q.prefill_last_head_enabled()),
                Some(q.grouped_expert_qmv_enabled()),
                Some(q.grouped_expert_stages_enabled()),
                Some(q.device_greedy_enabled()),
                json!({"fixed_bytes":30u64*(32*128*128*4+3*8192*2),"layers":[{"bytes_per_token":bytes,"step":step,"max_tokens":null}]}),
            )
        }
        NativeChatModel::Flash(_) => (None, None, None, None, None, Value::Null),
    };
    let (qwen_profile, qwen_effective_flags) = match &model {
        NativeChatModel::Qwen(q) => (Some(q.profile_name()), q.effective_flags()),
        NativeChatModel::Flash(_) => (None, Value::Null),
    };
    let size = c.size_bytes as f64 / 1e9;
    let mut head: Option<(String, ChatMtpHead)> = None;
    let mut draft: Option<(String, usize, RoundDraft)> = None;
    let mut prompt_cache: Option<PromptCache> = None;
    let mut mcp = mlxl3_native::mcp::Manager::disabled();
    let cancelled = gpu.cancellation_flag();
    signal_hook::flag::register(signal_hook::consts::SIGUSR1, Arc::clone(&cancelled))?;
    let mut random = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
        | 1;
    let mut ready = json!({"type":"ready","model":name,"model_path":path,"load_seconds":started.elapsed().as_secs_f64(),"resident_gb":size,"memory":model.memory_stats()?,"runtime_commit":env!("MLXL3_BUILD_REVISION"),"runtime_profile":env!("MLXL3_BUILD_PROFILE"),"runtime_executable":std::env::current_exe()?,"backend":"direct-metal","runtime_version":env!("CARGO_PKG_VERSION"),"bridge_protocol":1,"modules":c.modules.len(),"dflash_supported":speculative,"dflash_tune_supported":false,"dflash_configure_supported":speculative,"mtp_configure_supported":mtp_max_depth>0,"mtp_auto_download_supported":false,"mtp_supported":mtp_max_depth>0,"mtp_sampling_supported":false,"mtp_max_depth":mtp_max_depth,"mtp_tune_supported":false,"memory_saver_supported":true,"mcp_servers":0,"mcp_tools":0,"mcp_errors":{},"workspace_features":true,"context_limit":context,"model_context_limit":limit,"context_memory_profile":context_memory_profile,"qwen_profile":qwen_profile,"qwen_effective_flags":qwen_effective_flags,"qwen_device_kv":qwen_device_kv,"qwen_prefill_last_head":qwen_prefill_last_head,"qwen_group_expert_qmv":qwen_group_expert_qmv,"qwen_group_expert_stages":qwen_group_expert_stages,"qwen_device_greedy":qwen_device_greedy,"flash":if model.is_flash(){json!({"backend":"direct-metal","memory":model.memory_ledger(None)?})}else{Value::Null}});
    // Agent mode: `tool_rounds` per request, `callTimeoutSeconds` per MCP server (added
    // here: the `json!` above is at the macro recursion limit).
    ready["tool_rounds_supported"] = json!(true);
    ready["mcp_call_timeout_supported"] = json!(true);
    // AGENT-2026-11-23-BOUCLE: `reasoning_budget`, 512 rounds, pruning, repeated-call stop.
    ready["agent_loop_supported"] = json!(true);
    ready["agent_yield_supported"] = json!(false);
    ready["reasoning_effort_supported"] = json!(true);
    ready["reasoning_effort_levels"] = json!(mlxl3_native::tokenizer::REASONING_EFFORTS);
    // Of those, the levels a probe of this model's chat template does not reject.
    if let Some(levels) = tokenizer.reasoning_efforts_rendered() {
        ready[crate::openai::REASONING_EFFORT_TEMPLATE_LEVELS] = json!(levels);
    }
    emit_event(ready)?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let request: BridgeRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                prompt_cache = None;
                emit_event(
                    json!({"type":"error","request_id":"","message":format!("invalid bridge request: {e}")}),
                )?;
                continue;
            }
        };
        if request.kind == "shutdown" {
            break;
        }
        let id = request.request_id.clone();
        let result = (|| -> Result<()> {
            match request.kind.as_str() {
                "flash_memory" => emit_event(
                    json!({"type":"flash_memory","request_id":id,"ledger":model::ledger(&model,head.as_ref().map(|(_,head)|head),draft.as_ref().map(|(_,_,draft)|draft),prompt_cache.as_ref())?}),
                ),
                "ping" => emit_event(
                    json!({"type":"pong","request_id":id,"memory":model.memory_stats()?}),
                ),
                "set_mcp" => {
                    mcp.set_enabled(&registry_path, request.enabled, true);
                    emit_event(
                        json!({"type":"mcp_status","mcp_servers":mcp.server_count(),"mcp_tools":mcp.tools.len(),"mcp_errors":mcp.errors,"mcp_tool_catalog":mcp.chat_tools()}),
                    )
                }
                "set_mtp" => {
                    prompt_cache = None;
                    model.reset();
                    if request.enabled {
                        draft = None;
                        prepare_head(&request.mtp_head_path, &c, &model, &mut head)?;
                    } else {
                        head = None;
                    }
                    emit_event(
                        json!({"type":"mtp_status","request_id":id,"mtp_active":head.is_some(),"mtp_head_path":head.as_ref().map(|_|if model.is_flash(){path.as_path()}else{Path::new(&request.mtp_head_path)}),"memory":model.memory_stats()?}),
                    )
                }
                "set_dflash" => {
                    prompt_cache = None;
                    model.reset();
                    if request.enabled {
                        head = None;
                        prepare_draft(&request, &model, &mut draft)?;
                    } else {
                        draft = None;
                    }
                    emit_event(
                        json!({"type":"dflash_status","request_id":id,"dflash_active":draft.is_some(),"memory":model.memory_stats()?}),
                    )
                }
                "tune_dflash" => {
                    bail!("Flash DFlash2 learns its verify budget online; Tune is not supported")
                }
                "tune_mtp" => bail!("Tune MTP supports Qwen3.5/3.6/3.8 targets"),
                "generate" => {
                    let _reasoning = ReasoningRequest::set(request.reasoning_effort.clone())?;
                    let _preserve = PreserveThinkingRequest::set(request.preserve_thinking);
                    cancelled.store(false, Ordering::Relaxed);
                    anyhow::ensure!(
                        model.is_flash()
                            || !(request.dflash2 || (request.mtp && mtp_max_depth == 0)),
                        "native Qwen MTP/DFlash is not supported yet"
                    );
                    anyhow::ensure!(
                        !(request.response_schema.is_some() && request.mcp_enabled),
                        "JSON output and MCP must be used separately"
                    );
                    anyhow::ensure!(
                        !(request.mtp && request.dflash2),
                        "Choose either MTP or DFlash2"
                    );
                    if let Some(schema) = &request.response_schema {
                        mlxl3_native::structured::Schema::parse(schema)?;
                    }
                    let started = Instant::now();
                    let sampler = request.sampler()?;
                    // The direct engine verifies MTP drafts greedily only.
                    let active = request.mtp && request.greedy_unpenalized();
                    let draft_seconds = if active {
                        anyhow::ensure!(
                            (1..=mtp_max_depth).contains(&request.mtp_depth),
                            "native MTP depth exceeds the model capability"
                        );
                        if prepare_head(&request.mtp_head_path, &c, &model, &mut head)? {
                            prompt_cache = None;
                            started.elapsed().as_secs_f64()
                        } else {
                            0.
                        }
                    } else {
                        head = None;
                        0.
                    };
                    let draft_seconds = if request.dflash2 {
                        anyhow::ensure!(
                            request.greedy_unpenalized(),
                            "DFlash2 requires greedy sampling and repetition penalty 1.0"
                        );
                        head = None;
                        if prepare_draft(&request, &model, &mut draft)? {
                            prompt_cache = None;
                            started.elapsed().as_secs_f64()
                        } else {
                            0.
                        }
                    } else {
                        draft = None;
                        draft_seconds
                    };
                    mcp.set_enabled(&registry_path, request.mcp_enabled, false);
                    emit_generation_mode(
                        &request,
                        active,
                        draft.is_some(),
                        draft.as_ref().map_or(0, |(_, _, d)| d.width()),
                        draft.as_ref().map(|_| request.dflash_draft_path.clone()),
                    )?;
                    // An invalid round limit fails this request only, like any request error.
                    let rounds = mlxl3_native::tool_call::tool_rounds(request.tool_rounds)
                        .and_then(|rounds| {
                            mlxl3_native::agent_loop::reasoning_budget(request.reasoning_budget)
                                .map(|budget| (rounds, budget))
                        });
                    // As the MLX bridge: the request's stop sequences and seed (HTTP `stop`, `seed`).
                    // The guard lives until the generation ends (it clears the sequences on drop).
                    let rounds = StopRequest::set(request.stop)
                        .and_then(|stop| rounds.map(|rounds| (stop, rounds)));
                    if let Some(seed) = request.seed {
                        random = mlxl3_native::sampling::seeded_state(seed);
                    }
                    let result = rounds.and_then(|(_stop, (rounds, reasoning_budget))| {
                        bridge_generate(
                            &mut model,
                            &tokenizer,
                            &id,
                            request.messages,
                            request.max_tokens,
                            sampler,
                            context,
                            size,
                            &cancelled,
                            None, // This bridge only registers the cancellation signal.
                            &mut random,
                            &mut mcp,
                            draft.as_ref().map(|(_, _, d)| d),
                            head.as_mut().map(|(_, h)| h),
                            request.mtp_depth,
                            request.dflash_mode,
                            started,
                            draft_seconds,
                            &mut prompt_cache,
                            if request.conversation_id.is_empty() {
                                &id
                            } else {
                                &request.conversation_id
                            },
                            request.reuse_prompt_cache && !request.memory_saver,
                            request.allowed_tools.as_deref(),
                            request.response_schema.as_deref(),
                            rounds,
                            reasoning_budget,
                            request.client_tools,
                            request.agent_status,
                        )
                    });
                    if result.is_err() || cancelled.load(Ordering::Relaxed) || request.memory_saver
                    {
                        prompt_cache = None;
                    }
                    if request.memory_saver {
                        if let Err(error) = model.release_idle_state() {
                            eprintln!("Idle memory cleanup failed: {error:#}");
                        }
                    } else {
                        model.reset();
                    }
                    if let Some((_, _, d)) = &draft {
                        d.reset();
                    }
                    if let Some((_, h)) = &mut head {
                        h.reset();
                    }
                    result
                }
                other => bail!("unsupported request type: {other}"),
            }
        })();
        if let Err(e) = result {
            prompt_cache = None;
            model.reset();
            head = None;
            draft = None;
            if cancelled.swap(false, Ordering::Relaxed) {
                emit_event(json!({"type":"cancelled","request_id":id}))?;
            } else {
                emit_event(
                    json!({"type":"error","request_id":id,"message":e.to_string(),"mtp_active":false,"dflash_active":false}),
                )?;
            }
        }
    }
    Ok(())
}
