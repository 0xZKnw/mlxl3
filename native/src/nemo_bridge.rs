//! Desktop and Agent bridge. With 128-row prefill, a loaded model can reuse
//! matching complete prompt blocks from the previous successful turn.
use super::{BridgeRequest, bridge_emit_delta, emit_event, emit_generation_mode};
use anyhow::{Result, ensure};
use mlxl3_native::{
    array,
    checkpoint::Checkpoint,
    nemochonk::{MTP_CONTEXT, TEXT_CONTEXT, TextModel, reply_budget},
    sampling::{History, seeded_state},
};
use serde_json::json;
use std::{
    io::{self, BufRead},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub(super) fn run(checkpoint: Checkpoint, name: &str, requested: i32) -> Result<()> {
    ensure!(requested >= 0, "invalid context length");
    let limit = if requested == 0 {
        TEXT_CONTEXT
    } else {
        (requested as usize).min(TEXT_CONTEXT)
    };
    let started = Instant::now();
    let modules = checkpoint.modules.len();
    let model = TextModel::load(checkpoint)?.with_prefix_reuse();
    let cancelled = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGUSR1, Arc::clone(&cancelled))?;
    let mut random = seeded_state(SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64);
    emit_event(
        json!({"type":"ready","bridge_protocol":1,"model":name,"modules":modules,
        "context_limit":limit,"model_context_limit":TEXT_CONTEXT,"chat_supported":true,
        "images_supported":false,"mtp_supported":model.mtp_supported(),"dflash_supported":false,
        "reasoning_effort_supported":true,
        "reasoning_effort_levels":["none","low","high","max"],
        "reasoning_effort_template_levels":["none","low","high","max"],
        "agent_loop_supported":false,"load_seconds":started.elapsed().as_secs_f64(),
        "runtime_version":env!("CARGO_PKG_VERSION"),"runtime_commit":env!("MLXL3_BUILD_REVISION"),
        "mlx_version":env!("MLXL3_MLX_VERSION"),"memory":array::memory_stats(false)?}),
    )?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let r: BridgeRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(error) => {
                emit_event(json!({"type":"error","request_id":"","message":error.to_string()}))?;
                continue;
            }
        };
        let id = &r.request_id;
        match r.kind.as_str() {
            "shutdown" => break,
            "ping" => emit_event(
                json!({"type":"pong","request_id":id,"memory":array::memory_stats(false)?}),
            )?,
            "set_mcp" => emit_event(
                json!({"type":"mcp_status","request_id":id,"mcp_servers":0,"mcp_tools":0,"mcp_errors":{}}),
            )?,
            "generate" => {
                cancelled.store(false, Ordering::Relaxed);
                let result = turn(&model, &r, limit, &cancelled, &mut random);
                if let Err(e) = result {
                    if cancelled.load(Ordering::Relaxed) {
                        emit_event(json!({"type":"cancelled","request_id":id}))?;
                    } else {
                        emit_event(
                            json!({"type":"error","request_id":id,"message":format!("{e:#}")}),
                        )?;
                    }
                }
            }
            _ => emit_event(
                json!({"type":"error","request_id":id,"message":"Unsupported NemoChonk request"}),
            )?,
        }
    }
    Ok(())
}

fn turn(
    model: &TextModel,
    r: &BridgeRequest,
    limit: usize,
    cancelled: &AtomicBool,
    random: &mut u64,
) -> Result<()> {
    ensure!(
        !r.mcp_enabled && r.response_schema.is_none() && r.stop.is_empty(),
        "NemoChonk supports Agent tools, but not bridge-managed MCP, structured output or stop sequences."
    );
    let tools =
        mlxl3_native::tool_call::client_tools(r.client_tools.as_deref().unwrap_or_default())?;
    let started = Instant::now();
    let id = &r.request_id;
    let effort = r.reasoning_effort.as_deref().unwrap_or("high");
    let ids = model.conversation_with_tools(&r.messages, &tools, effort)?;
    let n=reply_budget(limit,ids.len(),r.max_tokens).ok_or_else(||anyhow::anyhow!(
        "NemoChonk needs space for a reply within {limit} tokens. Shorten the conversation or start a new one."))?;
    let sampler = r.sampler()?;
    if let Some(seed) = r.seed {
        *random = seeded_state(seed);
    }
    let mut history = History::from_tokens(&ids.iter().map(|&v| v as u32).collect::<Vec<_>>());
    let mtp = r.mtp
        && effort == "none"
        && tools.is_empty()
        && r.mtp_depth == 1
        && sampler.is_greedy()
        && model.mtp_supported()
        && n > 1
        && ids.len() + n <= MTP_CONTEXT;
    emit_generation_mode(r, mtp, false, 0, None)?;
    emit_event(
        json!({"type":"context_usage","request_id":id,"used_tokens":ids.len(),"context_limit":limit}),
    )?;
    let mut answer = String::new();
    let mut bytes = Vec::new();
    let mut output = mlxl3_native::nemochonk::tools::ToolOutput::default();
    let mut current = "answer";
    let mut emit = |phase: &'static str, chunk: &[u8]| {
        if current != phase && !bytes.is_empty() {
            bridge_emit_delta(
                id,
                current,
                &String::from_utf8_lossy(&bytes),
                false,
                &mut answer,
            )?;
            bytes.clear();
        }
        current = phase;
        bytes.extend_from_slice(chunk);
        // A byte BPE token can end inside a UTF-8 scalar.
        match std::str::from_utf8(&bytes) {
            Err(e) if e.error_len().is_none() => return Ok(()),
            _ => bridge_emit_delta(
                id,
                current,
                &String::from_utf8_lossy(&bytes),
                false,
                &mut answer,
            )?,
        }
        bytes.clear();
        Ok(())
    };
    let result = if mtp {
        model.decode_mtp(&ids, n, cancelled, |chunk| emit("answer", chunk))?
    } else {
        model.decode_tokens(
            &ids,
            n,
            cancelled,
            |values| {
                let token = super::sample_values(values, &history, &sampler, random)?;
                history.push(token);
                Ok(token as usize)
            },
            |token, chunk| {
                if let Some(phase) = output.consume(token, chunk, &tools)? {
                    emit(phase, chunk)?;
                }
                Ok(())
            },
        )?
    };
    if !bytes.is_empty() {
        bridge_emit_delta(
            id,
            current,
            &String::from_utf8_lossy(&bytes),
            false,
            &mut answer,
        )?;
    }
    let count = result["tokens"].as_u64().unwrap_or_default() as usize;
    let used = ids.len() + count;
    let elapsed = started.elapsed().as_secs_f64();
    let first = result["first_token_s"].as_f64().unwrap_or(elapsed);
    let eos = result["eos"] == true;
    let calls = output.finish(eos, &tools)?;
    let reason = if calls.is_empty() {
        mlxl3_native::GenerationStopReason::from_round(eos, used >= limit).as_str()
    } else {
        "tool_calls"
    };
    emit_event(
        json!({"type":"complete","request_id":id,"assistant_context":answer,
        "stop_reason":reason,"tool_calls":calls,
        "context_full":used>=limit,"stats":{"prompt_tokens":ids.len(),"generated_tokens":count,
        "cached_prompt_tokens":result["nano_reused_tokens"],
        "prefill_seconds":first,"decode_seconds":result["decode_s"],
        "dsa_fp8_tokens":result["dsa_fp8_tokens"], "nano_reused_tokens":result["nano_reused_tokens"],
        "ram_budget_bytes":result["ram_budget_bytes"],"kv_bytes":result["kv_bytes"],
        "mtp_proposed":result["mtp_proposed"],"mtp_accepted":result["mtp_accepted"],
        "mtp_windows":result["mtp_windows"],"mtp_bonus":result["mtp_bonus"],
        "mtp_prefill_pairs":result["mtp_prefill_pairs"],
        "mtp_draft_vocab":result["mtp_draft_vocab"],
        "mtp_stopped":result["mtp_stopped"],
        "context_used":used,"context_limit":limit,"ttft_seconds":first,"elapsed_seconds":elapsed,
        "decode_tps":result["decode_tok_s"],"prefill_tps":ids.len() as f64/first.max(1e-9)}}),
    )
}
