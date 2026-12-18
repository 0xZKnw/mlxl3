//! Text-only Desktop bridge. With 128-row prefill, a loaded model can reuse
//! matching complete prompt blocks from the previous successful turn.
use super::{BridgeRequest, bridge_emit_delta, emit_event, emit_generation_mode};
use anyhow::{Result, ensure};
use mlxl3_native::{
    array,
    checkpoint::Checkpoint,
    nemochonk::{TextModel, reply_budget},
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
        2048
    } else {
        requested.min(2048) as usize
    };
    let started = Instant::now();
    let modules = checkpoint.modules.len();
    let model = TextModel::load(checkpoint)?.with_prefix_reuse();
    let cancelled = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGUSR1, Arc::clone(&cancelled))?;
    let mut random = seeded_state(SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64);
    emit_event(
        json!({"type":"ready","bridge_protocol":1,"model":name,"modules":modules,
        "context_limit":limit,"model_context_limit":2048,"chat_supported":true,
        "images_supported":false,"mtp_supported":false,"dflash_supported":false,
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
        !r.mcp_enabled
            && r.client_tools.as_ref().is_none_or(Vec::is_empty)
            && r.response_schema.is_none()
            && r.stop.is_empty(),
        "NemoChonk supports plain text chat only. Disable tools and structured output."
    );
    let started = Instant::now();
    let id = &r.request_id;
    let ids = model.conversation(&r.messages)?;
    let n=reply_budget(limit,ids.len(),r.max_tokens).ok_or_else(||anyhow::anyhow!(
        "NemoChonk needs space for a reply within {limit} tokens. Shorten the conversation or start a new one."))?;
    let sampler = r.sampler()?;
    if let Some(seed) = r.seed {
        *random = seeded_state(seed);
    }
    let mut history = History::from_tokens(&ids.iter().map(|&v| v as u32).collect::<Vec<_>>());
    emit_generation_mode(r, false, false, 0, None)?;
    emit_event(
        json!({"type":"context_usage","request_id":id,"used_tokens":ids.len(),"context_limit":limit}),
    )?;
    let mut answer = String::new();
    let mut bytes = Vec::new();
    let result = model.decode(
        &ids,
        n,
        cancelled,
        |values| {
            let token = super::sample_values(values, &history, &sampler, random)?;
            history.push(token);
            Ok(token as usize)
        },
        |chunk| {
            bytes.extend_from_slice(chunk);
            // A byte BPE token can end inside a UTF-8 scalar.
            match std::str::from_utf8(&bytes) {
                Err(e) if e.error_len().is_none() => return Ok(()),
                _ => bridge_emit_delta(
                    id,
                    "answer",
                    &String::from_utf8_lossy(&bytes),
                    false,
                    &mut answer,
                )?,
            }
            bytes.clear();
            Ok(())
        },
    )?;
    if !bytes.is_empty() {
        bridge_emit_delta(
            id,
            "answer",
            &String::from_utf8_lossy(&bytes),
            false,
            &mut answer,
        )?;
    }
    let count = result["tokens"].as_u64().unwrap_or_default() as usize;
    let used = ids.len() + count;
    let elapsed = started.elapsed().as_secs_f64();
    let first = result["first_token_s"].as_f64().unwrap_or(elapsed);
    let mut event = json!({"type":"complete","request_id":id,"assistant_context":answer,
        "stop_reason":if result["eos"]==true {"stop"}else{"length"},
        "context_full":used>=limit,"stats":{"prompt_tokens":ids.len(),"generated_tokens":count,
        "context_used":used,"context_limit":limit,"ttft_seconds":first,"elapsed_seconds":elapsed,
        "decode_tps":result["decode_tok_s"],"prefill_tps":ids.len() as f64/first.max(1e-9)}});
    if let Some(mode) = result.get("prefill_mode") {
        event["stats"]["prefill_mode"] = mode.clone();
    }
    emit_event(event)
}
