//! NemoChonk Nano Preview. Shortcut MoE and paged FP8 DSA storage.
//! Mistral consolidated names put E tensors under the preceding mixer's sublayer ID.
use crate::checkpoint::{TensorInfo, read_header};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

#[cfg(feature = "mlx")]
mod experts;
#[cfg(feature = "mlx")]
pub use experts::ShortcutMoe;
#[cfg(feature = "mlx")]
mod dsa;
#[cfg(feature = "mlx")]
pub use dsa::DsaCache;
#[cfg(all(feature = "mlx", feature = "chat"))]
mod generate;
#[cfg(all(feature = "mlx", feature = "chat"))]
pub use generate::{TextModel, generate};

/// Desktop uses -1 for the remaining context, and permits a shorter reply
/// when the requested budget exceeds the available positions.
pub fn reply_budget(limit: usize, prompt: usize, requested: i64) -> Option<usize> {
    if limit > 2048 || prompt == 0 || prompt >= limit {
        return None;
    }
    let remaining = limit - prompt;
    match requested {
        -1 => Some(remaining),
        1.. => Some(usize::try_from(requested).ok()?.min(remaining)),
        _ => None,
    }
}

#[cfg(kani)]
#[kani::proof]
fn nemo_bridge_budget() {
    let limit: usize = kani::any();
    let prompt: usize = kani::any();
    let requested: i64 = kani::any();
    let budget = reply_budget(limit, prompt, requested);
    assert_eq!(
        budget.is_some(),
        limit <= 2048 && prompt > 0 && prompt < limit && (requested == -1 || requested > 0)
    );
    if let Some(n) = budget {
        assert!(short_context(prompt, n) && prompt + n <= limit);
        assert!(requested == -1 || n as i64 <= requested);
        kani::cover!(requested == -1 && prompt + n == 2048);
        kani::cover!(requested > n as i64 && prompt + n == limit);
    }
}
#[cfg(all(feature = "chat", any(test, feature = "mlx")))]
mod tekken;

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn short_context(prompt: usize, output: usize) -> bool {
    prompt > 0 && prompt < 2048 && output > 0 && output <= 2048 - prompt
}

#[cfg(kani)]
#[kani::proof]
fn nemo_causal_budget() {
    let prompt: usize = kani::any();
    let output: usize = kani::any();
    let ok = short_context(prompt, output);
    assert_eq!(
        ok,
        prompt != 0 && output != 0 && (prompt as u128 + output as u128) <= 2048
    );
    kani::cover!(ok && prompt + output == 2048);
    kani::cover!(!ok && prompt == usize::MAX);
}

const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const EXPERTS: usize = 512;
const TOP: usize = 10;
const LATENT: usize = 768;
const INNER: usize = 4096;
const HIDDEN: usize = 3072;

fn moe_layers() -> impl Iterator<Item = usize> {
    PATTERN.match_indices('E').map(|(i, _)| i - 1)
}

fn check_params(p: &Value) -> Result<()> {
    let m = &p["moe"];
    let dsa = &p["dsa"];
    ensure!(
        p["head_dim"] == 256
            && p["n_kv_heads"] == 1
            && dsa["head_dim"] == 128
            && dsa["fp8_kv_cache"] == true
            && dsa["fp8_indexer"] == true,
        "expected the main model's FP8 DSA cache and indexer"
    );
    ensure!(
        p["hybrid_layer_pattern"] == PATTERN
            && p["n_layers"] == PATTERN.len()
            && p["dim"] == HIDDEN
            && p["layer_naming_convention"] == "megatron",
        "expected the NemoChonk Nano 95B-A7B Preview sublayer layout"
    );
    ensure!(
        m["num_experts"] == EXPERTS
            && m["num_experts_per_tok"] == TOP
            && m["expert_latent_dim"] == LATENT
            && m["expert_hidden_dim"] == INNER
            && m["num_shared_experts"] == 1
            && m["num_expert_groups"] == 1
            && m["expert_latent_rms_norm"] == true
            && m["shortcut_moe_pos1"] == true
            && m["renorm_strategy"] == "NORMALIZED_SIGMOID"
            && m["use_load_balancing_bias"] == true
            && m["router_bias_space"] == "score"
            && m["routed_scale"].as_f64() == Some(3.16)
            && p["norm_eps"].as_f64() == Some(1e-5)
            && p["ffn_type"] == "squared_relu"
            && p["squared_relu_tanh_clamp_scale"].as_f64() == Some(16.),
        "unsupported NemoChonk shortcut MoE configuration"
    );
    Ok(())
}

fn check_index(index: &Value) -> Result<()> {
    let map = index["weight_map"]
        .as_object()
        .context("missing Mistral weight_map")?;
    let require = |name: String| {
        ensure!(
            map.get(&name)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()),
            "missing source tensor {name}"
        );
        Ok(())
    };
    for layer in moe_layers() {
        for suffix in [
            "gate.weight",
            "router_biases",
            "routed_expert_down_proj.weight",
            "routed_expert_up_proj.weight",
            "routed_expert_norm.weight",
            "shared_experts.w1.weight",
            "shared_experts.w2.weight",
        ] {
            require(format!("layers.{layer}.{suffix}"))?;
        }
        for id in 0..EXPERTS {
            for w in ["w1", "w2"] {
                for part in ["weight", "weight_scale"] {
                    require(format!("layers.{layer}.experts.{id}.{w}.{part}"))?;
                }
            }
        }
    }
    Ok(())
}

// Separate K per projection and layer. A model-wide bpw is not a tile width.
#[derive(Clone, Copy)]
struct Layout([usize; 2]);

impl Layout {
    fn widths(self) -> [usize; 8] {
        let bytes = LATENT * INNER / 8;
        [
            2 * LATENT,
            2 * INNER,
            4,
            self.0[0] * bytes,
            2 * INNER,
            2 * LATENT,
            4,
            self.0[1] * bytes,
        ]
    }

    fn bytes(self) -> u64 {
        self.widths().iter().sum::<usize>() as u64
    }

    #[cfg(any(feature = "mlx", kani, test))]
    fn destinations(self, slot: usize) -> [(usize, usize, usize); 8] {
        assert!(slot < EXPERTS);
        let widths = self.widths();
        std::array::from_fn(|i| (i, slot * widths[i], widths[i]))
    }
}

struct Records {
    layout: Layout,
    #[cfg(feature = "mlx")]
    sources: Vec<TensorInfo>,
}

impl Records {
    fn inspect(tensors: &BTreeMap<String, TensorInfo>, layer: usize) -> Result<Self> {
        ensure!(
            moe_layers().any(|i| i == layer),
            "not a NemoChonk MoE sublayer: {layer}"
        );
        let get = |name: &str| tensors.get(name).with_context(|| format!("missing {name}"));
        let prefix = format!("layers.{layer}.experts");
        let mut bits = [0; 2];
        for (i, w) in ["w1", "w2"].iter().enumerate() {
            let name = format!("{prefix}.0.{w}.trellis");
            let words = get(&name)?.shape.get(2).context("invalid EXL3 tile rank")?;
            ensure!(
                matches!(words, 16 | 32 | 48),
                "unsupported tile width in {name}"
            );
            bits[i] = words / 16;
        }
        let layout = Layout(bits);
        #[cfg(feature = "mlx")]
        let mut sources = Vec::with_capacity(EXPERTS);
        for id in 0..EXPERTS {
            let base = format!("{prefix}.{id}");
            let first = get(&format!("{base}.w1.suh"))?;
            let mut cursor = first.data_offsets[0];
            for (i, (w, input, output)) in [("w1", LATENT, INNER), ("w2", INNER, LATENT)]
                .into_iter()
                .enumerate()
            {
                let tile = [input / 16, output / 16, bits[i] * 16];
                for (j, (part, shape, dtype)) in [
                    ("suh", &[input][..], "F16"),
                    ("svh", &[output][..], "F16"),
                    ("mul1", &[][..], "I32"),
                    ("trellis", &tile[..], "I16"),
                ]
                .into_iter()
                .enumerate()
                {
                    let name = format!("{base}.{w}.{part}");
                    let t = get(&name)?;
                    ensure!(
                        t.shape == shape && t.dtype == dtype,
                        "unsupported routed tensor {name}"
                    );
                    let end = cursor
                        .checked_add(layout.widths()[4 * i + j] as u64)
                        .context("record overflow")?;
                    ensure!(
                        t.file == first.file && t.data_offsets == [cursor, end],
                        "expected one contiguous w1/w2 record per expert at {name}"
                    );
                    cursor = end;
                }
            }
            #[cfg(feature = "mlx")]
            {
                let mut record = first.clone();
                record.data_offsets[1] = cursor;
                sources.push(record);
            }
        }
        Ok(Self {
            layout,
            #[cfg(feature = "mlx")]
            sources,
        })
    }
}

// Planning assumptions until the full model can be profiled. GB here is decimal.
const RAM_BYTES: u64 = 12_000_000_000;
const RESIDENT_FLOOR: u64 = 4 << 30;
const WORKSPACE: u64 = 512 << 20;
const ALLOCATOR: u64 = 512 << 20;
const GDP_STATES: u64 = 64 << 20;
const MAX_CONTEXT: u32 = 1 << 20;
const PAGE: u32 = 4096;
const DSA_WIDTH: u32 = 256 + 256 + 128; // K, V, index key
// One E4M3FN byte per element plus one FP32 scale per 128 elements.
const DSA_ROW_BYTES: u32 = DSA_WIDTH + 4 * (DSA_WIDTH / 128);
const ATTENTION_PER_TOKEN: u64 = 8 * DSA_ROW_BYTES as u64;

// Eight FP8 caches plus one copy-on-write page each. Sealed pages never grow.
fn attention_bytes(context: u32) -> u64 {
    (u64::from(context) + u64::from(context.min(PAGE))) * ATTENTION_PER_TOKEN
}

#[cfg(any(feature = "mlx", test, kani))]
fn append_end(context: u32, used: u32, rows: u32) -> Option<u32> {
    if context > MAX_CONTEXT || rows == 0 || rows > PAGE {
        return None;
    }
    used.checked_add(rows).filter(|&end| end <= context)
}

fn bank_budget(resident: u64, context: u32, cap: u64) -> Option<u64> {
    if !(1..=MAX_CONTEXT).contains(&context) {
        return None;
    }
    let overhead = WORKSPACE + ALLOCATOR + GDP_STATES + attention_bytes(context);
    let remaining = RAM_BYTES
        .checked_sub(overhead)?
        .checked_sub(resident.max(RESIDENT_FLOOR))?;
    Some(remaining.min(cap))
}

// Count all other payloads conservatively, including optional side modules.
// The dense router, its bias and latent RMS weight are promoted to FP32 on load.
fn resident_bytes(tensors: &BTreeMap<String, TensorInfo>, routed: u64) -> Result<u64> {
    let mut total = 0u64;
    for (name, t) in tensors {
        let [start, end] = t.data_offsets;
        let mut size = end.checked_sub(start).context("invalid tensor extent")?;
        if matches!(t.dtype.as_str(), "F16" | "BF16")
            && (name.ends_with(".gate.weight")
                || name.ends_with(".router_biases")
                || name.ends_with(".routed_expert_norm.weight"))
        {
            size = size.checked_mul(2).context("FP32 weight size overflow")?;
        }
        total = total
            .checked_add(size)
            .context("resident weights overflow")?;
    }
    total
        .checked_sub(routed)
        .context("inconsistent routed expert size")
}

fn add_slot(remaining: &mut u64, slots: &mut u64, bytes: u64) -> bool {
    if *slots >= EXPERTS as u64 || *remaining < bytes {
        return false;
    }
    *remaining -= bytes;
    *slots += 1;
    true
}

// After reserving the largest common bank, maximize the number of additional
// experts. Equal-cost layers take turns, in model order.
fn spread_spare(sizes: &[u64], minimum: u64, mut spare: u64) -> (Vec<u64>, u64) {
    let mut counts = vec![minimum; sizes.len()];
    while let Some(i) = (0..sizes.len())
        .filter(|&i| counts[i] < EXPERTS as u64)
        .min_by_key(|&i| (sizes[i], counts[i]))
    {
        if !add_slot(&mut spare, &mut counts[i], sizes[i]) {
            break;
        }
    }
    (counts, spare)
}

/// Header-only preflight. Does not register a model or claim a full-model memory fit.
pub fn plan(
    source: &Path,
    exl3: Option<&Path>,
    cache_mib: Option<u64>,
    context: u32,
) -> Result<Value> {
    let params = fs::read(source.join("params.json")).context("reading Mistral params.json")?;
    check_params(&serde_json::from_slice(&params)?)?;
    let index = source.join("consolidated.safetensors.index.json");
    let indexed = index.try_exists()?;
    if indexed {
        check_index(&serde_json::from_slice(&fs::read(index)?)?)?;
    }
    let mut tensors = BTreeMap::new();
    if let Some(dir) = exl3 {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                for (key, tensor) in read_header(&path)? {
                    ensure!(
                        tensors.insert(key.clone(), tensor).is_none(),
                        "duplicate tensor {key}"
                    );
                }
            }
        }
    }
    let mut sizes = Vec::new();
    let mut layers = Vec::new();
    for layer in moe_layers() {
        let layout = if exl3.is_some() {
            Records::inspect(&tensors, layer)?.layout
        } else {
            Layout([2, 2])
        };
        sizes.push(layout.bytes());
        layers
            .push(json!({"sublayer":layer, "w1_w2_bits":layout.0, "record_bytes":layout.bytes()}));
    }
    let per_slot: u64 = sizes.iter().sum();
    let all_routed = EXPERTS as u64 * per_slot;
    let resident = if exl3.is_some() {
        resident_bytes(&tensors, all_routed)?.max(RESIDENT_FLOOR)
    } else {
        RESIDENT_FLOOR
    };
    let cap = match cache_mib {
        Some(mib) => mib.checked_mul(1 << 20).context("cache size overflow")?,
        None => u64::MAX,
    };
    let budget = bank_budget(resident, context, cap)
        .context("context must be 1..=1048576 and weights plus states must fit in 12 GB")?;
    let slots = (budget / per_slot).min(EXPERTS as u64);
    let minimum = TOP as u64 * per_slot;
    ensure!(
        slots >= TOP as u64,
        "need at least {minimum} bytes for top-10 across all layers"
    );
    let attention = attention_bytes(context);
    let (counts, unused) = spread_spare(&sizes, slots, budget - slots * per_slot);
    for (layer, count) in layers.iter_mut().zip(&counts) {
        layer["slots"] = json!(count);
    }
    let cache_bytes = budget - unused;
    let estimated = resident + WORKSPACE + ALLOCATOR + GDP_STATES + attention + cache_bytes;
    Ok(json!({
        "scope": "estimated_model_memory",
        "ram_budget_bytes": RAM_BYTES, "estimated_total_bytes": estimated,
        "resident_reserve_bytes": resident, "workspace_reserve_bytes": WORKSPACE,
        "allocator_reserve_bytes": ALLOCATOR, "gdp_reserve_bytes": GDP_STATES,
        "context": context, "attention_reserve_bytes": attention,
        "attention_format": "e4m3fn_128_pow2_f32", "attention_bytes_per_token": ATTENTION_PER_TOKEN,
        "attention_page_tokens": PAGE, "attention_payload_bytes": u64::from(context) * ATTENTION_PER_TOKEN,
        "source_index_checked": indexed,
        "layout": if exl3.is_some() { "exl3_headers" } else { "assumed_exl3_mul1_k2" },
        "moe_layers": layers.len(), "experts_per_layer": EXPERTS, "top_k": TOP,
        "slots_per_layer": slots, "total_slots": counts.iter().sum::<u64>(),
        "cache_bytes": cache_bytes,
        "cold_bytes_per_token": minimum, "all_routed_bytes": all_routed,
        "layers": layers,
    }))
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn nemochonk_slot_ranges() {
    let a: usize = kani::any();
    let b: usize = kani::any();
    let slot: usize = kani::any();
    // Records::inspect accepts exactly these tile widths, ExpertCache caps slots at 512.
    kani::assume((1..=3).contains(&a) && (1..=3).contains(&b) && slot < 512);
    let writes = Layout([a, b]).destinations(slot);
    let mut total = 0;
    for (i, (bank, start, length)) in writes.into_iter().enumerate() {
        assert_eq!(i, bank);
        assert!(length > 0 && start == slot * length);
        assert_eq!(start + length, (slot + 1) * length);
        assert!(start + length <= 512 * length);
        total += length;
    }
    assert_eq!(total, 19464 + (a + b) * 393216);
    kani::cover!(slot == 511 && a == 3 && b == 3);
    kani::cover!(slot == 0 && a == 1 && b == 2);
}

#[cfg(any(feature = "mlx", test))]
// The SSD scheduler needs host IDs. Rank the single FP32 sigmoid row on the host,
// retaining the lower ID on ties (the Flash Metal top-k breaks ties the other way).
fn route(scores: &[f32], bias: &[f32]) -> Result<([u32; TOP], [f32; TOP])> {
    ensure!(
        scores.len() == EXPERTS && bias.len() == EXPERTS,
        "expected 512 router scores and biases"
    );
    let mut ranked = [(0f32, 0u32); EXPERTS];
    for (i, entry) in ranked.iter_mut().enumerate() {
        let key = scores[i] + bias[i];
        ensure!(
            (0.0..=1.0).contains(&scores[i]) && key.is_finite(),
            "invalid router score"
        );
        *entry = (key, i as u32);
    }
    let order = |a: &(f32, u32), b: &(f32, u32)| {
        b.0.partial_cmp(&a.0)
            .expect("finite scores")
            .then(a.1.cmp(&b.1))
    };
    ranked.select_nth_unstable_by(TOP, order);
    ranked[..TOP].sort_unstable_by(order);
    let ids = std::array::from_fn(|i| ranked[i].1);
    // Bias influences selection only, never the contribution.
    let values = ids.map(|id| scores[id as usize]);
    let sum = values.iter().sum::<f32>();
    ensure!(sum > 0., "zero routing mass");
    Ok((ids, values.map(|v| v / sum * 3.16)))
}

#[cfg(test)]
mod tests;

#[cfg(kani)]
#[kani::proof]
fn nemochonk_total_ram_bound() {
    let weights: u64 = kani::any();
    let positions: u32 = kani::any();
    let cap: u64 = kani::any();
    let available = bank_budget(weights, positions, cap);
    let reserved = u128::from(weights).max(4_294_967_296)
        + 1_140_850_688
        + 5_280 * (u128::from(positions) + u128::from(positions.min(4096)));
    assert_eq!(
        available.is_some(),
        positions != 0 && positions <= 1_048_576 && reserved <= 12_000_000_000
    );
    if let Some(bytes) = available {
        let total = reserved + u128::from(bytes);
        assert!(bytes <= cap && total <= 12_000_000_000);
        assert!(bytes == cap || total == 12_000_000_000);
        kani::cover!(positions == 131072 && bytes == 5_850_494_976);
        kani::cover!(bytes == cap && total < 12_000_000_000 && weights > RESIDENT_FLOOR);
    }
    kani::cover!(weights == u64::MAX && available.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn nemochonk_page_bounds() {
    let context: u32 = kani::any();
    let used: u32 = kani::any();
    let rows: u32 = kani::any();
    let end = append_end(context, used, rows);
    let sum = u64::from(used) + u64::from(rows);
    assert_eq!(
        end.is_some(),
        context <= 1_048_576 && (1..=4096).contains(&rows) && sum <= u64::from(context)
    );
    if let Some(end) = end {
        assert_eq!(u64::from(end), sum);
        assert!((end - 1) / PAGE <= used / PAGE + 1);
        assert!(used % PAGE + rows.min(PAGE - used % PAGE) <= PAGE);
        kani::cover!(used == 4095 && rows == 2);
        kani::cover!(end == 131072);
    }
    kani::cover!(used == u32::MAX && end.is_none());
}

#[cfg(kani)]
#[kani::proof]
fn nemochonk_add_slot() {
    let budget: u64 = kani::any();
    let count: u64 = kani::any();
    let bytes: u64 = kani::any();
    let (mut spare, mut slots) = (budget, count);
    let ok = add_slot(&mut spare, &mut slots, bytes);
    assert_eq!(ok, count < 512 && bytes <= budget);
    if ok {
        assert!(slots == count + 1 && slots <= 512);
        assert!(u128::from(spare) + u128::from(bytes) == u128::from(budget));
        kani::cover!(slots == 512 && spare == 0 && bytes > 0);
    } else {
        assert_eq!((spare, slots), (budget, count));
        kani::cover!(count < 512 && budget < bytes);
        kani::cover!(count == 512 && budget >= bytes);
    }
}

#[cfg(any(kani, all(feature = "mlx", feature = "chat")))]
include!("nemochonk/bounds.rs");
