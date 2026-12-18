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
mod grouped;
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
mod pipeline;

// A rejected proposal, EOS or the last available output slot ends a window.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn keep_second(remaining: usize, proposal: usize, winner: usize) -> bool {
    remaining >= 2 && proposal == winner && winner != 2
}

// Leave the final prompt token for the first vocabulary projection.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn paired_prefix(prompt: usize) -> usize {
    prompt.saturating_sub(1) & !1
}

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
pub(crate) const DRAFT_BLOCKS: usize = 320;

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn draft_token(block: u32, slot: usize) -> Option<usize> {
    if block >= 2048 || slot >= DRAFT_BLOCKS * 128 {
        return None;
    }
    Some(block as usize * 128 + slot % 128)
}

// Keep the low IDs plus the most recent distinct high blocks. Only confirmed
// tokens are observed, including prompts and the token before a bonus.
#[cfg(any(test, all(feature = "mlx", feature = "chat")))]
#[derive(Default)]
struct DraftBlocks(Vec<u32>);

#[cfg(any(test, all(feature = "mlx", feature = "chat")))]
impl DraftBlocks {
    fn observe(&mut self, token: usize) {
        let block = (token / 128) as u32;
        if block >= 256 {
            self.0.retain(|&b| b != block);
            if self.0.len() == DRAFT_BLOCKS - 256 {
                self.0.remove(0);
            }
            self.0.push(block);
        }
    }

    fn sorted(&self) -> [u32; DRAFT_BLOCKS] {
        let mut blocks = std::array::from_fn(|i| i as u32);
        let mut next = 256;
        for b in &self.0 {
            if *b >= DRAFT_BLOCKS as u32 {
                while self.0.contains(&next) {
                    next += 1;
                }
                blocks[next as usize] = *b;
                next += 1;
            }
        }
        blocks[256..].sort_unstable();
        blocks
    }
}

// Two misses in the last eight proposals end speculation for this request.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
#[derive(Default)]
struct DraftHistory(u8);

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
impl DraftHistory {
    fn record(&mut self, hit: bool) {
        self.0 = (self.0 << 1) | u8::from(!hit);
    }

    fn stop(&self) -> bool {
        self.0.count_ones() >= 2
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(11)]
fn nemo_mtp_window() {
    let remaining: usize = kani::any();
    let draft: usize = kani::any();
    let id: usize = kani::any();
    let n = 1 + usize::from(keep_second(remaining, draft, id));
    if remaining > 0 {
        assert!(n <= remaining);
    }
    if id == 2 || id != draft || remaining < 2 {
        assert_eq!(n, 1);
    } else {
        assert_eq!(n, 2);
    }
    kani::cover!(n == 2 && remaining == 2);
    kani::cover!(draft == id && id == 2 && remaining > 1);
    kani::cover!(n == 1 && draft != id && remaining > 1);
    kani::cover!(remaining == 1 && draft == id && id != 2);
    let prompt: usize = kani::any();
    let paired = paired_prefix(prompt);
    assert!(paired.is_multiple_of(2));
    if prompt != 0 {
        assert!(paired < prompt && prompt - paired <= 2);
    } else {
        assert_eq!(paired, 0);
    }
    kani::cover!(prompt == 2047 && paired == 2046);
    kani::cover!(prompt == 2046 && paired == 2044);
    let bits: u8 = kani::any();
    let hit: bool = kani::any();
    let mut history = DraftHistory(bits);
    history.record(hit);
    let misses = (bits & 127).count_ones() + u32::from(!hit);
    assert_eq!(history.stop(), misses > 1);
    kani::cover!(bits == 128 && !hit && !history.stop());
    kani::cover!(bits == 64 && !hit && history.stop());
    let block: u32 = kani::any();
    let slot: usize = kani::any();
    let token = draft_token(block, slot);
    assert_eq!(token.is_some(), block < 2048 && slot < 40960);
    if let Some(id) = token {
        assert!(id < 262144 && id / 128 == block as usize && id % 128 == slot % 128);
        kani::cover!(id == 262143 && slot == 40959);
    }
    kani::cover!(block == 2048 && slot == 0 && token.is_none());
    let first: [u32; TOP] = kani::any();
    let expert: u32 = kani::any();
    let resident: bool = kani::any();
    let read = pipeline::second_read(&first, expert, resident);
    let index: usize = kani::any();
    if read {
        assert!(expert < 512 && !resident);
        if index < TOP {
            assert_ne!(expert, first[index]);
        }
        kani::cover!(expert == 511);
    }
    kani::cover!(!read && !resident && expert == first[9] && expert < 512);
}

// Use the proposal as the incumbent, including on ties. The target's
// lowest-index tie break must hold even when the draft picked a later ID.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn verify_draft(values: &[f32], proposal: usize) -> Option<usize> {
    let mut best = proposal;
    if best >= values.len() {
        return None;
    }
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return None;
        }
        if v > values[best] || (v == values[best] && i < best) {
            best = i;
        }
    }
    Some(best)
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(5)]
fn nemo_mtp_verify() {
    let scores: [f32; 4] = kani::any();
    let draft: usize = kani::any();
    let result = verify_draft(&scores, draft);
    assert_eq!(
        result.is_some(),
        draft < 4 && scores.iter().all(|v| v.is_finite())
    );
    if let Some(id) = result {
        assert!(id < 4);
        for i in 0..4 {
            assert!(scores[id] >= scores[i]);
            assert!(i >= id || scores[i] < scores[id]);
        }
        kani::cover!(id == draft);
        kani::cover!(id == 2 && id != draft);
        kani::cover!(id < draft && scores[draft] == scores[id]);
    } else {
        kani::cover!(draft == 0 && scores[1].is_nan());
        kani::cover!(draft >= 4);
    }
}

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn rotation_grid(rows: usize, width: i32) -> Option<[i32; 3]> {
    if (!(1..=TOP).contains(&rows) && rows != 2 * TOP) || !matches!(width, 768 | 4096) {
        return None;
    }
    Some([width / 128 * 8, rows as i32, 1])
}

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn expert_words(input: i32, output: i32, bits: i32) -> Option<i32> {
    match (input, output, bits) {
        (768, 4096, 2) | (4096, 768, 1 | 2) => Some(input / 16 * (output / 16) * 8 * bits),
        _ => None,
    }
}

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn gdp_grid(shape: &[i32]) -> Option<i32> {
    // One 32-lane SIMD group owns 16 value columns for all 128 keys.
    match shape {
        [24, 128, 64] => Some(24 * 4 * 32),
        _ => None,
    }
}

// Each M5 threadgroup produces nt adjacent tiles of 16 columns. Only
// two-row projections can opt into the measured Nano geometries.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
pub(crate) fn nemo_tile(
    input: i32,
    output: i32,
    bits: usize,
    tune_pair: bool,
) -> Option<(i32, i32)> {
    if !(128..=12288).contains(&input)
        || !(128..=262144).contains(&output)
        || input % 128 != 0
        || output % 128 != 0
        || !(4..=6).contains(&bits)
    {
        return None;
    }
    let standard = if output >= 16384 { 2 } else { 4 };
    // See the two-row sweep in nemochonk-mcg-20261217, experiment 33.
    // Changing only the column partition preserves the reduction tree.
    let nt = if tune_pair {
        match (input, output, bits) {
            (3072, 1536 | 4096 | 4608 | 9216, 4)
            | (3072, 768, 5)
            | (4096, 3072, 5)
            | (3072, 262144, 6) => 1,
            (3072, 256 | 3072 | 12288, 4) | (4096 | 12288, 3072, 4) | (768 | 1536, 3072, 5) => 2,
            _ => standard,
        }
    } else {
        standard
    };
    Some((nt, output / 16 / nt * 256))
}
#[cfg(all(feature = "mlx", feature = "chat"))]
pub use generate::{TextModel, generate};

pub const TEXT_CONTEXT: usize = 131_072;
pub const MTP_CONTEXT: usize = 2048;

/// Desktop uses -1 for the remaining context, and permits a shorter reply
/// when the requested budget exceeds the available positions.
pub fn reply_budget(limit: usize, prompt: usize, requested: i64) -> Option<usize> {
    if limit > TEXT_CONTEXT || prompt == 0 || prompt >= limit {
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
        limit <= TEXT_CONTEXT && prompt > 0 && prompt < limit && (requested == -1 || requested > 0)
    );
    if let Some(n) = budget {
        assert!(text_context(prompt, n) && prompt + n <= limit);
        assert!(requested == -1 || n as i64 <= requested);
        kani::cover!(requested == -1 && prompt + n == TEXT_CONTEXT);
        kani::cover!(requested > n as i64 && prompt + n == limit);
    }
}
#[cfg(all(feature = "chat", any(test, feature = "mlx")))]
mod tekken;
pub mod tools;

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn text_context(prompt: usize, output: usize) -> bool {
    prompt > 0 && prompt < TEXT_CONTEXT && output > 0 && output <= TEXT_CONTEXT - prompt
}

#[cfg(kani)]
#[kani::proof]
fn nemo_causal_budget() {
    let prompt: usize = kani::any();
    let output: usize = kani::any();
    let ok = text_context(prompt, output);
    assert_eq!(
        ok,
        prompt != 0 && output != 0 && (prompt as u128 + output as u128) <= TEXT_CONTEXT as u128
    );
    kani::cover!(ok && prompt + output == TEXT_CONTEXT);
    kani::cover!(!ok && prompt == usize::MAX);
}

const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const EXPERTS: usize = 512;
const TOP: usize = 10;
const LATENT: usize = 768;
const INNER: usize = 4096;
const HIDDEN: usize = 3072;

#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
mod decode_budget {
    use super::TOP;
    pub(super) const PROCESS_LIMIT: u64 = super::RAM_BYTES;
    // Two trellises, plus one 16 KiB allocation allowance per scale vector.
    pub(super) const SMALL: u64 = 3 * 393_216 + 4 * 16_384;
    pub(super) const LARGE: u64 = SMALL + 393_216;
    pub(super) const LAYER_MAX: u64 = 192 << 20;
    pub(super) const SLOTS: usize = (LAYER_MAX / SMALL) as usize;

    pub(super) fn layer_limit(resident: u64) -> Option<u64> {
        // Index and KV at 128k, one shared tail per layer, the short dense
        // prefix, and 1.5 GiB for GDP, MLX, scratch, reads and process overhead.
        let history = (super::TEXT_CONTEXT as u64 + 8192) * super::ATTENTION_PER_TOKEN;
        let spare = PROCESS_LIMIT
            .checked_sub(resident.max(3 << 30))?
            .checked_sub(history + (1536 << 20) + (32 << 20))?;
        let bytes = (spare / 28).min(LAYER_MAX);
        (bytes >= TOP as u64 * LARGE).then_some(bytes)
    }

    // Both intervals must be in the same shard (checked by the caller).
    pub(super) fn adjacent(start: u64, bytes: u64, next: u64) -> bool {
        bytes != 0 && start.checked_add(bytes) == Some(next)
    }

    // Both MCG trellis sizes have an integral number of 16 KiB pages per
    // half. Leave scales and batches with enough large reads intact.
    pub(super) fn split_at(misses: usize, bytes: usize) -> Option<usize> {
        ((1..=2).contains(&misses) && matches!(bytes, 1_179_648 | 1_572_864)).then_some(bytes / 2)
    }

    pub(super) fn row_offset(base: u64, token: usize, element: usize) -> Option<u64> {
        if token >= 262_144 || !matches!(element, 2 | 4) {
            return None;
        }
        let width = 3072 * element as u64;
        let start = base.checked_add(token as u64 * width)?;
        start.checked_add(width)?;
        Some(start)
    }
}

// On the measured M5, 32 slots avoided compression and won the short
// decode comparisons. Larger caches remain selectable for higher reuse.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn default_expert_slots(m5: bool, memory_bytes: Option<u64>) -> Option<usize> {
    (m5 && memory_bytes.is_some_and(|bytes| bytes >= 24 << 30)).then_some(32)
}

// Keep the entire current cohort. The remainder is the most recently used
// subset of the previous cohort, after extracting all hits.
#[cfg(any(test, kani, all(feature = "mlx", feature = "chat")))]
fn retain_experts(capacity: usize, old: usize, hits: usize) -> Option<usize> {
    if !(TOP..=decode_budget::SLOTS).contains(&capacity)
        || old > capacity
        || hits > TOP
        || hits > old
    {
        return None;
    }
    Some((old - hits).min(capacity - TOP))
}

#[cfg(kani)]
#[kani::proof]
fn nemo_expert_capacity() {
    use decode_budget::*;
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let bits: i32 = kani::any();
    if let Some(words) = expert_words(input, output, bits) {
        assert!(bits == 1 || bits == 2);
        assert_eq!(words * 4, if bits == 1 { 393216 } else { 786432 });
        let tile: i32 = kani::any();
        if (0..input / 16 * (output / 16)).contains(&tile) {
            let last = tile * (8 * bits) + (8 * bits - 1);
            assert!(last >= 0 && last < words);
            kani::cover!(last == words - 1 && bits == 1);
            kani::cover!(last == words - 1 && bits == 2);
        }
    }
    let rows: usize = kani::any();
    let width: i32 = kani::any();
    if let Some([threads, n, z]) = rotation_grid(rows, width) {
        assert!(((1..=10).contains(&n) || n == 20) && n as usize == rows && z == 1);
        assert!(threads > 0 && threads % 8 == 0 && threads / 8 * 128 == width);
        assert_eq!(
            (n - 1) * width + (threads / 8 - 1) * 128 + 7 * 16 + 15,
            n * width - 1
        );
        kani::cover!(n == 10 && width == 4096);
        kani::cover!(n == 1 && width == 768);
        kani::cover!(n == 20 && width == 768);
        kani::cover!(n == 20 && width == 4096);
    } else {
        assert!(rows == 0 || (rows > 10 && rows != 20) || !matches!(width, 768 | 4096));
    }
    let plan: pipeline::Pipeline = kani::any();
    use pipeline::Pipeline;
    if let Some(selected) = plan.for_budget() {
        assert!(!selected.adaptive() && !selected.ahead() && !selected.overlap());
        assert_eq!(selected.submit_early(true), plan == Pipeline::Scheduled);
        kani::cover!(selected == Pipeline::ScheduledBudget);
        kani::cover!(selected == Pipeline::Off);
    } else {
        assert!(!matches!(plan, Pipeline::Off | Pipeline::Scheduled));
    }
    let grouped: bool = kani::any();
    if plan.submit_early(grouped) {
        assert!(grouped && !plan.ahead());
        assert_eq!(plan.adaptive(), plan != Pipeline::ScheduledBudget);
        assert_eq!(plan.overlap(), plan == pipeline::Pipeline::Concurrent);
        kani::cover!(plan == pipeline::Pipeline::Concurrent);
        kani::cover!(plan == pipeline::Pipeline::Scheduled);
    } else {
        assert!(
            !grouped
                || !matches!(
                    plan,
                    Pipeline::Scheduled | Pipeline::ScheduledBudget | Pipeline::Concurrent
                )
        );
        kani::cover!(plan == pipeline::Pipeline::Scheduled && !grouped);
    }
    let shape: [i32; 3] = kani::any();
    if let Some(grid) = gdp_grid(&shape) {
        assert_eq!(shape, [24, 128, 64]);
        let tid: u32 = kani::any();
        let i: u32 = kani::any();
        if tid < grid as u32 && i < 16 {
            let head = tid / 128;
            let col = (tid / 32 % 4) * 16 + (tid % 4) * 4;
            let row = (tid % 32 / 4) * 4 + (i / 4) * 32 + i % 4;
            assert!(head < 24 && col + 3 < 64 && row < 128);
            assert!((head * 128 + row) * 64 + col + 3 < 24 * 128 * 64);
            kani::cover!(head == 23 && row == 127 && col == 60);
        }
    } else {
        assert_ne!(shape, [24, 128, 64]);
        kani::cover!(shape[0] == 0);
    }
    let input: i32 = kani::any();
    let output: i32 = kani::any();
    let bits: usize = kani::any();
    let tune_pair: bool = kani::any();
    if let Some((nt, grid)) = nemo_tile(input, output, bits, tune_pair) {
        assert!(grid > 0 && grid % 256 == 0 && matches!(nt, 1 | 2 | 4));
        if !tune_pair {
            assert_eq!(nt, if output >= 16384 { 2 } else { 4 });
        }
        assert!(nt * 16 * 2 <= 256);
        assert_eq!(grid / 256 * nt * 16, output);
        assert!(input / 128 * 8 > 0 && output / 128 * 8 > 0);
        assert!(input / 16 * (output / 16) * 8 * (bits as i32) > 0);
        kani::cover!(input == 3072 && output == 262144 && bits == 6 && nt == 1);
        kani::cover!(input == 768 && output == 3072 && bits == 5 && nt == 2);
        kani::cover!(!tune_pair && nt == 4);
        kani::cover!(tune_pair && nt == 4);
    }
    let reused: usize = kani::any();
    let adaptive = pipeline::capacity(reused);
    assert!((24..=96).contains(&adaptive));
    assert!(adaptive >= TOP && adaptive <= SLOTS);
    assert!(adaptive as u64 * LARGE * 28 <= 4_404_019_200);
    kani::cover!(adaptive == 24);
    kani::cover!(adaptive == 96);
    let hot: usize = kani::any();
    let cold: usize = kani::any();
    if pipeline::can_overlap(hot, cold) {
        assert!(hot >= 2 && cold >= 2 && hot + cold == TOP);
        kani::cover!(hot == 8);
        kani::cover!(cold == 8);
    }
    let resident: u64 = kani::any();
    let reserved = u128::from(resident).max(3_221_225_472) + 2379481088;
    let limit = layer_limit(resident);
    assert_eq!(
        limit.is_some(),
        reserved + 28 * 10 * 1_638_400 <= 12_000_000_000
    );
    if let Some(b) = limit {
        assert!(reserved + 28 * u128::from(b) <= 12_000_000_000);
        assert!(b >= 10 * LARGE && b <= LAYER_MAX);
        kani::cover!(b == LAYER_MAX);
        kani::cover!(b == 10 * LARGE);
    }
    kani::cover!(resident == u64::MAX && limit.is_none());
    let base: u64 = kani::any();
    let len: u64 = kani::any();
    let next: u64 = kani::any();
    assert_eq!(adjacent(base, len, next), next > base && next - base == len);
    kani::cover!(adjacent(base, len, next) && len == 786432);
    kani::cover!(base == u64::MAX && len == 1 && !adjacent(base, len, next));
    let misses: usize = kani::any();
    let size: usize = kani::any();
    let cut = split_at(misses, size);
    assert_eq!(
        cut.is_some(),
        (misses == 1 || misses == 2) && (size == 72 * 16384 || size == 96 * 16384)
    );
    if let Some(mid) = cut {
        assert!(mid > 0 && mid < size && mid % 16384 == 0 && mid + mid == size);
        if let Some(end) = base.checked_add(size as u64) {
            assert_eq!(base + mid as u64 + (size - mid) as u64, end);
        }
        kani::cover!(misses == 1 && mid == 589824);
        kani::cover!(misses == 2 && mid == 786432);
    }
    kani::cover!(misses == 3 && size == 1572864 && cut.is_none());
    let token: usize = kani::any();
    let element: usize = kani::any();
    if let Some(start) = row_offset(base, token, element) {
        assert!(token < 262144 && (element == 2 || element == 4));
        let width = 3072 * element as u64;
        assert_eq!(start - base, token as u64 * width);
        assert!(u128::from(start + width) <= u128::from(base) + 262144 * u128::from(width));
        kani::cover!(token == 262143 && element == 2);
    }
    let m5: bool = kani::any();
    let bytes: Option<u64> = kani::any();
    let slots = default_expert_slots(m5, bytes);
    let packed: usize = kani::any();
    let manual: bool = kani::any();
    let tuned = pipeline::m5_defaults(slots == Some(32), packed, manual);
    assert_eq!(
        tuned,
        m5 && bytes.unwrap_or(0) >= 24 << 30 && packed == 28 && !manual
    );
    kani::cover!(tuned && bytes == Some(24 << 30));
    kani::cover!(!tuned && slots == Some(32) && packed == 28 && manual);
    kani::cover!(!tuned && slots == Some(32) && packed == 27 && !manual);
    assert_eq!(
        slots.is_some(),
        m5 && bytes.unwrap_or(0) / 1_073_741_824 >= 24
    );
    if let Some(cap) = slots {
        assert!(cap == 32 && retain_experts(cap, cap, 0) == Some(22));
        kani::cover!(bytes == Some(25_769_803_776));
    }
    kani::cover!(slots.is_none() && m5 && bytes.is_none());
    kani::cover!(slots.is_none() && !m5 && bytes == Some(u64::MAX));
    let capacity: usize = kani::any();
    let old: usize = kani::any();
    let hits: usize = kani::any();
    let keep = retain_experts(capacity, old, hits);
    assert_eq!(
        keep.is_some(),
        capacity >= 10 && capacity <= 161 && old <= capacity && hits <= old && hits <= 10
    );
    if let Some(n) = keep {
        assert!(n + hits <= old && n + TOP <= capacity);
        assert!(n + hits == old || n + TOP == capacity);
        assert!((n + TOP) as u64 * SMALL <= LAYER_MAX);
        kani::cover!(n == 0 && hits == 10);
        kani::cover!(n == 151 && hits == 0);
    }
    kani::cover!(keep.is_none() && capacity == usize::MAX);
}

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
