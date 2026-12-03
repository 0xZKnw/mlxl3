# MLXL3 Engine 2.0.46

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **MiniCPM5 now stays near 10.7 GB at 16k tokens instead of 18.4 GB, resumes long conversations from its prompt cache, and samples about 14 % faster with the default thinking settings. The local servers are hardened and chat templates get an execution budget.**

## New

### MiniCPM5: memory, prompt cache and sampling

- **Bounded memory as the context grows.** MiniCPM5 was the only model without a limit on MLX's allocator cache. MLX therefore kept every freed buffer: the K/V buffers replaced every 256 positions and the prefill intermediates. MiniCPM5 now uses the same 512 MiB limit as the other models. `MLXL3_ALLOCATOR_CACHE_MIB` still overrides it.
- **Prompt cache.** A follow-up turn resumes the K/V cache of the previous turn instead of prefilling the whole conversation again.
  - Resuming takes no copy and no extra memory: each layer is moved back to the last 256-aligned position of the shared prefix, inside its existing buffers.
  - The answer generated in the previous turn is not reused; it is prefilled again with the new message.
  - `MLXL3_MINICPM5_PROMPT_CACHE=0` turns it off.
- **Faster top-p sampling (every model).** With top-k off (top-k 0) and top-p below 1, the sampler sorted the whole vocabulary on every token (130,560 entries for MiniCPM5). It now finds the nucleus by partial selection and sorts only that prefix. The tokens kept, their order, their weights and the total are identical to the bit. This is the setting of MiniCPM5's default **Thinking · general** preset (temperature 1.0, top-p 0.95).

### Security

- **HTTP/1 only.** The OpenAI server (`mlxl3 serve`) and the decision API were built with all of `hyper`'s features. They therefore also accepted cleartext HTTP/2 (h2c), whose connections skipped the header deadline and stayed open before any key check. Both servers now speak HTTP/1 only, and `h2 0.3.27` (RUSTSEC-2026-0258) leaves the build. Ordinary OpenAI, Ollama and Anthropic clients use HTTP/1.1 and are not affected.
- **Chat-template budget.** The chat template comes from the downloaded checkpoint. A hostile template with nested loops could keep the engine busy on every request. Each render now runs with a budget of 50 M template instructions. Real templates (Qwen3.8, Inkling 2, MiniCPM5, LFM2.5, LFM3) render 4,001 messages and 128 tools in 400k–600k instructions, about 80× below the budget.
- **Dependencies.**
  - `tokio` 1.50.0 → 1.54.1 (RUSTSEC-2026-0386).
  - `rustix` 1.1.4 → 1.1.6 (RUSTSEC-2026-0486).
  - The yanked `pin-project-lite` 0.2.17 → 0.2.19.
- **Parser fuzzing.** A deterministic fuzz test now covers the tool-call parsers, stop sequences and structured-output schemas, with 20,000 cases per parser. It adds no fix, only a regression guard.

### Diagnostics

- **Inherited overrides are named.** The engine reads several hundred `MLXL3_*` variables, and one left set in a shell silently changes the code path. When the bridge starts, it writes on stderr the names (never the values) of the inherited `MLXL3_*` variables, except those the apps set themselves. The Desktop app keeps that stderr tail in its failure reports.
- `docs/env-variables.md` lists every variable and where it is read (464 variables: 331 read by production code, 133 only by tests). CI fails when the list is stale.

## Performance

MiniCPM5-15B-A2.5B, EXL3 4.55 bpw, Apple M5 (24 GB), on AC power.

**Memory**, `mlxl3 run`, greedy, 64 tokens, one run per point:

| Prompt | Peak footprint, 2.0.45 | Peak footprint, 2.0.46 | Prefill / decode, 2.0.46 |
| --- | --- | --- | --- |
| 2,010 tokens | 10.53 GB | 10.22 GB | 593.6 / 35.4 tok/s |
| 8,010 tokens | 13.84 GB | 10.46 GB | 679.7 / 39.8 tok/s |
| 16,010 tokens | 18.39 GB | **10.71 GB** | 618.0 / 34.3 tok/s |

The generated text is identical to 2.0.45 on the three prompts. With a single run per point, the speeds are indicative.

**Second turn of a conversation**, through the bridge used by Desktop, greedy. Turn 1 is a long prompt; turn 2 is the same history, the answer and a short question. Each arm used a fresh bridge, comparing the cache on against `MLXL3_MINICPM5_PROMPT_CACHE=0`:

| Turn 2 | Prefill, cache off | Prefill, cache on |
| --- | --- | --- |
| 8,072 tokens | 12.33 s | **1.32 s** |
| 16,072 tokens (2 runs, alternated) | 26.63 s, 26.37 s | **1.38 s, 0.46 s** |

The generated tokens are identical with and without the cache (same token hash in every run).

**Sampling**, through the bridge, Thinking preset (temperature 1.0, top-p 0.95, top-k 0), seed 42, 384 tokens, two prompts (French, English), order A/B/B/A:

| | Decode |
| --- | --- |
| Before | 37.88 / 40.21 / 37.51 / 36.84 tok/s (mean 38.1) |
| After | 44.39 / 44.25 / 41.99 / 42.80 tok/s (mean **43.4**, ≈ +14 %) |

The tokens drawn are identical before and after for each prompt. The nucleus step alone goes from 3.2–4.1 ms to 0.19–0.23 ms per token on real chat rows.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.5.2](https://github.com/0xZKnw/mlxl3/releases/tag/v2.5.2) bundles this engine.

- A client that opened cleartext HTTP/2 (h2c prior knowledge) against `mlxl3 serve` is now refused.
- A chat template that exceeds the instruction budget fails with an error instead of running indefinitely.

## Verification and limits

Details: `opti.md`, entries `SPEED-2026-12-03-MCPM5-MEM-P0`, `SPEED-2026-12-03-MCPM5-MEM-P1`, `SPEED-2026-12-03-MCPM5-PC` and `SPEED-2026-12-03-SAMPLER-TOPP`.

- **Prompt cache, bit for bit.** A GPU test compares a cold 700-token prefill with a 600-token prefill, 5 decoded tokens, a resume at position 512 and the rest of the prompt. Logits and K/V are identical to the bit. A resume from an old cache (after a reset), past the end of the cache or at offset 0 is refused. Two deliberate mutations (K/V views not moved back; a rewind that keeps every row) make the test fail.
- **Top-p, bit for bit.** The new nucleus is compared with the previous full sort on 3,000 deterministic cases (1 to 5,000 candidates, forced ties, zero weights, top-p from 0 to 1) and on 200 rows with −∞ across 4 temperatures × 4 top-p values. Kept tokens and the bits of every weight and of the total match. A comparator without the token tie-break is caught.
- **Security changes.**
  - `cleartext_http2_prior_knowledge_is_refused` fails on the previous `Cargo.toml`.
  - `a_hostile_chat_template_runs_out_of_fuel` was still running after 60 s without the budget.
  - `cargo audit`: no known vulnerability left in the engine (`paste` is only unmaintained).
- **Test suites** on the merged source (`--no-default-features --features mlx,chat`):
  - `cargo test`: 778 + 109 + 73 + 17 + 1 passed, 0 failed. 419 + 18 + 3 tests are ignored: they need an Apple GPU and local checkpoints.
  - The MiniCPM5 GPU tests (serial, batched, prompt-cache resume) pass when selected explicitly.
  - `cargo clippy --all-targets -D warnings` and `cargo fmt --check` are clean.
- **Not verified:**
  - The prompt cache and the faster sampling were not driven through the Desktop app itself, only through the engine's bridge.
  - On very flat probability rows (tens of thousands of tokens in the nucleus), the nucleus step is about 1 ms slower than the full sort.
  - The memory figures come from one run per prompt.
  - Kani was not run for these changes.

## Artifacts

- Source: [`f2783fcdd`](https://github.com/0xZKnw/mlxl3/commit/f2783fcdd73a27534d9b215b4dd82e43ab54320f) (tag `engine-v2.0.46`).
- `MLXL3-Engine-v2.0.46-arm64.tar.gz`: 69,661,957 bytes, SHA-256 `376f60923ed6323a2b480a23fe27c92cac874ad4282505543180b656b7fe4a32`.
- `MLXL3-Engine-v2.0.46-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,246,752 bytes, SHA-256 `565cb33ce56b38054eaf177c80f0e7b8fe8aabb2bc27062967d9b2692c0ff3f6`.
  - `runtime-info`: 2.0.46, commit `f2783fcdd73a`, bridge protocol 1, MLX and chat enabled.
  - The binary is identical to the runtime bundled in Desktop 2.5.2.
- Smoke test of the extracted binary, through the bridge, on the MiniCPM5 checkpoint (8,072-token second turn, greedy): prefill 0.92 s with the prompt cache against 13.08 s without it, same token hash, footprint 10.19 GB. The Desktop check suite was running on the same machine at the time.
- CI: when this was written, the GitHub runs of the merge commits on `main` were still queued; no CI result is claimed here.

## Acknowledgements

- [OpenBMB](https://huggingface.co/openbmb) for MiniCPM5-15B-A2.5B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx); [hyper](https://hyper.rs), [tokio](https://tokio.rs) and [minijinja](https://github.com/mitsuhiko/minijinja), whose HTTP/1-only build and instruction budget made the hardening small; the [RustSec](https://rustsec.org) advisory database.
- [0xZKnw](https://github.com/0xZKnw) for the MiniCPM5 memory report and the pull requests [#258](https://github.com/0xZKnw/mlxl3/pull/258), [#259](https://github.com/0xZKnw/mlxl3/pull/259) and [#260](https://github.com/0xZKnw/mlxl3/pull/260).
