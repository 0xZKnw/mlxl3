# MLXL3 Engine 2.0.53

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Faster MTP drafts and about 2 GB less memory for Qwen4-35B-A3B, and `mlxl3 serve` now streams tool calls while the model writes them, so a long write call no longer leaves a client waiting on a silent connection.**

## Performance: Qwen4 MTP and memory

- **Faster drafts.** The MTP draft chain stays on the GPU and is read back once per cycle instead of once per level. Drafts are scored by a compact affine Q4 projection of the EXL3 `lm_head` (79,616 rows), built on first use in the managed drafts folder (`MLXL3_QWEN4_MTP_COMPACT=0` keeps the full head). Accepted rows are appended to the head cache in one call.
- **Less memory.** Token embedding rows are read from the checkpoint on demand instead of keeping the decoded table (about 1 GB) resident (`MLXL3_QWEN4_EMBED_LAZY=0` restores it). The allocator cache is trimmed after prompt chunks and K/V growth (`MLXL3_QWEN4_CACHE_TRIM`), and long masked prefill attention is sliced (`MLXL3_QWEN4_QSA_SLICE_MIB`).
- **Opt-in, off by default:** confidence truncation of the verified width (`MLXL3_QWEN4_MTP_EVICT=1`) and prompt lookup for Qwen4 (`MLXL3_MTP_LOOKUP=1`).
- The tokens kept always come from the model's own logits: the draft changes how many are accepted, never the output.

turboderp's Qwen4-35B-A3B 2.65 bpw, MacBook Pro M5 (24 GB), bridge bench, 256 tokens, 2 repeats per pass, passes in the order A B B A on the same binary (A = memory changes on, B = `MLXL3_QWEN4_EMBED_LAZY=0 MLXL3_QWEN4_CACHE_TRIM=0`), greedy:

| tok/s | 1A | 2B | 3B | 4A |
| --- | --- | --- | --- | --- |
| AR | 34.12 | 34.95 | 34.98 | 34.81 |
| MTP depth 1 | 43.90 | 45.84 | 45.93 | 45.92 |
| MTP depth 2 | 36.69 | 38.97 | 38.69 | 38.74 |
| MTP depth 3 | 34.28 | 36.07 | 36.16 | 36.04 |
| Memory (current / peak) | 13 / 14 GB | 15 / 15 GB | 15 / 15 GB | 13 / 14 GB |

- Before these changes, the same bench gave MTP depth 1 at 42.5 tok/s (AR 34.0): about +8 % with MTP depth 1. The first pass is slower in every series (warm-up); the warm passes 3B and 4A match.
- The greedy output was identical (same hash) in every pass, and equal to AR. Sampled MTP depth 1 is about 41.3 tok/s in both modes.
- One series of four passes; memory from `footprint`, rounded to 1 GB.

## Fixed: tool calls over `mlxl3 serve`

- The engine sends a tool call once the model has finished it. A model writing a large file through a `write` call could keep the HTTP stream silent for several minutes, and Desktop's Agent mode (pi) cut such a request after 10 minutes ("The operation timed out.") without showing or running the call.
- **OpenAI streams** now announce the first call as soon as the model has written its name: `delta.tool_calls` with `index` 0, its final `id`, `type` and `name`, and empty `arguments`. While the model writes the call, empty argument deltas follow as signs of life. At the end, the announced call gets only its `arguments`; other calls arrive whole, as before. Clients that join `tool_calls` deltas by index (the OpenAI SDKs, pi) get the same calls as before.
- While the prompt is read, OpenAI streams carry SSE comment lines (`: working`), which clients ignore. Anthropic streams carry `ping` events. Ollama streams and responses that are not streamed are unchanged.
- Supported call formats for the announcement: `<tool_call>` + `<function=NAME>` (Qwen4 and the other XML calls), `<tool_call>` + `{"name": …}` (JSON calls) and MiniCPM5. For the other formats the call arrives whole, as before.
- If the calls turn out unreadable after an announcement, the announced call closes with `{}` arguments and the reply ends normally.

## Fixed: CI

- The `direct-metal` build compiles again: the direct bridge now passes the Agent status flag and applies the request's stop sequences and seed, as the MLX bridge does.
- The API proof's build without features compiles (`base64` is no longer optional), and the Kani CI test's fake cargo reports the stub the invalid-budget proof expects.
- The Windows port ledger and the inventories are up to date.

## Verification and limits

Details: `opti.md`, entries `AGENT-2026-12-05-PI-TOOLCALL-TIMEOUT`, `ENGINE-2026-12-04-QWEN4-MTP-BOOSTS`, `ENGINE-2026-12-05-QWEN4-MTP-RAM-COMBO` and `ENGINE-2026-12-05-QWEN4-MTP-DRAFT-EMBED`.

- **Tool-call streaming:** a test drives `serve` against a fake bridge. It checks that the call is announced before its arguments, that the id is the same throughout and the name is sent once, that the joined arguments equal the call's JSON, the SSE comments, the Anthropic `ping` events, the unreadable case, and that responses which are not streamed are unchanged. Removing the announcement makes it fail. A unit test checks the name reader on every prefix of four call formats.
- **Qwen4 MTP and memory:** GPU tests `mtp_compact_scores_follow_the_full_head` (relative error 0.098 < 0.2) and `mtp_batched_extend_matches_row_extend` (9 cases, bit-identical) passed; the bench above found identical greedy output in all passes.
- **Kani:** `openai::proofs::validated_usage_respects_budget_without_total_overflow` verified locally with Kani 0.68.0 after the fix.
- **CPU checks on this source:** `cargo fmt --check`; `cargo clippy -D warnings` for `chat` (all targets) and `direct-metal,chat` (all targets); `cargo test --no-default-features --features chat` passed.
- **Not run for this release:** `clippy` for `mlx,chat`, the full Python suite (the local environment lacks a quantizer module the CI installs), and an end-to-end GPU run of the tool-call streaming with a real model. The CI of this commit is the reference for these.
- Not verified: the cause of the 10-minute cut inside pi's runtime itself (a test with 320 s of silence passed; the longer test was not run). With this release the stream is never silent, but a single model request longer than 10 minutes may still be cut if that limit is on the total time.

## Artifacts

- Source: [`f03bca63a`](https://github.com/0xZKnw/mlxl3/commit/f03bca63ad66f9188a69f319a917f6d3352c285d) (tag `engine-v2.0.53`).
- `MLXL3-Engine-v2.0.53-arm64.tar.gz`: 69,814,490 bytes, SHA-256 `29da0fa5a57fc070279974182a72f1d18c148e10a76222b87bde295cea420055`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,574,448 bytes, SHA-256 `5f6fd40d985c6475df59e12e1481baebc99ab90c453938aca5190e71d5dfb12a`;
  - `runtime-info`: 2.0.53, commit `f03bca63ad66`, bridge protocol 1, MLX and chat enabled;
  - the binary is identical to the runtime bundled in Desktop 2.5.9.

## Acknowledgements

- [pi](https://github.com/earendil-works/pi) by Earendil Inc. and Mario Zechner: Desktop's Agent mode, whose long tool calls showed the silent streams.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer, and [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the 2.65 bpw build.
- [Apple MLX](https://github.com/ml-explore/mlx), [Kani](https://github.com/model-checking/kani).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release, the Qwen4 MTP and memory changes ([#265](https://github.com/0xZKnw/mlxl3/pull/265)) and their GPU validation.
