# MLXL3 Engine 2.0.52

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **`mlxl3 serve` now reuses the model's prompt cache from one HTTP request to the next. Agent clients that resend the same conversation after every tool call no longer re-read it: on Qwen4 35B, a follow-up request over a 3,800-token conversation started answering in 0.6–1.3 s instead of 6.9 s, with the same text.**

## Fixed: the prompt cache over HTTP

- The bridge keeps the model state of the last prompt and resumes it when the next prompt starts with the same tokens. Through `mlxl3 serve` (OpenAI, Anthropic and Ollama APIs), every request reached the bridge under its own request id, which is also the cache's key, so the cache was **never resumed**. Coding agents send the whole conversation again after each tool call, so each step re-read the full context.
- Requests now share one cache key. The cache is still resumed only for the leading tokens that are exactly the same, so another client or another conversation reuses only what it really has in common (often the system prompt and tools).
- OpenAI responses now report the resumed tokens in `usage.prompt_tokens_details.cached_tokens`, whole and streamed (the Anthropic API already reported them as `cache_read_input_tokens`).

## Performance

turboderp's Qwen4-35B-A3B 2.65 bpw, MacBook Pro M5 (24 GB), `serve --context-length 32768`, greedy, reasoning off, one server at a time. Request A (3,803 tokens), then request B = A, its answer and a new question (3,851 tokens). Four runs in alternating order: with the cache, cold (`MLXL3_QWEN4_PROMPT_CACHE=0`), cold, with the cache.

| Request B | With the cache (2 runs) | Cold (2 runs) |
| --- | --- | --- |
| Tokens taken from the cache | 3,584 | 0 |
| Time to the first answer text | 1.27 s, 0.64 s | 6.90 s, 6.90 s |

The text of B was identical in the four runs. In Desktop's Agent mode (pi, Qwen4 with MTP), two short tasks with tool calls took 11.4 s and 5.5 s instead of 37.1 s and 24.4 s on 2.0.51 (one run each, an order of magnitude rather than a measurement).

## Verification and limits

Details: `opti.md`, entry `SPEED-2026-12-05-SERVE-PCACHE`.

- `openai` tests: a new test checks that two requests reach the bridge under the same cache key and that `cached_tokens` is reported in whole and streamed responses. Renaming the key makes it fail.
- GPU: the four-run comparison above. This is text equality on a short answer, not a logits comparison. Resuming the cache exactly is the existing contract of the Qwen4 prompt cache, validated in 2.0.50.
- Not verified: the cache over HTTP for the other model families (same code path, not run); Kani.
- After a cancelled request, the next request did not reuse the cache in one Agent trial. Not investigated.

- **Checks on this source** (CPU):
  - `cargo fmt --check`, and `cargo clippy -D warnings` for `chat` (all targets) and `mlx,chat` (lib, tests, bins): clean;
  - `cargo test --no-default-features --features chat`: lib 705 passed, 0 failed, 18 ignored; binary 76 passed, 3 ignored; the other test targets passed.

## Artifacts

- Source: [`0f24a4b30`](https://github.com/0xZKnw/mlxl3/commit/0f24a4b30e453318e7d65dcfcef9f9c3caba1bf1) (tag `engine-v2.0.52`).
- `MLXL3-Engine-v2.0.52-arm64.tar.gz`: 69,787,149 bytes, SHA-256 `4ea16f8b36f1007092b74a1c3aae7c74427f0322c5eacb8b4d4d3a8291477bf2`.
- `MLXL3-Engine-v2.0.52-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,515,216 bytes, SHA-256 `996aa9b88b614e04432c7cd9397cf572cbf29784f73b013a4dee189bb36f7099`;
  - `runtime-info`: 2.0.52, commit `0f24a4b30e45`, bridge protocol 1, MLX and chat enabled; `engine.json` names `engine-v2.0.52`;
  - the binary is identical to the runtime bundled in Desktop 2.5.8.
- GPU smoke: the binary from Desktop 2.5.8 (identical to this archive's) served pi 1.8.0 with Qwen4-35B-A3B 2.65 bpw and MTP: four turns (file creation, edit, stop, answer after the stop) passed 67 checks, and the edit turn reused 7,680 cached prompt tokens.

## Acknowledgements

- [pi](https://github.com/earendil-works/pi) by Earendil Inc. and Mario Zechner: testing Desktop's new Agent mode with it showed the missing cache reuse.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B, and [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the 2.65 bpw build.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
