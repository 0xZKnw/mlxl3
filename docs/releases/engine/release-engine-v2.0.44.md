# MLXL3 Engine 2.0.44

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **`mlxl3 serve` now speaks the Anthropic and Ollama APIs and serves embeddings, and the native converter handles dense Qwen 3.5, Inkling 2 Mini experts and Qwen3.8 Flash Next experts.**

## New

### Server (`mlxl3 serve`)

- **Anthropic Messages API** (`POST /v1/messages`). Claude Code (`ANTHROPIC_BASE_URL`) and the Anthropic SDKs can talk to a local model.
  - Thinking blocks, `tool_use` / `tool_result`, Anthropic SSE events and error shapes, and the `x-api-key` header.
  - What Claude Code 2.1 sends is accepted: `output_config` (effort accepted, JSON Schema `format` supported), `thinking.display: "omitted"`, and `system` messages inside `messages`.
- **Ollama API**: `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/embed`, `/api/embeddings`, streamed as NDJSON by default.
- **Embeddings**: `/v1/embeddings` (float or base64) for [`LiquidAI/LFM2.5-Embedding-350M`](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M), loaded from its Hugging Face folder as is (bidirectional LFM2 encoder, CLS pooling, unit vectors, 512-token limit).
- **A more permissive OpenAI API**:
  - `stop` sequences end the round like an end token, so the prompt cache stays valid; the server holds back any tail that could still become a match.
  - `seed` (SplitMix64).
  - Metadata fields (`user`, `metadata`, `store`…) are ignored, and any model name is accepted.
  - A FIFO queue (16 waiting requests, 10 minutes each) replaces the immediate HTTP 429.
- **Speculation over HTTP**: `serve --mtp-head DIR --mtp-depth N` or `--dflash-draft DIR --dflash-mode N`. DFlash2 is only added to greedy requests.

### Native EXL3 converter (`mlxl3-convert`)

- **Dense Qwen 3.5** (`model_type: qwen3_5`; Qwen 3.5 / 3.6 / 3.8 dense): `capture-calibration`, `teacher-logits` and `convert-model --family qwen3_5`. The language model is quantized; the vision tower stays FP16 and the MTP head is dropped. A tied head is quantized from the embeddings as `lm_head`, as ExLlamaV3 stores it.
- **Inkling 2 Mini routed experts** (`--family inkling2_loop`), from the original ModelOpt NVFP4/MXFP8 checkpoint. Calibration rows come from the tokens actually routed to each expert; all other weights keep their source precision.
- **Qwen3.8 Flash Next routed experts** (`--family qwen4_exp`), from the original BF16 checkpoint, at 2, 4 or 6 bits with the MUL1 codebook. Experts are read one projection at a time, and the MTP draft layer is calibrated too.
- **Publishing**: `mlxl3-quantize publish` (`scripts/mlxl3_publish.py`) checks an EXL3 folder, writes a model card with the quality actually measured, and uploads it to a new or empty Hugging Face repository (private by default). `--dry-run` makes no network call.

### Engine

- Qwen 3.5 checkpoints with **tied embeddings** (0.8B, 2B, 4B) now load.
- `partial_rotary_factor` is read from `text_config.rope_parameters` when only the nested value exists (transformers 5.x configs).

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.5.0](https://github.com/0xZKnw/mlxl3/releases/tag/v2.5.0) bundles this engine.

## Verification and limits

Details: `opti.md`, entries `SERVER-2026-12-03`, `CONVERT-QWEN-20261203`, `INKLING-NATIVE-20261202`, `QWEN-FLASH-CONVERT-20261202` and `RELEASE-2026-12-03-ENGINE-2.0.44-DESKTOP-2.5.0`.

- **Server, checked on an Apple M5 (24 GB):**
  - Embeddings against `sentence-transformers` in PyTorch: minimum cosine 0.9999987 over 8 texts; `/api/embed` and base64 give the same vectors. A deliberate bug (causal instead of centred convolution) dropped it to 0.88 and failed the check.
  - Chat APIs on Qwen 3.6 35B-A3B (EXL3 2.49 bpw), 9/9: Anthropic whole, streamed and with a tool round trip; `/api/chat`; stop sequences; seeds.
  - 72 server tests on CPU, including an exhaustive stop-sequence holdback check.
- **Converter:**
  - Qwen3.5-0.8B: the engine's teacher matches an independent `mlx_lm` FP32 oracle (KL 1.0e-5). **The 4.0 bpw conversion does not yet meet the quality gates** (mean KL 0.066 vs ≤ 0.05; ΔNLL +0.109 vs ≤ 0.1, on one 473-token passage). The ExLlamaV3 conversion of the same model passes them on this engine, so the gap is in the converter.
  - Inkling 2 Mini and Qwen3.8 Flash Next: qualified on **miniature** checkpoints only (4-bit passes on both; Inkling 3⅓-bit and Flash Next 2-bit miss the fidelity threshold). Full-size quality, vision, speculation, memory and speed are not measured.
- **This release's integration:** the six pull requests were merged together with conflict resolution in the converter, Studio and capture code. On that merged source: strict Clippy for `mlx,chat` and `mlx,direct-metal,chat`; `cargo test --lib --bins` for `mlx,chat` (883 passed, 422 ignored GPU tests); converter and capture tests for `mlx,direct-metal,chat` (34 passed, 3 ignored); Studio, publishing, Kani-CI and quality Python tests (187 passed, 77 Linux-only skips). The eight new Kani proofs passed in each pull request's CI; Kani was not rerun locally.
- **Not verified:**
  - Claude Code end to end: it connects and its requests are accepted, but no full session completed (a long thinking turn hit Claude Code's 10-minute limit on a busy machine, then cancellation failed to drain twice).
  - MTP / DFlash2 through `serve`: CPU test only, no GPU parity or speed run.
  - **Long-context decode speed through the server**: one unpaired diagnostic on a busy machine read 15.0 tok/s against 31.5 tok/s for engine 2.0.43 (11.9k-token prompt); the paired rerun was stopped. Inconclusive, not confirmed or ruled out.
  - A real Hugging Face upload, Ollama clients and the Anthropic SDK examples.

## Artifacts

- Source: [`1e0374492`](https://github.com/0xZKnw/mlxl3/commit/1e0374492) (tag `engine-v2.0.44`).
- `MLXL3-Engine-v2.0.44-arm64.tar.gz`: 69,954,835 bytes, SHA-256 `14ca969583d02e90d2bd45524391c00490139dd2a0d9d957bc8e5163616739d9`.
- `MLXL3-Engine-v2.0.44-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder: `mlxl3` passes `codesign --verify --strict`, 17,089,552 bytes, SHA-256 `e734bf7913c30d95484ccf4036d785e64b2f97f8af26f6d3c50964384f55c6b8`. `runtime-info`: 2.0.44, commit `1e0374492d92`, bridge protocol 1, MLX and chat enabled; `mlxl3 serve --help` lists `--mtp-head` and `--dflash-draft`. The binary is identical to the runtime bundled in Desktop 2.5.0.
- CI of `main` for this source was still queued when this release was published (published without waiting, at the maintainer's request).

## Acknowledgements

- [Henko (HENK0O)](https://github.com/HENK0O) for native Inkling 2 Mini ([#250](https://github.com/0xZKnw/mlxl3/pull/250)) and Qwen3.8 Flash Next ([#251](https://github.com/0xZKnw/mlxl3/pull/251)) expert conversion.
- [0xZKnw](https://github.com/0xZKnw) for the server compatibility ([#255](https://github.com/0xZKnw/mlxl3/pull/255)) and dense Qwen 3.5 conversion ([#253](https://github.com/0xZKnw/mlxl3/pull/253)) requests.
- [Liquid AI](https://huggingface.co/LiquidAI) for LFM2.5-Embedding-350M; [Qwen](https://huggingface.co/Qwen) for Qwen 3.5 and Qwen3.8 Flash Next; [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Ollama](https://github.com/ollama/ollama) and [Anthropic](https://docs.anthropic.com) for the API formats served here.
- [Apple MLX](https://github.com/ml-explore/mlx).
