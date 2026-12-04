# MLXL3 Engine 2.0.48

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4-35B-A3B (`qwen4_moe`) now runs natively, with its experts in memory and its 41 GB Engram n-gram table read from the SSD.**

## New

### Qwen4 MoE support

The engine loads `qwen4_moe` checkpoints, such as [SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw](https://huggingface.co/SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw):

- **Architecture.** 40 layers:
  - 30 Gated DeltaNet layers with a sigmoid output gate;
  - 10 QSA attention layers with a block indexer (budget 2,048 tokens, blocks of 4);
  - 4 hyper-connection streams in F32;
  - 256 routed experts, top-8, plus a shared expert.
- **Engram.** The BF16 n-gram table (40.96 GB, 128 tensors) is never loaded into memory. Each token reads its rows from the SSD.
- **Attention.**
  - Prompt: dense causal attention while a row sees at most 512 blocks. Beyond that, a sparse mask built on the GPU.
  - Decoding: a gather of the 512 best blocks plus the recent tail.
- **Context.** Up to 262,144 tokens in one request (the model's own limit is 1,048,576).
- **Chat.** The Qwen4 chat template is used as published. Tool calls use the Qwen 3.5 format. `reasoning_effort` maps to the template's `off`, `low`, `high` and `xhigh`.
- **Not supported yet:** vision and the MTP head shipped in the repository. Both are downloaded with the weights but not loaded.

### Faster decoding and prefill for Qwen4

Three changes made during the port. Each is bit-identical to the path it replaces, checked on the real model before timing:

- **Half-precision GEMV for F32 inputs.** MLX promotes a whole F16 weight to F32 on every F32 × F16 matmul. A dedicated GEMV now reads the F16 weight directly and keeps MLX's reduction order.
- **One synchronization per decoding step.** The step no longer waits for the GPU before building the output head. The GPU also starts on layers 1–10, 11–20 and 21–30 while the next layers are built.
- **Parallel Engram reads.** Prompt chunks read their n-gram rows with 16 threads instead of one by one. Decoding still reads serially.

### Hub

- `qwen4_moe` is recognized: the model page reports the architecture as supported and estimates its K/V cache and recurrent state.
- **Index-named shards.** Some checkpoints do not name their shards `model*`. SourceHat Qwen4 uses `native-model-*`, `experts-k2-*` and `compact-k8-*`. For those, every `.safetensors` file of the folder is now downloaded when the folder has a `model.safetensors.index.json`.
  - Repositories with `model*` weights keep exactly the previous selection.
  - Sidecars (`ngram_embedding`, `mtp`, `mtp_hyper_connection_mixer_patch`) never count as weights.

## Performance

Apple M5, 24 GB, macOS 27.2. SourceHat Qwen4-35B-A3B EXL3 2.0 bpw (experts K2, linear projections and head K8). Real bridge (the process Desktop starts), greedy decoding, prompts from `benchmarks/qwen4_ar_sweep.py`, one model loaded, other apps open.

| | First port | This release |
| --- | --- | --- |
| Decoding, code prompt (256 tokens, 3 runs) | 11.5 tok/s | 26.4 / 27.4 / 26.9 / 27.6 tok/s (warmup first) |
| Prefill, 31,011-token prompt | 309 s to first token | 82.6 s (376 tok/s) |

- Prefill at 676 / 2,248 / 8,375 / 16,342 tokens: 436 / 491 / 461 / 402 tok/s. Decoding at those contexts: 22–27 tok/s.
- **Memory:** process footprint 13.2 GB after load, 13.9 GB at 31 k tokens. Peak 15.5 GB.
  - With other apps open, macOS compressed part of the process and system swap grew by about 1.3 GB.
  - Prefill figures under this pressure vary from run to run.
- **How the runs compare:** the two columns ran under different power conditions (battery for the first port, mains for this release). The decoding gain was confirmed bit for bit, A/B, inside one process. The 16 k prefill stage gain was measured with a per-stage profile: Engram 463 → 62 ms per 512-token chunk.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.5.4](https://github.com/0xZKnw/mlxl3/releases/tag/v2.5.4) bundles this engine and lists Qwen4 in its catalog.

The download is about 56 GB, with 41 GB of Engram table that stays on the SSD. Keep the model on the internal SSD: the table is read on every token.

## Verification and limits

Details: `opti.md`, entries `ENGINE-2026-12-04-QWEN4-MOE`, `SPEED-2026-12-04-QWEN4-D1`, `-D3`, `-P1` (validated) and `-D2`, `-P2` (rejected: bit-identical but no gain, code removed), and `RELEASE-2026-12-04-QWEN4-APP`.

- **Correctness before speed (real model, Apple GPU).** No reference implementation of Qwen4 was available to compare against (no ExLlamaV3 oracle on this Mac), so the port is checked against independent internal oracles:
  - QSA block scores against a host F32 reduction (≤ 1e-4 relative), the sparse mask against a host selection, and the sparse gather against masked attention;
  - a prompt in chunks of 24 + 24 tokens gives bit-identical logits to one 48-token pass; causality is exact (changing a suffix changes no earlier row);
  - token-by-token decoding against batched prefill: same top-1, KL < 0.05 (EXL3 kernels choose their algorithm by row count, so different batch widths are not bit-identical);
  - prompt and decode agree past the 512-block sparse threshold;
  - each speed change is bit-identical to the path it replaces: the GEMV against MLX on every weight shape, decoding logits with and without the pipeline over 32 steps, and Engram rows read in parallel against serial reads;
  - `qwen4_moe` suite: 9 tests passed, 6 of them on the real model.
- **Real bridge and server, sampled (temperature 1, top-k 20, top-p 0.95), release-mode binary of this source:**
  - at `reasoning_effort` none, low, high and xhigh, every answer stopped on its own before `max_tokens`. The arithmetic answers were correct. Thinking text stayed in the reasoning phase, with none at all for `none`, and no control token reached the text;
  - over the OpenAI-compatible server, a client tool `get_weather` came back as `finish_reason: tool_calls` with `{"city":"Paris"}`;
  - the hub reports the pinned SourceHat revision as one 56,005,949,086-byte variant with `qwen4_moe` supported.
- **Bug found and fixed during this check:** turning thinking off failed with the Qwen4 template ("rendering chat template"). A test with the template's real guards now covers it, and a temporary mutant without the fix fails it.
- **Checks on this source:**
  - `cargo test --no-default-features --features chat`: 877 passed, 0 failed, 22 ignored;
  - `mlx,chat`: `hub::` 44 passed, `tokenizer::` 18 passed and 6 ignored (they need an Apple GPU);
  - `cargo clippy -D warnings` for `chat` (all targets) and `mlx,chat` (lib, tests, bins), and `cargo fmt --check`: clean;
  - `scripts/check_native_coverage.py`: the MLX inventory matches. The baseline was regenerated: it was already stale on `main` for Inkling 2 files.
- **Not run or not verified:**
  - Kani was not run;
  - vision and MTP are not supported;
  - quality was not measured against a reference;
  - memory fit was measured only on a 24 GB Mac with other apps open;
  - two Flash Next GEMV checks need a Flash Next model, absent from this Mac. They cover the shared GEMV helper, which this release refactors, and were not run.

## Artifacts

- Source: [`649efb881`](https://github.com/0xZKnw/mlxl3/commit/649efb881fe2eba3c2fb8aae581dc84ef8ccc799) (tag `engine-v2.0.48`).
- `MLXL3-Engine-v2.0.48-arm64.tar.gz`: 69,717,580 bytes, SHA-256 `ff7bd9bc8f5a2706178dd81e79435397a15a7a8ddbe0e7b7daf49b4d59c7497c`.
- `MLXL3-Engine-v2.0.48-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,359,456 bytes, SHA-256 `c1cb95f1907f7d3020f9f900c188019763febab9f783605ae7e6677053fc294f`;
  - `runtime-info`: 2.0.48, commit `649efb881fe2`, bridge protocol 1, MLX and chat enabled;
  - the binary is identical to the runtime bundled in Desktop 2.5.4.
- **Smoke test on this binary** (SourceHat Qwen4 2.0 bpw, real bridge and server, sampled). It ran the same checks as above and all passed: the four reasoning levels and the `get_weather` tool call.
- CI: when this was written, the GitHub runs of `main` for this source had not finished; no CI result is claimed here.

## Acknowledgements

- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for the EXL3 conversion of Qwen4-35B-A3B used to build and check this support.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
