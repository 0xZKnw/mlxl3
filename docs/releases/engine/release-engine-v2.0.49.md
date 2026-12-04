# MLXL3 Engine 2.0.49

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4 now runs with an EXL3 6-bit Engram table (0xzknw's 2.46 bpw build, 30 GB instead of 56 GB), and Agent mode keeps Qwen4's thinking in its thinking block.**

## New

### Qwen4 checkpoints with a trellis Engram table

[0xzknw/Qwen4-35B-A3B-EXL3-2.46bpw](https://huggingface.co/0xzknw/Qwen4-35B-A3B-EXL3-2.46bpw) stores its n-gram table in ExLlamaV3's `exl3_ngram_trellis` format: 6 bits per value, 15.68 GB instead of 40.96 GB in BF16. The engine now reads it:

- **Format.** Each row stores an f16 scale, then a ring of trellis bits decoded with the `mul1` codebook, plus a per-head bias. The bits per value and the row width come from the files. The reader already used for Flash Next handled only 4 bits and rows of 160.
- **Loading.** The table is read even when `model.safetensors.index.json` does not list it.
- **Unchanged:** BF16 tables, such as SourceHat's, use the same path as before.

## Fixes

### Qwen4 in Agent mode

- **Thinking stayed out of its block.** Desktop sends an earlier turn back as the engine generated it (`thinking</think>answer`). The Qwen4 and Qwen3.8 templates read thinking only from `reasoning_content`, so that turn was rendered after an empty think block. The model then copied the pattern: it closed its thinking at once and reasoned in its answer.
  - The engine now splits such a turn into `reasoning_content` and `content` before rendering.
  - This applies only to templates that read `reasoning_content` and do not split `</think>` themselves. Other templates (LFM, Qwen3.5 and those without `reasoning_content`) render exactly as before.
- **Calls written after text were shown, not run.** Qwen4 writes its text, then `<tool_call>` right after it. The answer now shows the text, and the calls run.

## Verification and limits

Details: `opti.md`, entries `ENGINE-2026-12-04-QWEN4-NGRAM-TRELLIS` and `FIX-2026-12-04-QWEN4-AGENT`.

- **Trellis table, correctness before speed:**
  - 160 real rows of the 2.46 bpw table, from 5 of its 128 shards, are bit-identical to ExLlamaV3's `ngram_codec.dequant_rows` (PyTorch CPU);
  - parallel prompt reads equal serial reads;
  - a property test checks every state against the trellis shift rule at 1, 2, 3, 4, 6 and 8 bits. At 4 bits and rows of 160, the new reader equals the Flash Next reader;
  - a temporary mutant that drops the head bias fails the oracle test.
- **Real model, 2.46 bpw, real bridge and server, sampled (temperature 1, top-k 20, top-p 0.95), release-mode binary of this source:**
  - loaded in 3.8 s;
  - at `reasoning_effort` none, low, high and xhigh, every answer was correct and stopped on its own. Thinking stayed in the reasoning phase, with none for `none`;
  - a client tool `get_weather` came back as `finish_reason: tool_calls` with `{"city":"Paris"}`;
  - decoding ran at 30–32 tok/s on these short answers (16–29 tokens). This is a smoke test, not a benchmark.
- **Agent mode:**
  - deterministic tests:
    - the real Qwen4 template renders a raw earlier turn exactly like the same turn already split;
    - the Qwen3.8 framing is covered too;
    - templates that split `</think>` themselves are left alone;
    - the Qwen4 call filter is checked at every chunk boundary and is in the parser fuzz list.
  - temporary mutants of the split and of the call cut were caught;
  - on the real model, a second turn with a raw earlier turn and client tools gave thinking in its block and a `list_files` call: 3 of 3 runs with SourceHat 2.0 bpw, 2 of 2 with 0xzknw 2.46 bpw;
  - **limit:** engine 2.0.48 also passed this short scenario (2 of 2), so it does not reproduce the user's failure. The fix is shown at the level of the rendered prompt.
- **Checks on this source:**
  - `cargo test --no-default-features --features chat` (library): 699 passed, 0 failed, 16 ignored, before the trellis change;
  - with `mlx,chat`: `checkpoint::`, `convert_qwen_flash::`, `hub::`, `tokenizer::` and `tool_call::`: 89 passed, 0 failed, 7 ignored (they need an Apple GPU or a model file). The trellis oracle test, ignored by default, ran on its own and passed;
  - `cargo clippy -D warnings` for `chat` (all targets) and `mlx,chat` (lib, tests, bins), and `cargo fmt --check`: clean;
  - `cargo check` of the Windows Tauri app: clean.
- **Not run or not verified:**
  - Kani;
  - long prefill, long context, memory and quality of the 2.46 bpw build in this engine;
  - the user's own Agent conversation replayed in the app.
- **CI:** the `Native Rust checks` and `Regression checks` workflows were already failing on `main` before this release, with the same jobs:
  - a direct-metal build error (E0061);
  - Kani contracts (a missing `base64` crate);
  - a Python Kani CI test;
  - an environment inventory check.

  This release does not fix them.

## Artifacts

- Source: [`3a8caeb88`](https://github.com/0xZKnw/mlxl3/commit/3a8caeb88bf99956163a1e35d7844a638390f287) (tag `engine-v2.0.49`).
- `MLXL3-Engine-v2.0.49-arm64.tar.gz`: 69,727,351 bytes, SHA-256 `f944bacf3b984789b4b58d1cc0b88fbbdd147be7503fff81c4603e655cd7b285`.
- `MLXL3-Engine-v2.0.49-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,372,096 bytes, SHA-256 `f34f544f44b387882c68a84ea8255bb3956b17dc75d0f09b160e05bead963062`;
  - `runtime-info`: 2.0.49, commit `3a8caeb88bf9`, bridge protocol 1, MLX and chat enabled;
  - the binary is identical to the runtime bundled in Desktop 2.5.5.
- **Smoke test on this binary** (0xzknw Qwen4 2.46 bpw at `92e141bb`, from its installed folder, real bridge and server, sampled):
  - loaded in 4.5 s;
  - none, low, high and xhigh answered correctly (391, 42), with thinking in the reasoning phase;
  - `get_weather` came back as a tool call;
  - Agent mode, 2 of 2 runs passed. One run wrote "Je regarde." and then a call: the text was shown without markers and the `list_files` call ran.

## Acknowledgements

- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the n-gram trellis codec used as the oracle.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for their Qwen4 EXL3 build and the Jinja chat template.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the 2.46 bpw conversion and the maintainer work on this release.
