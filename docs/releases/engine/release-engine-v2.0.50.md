# MLXL3 Engine 2.0.50

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4 now keeps a prompt cache: from the second turn of a conversation, it answers in about a second instead of re-reading the whole prompt (8.8 s → 0.73 s at 2.2k tokens, 66 s → 1.6 s at 16k). Its decoding is also 2 to 5 % faster, with the same output.**

## New: turboderp's Qwen4 EXL3 builds

turboderp's [Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) builds now load and run. Two parts of their format were missing from the engine.

- **Trellis token embeddings.** The token embedding table is stored as EXL3 trellis rows (6 bits per weight, in rotated groups of 256 with signs), not as a plain 16-bit matrix. The engine decodes it to 16 bits once, at load, on every CPU core.
- **Half-integer bitrates (K = 1.5, 2.5, 3.5).** The routed experts of the 2.65 bpw branch use ExLlamaV3's fractional trellis at 2.5 bits per weight: even positions of a tile carry 2 bits and odd positions 3 bits (mask `0xAAAA`), so a 256-weight tile holds 40 words instead of 32 or 48.
  - The expert decode kernel (per route, below 64 rows) and both segmented TensorOps prefill kernels gained a half-integer branch.
  - The width is read from the tile size, as ExLlamaV3 does, and is accepted only with the `mul1` codebook and only in routed expert banks. Other layers at a half-integer width are refused with an explicit error.
  - The integer-K kernels keep their code. On 0xzknw's 2.46 bpw build, a 160-token greedy answer is identical, token for token, between the 2.0.50 engine built before this change and after it.

**turboderp 2.65 bpw against 0xzknw's 2.46 bpw** (same engine, same bridge benchmark, greedy, one run each on a MacBook Pro M5 with 24 GB; two different quantizations, so this compares products, not an optimization):

| | 2.46 bpw | 2.65 bpw |
| --- | --- | --- |
| Decode, short prompt, 256 tokens (median of 3) | 34.8 tok/s | 33.3 tok/s |
| Decode at 2.2k / 8.4k / 16.3k tokens | 31.7 / 31.2 / 30.7 tok/s | 28.7 / 30.5 / 27.8 tok/s |
| MLX memory in use after load | 12.95 GB | 13.46 GB |
| Peak process footprint | 14.3 GB | 15.3 GB |

The 2.65 bpw build is about 4 to 9 % slower to decode and needs about 0.5 to 1 GB more memory. During its run, macOS swap grew by 0.7 GB, so the speed may be slightly understated on a 24 GB Mac.

## Performance

All numbers below: 0xzknw's Qwen4-35B-A3B EXL3 2.46 bpw (revision `92e141bb`), MacBook Pro M5 (24 GB), real bridge, greedy decoding, one run per configuration. Before = engine 2.0.49 source (`b644e6ed8`).

### Qwen4 prompt cache

Before this release, Qwen4 had no prompt cache: every request prefilled the whole conversation again, including each tool round in Agent mode.

- **What it does.** After a request, the engine keeps a position of Qwen4's live state at the last 512-token boundary of the prompt:
  - the full-attention keys and values and the indexer block keys stay where they are, and go back to that position;
  - the GatedDeltaNet and n-gram (PLE) states of that position are kept apart.
  
  The next request of the same conversation resumes from there and prefills only the new tokens (plus at most 511 already seen).
- **On by default.** `MLXL3_QWEN4_PROMPT_CACHE=0` turns it off. It is not used with Memory saver, with images, or when the conversation changes or an earlier message is edited. A reset of the model makes the kept position stale, and it is then refused.
- **Time to first token**, three turns of one conversation (a long source file, then two short follow-ups):

  | Prompt | Turn 2, before → after | Turn 3, before → after |
  | --- | --- | --- |
  | 2.2k tokens | 8.76 s → **0.73 s** | 7.08 s → **0.86 s** |
  | 8.4k tokens | 19.91 s → **0.77 s** | 20.17 s → **0.92 s** |
  | 16.3k tokens | 66.14 s → **1.63 s** | 45.96 s → **0.46 s** |

  The first turn is unchanged (it has nothing to resume). Each turn's text is identical with and without the cache.

### Qwen4 decoding

A decode step is now submitted to the GPU after the first layer and then every four layers (the schedule already used for Qwen3.6), instead of every ten layers from layer 10 on. The GPU starts earlier while the CPU builds the later layers. The computation is the same, and the logits are bit-identical.

| Context | 2.0.49 | 2.0.50 |
| --- | --- | --- |
| Short prompt, 256 tokens (median of 3) | 34.18 tok/s | 34.83 tok/s (+1.9 %) |
| 2.2k tokens | 30.9 tok/s | 31.7 tok/s (+2.6 %) |
| 8.4k tokens | 30.0 tok/s | 31.2 tok/s (+4.0 %) |
| 16.3k tokens | 29.2 tok/s | 30.7 tok/s (+5.1 %) |

The two runs were taken back to back on mains power, and their prefill speeds were equal (425–469 tok/s), which shows no drift between them. This is a single pair of runs: treat it as a small gain. `MLXL3_QWEN4_PIPELINE_STRIDE=k` (1–64) changes the stride; `0` restores the previous schedule.

### Not shipped

Two other leads were tested and dropped. Both gave bit-identical output but no speed:

- batching the MoE of several prompt chunks in one call (as for Qwen3.6): prefill was equal or slower;
- a selection kernel for the 512 attention blocks instead of a full sort: decoding was slower (29.1 against 30.7 tok/s at 16k).

## Verification and limits

Details: `opti.md`, entries `SPEED-2026-12-04-QWEN4-PCACHE`, `SPEED-2026-12-04-QWEN4-PIPE` and `MEASURE-2026-12-04-QWEN4-BOOSTS-BRIDGE`.

- **Correctness before speed** (real 2.46 bpw model, Apple GPU):
  - **prompt cache, engine level:** after prefill, a position kept at a boundary, then more prompt and decoding past it, the resumed model gives every state (GatedDeltaNet, PLE, attention keys and values, indexer blocks) and the logits of 6 decoding steps **byte for byte equal** to a cold prefill of the same prompt. Boundaries 512, 1,024 (two continuations), 2,560 (sparse attention) and 3,072. A stale position is refused without moving the model.
  - **prompt cache, bridge level:** seven turns through the request path the bridge uses (`prefill_round`): growing prompts, replays and the sparse-attention range. Each turn reuses the expected number of tokens and gives logits byte for byte equal to a cold prefill. An edited history, a new conversation and a reset all miss the cache.
  - **mutation:** a temporary change that skips restoring the GatedDeltaNet states makes the engine-level check fail at the first boundary. It was then removed.
  - **decode schedule:** strides 1, 2, 3, 4 and 8 give logits byte for byte equal to unpipelined decoding over 64 steps.
  - synthetic tests: the rewound key/value cache equals a cache that never went further (across a buffer growth), and the attention rewind accepts only block boundaries.
- **Trellis embeddings and half-integer K** (`opti.md`, entries `ENGINE-2026-12-04-QWEN4-EMBED-TRELLIS` and `ENGINE-2026-12-04-QWEN4-FRAC-TRELLIS`):
  - **embeddings:** 64 real rows of turboderp's 3.17 bpw table (first, last, special and random tokens) decode **bit for bit** like ExLlamaV3's own codec (`ngram_codec.py`, run on the CPU with PyTorch). A mutation that drops the group signs is detected;
  - **half-integer states:** the engine's CPU decoder gives the same 16-bit states as two independent transcriptions of ExLlamaV3's CUDA code (`frac.cu` and `dq8_half`), for K 1.5, 2.5 and 3.5; the opposite bit pattern (`0x5555`) is told apart;
  - **GPU kernels:** the weights decoded by the three expert kernels, read back exactly through one-hot inputs, equal the CPU decoder's **bit for bit**: 7,962,624 synthetic weights (K 1.5, 2.5, 3.5, with half-integer or integer down projections) and 2,359,296 real weights of the 2.65 bpw build (layers 0 and 39, three experts, gate, up and down). A one-position shift in each kernel is detected;
  - **whole expert bank:** against an f64 reference built from the decoded weights, the relative L2 error is 0.9–1.05 × 10⁻³ at 1, 5 and 72 rows, the same as an integer-K bank checked the same way (0.9–1.3 × 10⁻³);
  - **not checked:** end-to-end logits against ExLlamaV3 running the same 2.65 bpw build (no CUDA machine was used for this).
- **Checks on this source:**
  - `cargo test --no-default-features --features chat` (library): 705 passed, 0 failed, 18 ignored;
  - `cargo test --features mlx,chat --lib` filtered on `moe::`, `codec::` and `qwen4_moe`: 19 passed, 0 failed, 68 ignored. The GPU and real-model tests, ignored by default, ran one at a time, as listed in `opti.md`;
  - one of those real-model tests fails: `sparse_attention_prompt_and_decode_agree` (KL 0.195 between sparse prompt and sparse decode logits on the 2.46 bpw build). It fails the same way on the 2.0.49 source (`b644e6ed8`), so this release does not cause it; it was not fixed here;
  - `cargo clippy -D warnings` for `chat` (all targets) and `mlx,chat` (lib, tests, bins), and `cargo fmt --check`: clean;
  - `docs/env-variables.md` regenerated (`MLXL3_QWEN4_PROMPT_CACHE`, `MLXL3_QWEN4_PIPELINE_STRIDE`).
- **Measurement tool fix:** `benchmarks/qwen4_ar_sweep.py` could wait forever when the bridge wrote two events at once. It now reads the bridge with a thread and a bounded queue. The hang was reproduced with a fake bridge before the fix.
- **Not run or not verified:**
  - Kani;
  - the prompt cache with sampling, with the Agent tool loop in the app, or beyond 16k tokens. The engine-level check covers the state; the app path was not driven by hand;
  - memory used by the kept states (they are counted against the prompt cache budget, `MLXL3_PROMPT_CACHE_MIB`, 256 MiB by default; the actual size was not recorded);
  - repeated benchmark runs: one pair for decoding, one run each for the cache.

## Artifacts

- Source: [`d2dbfc996`](https://github.com/0xZKnw/mlxl3/commit/d2dbfc996f07fe778e4976d5f056961f25463fae) (tag `engine-v2.0.50`).
- `MLXL3-Engine-v2.0.50-arm64.tar.gz`: 69,737,588 bytes, SHA-256 `c6c01104224c35f7f98831ff8e4062ed493c1aecc0a4011d69b387b375dc92e7`.
- `MLXL3-Engine-v2.0.50-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,416,816 bytes, SHA-256 `5d2926e3dbb0fb80cd66247afc893e88b6a831b543d2d2724b521e43af965ad8`;
  - `runtime-info`: 2.0.50, commit `d2dbfc996f07`, bridge protocol 1, MLX and chat enabled;
  - the binary is identical to the runtime bundled in Desktop 2.5.6.
- Smoke on the extracted binary (bridge, Qwen4 sampling preset, one model at a time):
  - turboderp 2.65 bpw: the four reasoning levels answer correctly ("Hello!", "391", "391", "42"), a `get_weather` tool call is made, and the Agent check (a raw history with client tools) calls a tool in 2 runs out of 2;
  - 0xzknw's 2.46 bpw: the reasoning levels and the tool call pass; the Agent check called a tool in 6 runs out of 8 (7 out of 8 on the 2.0.50 build before the half-integer change). In each failure the model asked whether it should look at the project instead of calling a tool. The 2.46 bpw path is not changed by this release's half-integer code, so this is attributed to sampling, but 8 runs cannot prove it.

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for their Qwen4 EXL3 build and chat template.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the 2.46 bpw conversion and the maintainer work on this release.
