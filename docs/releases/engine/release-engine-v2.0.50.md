# MLXL3 Engine 2.0.50

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4 now keeps a prompt cache: from the second turn of a conversation, it answers in about a second instead of re-reading the whole prompt (8.8 s → 0.73 s at 2.2k tokens, 66 s → 1.6 s at 16k). Its decoding is also 2 to 5 % faster, with the same output.**

## Performance

All numbers below: 0xzknw's Qwen4-35B-A3B EXL3 2.46 bpw (revision `92e141bb`), MacBook Pro M5 (32 GB), real bridge, greedy decoding, one run per configuration. Before = engine 2.0.49 source (`b644e6ed8`).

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
- **Checks on this source:**
  - `cargo test --no-default-features --features chat` (library): 700 passed, 0 failed, 17 ignored;
  - `cargo test --features mlx,chat --lib qwen4_moe`: 8 passed, 0 failed, 13 ignored. The real-model tests, ignored by default, ran one at a time, as listed in `opti.md`;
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

To be filled in after the build.

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for their Qwen4 EXL3 build and chat template.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the 2.46 bpw conversion and the maintainer work on this release.
