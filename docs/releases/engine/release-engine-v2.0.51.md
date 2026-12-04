# MLXL3 Engine 2.0.51

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4 35B can now draft with the MTP head built into its own checkpoint: with one draft token, greedy decoding went from 34.0 to 42.5 tok/s (+24.9 %) on turboderp's 2.65 bpw build, with the same output.**

## New: Qwen4 MTP

Qwen4-35B-A3B ships one multi-token prediction (MTP) layer inside its checkpoint. Until now the engine ignored it. In 2.0.51 it loads that layer and uses it for speculative decoding:

- **Nothing to download.** The head is read from the model's own files. The bridge reports `mtp_builtin: true`, so Desktop shows it as part of the model instead of asking for a draft folder.
- **How it works.** The head proposes 1 to 3 tokens. The model then checks them all in one pass of 2 to 4 rows and keeps the longest correct prefix, then rolls back the GatedDeltaNet, sparse attention (QSA) and n-gram (PLE) states of the rejected rows.
- **Same output.** Each verified row gives the same bits as decoding that token alone. A new mixed GEMV kernel (`flash_hc_gemv_rows.metal`) reads the weights once for all rows while keeping the single-row reduction order of each row.
- **Depth 1 is the one to use.** Depths 2 and 3 are accepted but were slower or neutral (see below). Desktop keeps depth 1 by default.
- **Off unless enabled.** MTP stays opt-in: turn it on in the model's speculative decoding settings.

## Performance

turboderp's Qwen4-35B-A3B 2.65 bpw (`2.65bpw_h4_ng8`, revision `195bf3c9`), MacBook Pro M5 (24 GB), real bridge, a code prompt, 256 generated tokens, one warm-up per mode, three runs in rotating order, on mains power. One series. Median `decode_tps`:

| Mode | Greedy | Acceptance | Sampled (T 1.0, top-k 20, top-p 0.95) | Acceptance |
| --- | --- | --- | --- | --- |
| No MTP | 34.0 tok/s | | 30.7 tok/s | |
| MTP1 | **42.5 tok/s (+24.9 %)** | 0.81 | 34.6 tok/s (+12.8 %) | 0.72 |
| MTP2 | 35.4 tok/s (+4.1 %) | 0.63 | 29.3 tok/s (−4.5 %) | 0.56 |
| MTP3 | 31.5 tok/s (−7.5 %) | 0.45 | 24.7 tok/s (−19.6 %) | 0.41 |

- **Greedy MTP1:** all three MTP1 runs were faster than all three runs without MTP. The greedy text was identical in the four modes in every run.
- **Sampled MTP1:** +12.8 % in the median, but the runs spread widely (the slowest MTP1 run, 33.5 tok/s, matches the fastest run without MTP, 33.4 tok/s). Treat this as likely but not established. Desktop samples by default, so this is the number that matters in the app.
- **Depths 2 and 3:** the later draft positions are rarely accepted, and every verified row pays for its routed experts.

## Verification and limits

Details: `opti.md`, entry `ENGINE-2026-12-04-QWEN4-MTP`.

- **Correctness before speed** (Apple GPU, 0xzknw's 2.46 bpw and turboderp's 2.65 bpw builds):
  - **decoding without MTP is unchanged:** the 2.0.50 source and this one, built side by side, give the same greedy tokens and the same logits digests on prompts of 37, 600 and 2,600 tokens;
  - **multi-row kernel:** each row of a 2- to 4-row launch equals the single-row kernel bit for bit (11 weight shapes);
  - **verification and rollback:** for 72 cases (dense and sparse attention ranges, offsets inside a QSA block, 2 to 4 rows, every number of kept rows), the logits, kept hidden states, full model state and the next two decode steps equal serial decoding **bit for bit**;
  - **greedy session:** MTP tokens equal plain greedy tokens over 97 tokens at depths 1, 2 and 3, with prompts of 600 and 2,600 tokens; the prompt cache resumes the same way with or without the head;
  - **real bridge:** for budgets of 1 to 64 tokens, MTP1/2/3 give the same greedy tokens as no MTP; depths 0 and 4 are refused; cancellation and a two-turn prompt cache work; sampling with a fixed seed repeats exactly;
  - **mutation:** a change that skips the PLE rollback is detected.
- **Checks on this source:** see the release checks below.
- **Not verified:**
  - that sampled MTP keeps the sampling distribution exactly (the rejection-sampling code is shared with Qwen3.6 and was not re-checked for Qwen4);
  - the meaning of depths 2 and 3 against a reference implementation;
  - the `direct-metal` build, which already failed to compile on 2.0.50 (`E0061`, an unrelated pre-existing error);
  - Kani;
  - a second speed series.
- `sparse_attention_prompt_and_decode_agree` still fails on real Qwen4 checkpoints, as on 2.0.49 and 2.0.50 (pre-existing, not caused by this release).

RELEASE_CHECKS_PLACEHOLDER

## Artifacts

ARTIFACTS_PLACEHOLDER

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the Qwen4 2.65 bpw build.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MTP for Qwen3.6, PR #22673) and [mlx-lm](https://github.com/ml-explore/mlx-lm) (PR #990), read while planning the next MTP steps.
- [Apple MLX](https://github.com/ml-explore/mlx), whose GEMV geometry the multi-row kernel follows (MIT License).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
