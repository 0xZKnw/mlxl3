# MLXL3 Engine 2.0.57

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4-35B-A3B: prompt processing is about 15% faster between 2k and 8k tokens, MTP depths 2 and 3 are faster, and the speed comparison of MTP depths (Tune) now runs on Qwen4.**

## Faster

### Qwen4 prompt processing (prefill)

- The mixture-of-experts step of up to four 512-token prompt chunks now runs in one pass. Attention, the recurrent layers and the prompt cache keep their 512-token chunks.
- Outputs are **bit-identical** to the previous path: every model state, the prompt logits and the following decode steps, with and without the MTP head.
- Measured on the Mia-AiLab 2.0 bpw build, MacBook Pro M5 (24 GB), on AC power, through the real bridge, runs ordered old / new / new / old, one run per pass:

| Prompt | Before | After |
|---|---|---|
| 676 tokens (nothing to group) | 424–430 tok/s | 434–438 tok/s |
| 2,246 tokens | 461–469 tok/s | 534–539 tok/s |
| 8,283 tokens | 361–400 tok/s | 538–539 tok/s |
| 16,466 tokens | 444–451 tok/s | 469–478 tok/s |

- At 8,283 tokens the two reference runs were low; an earlier campaign with higher references gave +17%. Read it as "at least +15%", not +40%.
- Peak MLX memory: +0.16 GB at 8k tokens, +0.05 GB at 16k.
- `MLXL3_QWEN4_MOE_GROUP` sets the number of chunks per pass (1 to 8, default 4); `1` restores the previous path.

### Qwen4 MTP depths 2 and 3

- The draft is now cut short when its confidence is low (EVICT), **on by default** for the MTP head built into Qwen4 checkpoints. `MLXL3_QWEN4_MTP_EVICT=0` turns it off.
- Greedy, five 400-token prompts, 128 tokens each, measured before the default changed: depth 2 goes from 43.6 to 49.1 tok/s and depth 3 from 39.0 to 46.6 tok/s. Depth 1 is unchanged (48.6 tok/s in the same series).
- The emitted tokens do not change in greedy decoding: depths 1, 2 and 3 return the tokens of plain decoding.
- Decoding without MTP is unchanged (about 39 tok/s on this build).

## New

### MTP speed comparison (Tune) on Qwen4

- The `tune_mtp` bridge request now accepts a Qwen4 checkpoint loaded with its built-in MTP head. It measures decoding without MTP and MTP depths 1 to 3 on two local prompts and reports the fastest. It was limited to Qwen 3.5/3.6 with an external head.
- The saved result is tied to the EVICT setting, so a result measured with EVICT off is not reused with it on.
- Measured through the real bridge on the Mia-AiLab 2.0 bpw build (two prompts of 96 tokens): greedy 39.3 tok/s without MTP, 52.3 at depth 1, 52.2 at depth 2, 48.3 at depth 3; sampled (temperature 0.7, top-p 0.8, top-k 20) 39.0, 51.2, 52.5 and 49.5 tok/s. Depths 1 and 2 are within noise of each other.

## Fixed

- **CI:** the checkpoint contract test still required a release without `quantization_config.json` to be rejected, although the engine has loaded such releases since 2.0.55. The native CI had been red on `main` since then. The test now checks that such a release loads and that a descriptor naming another quantization method is still rejected. No engine code changes with it.

## Verification and limits

Details: `opti.md`, entries `SPEED-2026-12-06-QWEN4-MIA-MOE-GROUP`, `DECISION-2026-12-06-QWEN4-MTP-EVICT-ON`, `PRODUCT-2026-12-06-QWEN4-MTP-TUNE` and `RELEASE-2026-12-06-ENGINE-2.0.57-DESKTOP-2.5.13`.

- **Grouped prefill:** physical GPU tests compare the grouped path with the per-chunk path on real text (prompts of 1,024 to 4,141 tokens, groups of 2, 3, 4 and 8): identical bits. A deliberately wrong build (expert outputs swapped between neighbouring chunks) was caught by the test.
- **MTP with EVICT:** depths 1 to 3 return the tokens of plain greedy decoding through the bridge for budgets of 1, 2, 3, 4, 17 and 64 tokens, after cancellations and with a cached prompt prefix.
- **Tune:** identical greedy token hashes across the four modes; a cancellation in the middle of a comparison leaves the bridge usable.
- **Packaged binary:** the `mlxl3` binary extracted from the 2.0.57 archive ran the MTP depth check on the Mia-AiLab 2.0 bpw build (on battery): depths 1 to 3 return the tokens of plain decoding, the prompt prefix cache and a cancellation behave as before, and the comparison completes (37.5 tok/s without MTP, 50.0 / 50.4 / 46.1 tok/s at depths 1 / 2 / 3, greedy).
- **CPU suites:** `cargo test --locked --features mlx,chat`: 840 library tests, 112 binary tests, 17 contract tests and 75 transport tests pass, none fail; GPU tests are ignored there and were run one by one. `cargo fmt`, `clippy -D warnings` (`mlx,chat` and `chat`), the environment-variable and MLX-site inventories, and `cargo check --locked` of the Windows core pass.
- **Not verified:**
  - only the Mia-AiLab 2.0 bpw build was measured; the five other builds use the same code path;
  - prompts beyond 16,466 tokens were not measured;
  - one run per prompt length and per pass; the Mac went to sleep between some passes of one campaign (prefill timings stayed consistent);
  - sampled MTP was only checked for speed through Tune, not for the distribution of its output;
  - Kani was not attempted on this change.

## Artifacts

- Source: [`9fd233690`](https://github.com/0xZKnw/mlxl3/commit/9fd23369049308bc341d121128a6a5590c469165) (tag `engine-v2.0.57`).
- `MLXL3-Engine-v2.0.57-arm64.tar.gz`: 69,860,758 bytes, SHA-256 `c694939c20871cccaaea7fdee0ad42b84594eeb16cf9f2f156c475056632331d`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,671,264 bytes, SHA-256 `ee25194a3419272f55cce48ece64a4694994e94438224cbd01f69bcdc862d986`;
  - the binary is identical to the runtime bundled in Desktop 2.5.13; `runtime-info` reports 2.0.57, commit `9fd233690493`, bridge protocol 1, MLX and chat enabled.
- CI of the pull request ([#266](https://github.com/0xZKnw/mlxl3/pull/266)) at publication: the native Rust job on Ubuntu passed; the macOS native job, the Desktop jobs and the Kani contracts were still running.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which this work was measured.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the direction of this work (EVICT by default, MTP depths 2 and 3 in the app) and the maintainer work on this release.
