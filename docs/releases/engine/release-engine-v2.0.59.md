# MLXL3 Engine 2.0.59

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **No functional change from [2.0.58](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.58).** This version pairs with Desktop 2.5.15, whose MTP settings now describe sampled MTP correctly.

## What this release contains

- The engine code is the same as 2.0.58; only the version number changes.
- Reminder, unchanged since earlier releases: with MTP on, the engine keeps your sampling settings (temperature, top-k, top-p, penalties). The MTP drafts are verified by exact speculative sampling, so the text follows the same distribution as ordinary decoding. Greedy decoding is not required.
- Speed measured earlier for sampled MTP on Qwen4-35B-A3B (Mia-AiLab 2.0 bpw build, MacBook Pro M5 24 GB, T 0.7, top-p 0.8, top-k 20, MTP Tune of 2 prompts × 96 tokens): 38.95 tok/s without MTP, 51.16 tok/s at depth 1, 52.51 tok/s at depth 2. These figures come from the 2.0.57 cycle and were not measured again for this release.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-06-ENGINE-2.0.59-DESKTOP-2.5.15`.

- GPU smoke of the packaged engine (extracted from the archive), Mia-AiLab 2.0 bpw build, MacBook Pro M5 24 GB, alone on the GPU, **on battery**:
  - **sampled MTP** (`benchmarks/qwen4_mtp_bridge.py --phase check`, T 1.0, top-k 20, top-p 0.95, 128 tokens, fixed seed): each depth gives the same tokens twice for the same seed, and the drafts are accepted (depth 1: 46/80, depth 2: 67/92, depth 3: 64/95). Decode speed in this single check, not a benchmark: 37.1 tok/s without MTP, 43.4 / 47.9 / 43.7 tok/s at depths 1 / 2 / 3. The same check also covered greedy budgets of 1 to 64 tokens, refused depths, cancellation and cache turns;
  - greedy MTP depths 1 to 3 with the Tune (`scripts/check-mtp-depths.py --tune`, prefix store off): same tokens at every depth, prompt-cache parity, recovery after cancellation; Tune 38.86 / 51.44 / 52.26 / 48.23 tok/s for depths 0 / 1 / 2 / 3, best depth 2;
  - prefix store (`benchmarks/qwen4_prefix_store.py`): same replies with and without the store on 5 requests; first token 4.34 → 1.00 s on a second turn, 4.84 → 1.07 s after restarting the engine, 4.34 → 2.97 s for a new conversation sharing the system prompt.
- The first run of the sampled-MTP check stopped before any request because the script still expected the engine to refuse the MTP Tune for Qwen4 (supported since 2.0.57). The expectation was updated and the check run again on the same binary.

- Not verified for this release: only the Mia-AiLab 2.0 bpw build was run; Kani was not run (no engine code changed).

## Artifacts

- Source: [`bd04afa5e`](https://github.com/0xZKnw/mlxl3/commit/bd04afa5e752824164f81d5e260f1b4a265d6c4b) (tag `engine-v2.0.59`).
- `MLXL3-Engine-v2.0.59-arm64.tar.gz`: 69,917,261 bytes, SHA-256 `3251ce769fabde4e3f30646685cfd9bb770661537a5aa7727f0496a6deea7c10`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,806,832 bytes, SHA-256 `72b69156e15d80d021512c9ac480c03fc344378c08bad45d7a27c04f7a55e5d6`;
  - the binary is identical to the runtime bundled in Desktop 2.5.15; `runtime-info` reports 2.0.59, commit `bd04afa5e752`, bridge protocol 1, MLX and chat enabled.
- CI of `bd04afa5e` at publication: not awaited, at the maintainer's request. Passed: `python-tools`, `desktop-sdk27`, `mlx-package`, `native (ubuntu-latest)`, the conversion contracts and commit attribution. Still running: `native (macos-26)`, the 12 Kani contract jobs, `desktop-preferences` and `desktop-and-protocol` (the last one has been failing on `main` since before 2.5.11 on a Desktop UI precondition of the Lab total, unrelated to this release).

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which MTP was measured.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for asking for sampled MTP to be stated clearly in the app and for the maintainer work on this release.
