# MLXL3 Engine 2.0.63

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **EXL3 repositories that ship without a `tokenizer.json` now download into a model that loads.**

## Fixed

- **Missing tokenizer after download.** The six [Mia-AiLab/Cyber-Frost-35B-EXL3](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw) builds publish only `tokenizer_config.json`: they downloaded fine, then failed at load with `loading tokenizer.json: No such file or directory`. When the selected variant has no `tokenizer.json`, the download now follows the model card's `base_model` chain (up to 3 hops; here Cyber-Frost → Blackfrost-AI/Cyber-Frost-35B → Qwen/Qwen4-35B-A3B) to the first repository that has one, at its root or in `tokenizer-compat/`, and installs it, plus the chat template when the repository has none.
- The borrowed files are pinned to that repository's commit and checked against its content identity (LFS SHA-256 or Git blob id), like every checkpoint file. The chain is resolved before any weight is transferred: if no ancestor provides a tokenizer, the download stops at once with a clear error instead of installing a model that can never load.
- Repositories that ship their own `tokenizer.json` are unchanged; in the Desktop catalog, only Cyber-Frost is affected.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-08-ENGINE-2.0.63-DESKTOP-2.5.19`; change in [PR #275](https://github.com/0xZKnw/mlxl3/pull/275).

- `cargo fmt --check`, `cargo clippy --features mlx,chat --all-targets -- -D warnings`, `cargo test --lib --features mlx,chat hub::`: 47 passed, 1 ignored (network). The network test, run on its own, resolves the live chain to `Qwen/Qwen4-35B-A3B` `tokenizer-compat/tokenizer.json`, SHA-256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`, the same file Mia-AiLab ships with its plain Qwen4 builds.
- **Real bridge, packaged engine** (extracted from the archive), Cyber-Frost-35B 2.0 bpw with the Qwen4 tokenizer and chat template, MacBook Pro M5 24 GB, on battery: `mlxl3 bridge` loads the model, and a greedy request (prefill + 96 decode tokens) gives a coherent answer, the same text as engine 2.0.62.
- **Not verified:** a full download through the new path (about 53 GB) was not run; the installed Cyber-Frost was completed by hand with the same two files. The CI was not awaited.

## Artifacts

- Source: [`637450128`](https://github.com/0xZKnw/mlxl3/commit/637450128a3a1daad48b9cbc084f60140a17ffd2) (tag `engine-v2.0.63`).
- `MLXL3-Engine-v2.0.63-arm64.tar.gz`: 69,941,415 bytes, SHA-256 `1ed2ccb3f1ff5669c5dd67800ad9d2dec870f93e3846bd90c6a09f2e8edc83df`.
- Extracted: `mlxl3` passes `codesign --verify --strict`; 16,868,352 bytes, SHA-256 `21fa35c60423f80e13a515ba7ffa09fd41c30277aa376fc5d1bd716d43b1f985`, identical to the runtime bundled in Desktop 2.5.19; `runtime-info` reports 2.0.63, commit `637450128a3a`.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Cyber-Frost-35B EXL3 builds, [Blackfrost-AI](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B) for Cyber-Frost-35B, and the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its tokenizer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for reporting the failed Cyber-Frost load and for the maintainer work on this release.
