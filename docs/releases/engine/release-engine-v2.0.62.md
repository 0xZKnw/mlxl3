# MLXL3 Engine 2.0.62

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **No functional change since [2.0.61](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.61)**: this version pairs with Desktop 2.5.18, whose change (scanned PDFs read by on-device text recognition) is in the app.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-07-ENGINE-2.0.62-DESKTOP-2.5.18`.

- **Real server, packaged engine** (extracted from the archive), Mia-AiLab Qwen4-35B-A3B 2.0 bpw, MacBook Pro M5 24 GB, on battery: `mlxl3 serve --mtp-head` reports `api.images: true`; a sampled request with MTP carrying a photographed page with a Git commit graph named all six branches and the Git Flow workflow, with the same 357 tokens as 2.0.61 at the same seed.
- **Not verified:** the CI was not awaited; only the Mia-AiLab 2.0 bpw build was run.

## Artifacts

- Source: [`5c58fd217`](https://github.com/0xZKnw/mlxl3/commit/5c58fd21738024fafddb0b2781384b1a22f5b45d) (tag `engine-v2.0.62`).
- `MLXL3-Engine-v2.0.62-arm64.tar.gz`: 69,917,214 bytes, SHA-256 `2f1e2472dde99e07c7cc33a6196bafe640b8354ec27269808c382aa4d6e7d27a`.
- Extracted: `mlxl3` passes `codesign --verify --strict`; 16,806,800 bytes, SHA-256 `1f9cb1f628f3338547350ba6072fa005c1b27da5767c5c26ce08e6b83630b572`, identical to the runtime bundled in Desktop 2.5.18; `runtime-info` reports 2.0.62, commit `5c58fd217380`.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build used in the checks, and the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
