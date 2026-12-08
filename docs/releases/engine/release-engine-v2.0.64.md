# MLXL3 Engine 2.0.64

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **No functional change from [2.0.63](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.63).** This version pairs with Desktop 2.5.20, which fixes the "item is too large" error of Agent tasks that produce large folders.

## What this release contains

- The engine code is the same as 2.0.63; only the version number changes.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-08-ENGINE-2.0.64-DESKTOP-2.5.20`.

- Bridge smoke of the packaged engine (extracted from the archive), Mia-AiLab Qwen4-35B-A3B 2.0 bpw build, MacBook Pro M5 24 GB, alone on the GPU, on battery: one greedy request (33 prompt tokens, 64 generated) completed in 3.5 s with a coherent answer, and the process exited cleanly. Not a speed measurement.
- Not verified for this release: Kani was not run (no engine code changed); no speed was measured.

## Artifacts

- Source: [`803ce68d8`](https://github.com/0xZKnw/mlxl3/commit/803ce68d84831859066198c16150325e8b9fe88a) (tag `engine-v2.0.64`).
- `MLXL3-Engine-v2.0.64-arm64.tar.gz`: 69,941,772 bytes, SHA-256 `c01e79597a4917c734f35fd5f30ef4653cd02b66121242ed0fe933765b204fd7`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,868,208 bytes, SHA-256 `5fbb1c48a1fd40990565cbc938de02e973ad8a47ef3a0ee93f24b65c82d98e44`;
  - the binary is identical to the runtime bundled in Desktop 2.5.20; `runtime-info` reports 2.0.64, commit `803ce68d8483`, bridge protocol 1, MLX and chat enabled.
- CI of `803ce68d8` at publication: not awaited. Passed: commit attribution. Queued or running: native Rust checks, conversion contracts and regression checks. In the regression checks, `desktop-and-protocol` and `python-tools` already fail on `main` before this release (pending review of the Windows port of `native/src/hub.rs`).

## Acknowledgements

- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build used in the smoke test, and the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
