# MLXL3 Engine 2.0.60

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **`mlxl3 serve` now reports that it verifies MTP drafts by exact speculative sampling, so Desktop's Agent mode keeps the user's sampling settings with MTP.**

## Fixed

- `/v1/capabilities` now includes `bridge.mtp_sampling_supported` (a boolean taken from the bridge). Before this release the server dropped it, so Desktop 2.5.15 and earlier locked Agent mode to greedy decoding whenever MTP was on. Generation itself is unchanged: the server already passed the request's sampling settings to the bridge with MTP, and the bridge verifies the drafts by exact speculative sampling.

## Verification and limits

Details: `opti.md`, entry `APP-2026-12-06-AGENT-MTP-SAMPLING`.

- **Real server:** the packaged engine (extracted from the archive) ran `mlxl3 serve --mtp-head` on the Mia-AiLab 2.0 bpw build of Qwen4-35B-A3B, MacBook Pro M5 24 GB, on battery. `/v1/capabilities` reports `api.mtp: true` and `bridge.mtp_sampling_supported: true`. A sampled chat request with MTP (temperature 0.7, top-k 20, top-p 0.8, seed 7, 96 tokens) completed with a coherent answer.
- **App checks:** the speculative sampling check passed locally with 10,160 assertions, including 18 new ones for Agent mode: the inspector and the settings sent to pi stay unlocked only when the server announces sampled MTP. The engine test `capabilities_forward_mtp_sampling` fails when the flag is no longer passed on, and passes with the fix. Rust: `cargo fmt`, strict clippy (`mlx,chat` and `chat`), 113 binary tests.
- **Not verified for this release:** the packaged app was not opened in Agent mode on a real model (the server and the app logic were checked separately); the CI was not awaited; only the Mia-AiLab 2.0 bpw build was run.

## Artifacts

- Source: [`f49884ce6`](https://github.com/0xZKnw/mlxl3/commit/f49884ce6763be074f48a99644dfadaac791f7de) (tag `engine-v2.0.60`).
- `MLXL3-Engine-v2.0.60-arm64.tar.gz`: 69,917,836 bytes, SHA-256 `16115e003767a3455eb4334c1030f1ee5c39b504c55c16365d02db1b988487cd`.
- Extracted: `mlxl3` passes `codesign --verify --strict`; 16,806,640 bytes, SHA-256 `211b1382983d04f1f71b802b9b5446358797a2dae726450898eddc6e9b768647`, identical to the runtime bundled in Desktop 2.5.16; `runtime-info` reports 2.0.60, commit `f49884ce6763`.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build used in the checks.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for reporting the locked sampling in Agent mode and for the maintainer work on this release.
