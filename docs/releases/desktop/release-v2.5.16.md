# MLXL3 Desktop 2.5.16

**Agent mode now keeps your sampling settings when MTP is on.**

Desktop **2.5.16 / build 115** bundles MLXL3 engine **[2.0.60](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.60)** and pi **1.8.0** (unchanged).

## Fixed

- **Sampling locked to greedy in Agent mode with MTP.** In Agent mode the model runs in `mlxl3 serve`. The server did not pass on the engine's "sampled MTP supported" flag, and the app did not read it there, so the inspector showed "MTP uses greedy sampling" and the agent ran at temperature 0, top-k 1. Now the server reports the flag and the app reads it: with MTP on, Agent mode uses your temperature, top-k, top-p and penalties, and the MTP drafts are verified by exact speculative sampling (same distribution as without MTP). Chat mode was not affected.
- With an older managed engine that does not report the flag, the app keeps the previous, locked behaviour.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change.

## Verification and limits

Details: `opti.md`, entry `APP-2026-12-06-AGENT-MTP-SAMPLING`.

- **Real server:** the packaged engine (extracted from the archive) ran `mlxl3 serve --mtp-head` on the Mia-AiLab 2.0 bpw build of Qwen4-35B-A3B, MacBook Pro M5 24 GB, on battery. `/v1/capabilities` reports `api.mtp: true` and `bridge.mtp_sampling_supported: true`. A sampled chat request with MTP (temperature 0.7, top-k 20, top-p 0.8, seed 7, 96 tokens) completed with a coherent answer.
- **App checks:** the speculative sampling check passed locally with 10,160 assertions, including 18 new ones for Agent mode: the inspector and the settings sent to pi stay unlocked only when the server announces sampled MTP. The engine test `capabilities_forward_mtp_sampling` fails when the flag is no longer passed on, and passes with the fix. Rust: `cargo fmt`, strict clippy (`mlx,chat` and `chat`), 113 binary tests.
- **Not verified for this release:** the packaged app was not opened in Agent mode on a real model (the server and the app logic were checked separately); the CI was not awaited; only the Mia-AiLab 2.0 bpw build was run.

## Source and download

- Source: [`f49884ce6`](https://github.com/0xZKnw/mlxl3/commit/f49884ce6763be074f48a99644dfadaac791f7de) (tag `v2.5.16`).
- `MLXL3-Desktop-v2.5.16-b115-Apple-Silicon.dmg`: 149,360,599 bytes, SHA-256 `e5f81e1628cb2cea455afeebef4ebc586f4d4c05b9999fa3597ed13013e4e133`.
- `hdiutil verify` reports it valid; `codesign --verify --deep --strict` passes; version 2.5.16, build 115; pi 1.8.0; `build-info.json` names commit `f49884ce6` and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.60, commit `f49884ce6763`, SHA-256 `211b1382983d04f1f71b802b9b5446358797a2dae726450898eddc6e9b768647`, identical to the binary in the engine 2.0.60 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build used in the checks.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for reporting the locked sampling in Agent mode (with a screenshot) and for the maintainer work on this release.
