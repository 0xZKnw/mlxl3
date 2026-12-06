# MLXL3 Desktop 2.5.15

**MTP works with your sampling settings, and the app now says so.**

Desktop **2.5.15 / build 114** bundles MLXL3 engine **[2.0.59](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.59)** (no functional change from 2.0.58) and pi **1.8.0** (unchanged).

## Fixed

- **MTP help text:** the MTP switch in Settings said that MTP uses deterministic decoding. With the bundled engine, MTP keeps your temperature, top-k and top-p: the target model verifies the drafts by exact speculative sampling, so replies follow the same distribution as without MTP. The help now says this. It keeps the old wording only for an engine that does not announce sampled MTP, where the app still locks sampling to greedy as before.
- Nothing else changes: sampling with MTP was already active in 2.5.14 with the bundled engine. On Qwen4-35B-A3B (Mia-AiLab 2.0 bpw, MacBook Pro M5 24 GB, T 0.7, top-p 0.8, top-k 20), an earlier MTP Tune measured 38.95 tok/s without MTP, 51.16 tok/s at depth 1 and 52.51 tok/s at depth 2. These figures were not measured again for this release.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-06-ENGINE-2.0.59-DESKTOP-2.5.15`.

- **App checks:** `scripts/check-desktop.sh --skip-preferences` passed locally (653 s), including the speculative sampling check (10,142 assertions: sampled MTP, relaunch, persisted settings, real bridge requests). The new help text is present in the built app binary.
- **Bundled engine:** its binary is the one of the engine 2.0.59 archive; the GPU smoke covered sampled MTP (same tokens for the same seed at depths 1 to 3, drafts accepted), greedy MTP depths with the Tune, and the prefix store (see the engine notes).
- **Not verified for this release:**
  - the packaged app was not opened on a real model: only its bundled engine was run;
  - the CI was not awaited, at the maintainer's request: `python-tools`, `desktop-sdk27`, `mlx-package` and `native (ubuntu-latest)` had passed; `native (macos-26)`, the Kani contracts, `desktop-preferences` and `desktop-and-protocol` were still running (`desktop-and-protocol` has been failing on `main` since before 2.5.11 on a rendering check of the Lab total, and passes locally);
  - only the Mia-AiLab 2.0 bpw build was run.

## Source and download

- Source: [`bd04afa5e`](https://github.com/0xZKnw/mlxl3/commit/bd04afa5e752824164f81d5e260f1b4a265d6c4b) (tag `v2.5.15`).
- `MLXL3-Desktop-v2.5.15-b114-Apple-Silicon.dmg`: 147,659,591 bytes, SHA-256 `32dfbaa85a7c3d750902546d75399d1d1fec65da6586975f7627760deef37168`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the built app;
  - version 2.5.15, build 114; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `bd04afa5e`, engine 2.0.59, the macOS 27.2 SDK and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.59, commit `bd04afa5e752`, SHA-256 `72b69156e15d80d021512c9ac480c03fc344378c08bad45d7a27c04f7a55e5d6`, identical to the binary in the engine 2.0.59 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which MTP was measured.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for asking for sampled MTP to be stated clearly in the app and for the maintainer work on this release.
