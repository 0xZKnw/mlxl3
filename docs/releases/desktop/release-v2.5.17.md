# MLXL3 Desktop 2.5.17

**Qwen4-35B-A3B (Mia-AiLab 2.0 bpw) now reads images, in chat and in Agent mode.**

Desktop **2.5.17 / build 116** bundles MLXL3 engine **[2.0.61](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.61)** and pi **1.8.0** (unchanged).

## Fixed

- **Images ignored by Qwen4 builds with a BF16 vision tower.** The bundled engine only recognised the Qwen4 vision tower in its EXL3-quantized form. With the Mia-AiLab 2.0 bpw build (vision tower in BF16) the app treated the model as text only: images could not be attached in chat, and in Agent mode the pictures read by tools (for example a PDF page rendered to PNG) were never sent to the model, which then tried OCR and pixel scans instead. The engine now loads the BF16 tower, so the app enables image input for this model and Agent mode passes pictures to it. Text-only replies are unchanged.
- No app change besides the version: the app already follows the engine's image flag.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change.

## Verification and limits

Details: `opti.md`, entries `ENGINE-2026-12-07-QWEN4-BF16-VISION` and `RELEASE-2026-12-07-ENGINE-2.0.61-DESKTOP-2.5.17`.

- **Real server, packaged engine:** `mlxl3 serve --mtp-head` on the Mia-AiLab Qwen4-35B-A3B 2.0 bpw build (MacBook Pro M5 24 GB, on battery) reports `api.images: true`; a sampled request with MTP carrying a photographed exam page with a Git commit graph named all six branches and the Git Flow workflow.
- **Bridge:** 12/12 correct answers on synthetic pictures (plain and MTP); greedy text-only outputs bit-identical to engine 2.0.59.
- **Not verified for this release:** the packaged app was not opened in Agent mode on a real model (the server path that Agent mode uses was checked); the CI was not awaited; only the Mia-AiLab 2.0 bpw build was run.

## Source and download

- Source: [`6595e3060`](https://github.com/0xZKnw/mlxl3/commit/6595e306063536b5969d913d93027567e5fcb8d4) (tag `v2.5.17`).
- `MLXL3-Desktop-v2.5.17-b116-Apple-Silicon.dmg`: 147,655,859 bytes, SHA-256 `c14a35f8861da8639077cbfa007d1864d3810621891d18cb4444af35873e7f0d`.
- `hdiutil verify` reports it valid; `codesign --verify --deep --strict` passes; version 2.5.17, build 116; pi 1.8.0; `build-info.json` names commit `6595e3060` and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.61, commit `6595e3060635`, SHA-256 `3f3205207ef6fd56bd1fc0a877f4d973dbbfb29363d54452c8832a619561b0a8`, identical to the binary in the engine 2.0.61 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build with its BF16 vision tower.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B, its vision encoder and its MTP layer.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for reporting the unread image in Agent mode and for the maintainer work on this release.
