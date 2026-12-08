# MLXL3 Desktop 2.5.19

**Cyber-Frost 35B joins the model catalog, and it now loads after download.**

Desktop **2.5.19 / build 118** bundles MLXL3 engine **[2.0.63](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.63)** and pi **1.8.0** (unchanged).

## New

- **Cyber-Frost in the catalog.** A Cyber-Frost card sits next to Qwen4 in the Qwen family: [Blackfrost-AI's Cyber-Frost-35B](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B), a cybersecurity fine-tune of Qwen4-35B-A3B, in the six EXL3 builds by Mia-AiLab (2.0, 2.5 and 3.0 bpw, 16 GB, 3.5 bpw, 24 GB), picked in the card's header like Qwen4. It uses the Qwen4 sampling presets.

## Fixed

- **"loading tokenizer.json: No such file or directory".** The Cyber-Frost repositories ship no tokenizer, so a downloaded Cyber-Frost failed to load. Engine 2.0.63 now installs the tokenizer and chat template of the model it is based on (Qwen4-35B-A3B), pinned and checked, during the download. See the [engine notes](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.63).
- **Already downloaded Cyber-Frost with 2.5.18?** That copy has no tokenizer. Delete it in the model library and download it again with 2.5.19.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change (the Windows catalog lists EXL3 repositories itself and has no Qwen4 path yet).

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-08-ENGINE-2.0.63-DESKTOP-2.5.19`; change in [PR #275](https://github.com/0xZKnw/mlxl3/pull/275).

- Engine checks: see the engine 2.0.63 notes (unit tests, live base-model resolution, bridge smoke on Cyber-Frost 2.0 bpw).
- **Not verified for this release:** the Desktop Swift check suite was not run locally (the catalog and preset checks were updated for the new card); the packaged app was not opened on the new card; a full Cyber-Frost download through the new path was not run; the CI was not awaited.

## Source and download

- Source: [`637450128`](https://github.com/0xZKnw/mlxl3/commit/637450128a3a1daad48b9cbc084f60140a17ffd2) (tag `v2.5.19`).
- `MLXL3-Desktop-v2.5.19-b118-Apple-Silicon.dmg`: 148,430,945 bytes, SHA-256 `fa21009eae8ddbe0374a01d3c6fc40a75559a8bca0aff711076a13d3c6053f29`.
- `hdiutil verify` reports it valid; `codesign --verify --deep --strict` passes; version 2.5.19, build 118; pi 1.8.0; `build-info.json` names commit `637450128` and `tracked_changes: false`; the app binary holds the six Cyber-Frost repository names.
- Bundled engine: `runtime-info` 2.0.63, commit `637450128a3a`, SHA-256 `21fa35c60423f80e13a515ba7ffa09fd41c30277aa376fc5d1bd716d43b1f985`, identical to the binary in the engine 2.0.63 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Cyber-Frost-35B and Qwen4-35B-A3B EXL3 builds, [Blackfrost-AI](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B) for Cyber-Frost-35B, and the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for reporting the failed Cyber-Frost load (with a screenshot) and for the maintainer work on this release.
