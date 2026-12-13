# Trellis Desktop 3.0.0 Beta 13 · build 132

On Mac, Trellis can reopen an interrupted task, prepare a summary when the conversation fills up and remember generation settings for each model. The model picker now shows **Qwen4 35B A3B · 2 bpw** for the v2 catalog entry. Your files and saved model IDs keep their original names.

## What’s new on Mac

- **Recover interrupted replies.** Trellis saves the question before dispatch and checkpoints the answer as it arrives. After an unexpected exit, review the saved text and any file changes before resuming. Recent tokens may be missing. Commands are never replayed automatically.
- **Continue in a new task.** Near the context limit, choose **Prepare summary** with an empty composer. Review the Plan prompt and send it unchanged to get a summary you can carry into a new draft. The original conversation stays in history.
- **Keep settings per model.** Temperature, top K, top P, repetition penalty and presence penalty follow each registered installation. Explicit project settings take priority. Lab keeps the existing performance history.
- **Check downloads before starting.** Trellis checks known architecture mismatches and available disk space. Resuming accounts for retained bytes. Missing metadata can leave compatibility uncertain until the engine reads the files.
- **Review storage.** Inspect partial downloads, possible duplicates and unregistered model folders. Matching labels and sizes are clues. Check paths before deleting anything. Unregistered folders can be revealed in Finder.
- **Diagnose load failures.** Open Activity with **⌘⇧J** for suggested actions and a local report that omits prompts, paths, model names and raw errors. Elevated memory pressure stops background calibration.

## Compatibility and fixes

- Lab recognizes Qwen4 MoE, LFM3 Omni and MLX affine checkpoints. Model labels preserve fractional rates. A nominal catalog rate can differ from the measured average across weights.
- The Mac engine handles mixed quantization per projection for supported layouts, including EXL3 expert banks and MLX affine overrides. The Kindling Qwen4 EXLR8 reader accepts 11 matching manifests, including separate widths for gate/up and down. Mixed variants may download two complete banks.
- The release includes the [mixed-quantization changes](https://github.com/0xZKnw/mlxl3/pull/300), [EXLR8 reader](https://github.com/0xZKnw/mlxl3/pull/304), [model and Lab updates](https://github.com/0xZKnw/mlxl3/pull/305) and [workspace changes](https://github.com/0xZKnw/mlxl3/pull/306). No inference speedup is claimed.

## Installation

- **Mac** requires Apple Silicon and macOS 26.2 or later. Back up your workspace. Select the beta update channel or verify the DMG checksum, open the disk image and drag Trellis Desktop into Applications. The app is ad-hoc signed without Apple notarization. Estampe remains the default. Ordinary Agent permissions are unchanged.
- **Windows x64** uses the separate Tauri app and ExLlamaV3 backend. The Rune and MLX changes above are Mac-only. Verify the installer checksum before running it.
- This is a Desktop prerelease. The stable channel remains on MLXL3 Desktop 2.5.20. No separate engine update is published.

## Source and downloads

Built from [5d4910759b839bed4156f33b55ec2475a4aa316c](https://github.com/0xZKnw/mlxl3/commit/5d4910759b839bed4156f33b55ec2475a4aa316c). The Mac bundle includes MLX 0.32.2, pi 1.8.0 and a new build of engine 2.0.65.

- [MLXL3-Desktop-v3.0.0-beta.13-b132-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.13/MLXL3-Desktop-v3.0.0-beta.13-b132-Apple-Silicon.dmg) · 164,712,187 bytes · SHA-256 `1effbd9b0d846680f7fe60058f3a01ccd69d02402ab9871dceee5e3e5678c852`.
- [MLXL3-Desktop-v3.0.0-beta.13-b132-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.13/MLXL3-Desktop-v3.0.0-beta.13-b132-Apple-Silicon.dmg.sha256) · 118 bytes · SHA-256 `7c2f2d0d71d19dfbb03d5383d2c81747cedac8644fa7a25f02fe8148f8e225c9`.
- [MLXL3-Desktop-v3.0.0-beta.13-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.13/MLXL3-Desktop-v3.0.0-beta.13-Windows-x64-setup.exe) · 26,013,415 bytes · SHA-256 `597fdc603c5e700f0934ec829136060d28569e3d7d59645a05b12d233babc2e3`.
- [MLXL3-Desktop-v3.0.0-beta.13-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.13/MLXL3-Desktop-v3.0.0-beta.13-Windows-x64-setup.exe.sha256) · 116 bytes · SHA-256 `d183733a2baa5cf2ef898109dffaef50cf59517be4bc54fcf37fd8b08fafc171`.
- Bundled `MLXL3Studio` · 59,761,632 bytes · SHA-256 `f6d036ff89f77546050d6ec5a0e362c4b3fb5bf40ee5768bc848b7850ec67ce0`.
- Bundled `mlxl3` · 17,575,520 bytes · SHA-256 `1c95c15a8d4fe759404e44d051a4916a9a1d44834386fee6760cd6ed701768ec`.

## Verification and limits

- All four public files matched the release sizes and SHA-256 digests. Rune passed 367 tests with 32 opt-in cases skipped. Rustfmt, strict Clippy and the release build passed. The mounted DMG passed integrity, signature, arm64, version, source revision and runtime manifest checks. The model label was inspected at Retina scale.
- The native MLX and chat suite passed 911 library tests and 116 CLI tests with 542 opt-in tests skipped by default. Two explicitly selected Apple M5 tests compared five EXLR8 configurations against an independent scalar calculation on synthetic data. Eleven real manifest headers passed the reader up to the intentionally missing dense weights. Full EXLR8 model generation for the new widths remains unverified.
- Three bounded Kani harnesses checked expert offsets, download and context boundaries, and format recognition up to ten UTF-8 bytes. All nine coverage goals were reached. These checks do not prove GPU execution or model quality.
- The shipping Mac engine correctly recalled a project code on the second turn of a Qwen4 EXL3 conversation. The integrated development build completed four Qwen4 EXL3 Agent turns with MTP off and on. LFM2.5 350M MLX 4-bit generated an incorrect arithmetic answer that MLX-LM 0.32.0 also produced on the same weights.
- On disposable copies of v2.5.20 and Beta 11, successful replacements preserved the original app and simulated launch failures restored its executable and signature. Interactive relaunch and migration of a live user library were not tested.
- Memory pressure was simulated. Missing psm and blake3 debug objects may limit crash symbolication. The Mac build reported a deprecated hdiutil command.
- The [Windows release workflow](https://github.com/0xZKnw/mlxl3/actions/runs/49174232047) passed 55 worker tests with a simulated backend, 96 UI tests, 136 Rust tests on Linux and 134 Rust tests on Windows. The installer was built and uploaded. Installation and GPU inference on a physical Windows PC remain unverified.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for Trellis Desktop and testing, [Lucas Bauduin](https://github.com/HENK0O) for the existing Qwen4 integration, [Kindling](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) for the EXLR8 checkpoints, [Anomaly](https://github.com/anomalyco/rune) for Rune, the [pi contributors](https://github.com/earendil-works/pi) for the Agent runtime and the [MLX contributors](https://github.com/ml-explore/mlx) for Apple Silicon inference.
