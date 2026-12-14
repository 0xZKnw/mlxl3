# Trellis Desktop 3.0.0 Beta 16 · build 135

This beta checks the upgrade from MLXL3 2 and earlier Trellis previews. It keeps the Rune interface and inference engine from Beta 15. The stable channel still offers MLXL3 Desktop 2.5.20.

On Mac, [Homebrew](https://github.com/0xZKnw/homebrew-mlxl3#install) installs the stable app. Choose the beta channel in Desktop to try build 135. The [Trellis website](https://mlxl3.0xzknw.tech/) now offers a corrected Terminal installer.

## Installation and compatibility

- **Mac beta** requires Apple Silicon and macOS 26.2 or later. [Back up your workspace](https://github.com/0xZKnw/mlxl3/blob/main/docs/desktop/trellis-v3.md) and choose the beta update channel in Desktop. Alternatively, verify the DMG below and drag Trellis Desktop into Applications. If an older updater reports code 23, quit Desktop and use the DMG. The app is ad-hoc signed without Apple notarization. macOS may require first-launch approval.
- **Mac stable** · Run `brew install --cask 0xzknw/mlxl3/mlxl3-desktop` for the stable app. The separate `mlxl3` formula installs the command-line engine only.
- **Windows x64** uses the separate Tauri app and ExLlamaV3 backend. Download the installer below and verify its checksum before running it.

## Distribution fixes

- The [website](https://mlxl3.0xzknw.tech/#homebrew) now offers a copyable Homebrew command next to the download options. The Terminal installer recognizes both Mac bundle names and preserves the existing CLI destination on upgrade.
- The [Homebrew cask](https://github.com/0xZKnw/homebrew-mlxl3/pull/1) selects the correct app name for each major version. Once Trellis 3 is stable, the download buttons will follow the stable release even when a newer preview exists.
- The updater test for the legacy interface renders small error codes at Retina resolution on CI. The Mac app ships with Rune.

## Source and downloads

[Desktop source](https://github.com/0xZKnw/mlxl3/tree/8088d65fe38f695a0120231638f703b501283239) `8088d65fe38f695a0120231638f703b501283239` · [bundled engine](https://github.com/0xZKnw/mlxl3/tree/54081c27d5083367d52752ec9277d07794dcd118) 2.0.65 from `54081c27d5083367d52752ec9277d07794dcd118` · MLX 0.32.2 · pi 1.8.0. No separate engine release.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [MLXL3-Desktop-v3.0.0-beta.16-b135-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.16/MLXL3-Desktop-v3.0.0-beta.16-b135-Apple-Silicon.dmg) | 164831908 | `24bba06d2ef4a59b564257ca1ef65ff0a715034caa952cbe1e8d73ccde1f0d9a` |
| [MLXL3-Desktop-v3.0.0-beta.16-b135-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.16/MLXL3-Desktop-v3.0.0-beta.16-b135-Apple-Silicon.dmg.sha256) | 118 | `1130566490fa1d462315910ac7fa4937e478855892bbd629f5da0d567fc33fa4` |
| [MLXL3-Desktop-v3.0.0-beta.16-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.16/MLXL3-Desktop-v3.0.0-beta.16-Windows-x64-setup.exe) | 26013649 | `35e365d135b68411ec0bc9c5b0f33b7d3a55cbea21fe3cdcc4da1f32fafa680f` |
| [MLXL3-Desktop-v3.0.0-beta.16-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.16/MLXL3-Desktop-v3.0.0-beta.16-Windows-x64-setup.exe.sha256) | 116 | `3063faa198411e0611465f2083d71bafedf3f5b2275ed59ff0f8eb22ce6877a4` |

## Verification and limits

- The mounted DMG passed image verification, strict deep signature checks and all four runtime manifest checks. Missing psm and blake3 debug objects may limit crash symbolication.
- On disposable copies of 2.5.20 and Beta 15, both installers replaced the app and restored the previous signed binary after a simulated launch failure. A separate headless test opened an isolated copy of a real workspace twice, retained messages, projects, model selection and a new draft, and restored the original bytes. Interactive relaunch was not tested.
- Local tests passed 371 Rune cases with 32 opt-in cases skipped by default, plus 81 website and installer cases. No performance change is claimed.
- The packaged Agent completed two turns each with MTP off and on using [Mia-AiLab Qwen4 EXL3 v2, 2 bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB).
- **Known limitation on Mac.** On an Apple M5 with 24 GB, [Kindling Qwen4 EXLR8 2.50 bpw](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4/tree/73fae1d0c5861237fa3f8b046edf25f8b27bdb4f) answered 2 + 2 correctly in two separate Rune bridge processes. Total test times were 24.55 and 104.78 seconds with a 4,096-token context, temperature 0 and a 96-token limit. Memory pressure rose during both runs. The earlier 120-second timeouts remain unexplained. For a lighter option, the 2.25 bpw variant completed the same check in Beta 14.
- All four [public files](https://github.com/0xZKnw/mlxl3/releases/tag/v3.0.0-beta.16) matched their published SHA-256 digests. The Mac updater selected build 135 for beta and 2.5.20 for stable.
- The [Windows workflow](https://github.com/0xZKnw/mlxl3/actions/runs/49328523158) passed 55 simulated worker tests, 96 UI tests, 136 Rust tests on Linux and 134 Rust tests on Windows. Installation and GPU inference on a physical Windows PC remain unverified.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for development and Mac qualification, the [Rune contributors](https://github.com/anomalyco/rune) for the Mac interface toolkit, [Homebrew](https://github.com/Homebrew/brew) for package distribution, [MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference, and the [Tauri](https://github.com/tauri-apps/tauri) and [ExLlamaV3](https://github.com/turboderp-org/exllamav3) teams for the Windows stack.
