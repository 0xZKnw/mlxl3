# MLXL3 Desktop 2.5.6

**Qwen4 answers the next turn of a conversation in about a second instead of re-reading the whole conversation, and decodes 2 to 5 % faster. turboderp's Qwen4 3.17 bpw build now leads the Qwen family.**

Desktop **2.5.6 / build 105** bundles MLXL3 engine **[2.0.50](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.50)**. See the engine notes for the details and the checks.

## New

- **Qwen4 3.17 bpw by turboderp first in the Qwen family.** The catalog lists **Qwen4 · 35B · A3B · 3.17 bpw · Engram SSD** first.
  - It points to [turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3), branch `3.17bpw_h4_ng8`, pinned at revision `7caa9486`.
  - **Size.** About 36.7 GB to download:
    - 15.8 GB of weights (3.17 bits per weight, head in 4 bits);
    - a 20.8 GB Engram n-gram table, stored in 8 bits. It stays on the SSD and is read on every token.
  - QUALITY_AND_SPEED_PLACEHOLDER
  - 0xzknw's 2.46 bpw build (30 GB) stays in the catalog, right after it, and SourceHat's 2.0 bpw build further down.
  - It uses the Qwen4 sampling presets and reasoning levels.

## Performance

In the engine, for Qwen4:

- **Prompt cache.** From the second turn of a conversation, Qwen4 resumes where the previous turn's prompt ended instead of reading the whole conversation again. On 0xzknw's 2.46 bpw build, the wait before the first token of the next turn went from 8.8 s to 0.7 s at 2.2k tokens of conversation, from 20 s to 0.8 s at 8.4k, and from 66 s to 1.6 s at 16k. It works in Chat and Agent mode, and not with Memory saver.
- **Decoding** is 2 to 5 % faster, with the same output.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. The Windows app has no change in this release.

## Verification and limits

- **Engine:** see the engine 2.0.50 notes.
- **App changes:** one catalog entry, its sampling preset and the test fixtures that list the recommended models.
- CHECKS_PLACEHOLDER

## Source and download

To be filled in after the build.

## Acknowledgements

- [turboderp](https://github.com/turboderp-org/exllamav3) for the Qwen4 3.17 bpw EXL3 build, ExLlamaV3 and the EXL3 format.
- [0xZKnw](https://github.com/0xZKnw) for the Qwen4 2.46 bpw conversion and the maintainer work on this release.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for their Qwen4 EXL3 build and its chat template.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
