# MLXL3 Desktop 2.5.5

**Qwen4 by 0xzknw now leads the Qwen family: a 30 GB download instead of 56 GB, and closer to the original model. In Agent mode, Qwen4 thinks in its thinking block again and runs the tools it calls after writing text.**

Desktop **2.5.5 / build 104** bundles MLXL3 engine **[2.0.49](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.49)**. See the engine notes for the details and the checks.

## New

- **Qwen4 2.46 bpw first in the Qwen family.** The catalog lists **Qwen4 · 35B · A3B · 2.46 bpw · Engram SSD** first.
  - It points to [0xzknw/Qwen4-35B-A3B-EXL3-2.46bpw](https://huggingface.co/0xzknw/Qwen4-35B-A3B-EXL3-2.46bpw), pinned at revision `92e141bb`.
  - **Size.** About 30 GB to download:
    - 14.2 GB of weights;
    - a 15.7 GB Engram n-gram table, stored in 6 bits. It stays on the SSD and is read on every token.
  - **Quality.** Its model card measures it against the BF16 model on wikitext-2:
    - KL divergence 0.176 against 0.236 for the SourceHat 2.0 bpw build;
    - top-1 agreement 84.2 % against 81.3 %.
  - The SourceHat 2.0 bpw entry stays in the catalog, after it.
  - It uses the Qwen4 sampling presets and reasoning levels.

## Fixes

- **Qwen4 in Agent mode** (in the engine):
  - from the second turn on, thinking now stays in the thinking block instead of appearing as answer text;
  - tool calls written right after text now run, instead of showing as raw `<tool_call>` text.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. The Windows app has no change in this release.

## Verification and limits

- **Engine:** see the engine 2.0.49 notes. On the real model, the 2.46 bpw build loaded and answered correctly at every reasoning level, and a client tool call was parsed.
- **App changes:** the catalog entry, its sampling preset and the test fixtures that list the recommended models.
- **Not run:**
  - `scripts/check-desktop.sh` was not run for this release. Desktop 2.5.4 passed it, and this release changes only data (one catalog entry, one preset key and the matching test lists);
  - a 30 GB download from the app;
  - a conversation driven by hand in the built app.

## Source and download

- Source: [`3a8caeb88`](https://github.com/0xZKnw/mlxl3/commit/3a8caeb88bf99956163a1e35d7844a638390f287) (tag `v2.5.5`).
- `MLXL3-Desktop-v2.5.5-b104-Apple-Silicon.dmg`: 99,147,683 bytes, SHA-256 `58ce49affdc38a3b48447b24a76d77ba91fa856a6e65183578c38353f980eae5`.
- `MLXL3-Desktop-v2.5.5-b104-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes;
  - version 2.5.5, build 104;
  - `build-info.json` names commit `3a8caeb88`, with no tracked changes, engine 2.0.49 and the macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.49, commit `3a8caeb88bf9`, SHA-256 `f34f544f44b387882c68a84ea8255bb3956b17dc75d0f09b160e05bead963062`. It is identical to the binary in the engine 2.0.49 archive, which passed the Qwen4 2.46 bpw smoke test.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the Qwen4 2.46 bpw EXL3 conversion and the maintainer work on this release.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the n-gram trellis codec.
- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for their Qwen4 EXL3 build and its chat template.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
