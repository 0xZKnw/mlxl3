# MLXL3 Desktop 2.3.2

**Image to SVG no longer slows the whole Mac down, and the live drawing shows up right away. The quantization studio now converts with the engine itself.**

Desktop **2.3.2 / build 96** bundles MLXL3 engine **[2.0.42](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.42)**.

## Fixed

- **The Mac lagged during Image to SVG.**
  - The engine's memory kept growing while the model wrote the SVG, up to **17 GB on a 24 GB Mac**. macOS then swapped and every app slowed down.
  - With engine 2.0.42 it stays at about **6.5 GB** for the whole run, and the SVG is the same, byte for byte.
  - In one indicative pair of runs on a chart, writing went from 57.8 to 99.4 tokens per second. See the [engine notes](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.42) for the cause and the measurements.
- **The live drawing looked empty.**
  - The model first writes the SVG's definitions (gradients, filters), which draw nothing, often for several hundred tokens.
  - In 2.3.1, that invisible drawing replaced the waiting icon, so the panel stayed blank.
  - Now the panel shows the **SVG code being written** until the first shape appears. The live drawing then takes over.

## Changed

- **Quantization studio on the native converter** ([#249](https://github.com/0xZKnw/mlxl3/pull/249)).
  - The studio converts **LFM2 and LFM3** with the engine's own converter (`mlxl3-convert`): calibration capture, conversion, and quality validation against the engine's FP32 teacher.
  - PonyExl3, Python MLX and `mlx_lm` no longer ship. The DMG drops from 152 MB to 95 MB.
  - **LFM2-MoE and Ling conversion are no longer offered in the studio**, until the engine's calibration capture covers them.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

The **Images** page is shown on Macs that meet the Images requirements (Apple M5 and macOS 26.3 or later).

**Windows:** the installer is built by CI from this tag and attached to this release. It has no change of its own (Image to SVG is Mac-only).

## Verification and limits

- **Live drawing** (`tests/svg-vectorizer-check.swift`, part of `scripts/check-desktop.sh`):
  - Unit cases: when a partial document starts to draw. Shapes inside definitions, metadata and unfinished tags do not count.
  - Exhaustive check: on every prefix of a realistic SVG, the drawing starts exactly at the first painted shape.
  - The real controller publishes no image for definitions alone, then a non-transparent image at the first shape.
  - A deliberate bug (publishing the empty drawing again) made the check fail; it was then reverted.
- **End to end** through the real engine 2.0.42 on an Apple M5, on a chart (1,926 tokens): the first live image was not transparent, the final SVG was complete, and **Cancel** kept the partial drawing.
- **Not verified:**
  - the page in the running app, by eye (there is no automated UI test of this page);
  - output quality beyond 8,192 tokens, unchanged since 2.3.1;
  - a real conversion of a model through the studio, end to end. The packaged converter, its teacher and the studio's validation step were each checked on LFM3-1.7B (details in the [engine notes](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.42)), but not one full run from the studio window.
- CI of `main` for this source had not finished when this release was published (published without waiting, at the maintainer's request).

## Source and download

- Source: [`3f5392cc0`](https://github.com/0xZKnw/mlxl3/commit/3f5392cc0) (tag `v2.3.2`).
- `MLXL3-Desktop-v2.3.2-b96-Apple-Silicon.dmg`: 94,621,418 bytes, SHA-256 `2200391331d287ca86d29ff35af340cc3a6d823b872f896cd0f72e8f0edc785b`.
- `MLXL3-Desktop-v2.3.2-b96-Apple-Silicon.dmg.sha256`: 109 bytes.
- This DMG:
  - `hdiutil verify` valid.
  - The app of the mounted DMG passes `codesign --deep --strict`: version 2.3.2 / build 96, minimum macOS 26.2, arm64. `vtool` shows `minos 26.0` / `sdk 27.2`.
  - `build-info`: commit `3f5392cc0` with no tracked changes, `swift_sdk_version` 27.2, engine `engine-v2.0.42`.
  - Its five runtime files are identical to the engine 2.0.42 archive (`mlxl3` SHA-256 `7ad3922ba4ca1525af3ca9739bdf42f1fda0748d08f735244638dbe1f76339de`).
  - The bundled `mlxl3-convert` reports engine 2.0.42, commit `3f5392cc0b89`, and loads MLX only from the app's runtime (`@executable_path`, `@executable_path/../runtime`).
  - The app carries `LICENSE` (GPL-3.0), `LICENSES/` and `THIRD_PARTY_NOTICES.md`.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the reports and the native converter ([#249](https://github.com/0xZKnw/mlxl3/pull/249)).
- [PonyExl3](https://github.com/0xZKnw/mlxl3/tree/main/apps/MLXL3Studio/Vendor/PonyExl3) (Apache-2.0), whose conversion pipeline the native converter ports.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
