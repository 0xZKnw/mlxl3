# MLXL3 Desktop 2.3.2

**Image to SVG no longer slows the whole Mac down, and the live drawing shows up right away.**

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
  - output quality beyond 8,192 tokens, unchanged since 2.3.1.

## Source and download

Filled in after the build.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the reports.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
