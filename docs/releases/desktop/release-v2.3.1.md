# MLXL3 Desktop 2.3.1

**Image to SVG now draws the SVG while the model writes it, and never throws away a long drawing.**

Desktop **2.3.1 / build 95** bundles MLXL3 engine **[2.0.41](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.41)**. The engine is unchanged; the bundled binary is rebuilt from this source.

## New

- **Live drawing.** In **Images › Image to SVG**, the result panel now shows the SVG as it is written. It is redrawn each time the model completes an element, so shapes appear one after another. **Code** still shows the raw text, live or finished.

## Fixed

- **No more "SVG cut off: token limit reached."**
  - The model may now write up to **31,708 tokens**, its whole context, instead of 7,132. Detailed images, such as photos, can finish their SVG.
  - If a document still stops before its end, it is closed where it stopped and kept as the result, with a short grey note. This happens at the limit, or when you press **Cancel**. You can still preview, copy and save it.
  - Only an answer with no SVG at all is reported as an error.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

The **Images** page is shown on Macs that meet the Images requirements (Apple M5 and macOS 26.3 or later).

**Windows:** the installer is built by CI from this tag and attached to this release. It has no change of its own (Image to SVG is Mac-only).

## Verification and limits

- **Partial documents** (`tests/svg-vectorizer-check.swift`, part of `scripts/check-desktop.sh`):
  - Unit cases: incomplete root tag, `>` inside quoted values, comments, CDATA, nested elements.
  - Exhaustive check: every prefix of a realistic SVG yields well-formed XML.
  - A deliberate bug (comments not handled) was caught, then reverted.
- **End to end** through the real engine on an Apple M5, on an icon (691 tokens) and a chart (1,926 tokens): the drawing was rendered while it was written, the final SVG was complete, and **Cancel** kept the partial drawing.
- **Not verified:**
  - the page in the running app, by eye;
  - live drawing cost on SVGs much longer than 8,192 tokens;
  - output quality beyond 8,192 tokens: the 8-bit quantization was calibrated and checked up to 8,192 tokens, and the model declares 32,768.
- CI: the native coverage inventory, failing on `main` since [#243](https://github.com/0xZKnw/mlxl3/pull/243) and 2.3.0, is updated and passes locally. The `python-tools` job, already failing before 2.3.0, is not addressed.

## Source and download

- Source: [`5127b23a9`](https://github.com/0xZKnw/mlxl3/commit/5127b23a9) (tag `v2.3.1`).
- `MLXL3-Desktop-v2.3.1-b95-Apple-Silicon.dmg`: 152,236,947 bytes, SHA-256 `8e81f4f3b9fa645f2ba4cf67eb3004a60f465e8834154ec7780fb207117beb4a`.
- `MLXL3-Desktop-v2.3.1-b95-Apple-Silicon.dmg.sha256`: 109 bytes.
- This DMG:
  - `hdiutil verify` valid.
  - The app of the mounted DMG passes `codesign --deep --strict`: version 2.3.1 / build 95, minimum macOS 26.2, arm64. `vtool` shows `minos 26.0` / `sdk 27.2`.
  - `build-info`: commit `5127b23a9` with no tracked changes, `swift_sdk_version` 27.2.
  - Its runtime `mlxl3` reports engine 2.0.41, commit `5127b23a9661`, bridge protocol 1, MLX and chat enabled (SHA-256 `d9cfb730d2b18d4d06ae4bb8199167068652c4f84dbbce49755e836730285ef3`). It is rebuilt from this source, so it is not byte-identical to the engine 2.0.41 archive; no engine code changed between the two sources.
  - The app carries `LICENSE` (GPL-3.0), `LICENSES/` and `THIRD_PARTY_NOTICES.md`.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the request and the report.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
