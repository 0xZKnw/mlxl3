# MLXL3 Desktop 2.3.0

**Turn an image into an editable SVG, entirely on your Mac.** Images gain an **Image to SVG** page powered by Unlimited-SVG. The app is also much lighter to download and install.

Desktop **2.3.0 / build 94** bundles MLXL3 engine **[2.0.41](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.41)**.

## New

- **Images › Image to SVG.**
  - Drop or choose an image (PNG, JPEG, HEIC…). Press **Vectorize** (⌘↩).
  - [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) writes an SVG document. You watch the code appear live, then see it rendered.
  - Switch between the preview and the code, **Copy** the code, or **Save** it as `.svg`. **Cancel** stops the run at once.
  - Two styles: **Graphic / icon** (greedy, for icons, logos, illustrations and charts) and **Photo** (sampling at 0.6).
  - The model is downloaded on first use: [`0xzknw/Unlimited-SVG-EXL3-8bpw`](https://huggingface.co/0xzknw/Unlimited-SVG-EXL3-8bpw), 4.1 GB. It is pinned to a fixed revision and every file is checked against its SHA-256. An existing `hf download` of that repository is found and reused.
  - It runs in the MLXL3 engine (`mlxl3 svg`), with no Python.
- **OpenAI tool calling in the local server** (engine 2.0.41, [#248](https://github.com/0xZKnw/mlxl3/pull/248)). Agent clients such as OpenCode, Continue Agent or Zed with tools can now use the **Server** tab. See [`docs/integrations.md`](https://github.com/0xZKnw/mlxl3/blob/main/docs/integrations.md).
- **Support MLXL3 in Settings → License** ([#246](https://github.com/0xZKnw/mlxl3/pull/246)): a quiet **Star on GitHub** button. No popup, no counter, no network call. Also on Windows.

## Changed

- **Lighter app** ([#243](https://github.com/0xZKnw/mlxl3/pull/243)). Figures are from that pull request:
  - DMG 252 MB → about 172 MB; app on disk 609 MB → 430 MB.
  - How: the quantizer now shares the engine's MLX files, the DMG is compressed with LZFSE, the app binary is stripped (symbols kept outside the DMG), and the quantizer no longer bundles scipy and PIL.
  - An interrupted update could leave full copies of the app in /Applications. They are now removed after the next successful update.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

The **Images** page, and so Image to SVG, is shown on Macs that meet the Images requirements (Apple M5 and macOS 26.3 or later).

**Windows:** the installer is built by CI from this tag and attached to this release. Image to SVG is Mac-only.

## Verification and limits

- **Image to SVG**, on an Apple M5:
  - The page's controller was run end to end through the real engine: SVG streamed, well-formed, rendered by AppKit (1024 × 1024). Cancelling stops the engine within 10 s.
  - Model discovery (managed folder, Hugging Face cache, truncated files) and event parsing are covered by `tests/svg-vectorizer-check.swift`, now part of `scripts/check-desktop.sh`.
  - Model quality: see [engine 2.0.41](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.41).
  - **Not verified:** the page was not reviewed visually in a running app, and there is no automated UI test of it. The Photo style was not validated on photos.
- The lighter-app figures come from [#243](https://github.com/0xZKnw/mlxl3/pull/243) and were not measured again on this DMG.
- **Not run:** Kani, and the full local `check-desktop.sh` suite (CI runs it).
- **CI of `main` for this source had not finished when this release was published** (published without waiting, at the maintainer's request).

## Source and download

- Source: [`7a38291c0`](https://github.com/0xZKnw/mlxl3/commit/7a38291c0) (tag `v2.3.0`).
- `MLXL3-Desktop-v2.3.0-b94-Apple-Silicon.dmg`: 154,927,331 bytes, SHA-256 `7d73eaf35dbbbfdd0b28bf6730664c9c8a30c8234d51c30af0e44e39dabefa17`.
- `MLXL3-Desktop-v2.3.0-b94-Apple-Silicon.dmg.sha256`: 109 bytes.
- This DMG:
  - `hdiutil verify` valid.
  - The app of the mounted DMG passes `codesign --deep --strict`: version 2.3.0 / build 94, minimum macOS 26.2, arm64. `vtool` shows `minos 26.0` / `sdk 27.2`.
  - `build-info`: commit `7a38291c0` with no tracked changes, `swift_sdk_version` 27.2.
  - Its runtime (`mlxl3`, MLX libraries, `engine.json`) is byte-identical to the [engine 2.0.41](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.41) archive. `runtime-info`: 2.0.41, bridge protocol 1.
  - The app carries `LICENSE` (GPL-3.0), `LICENSES/` and `THIRD_PARTY_NOTICES.md`.
  - The DMG is 155 MB, against 243 MB for 2.2.2.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the requests, the GitHub star link ([#246](https://github.com/0xZKnw/mlxl3/pull/246)), the lighter app ([#243](https://github.com/0xZKnw/mlxl3/pull/243)), OpenAI tool calling ([#248](https://github.com/0xZKnw/mlxl3/pull/248)), and the integration and performance docs ([#247](https://github.com/0xZKnw/mlxl3/pull/247), [#245](https://github.com/0xZKnw/mlxl3/pull/245)).
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [Youssof Altoukhi / MTPLX](https://github.com/youssofal/mtplx) for MTP speculative decoding, credited in Settings.
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
