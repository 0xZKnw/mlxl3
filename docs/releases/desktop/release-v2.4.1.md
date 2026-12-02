# MLXL3 Desktop 2.4.1

**Schibsted Grotesk for the interface and the messages; OpenMono stays for code.**

Desktop **2.4.1 / build 98** bundles MLXL3 engine **[2.0.43](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.43)**. The engine is unchanged; the bundled binary is rebuilt from this source.

## New

- **A new interface typeface: [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk).** Desktop 2.4.0 set OpenMono everywhere. In 2.4.1:
  - **Schibsted Grotesk** is used for the interface, titles, numbers and message text. It was picked by the maintainer from side-by-side captures of several sans-serif families.
  - **OpenMono** stays for code: code blocks, inline code, the code editor, paths, commands, the ASCII aurora and the other places that were monospace before 2.4.0.
  - Weights are used as asked (no longer one step heavier), since Schibsted Grotesk is a variable font with its own weight range.
  - The OpenMono Nerd icons from 2.4.0 (languages, attachments, agent tool calls) are unchanged.
- **Settings → Appearance → conversation font:**
  - **Standard** is now Schibsted Grotesk (it was OpenMono in 2.4.0).
  - **Monospaced** is now OpenMono (it was SF Mono in 2.4.0).
  - **Rounded** and **Serif** are unchanged.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

Schibsted Grotesk adds about 360 KB to the app. If it is missing, the app falls back to SF Pro.

**Windows:** the installer is built by CI from this tag and attached to this release. It has no change of its own: the typefaces are Mac-only for now.

## Verification and limits

- **Fonts** (`MLXL3Studio --check-fonts`, part of `scripts/check-desktop.sh`):
  - Schibsted Grotesk registers with its 12 styles, and regular and bold resolve to different faces;
  - the conversation font names match the fonts they use;
  - the OpenMono and icon checks from 2.4.0 still pass (6 faces, 67 icons, 122 aliases, 15 languages, 12 files, 7 tool calls).
  - Removing `SchibstedGrotesk.ttf` from the app makes the check fail; it was then restored.
- **Full Desktop suite** (`scripts/check-desktop.sh`) passed on these Desktop sources before they were rebased onto the 2.4.0 publication commit. The rebase changed no app, test or script file, so the suite was not run again.
- **By eye**, in dark mode: the chat, a prose reply with headings and lists (new `--ui-preview-prose` fixture), code blocks, an agent run, the model library and Settings, through the app's preview fixtures.
- **Not verified:**
  - every page in light mode, by eye;
  - Windows, which keeps its own fonts.
- Live network checks were not run (`MLXL3_NETWORK_TESTS` unset), as in previous releases.
- **CI of this commit:** `Native Rust checks`, `EXL3 conversion contracts` and the Windows installer build passed. `Regression checks` failed in `desktop-and-protocol`: on the hosted runner, Vision did not read the large "214" token total on the Lab usage page. This job has not passed on `main` since 2026-11-26 (before 2.4.0) at a different OCR check each time, as the first failure stops the suite; the same check passed in the local full suite.

## Source and download

- Source: [`2c2ece327`](https://github.com/0xZKnw/mlxl3/commit/2c2ece327) (tag `v2.4.1`).
- `MLXL3-Desktop-v2.4.1-b98-Apple-Silicon.dmg`: 98,577,916 bytes, SHA-256 `cda1735d31f4390d2be52b28b0d6d1f71deaa3676ca157257d683d3ae46662d8`.
- `MLXL3-Desktop-v2.4.1-b98-Apple-Silicon.dmg.sha256`: 109 bytes.
- Checks on the DMG and app: `hdiutil verify` valid; `codesign --verify --deep --strict` passes; version 2.4.1, build 98; `build-info.json` names commit `2c2ece327`, no tracked changes, engine 2.0.43; the 11 font files and their licenses are in `Contents/Resources/Fonts`; `--check-fonts` passes on the app from the DMG.
- Bundled engine: `runtime-info` 2.0.43, commit `2c2ece327689`, bridge protocol 1, MLX and chat enabled (SHA-256 `a2a0a0d00f1a88544c6025225ae0c26141701d5bb2d33761096f479a94f5062a`). It is rebuilt from this source, so it is not byte-identical to the engine 2.0.43 archive; no engine code changed between the two sources.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the request and for choosing the typeface.
- [Schibsted](https://github.com/schibsted) and the [Schibsted Grotesk project authors](https://github.com/schibsted/schibsted-grotesk) for Schibsted Grotesk (SIL OFL 1.1), and [Google Fonts](https://github.com/google/fonts/tree/main/ofl/schibstedgrotesk) for the variable build bundled here.
- [Anomaly](https://github.com/anomalyco) for [OpenMono and OpenMono Nerd](https://github.com/anomalyco/openmono) (SIL OFL 1.1), and [Belleve Invis](https://github.com/be5invis) for [Iosevka](https://github.com/be5invis/Iosevka), which OpenMono is built on.
- [Nerd Fonts](https://github.com/ryanoasis/nerd-fonts) (Ryan L McIntyre), [Seti-UI](https://github.com/jesseweed/seti-ui) (Jesse Weed) and [Codicons](https://github.com/microsoft/vscode-codicons) (Microsoft) for the icons.
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
