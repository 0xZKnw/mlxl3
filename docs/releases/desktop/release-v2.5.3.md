# MLXL3 Desktop 2.5.3

**In Agent mode, the model now sees where its task stands: after each step it reads a one-line status with the step number and how full its context is.**

Desktop **2.5.3 / build 102** bundles MLXL3 engine **[2.0.47](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.47)**. See the engine notes for the details and the checks.

## New

- **Agent status line.** The last tool result of each Agent step now ends with a line such as `[Status: step 5 of 256 · context 9812 of 32768 tokens (29%)]`.
  - It gives facts only, no advice, so the model can pace its reads and outputs before the context fills.
  - It follows the "meter" of Freehand ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442)).
  - The app turns it on automatically in Agent mode when the engine announces it. Chat is unchanged.
  - The line is for the model: it does not appear in the tool cards of the conversation.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. The Windows app has no change in this release.

## Verification and limits

- **App checks on the source of this change:** `scripts/check-desktop.sh --skip-preferences` passed in 690 s, including:
  - Studio modes: 2,631 checks, among them the new ones. An Agent turn on an engine that announces the status line asks for it; an older engine and Chat do not.
  - Agent sandbox: 635 checks. Agent protocol: 153. Python suite: 97 passed.
- **Engine:** see the engine 2.0.47 notes. The line was checked on Inkling 2 Mini over 6 real Agent tasks; no speed or success gain is claimed.
- **Not run for this release, at the maintainer's request:**
  - the suites on the release build itself;
  - `scripts/check-desktop.sh --preferences-only` (icon, context memory, voice, preferences, response UI; not touched by this change).
- **Not verified:** an Agent task driven by hand in the built app. The line was measured through the engine's bridge, the same process the app starts.

## Source and download

- Source: [`6ba3fbc85`](https://github.com/0xZKnw/mlxl3/commit/6ba3fbc850321fd4d935fc5bd2975587b80f3e92) (tag `v2.5.3`).
- `MLXL3-Desktop-v2.5.3-b102-Apple-Silicon.dmg`: 98,784,495 bytes, SHA-256 `c9cc370352e78d0c397a692fbd17181b98e7be8aa01964379629aafca48120c5`.
- `MLXL3-Desktop-v2.5.3-b102-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes.
  - Version 2.5.3, build 102.
  - `build-info.json` names commit `6ba3fbc85`, with no tracked changes, engine 2.0.47 and the macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.47, commit `6ba3fbc85032`, SHA-256 `2cc9e429f56a9cc52bbc76fbdadb8acb5a3131920aacdc7a5db18da4016f3cb1`. It is identical to the binary in the engine 2.0.47 archive.

## Acknowledgements

- The authors of Freehand ([arXiv:2612.02442](https://arxiv.org/abs/2612.02442), [microsoft/FreeHand](https://github.com/microsoft/FreeHand)) for the status footer idea.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the pull request [#262](https://github.com/0xZKnw/mlxl3/pull/262).
