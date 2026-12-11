# Trellis Desktop 3.0.0 Beta 4

Build 123 refreshes the Mac workspace. Start a task from the sidebar, drop files into the composer and choose where the agent works. If you need a model first, Trellis keeps your draft while you choose one.

## What's new on macOS

- Graphite ASCII now shows the Trellis mark in light and dark mode. The sidebar has a dedicated New Task button, and 104 controls use redrawn vector icons.
- The folder picker stays below the composer. The home screen indicates whether the agent works on a private copy or edits the selected folder directly.
- Reply speed stays visible. Click it to expand the full generation statistics.

## Fixes

- Sending without a selected model opens Models and preserves your text, files and working folder.
- Long drafts scroll inside the editor, keeping the send button and folder picker accessible.
- ⌘K reveals a hidden sidebar. The downloads button opens the download panel directly.

## Installation and compatibility

On Apple Silicon with macOS 26.2 or later, select the beta channel or open the DMG and drag Trellis Desktop into Applications. The app is ad-hoc signed and has no Apple notarization. Windows x64 uses its existing interface and a separate installer built by GitHub Actions.

## Verification and known limits

The DMG passed its integrity check. The mounted Mac app passed deep signature, arm64, version and runtime manifest checks. The bundled engine listed models and pi started. Seven focused tests passed on the release source. The full test suite and live model inference were skipped for this beta. Two missing object files may limit crash symbolication in psm and blake3.

If an update stops with error 23, install the DMG manually. The [Swift installer fix](https://github.com/0xZKnw/mlxl3/pull/289) does not change the Rune installer shipped here. An existing [Swift catalog test failure](https://github.com/0xZKnw/mlxl3/actions/runs/48861497934) remains open.

## Source and downloads

- [Desktop source](https://github.com/0xZKnw/mlxl3/commit/bdf3660a95868f5317f3530cec0a2745d96c7a95) `bdf3660a95868f5317f3530cec0a2745d96c7a95`.
- The bundled engine is the same 2.0.65 binary as Beta 3, reporting `cc7987469daf-dirty`. SHA-256 `ae85fd6de1c0722ec9dc38fcbe288cce4527c0ca41ab5d08092b79d683dc1339`.
- [MLXL3-Desktop-v3.0.0-beta.4-b123-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.4/MLXL3-Desktop-v3.0.0-beta.4-b123-Apple-Silicon.dmg) · 164,922,495 bytes · SHA-256 `ad688350b577bf0b1b5c53c4cd8617558eb3512d765157620a57d4c3f8919f4d`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the [icon set](https://github.com/0xZKnw/mlxl3/pull/288) and [workspace redesign](https://github.com/0xZKnw/mlxl3/pull/290), and to [Anomaly](https://github.com/anomalyco/rune) for the Rune framework and its headless UI testing tools.
