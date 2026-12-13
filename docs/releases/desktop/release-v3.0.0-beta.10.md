# Trellis Desktop 3.0.0 Beta 10 · build 129

**Woodcut (Estampe in French) is the new default on Mac.** Open a new Agent task to see the mountain lake. If you already chose a style, Trellis keeps it. To try the new look, open **Settings → Appearance → Woodcut**. Resetting appearance also selects Woodcut. Graphite, Minimal and both Aurora styles remain available.

## A new home for Agent

- A 251 × 64 ASCII landscape brings together mountains, pines and a lake. Only the reflections move. Turn on Reduce Motion in macOS to keep the water still. An orange sun appears from 06:00 to 20:00 local time and a crescent appears at night. Trellis uses the system clock without requesting your location.
- Use the button below the Trellis logo to expand the task list. The compact sidebar keeps new tasks, search, projects, history and settings within reach.
- Choose a folder directly in the composer. Open the Agent menu beside the microphone to switch modes or manage MCP tools. Resume the last active task in your project from below the composer. To switch or unload a model, open the model menu in the top bar.

## Installation and compatibility

This is a prerelease. The stable channel stays on MLXL3 Desktop 2.5.20. Back up your workspace before testing. See the [migration guide](https://github.com/0xZKnw/mlxl3/blob/f83a10e0c6605e61a4856a0de6b2f4dcd2d72ad0/docs/desktop/trellis-v3.md) for recovery instructions.

- **Mac** requires Apple Silicon and macOS 26.2 or later. Verify the SHA-256, open the DMG and drag Trellis Desktop to Applications. The app is ad-hoc signed without Apple notarization. Choose the beta channel for prerelease updates.
- **Windows x64** uses the separate Tauri app and ExLlamaV3 backend. Its sources are unchanged from Beta 9. Woodcut and the Rune navigation changes are specific to macOS. Download the x64 installer and verify its SHA-256 before running it.
- Agent permissions are unchanged. Commands can affect files outside the selected folder and delete files without confirmation. Experimental PR #298 remains excluded.

## Downloads

Source [`f83a10e0c6605e61a4856a0de6b2f4dcd2d72ad0`](https://github.com/0xZKnw/mlxl3/commit/f83a10e0c6605e61a4856a0de6b2f4dcd2d72ad0). The Mac package reuses the Beta 9 runtime with MLX 0.32.2 and engine 2.0.65, SHA-256 `ff1e8a73455151a073af1fc04f3c2934bd20ff175acf8c87f1e8954fb0ca8b9f`.

- [MLXL3-Desktop-v3.0.0-beta.10-b129-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.10/MLXL3-Desktop-v3.0.0-beta.10-b129-Apple-Silicon.dmg) · 163,832,098 bytes · SHA-256 `11e1e51d335f05b0062a75861b7c768da3717351ad9eeacb04c6d56e8193d844`.
- [MLXL3-Desktop-v3.0.0-beta.10-b129-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.10/MLXL3-Desktop-v3.0.0-beta.10-b129-Apple-Silicon.dmg.sha256) · 118 bytes · SHA-256 `da442464b2982720bf4e4cd2b4716385660daa3c2ff36f0e7c5dfacbdaac3722`.
- [MLXL3-Desktop-v3.0.0-beta.10-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.10/MLXL3-Desktop-v3.0.0-beta.10-Windows-x64-setup.exe) · 26,015,968 bytes · SHA-256 `545bb2bc079e9bd950a1e9cc4444d1833ec28ee83c546ade08ed7189caa0b2d9`.
- [MLXL3-Desktop-v3.0.0-beta.10-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.10/MLXL3-Desktop-v3.0.0-beta.10-Windows-x64-setup.exe.sha256) · 116 bytes · SHA-256 `b6459bf8aa477c65fcafa9aa0daef278457cff2acf8d4fe4cedf3938838ef742`.
- Bundled `MLXL3Studio` · 57,755,920 bytes · SHA-256 `18332f93eafc435d02ac51b2fb0b8d5644f413accb22b6617c297dec8be64005`.

## Verification and limits

- The [Windows build and upload](https://github.com/0xZKnw/mlxl3/actions/runs/49052902157) passed. The workflow passed 55 worker tests with a simulated backend, 96 UI tests and 136 Rust tests on Linux, plus 134 Rust tests on Windows. The sizes and SHA-256 digests of all four downloads matched GitHub's metadata. Both downloaded checksum files verified their installers. The downloaded DMG passed hdiutil verification.
- In this release the compact sidebar divider extends behind the macOS window buttons. Expanding the sidebar clears the overlap.
- Rustfmt, Clippy with warnings denied and test-target type checking passed locally. The serial Rune suite passed 347 tests with 31 opt-in tests ignored. All seven Woodcut tests passed, including defaults, style persistence, draft recovery, menus, compact layouts and Reduce Motion.
- Kani 0.68.0 passed 14 checks and reached all four coverage goals for glyph mapping over all byte inputs and local minutes in 0–1439 over signed 64-bit time and offset inputs. These checks cover CPU logic only.
- The mounted DMG passed integrity, arm64, signature and runtime manifest checks. We inspected Rune captures from 820 × 600 to 1586 × 992 with disposable data. Two frames 2.7 seconds apart had identical upper regions and different lake reflections. The build reported missing psm and blake3 debug objects, which may affect crash reports, and a deprecated hdiutil command. Captures completed despite a macOS sandbox extension warning on the read-only mount.
- No new model inference, physical Windows GPU, VoiceOver or live upgrade test was run for this build. No performance gain is claimed. See the [local verification log](https://github.com/0xZKnw/mlxl3/blob/f4d42018f6d6aba035d707e9c6890020de222997/opti.md).

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for Trellis Desktop and the Woodcut design, [Lucas Bauduin](https://github.com/HENK0O) for the Qwen4 work in the reused engine and [Anomaly](https://github.com/anomalyco/rune) for Rune's native rendering and motion APIs.
