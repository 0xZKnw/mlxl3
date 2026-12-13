# Trellis Desktop 3.0.0 Beta 9 · build 128

On Mac, Beta 9 brings a quieter workspace, a shortcut to resume your last task and more ways to navigate with **⌘K**. Your existing style stays selected. To enable the animated ASCII texture on the home screen, choose **Settings → Appearance → Graphite**. The stable channel remains on MLXL3 Desktop 2.5.20.

## Appearance and navigation

- New installations and appearance resets start in Minimal with a neutral accent. Light and dark themes use warm greys. The retired Iris preset loads as Neutral. Existing style choices and explicit custom colours remain available.
- Graphite keeps its lighter home texture. Aurora and Aurora ASCII use monochrome light. The macOS Reduce Motion setting now suppresses these backgrounds. The settings previews reflect the new colours.
- The task composer, sidebar, library, settings and search share updated spacing, stronger focus indicators and more consistent selection states. Installed models are grouped in one list. The generation inspector now has an opaque background so the conversation stays out of the way.
- When the Agent workspace has fewer than 640 points available, use **Generation settings** for supported acceleration options. The toolbar leaves more room for the task title and model.

## Resume and search

- **Resume** opens the most recently active Agent task with messages in the current project. A pencil beside a task in the sidebar marks an unsent draft. Switching back restores the draft.
- Use **⌘K** to reach projects, Decision, the local server and image generation on supported Macs. With a query, matching workspace items come before commands. The combined list remains limited to 100 results.
- New tasks clear stale search filters and leave the Image page cleanly. The mode shortcuts respect the generation lock. Reopening an imported project now checks activity dates and handles mixed-case project identifiers consistently.

## Installation and compatibility

Apple Silicon with macOS 26.2 or newer. Back up your work before testing the beta. Verify the checksum, open the DMG and drag Trellis Desktop to Applications. Use the beta channel for prerelease updates. The app is ad-hoc signed without Apple notarization. Windows x64 uses a separate Tauri app with the ExLlamaV3 backend. Its sources are unchanged from Beta 8. The Rune changes above apply to macOS. Download the x64 installer and check its SHA-256 before running it.

The engine, converter and pi were reused from Beta 8. The existing Agent permissions are unchanged. Commands may affect files outside the selected folder and can delete files without confirmation. Experimental PR #298 remains excluded.

## Downloads

Source `18bc6be9248830da7c906d6adabac00a8a3bcd54`. Engine 2.0.65 reports `03b3c6fb2aac-dirty` with SHA-256 `ff1e8a73455151a073af1fc04f3c2934bd20ff175acf8c87f1e8954fb0ca8b9f`, matching the Beta 8 engine. MLX 0.32.2 and pi 1.8.0.

- [MLXL3-Desktop-v3.0.0-beta.9-b128-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.9/MLXL3-Desktop-v3.0.0-beta.9-b128-Apple-Silicon.dmg) · 164,363,068 bytes · SHA-256 `3d70b39530a86708608e80ae5d24680d327f4754b66590cbcfbd7b6e6905bfc5`.
- [MLXL3-Desktop-v3.0.0-beta.9-b128-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.9/MLXL3-Desktop-v3.0.0-beta.9-b128-Apple-Silicon.dmg.sha256) · 117 bytes · SHA-256 `05fe54fe5c584bbaf0b791f058f4a63f1b371e4981a3945ff5cb4834981cdd1f`.
- [MLXL3-Desktop-v3.0.0-beta.9-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.9/MLXL3-Desktop-v3.0.0-beta.9-Windows-x64-setup.exe) · 26,011,270 bytes · SHA-256 `8cba5fc475d789856748df9e91171027ca8e8098d3251d8d67830e6e12166e02`.
- [MLXL3-Desktop-v3.0.0-beta.9-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.9/MLXL3-Desktop-v3.0.0-beta.9-Windows-x64-setup.exe.sha256) · 115 bytes · SHA-256 `70fba8d337e3ec938a3bb491a2f62b66e5d60e13d9d64f65286f937f20a4ebe6`.
- `MLXL3Studio` · 59,167,616 bytes · SHA-256 `efab1a44854954299f63b4d614b8283a546822c8f846b9e917207fd99bc8c0c0`.

## Verification and limits

- The [Windows build and upload](https://github.com/0xZKnw/mlxl3/actions/runs/49047907195) passed. The workflow ran 55 worker tests with a simulated backend, 96 UI tests and 136 Rust tests on Linux, plus 134 Rust tests on Windows. The sizes and SHA-256 digests of all four downloads matched the release metadata. Each checksum file verified its installer. The downloaded DMG also passed hdiutil verification.

- Rustfmt, Clippy with warnings denied, test-target type checking and the local debug build passed. The focused run passed 24 tests. The full serial Rune suite passed 340 tests with 31 opt-in tests ignored. Cases include draft recovery, local search navigation through 200 messages, mixed-case project IDs, neutral defaults and a live Reduce Motion change.
- Kani 0.68.0 checked the compact-toolbar decision for symbolic 32-bit unsigned widths and both inspector states. The desktop harness at unwind 4 passed 114 checks and reached all ten coverage goals. This does not verify physical layouts, colour perception, GPU code or user interactions.
- Inspected headless Rune views at 820 × 600 and 1180 × 780. The first-run, home, search and inspector captures use disposable scene data. No inference speed or frame rate improvement is claimed.
- The downloaded Beta 8 package and the Beta 9 build were checked separately. The mounted Beta 9 DMG passed signature and arm64 checks. The four runtime files matched the manifest. On a disposable copy, the updater installed build 128 over build 127 and restored the previous binary after a simulated launch failure. Both checks substituted a background render for LaunchServices. macOS logged a sandbox extension warning on both temporary launches. Both renders completed. The build reported missing psm and blake3 debug objects, which may affect crash reports, and a deprecated hdiutil command.
- The Rune checks ran locally. The release event does not trigger the Rune test workflow. A real user upgrade, VoiceOver, a physical Windows GPU test and new model inference runs remain unverified. See the [verification log](https://github.com/0xZKnw/mlxl3/blob/0f69cb7dfeeeff34a3c960485697bb93d8dc2482/opti.md) and [migration guide](https://github.com/0xZKnw/mlxl3/blob/18bc6be9248830da7c906d6adabac00a8a3bcd54/docs/desktop/trellis-v3.md).

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for maintaining Trellis Desktop, [Lucas Bauduin](https://github.com/HENK0O) for the Qwen4 work in the reused engine and [Anomaly](https://github.com/anomalyco/rune) for Rune's native rendering, virtual lists and motion APIs.
