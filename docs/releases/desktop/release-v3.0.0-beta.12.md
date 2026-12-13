# Trellis Desktop 3.0.0 Beta 12 · build 131

On Mac, choose **Plan** to discuss a task before giving the agent tools. Use **⌥⇧Space** from another app to search Trellis or prepare a draft. Open **Activity** with **⌘⇧J** to check progress and manage memory.

## New on macOS

- **Plan** disables tools, extensions, skills and MCP for one question. Your next ordinary Agent message restores the usual tools. Editing or retrying a Plan question keeps it in Plan mode.
- **Project notes** let you save one note per line. Trellis includes up to three relevant notes from the conversation's project based on matching words. Notes over 1,024 bytes are skipped. These notes follow project instructions independently of the general memory setting.
- **Floating palette** opens while Trellis is running. Draft never submits a message. If the composer already contains text or attachments, the palette opens search instead. The shortcut is enabled by default. Change it in Settings → General and relaunch.
- **Activity** brings together replies, downloads, conversions, images, comparisons and calibration. Pause and resume model downloads, stop running tasks and opt into background completion notifications. Copy a local diagnostic report without prompts, paths, model names or raw errors. Trellis does not upload it.
- **Memory pressure** warnings offer a smaller context when the current conversation fits. Choosing Reduce applies the Battery preset, reloads the model, turns off MTP, enables memory saver and sets the idle unload delay to one minute. Automatic MTP calibration runs on compatible idle configurations and waits during memory pressure. Activity also offers manual calibration where available.
- **Previews** support basic Markdown, JSON and simple CSV or TSV blocks up to 64 KiB. Two-column tables with non-negative numeric values can display a chart. Complex CSV falls back to text.
- **Lab** lets you mark a preferred answer for the current comparison and see memory readings when the engine reports them.

## Fixes

- Resuming an interrupted plan, switching drafts and regenerating a plan preserve its tool restrictions. Returning to Agent restores the standard pi tools even when pi saved the previous tool selection.
- Project instructions stay with the conversation if you change the sidebar filter while a model loads.
- Lab metrics fit narrow windows. Sidebar and Activity transitions respect Reduce Motion.

## Installation and compatibility

- **Mac** requires Apple Silicon and macOS 26.2 or later. Back up your workspace. Select the beta update channel or verify the DMG checksum, open the disk image and drag Trellis Desktop into Applications. The app is ad-hoc signed without Apple notarization.
- Woodcut (Estampe) remains the default. Existing appearance preferences are preserved. Ordinary Agent permissions are unchanged. Commands may affect files outside the selected folder.
- **Windows x64** uses the separate Tauri app and ExLlamaV3 worker. The Windows sources are unchanged from Beta 11. The new Rune features above are Mac-only. Verify the installer checksum before running it.
- This is a Desktop prerelease. The stable channel remains on MLXL3 Desktop 2.5.20.

## Downloads

Source [`60826209358d2a36b97d93a57fad76d1e789d202`](https://github.com/0xZKnw/mlxl3/commit/60826209358d2a36b97d93a57fad76d1e789d202). The Mac package reuses MLX 0.32.2 and engine 2.0.65, SHA-256 `ff1e8a73455151a073af1fc04f3c2934bd20ff175acf8c87f1e8954fb0ca8b9f`.

- [MLXL3-Desktop-v3.0.0-beta.12-b131-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.12/MLXL3-Desktop-v3.0.0-beta.12-b131-Apple-Silicon.dmg) · 164,449,378 bytes · SHA-256 `2e010acc048d575703265748d389b87a3f6dbf6589aab6e031d17b8901a12fbc`.
- [MLXL3-Desktop-v3.0.0-beta.12-b131-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.12/MLXL3-Desktop-v3.0.0-beta.12-b131-Apple-Silicon.dmg.sha256) · 118 bytes · SHA-256 `bed227aa43b65c065dd7b4af3a86144c6ce8c677f404e3e8c8e4c70cc118007f`.
- Bundled `MLXL3Studio` · 59,712,112 bytes · SHA-256 `0dc6154d982b54b27e6a338b1b0733262c853887d0a2865bfa9fd0f2e2fdffb9`.
- [MLXL3-Desktop-v3.0.0-beta.12-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.12/MLXL3-Desktop-v3.0.0-beta.12-Windows-x64-setup.exe.sha256) · 116 bytes · SHA-256 `3dc2c7746ce3f1fb7923ab8de8882e7910536e63d8ffd32827c2bac57b4530b1`.
- [MLXL3-Desktop-v3.0.0-beta.12-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.12/MLXL3-Desktop-v3.0.0-beta.12-Windows-x64-setup.exe) · 26,016,548 bytes · SHA-256 `47076e03a10414a9b9e3fc6e7810f0b65bfd20ec72595d9e9ae10144416507bf`.

## Verification and limits

- All four public downloads matched the sizes and SHA-256 digests reported by GitHub. Both checksum files verified the corresponding installers. The downloaded DMG also passed hdiutil verification.
- The [Windows release workflow](https://github.com/0xZKnw/mlxl3/actions/runs/49114650350) passed on the tagged commit. It ran 55 worker tests with a simulated backend, 96 UI tests, 136 Rust tests on Linux and 134 Rust tests on Windows. The installer was built and uploaded. Installation on a physical Windows PC and GPU inference remain unverified.
- The local Rune suite passed 359 tests with 31 opt-in cases skipped. Rustfmt, type checking, strict Clippy and the release build passed. Three bounded Kani harnesses checked 296 assertions and reached 26 coverage goals at unwind bounds 4 and 12. They cover selected workspace, layout, memory and model-control calculations.
- With bundled pi 1.8.0 and a local test endpoint, an Agent → Plan → Agent session exposed 7 → 0 → 7 tools for text and 8 → 0 → 8 with screenshot support. These checks used simulated model responses.
- Keyboard search located the target in 5,000 synthetic messages and preserved the draft. The interface was reviewed at three window sizes. Rune's virtual desktop verified palette handoff. Six captures of long conversations, project documents and streaming matched Beta 11. No inference speedup is claimed.
- The mounted DMG passed integrity, signature, architecture, version and runtime manifest checks. Missing psm and blake3 debug objects may affect crash reports. The build also reported deprecated hdiutil commands. A live upgrade, physical global shortcut, macOS notification delivery, real critical memory pressure, external MCP servers and new GPU inference were not verified.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for Trellis Desktop and testing feedback, [Anomaly](https://github.com/anomalyco/rune) for Rune and its virtual desktop, the [pi contributors](https://github.com/earendil-works/pi) for the Agent runtime, [MLX contributors](https://github.com/ml-explore/mlx) for Apple Silicon inference and [Lucas Bauduin](https://github.com/HENK0O) for Qwen4 support in the reused engine.
