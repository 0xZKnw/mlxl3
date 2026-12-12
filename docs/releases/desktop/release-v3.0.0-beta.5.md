# Trellis Desktop 3.0.0 Beta 5

Build 124 makes replies easier to follow on Mac, especially when a model pauses and then sends several words at once.

## What's new on macOS

- Trellis shows the first available Agent text on the next display poll, including after a pause. During a burst, the app groups updates at 33 ms intervals.
- New words fade in over 120 ms in live answers and expanded reasoning. The message grows smoothly as lines wrap. Saved conversations keep their existing layout.

## Fixes

- A final queued fragment can now refresh the conversation even when no further event arrives.
- Stop flushes the pending Agent text. Reasoning, tool calls and answer text keep their original order.

## Installation and compatibility

On Apple Silicon with macOS 26.2 or later, select the beta update channel or open the DMG and drag Trellis Desktop to Applications. The Mac app is ad-hoc signed and has no Apple notarization. If the updater reports error 23, install the DMG manually.

The streaming changes apply to the Mac Rune interface. The separate Windows x64 build keeps its existing interface.

## Verification and limits

A simulated replay of 31 UTF-8 fragments produced 13 text updates, up from 7 on the previous UI. Each of the three bursts began updating immediately on the simulated clock, previously after 50 ms. All 231 bytes matched. This measures text updates only. Live inference speed and display frame rate were not measured.

Six focused tests passed on the release source, covering streaming, bridge wakeups and update channels. The [streaming PR](https://github.com/0xZKnw/mlxl3/pull/291) passed 305 local tests with 30 ignored. Kani checked the timing decision in isolation. The mounted DMG passed integrity, signature, architecture, version and runtime manifest checks. The packaged app rendered the streaming scene, the engine listed models and pi started. Two missing object files may limit crash symbolication in psm and blake3.

The [Windows build and checks](https://github.com/0xZKnw/mlxl3/actions/runs/48883195059) passed. The downloaded installer matches its SHA-256 file. Installation on a Windows PC was not tested locally.

## Source and downloads

- [Desktop source](https://github.com/0xZKnw/mlxl3/commit/2132fe08e0ed99bc9cfea346dea339be3e63a1be) `2132fe08e0ed99bc9cfea346dea339be3e63a1be`.
- The bundled engine is unchanged from Beta 4. Version 2.0.65 reports `cc7987469daf-dirty`. SHA-256 `ae85fd6de1c0722ec9dc38fcbe288cce4527c0ca41ab5d08092b79d683dc1339`.
- [MLXL3-Desktop-v3.0.0-beta.5-b124-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.5/MLXL3-Desktop-v3.0.0-beta.5-b124-Apple-Silicon.dmg) · 164,628,516 bytes · SHA-256 `5414d92e6a9616b171b81ac8f9b259e08f9f934b69d66b2feb3c5b28ea139301`.
- [MLXL3-Desktop-v3.0.0-beta.5-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.5/MLXL3-Desktop-v3.0.0-beta.5-Windows-x64-setup.exe) · 26,014,387 bytes · SHA-256 `6445bf2db72dc054f8afec463ec11c5b1b91f28479a75ae20a50d695848b9bdd`.
- [MLXL3-Desktop-v3.0.0-beta.5-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.5/MLXL3-Desktop-v3.0.0-beta.5-Windows-x64-setup.exe.sha256) · 115 bytes · SHA-256 `616f48dba47e6d27108c81f2e60586bca8e71c96bb26fcf2d0207df8b92cb580`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for [the streaming changes and regression tests](https://github.com/0xZKnw/mlxl3/pull/291) and to [Anomaly](https://github.com/anomalyco/rune) for Rune’s text animations and headless rendering tools.
