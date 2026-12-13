# Trellis Desktop 3.0.0 Beta 11 · build 130

Beta 11 fixes the thin line that crossed the green macOS window button in **Woodcut** (Estampe in French). The compact sidebar divider now starts just below the toolbar on the Agent home screen and in conversations. The window buttons, sidebar width and controls stay in place.

## Updating

- **Mac** requires Apple Silicon and macOS 26.2 or later. Choose the beta channel to update from Beta 10, or verify the DMG checksum, open the disk image and drag Trellis Desktop to Applications. Back up your workspace before testing. The app is ad-hoc signed without Apple notarization.
- Woodcut remains the default for new installations and appearance resets. Your existing style selection is preserved. The stable channel remains on MLXL3 Desktop 2.5.20.
- **Windows x64** uses the separate Tauri app with ExLlamaV3. Its sources are unchanged from Beta 10. Verify the x64 installer checksum before running it.
- The model runtime and Agent permissions are unchanged. Commands can affect files outside the selected folder and delete files without confirmation. Experimental PR #298 remains excluded.

## Downloads

Source [`309d5300cbe7c7c99269c5b453c1e6ed9206aa35`](https://github.com/0xZKnw/mlxl3/commit/309d5300cbe7c7c99269c5b453c1e6ed9206aa35). The Mac package reuses the Beta 10 runtime with MLX 0.32.2 and engine 2.0.65, SHA-256 `ff1e8a73455151a073af1fc04f3c2934bd20ff175acf8c87f1e8954fb0ca8b9f`.

- [MLXL3-Desktop-v3.0.0-beta.11-b130-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.11/MLXL3-Desktop-v3.0.0-beta.11-b130-Apple-Silicon.dmg) · 163,832,802 bytes · SHA-256 `e2772f24b0ba4bbf0f4d52add1baf60ae5deb89619dd66de05ed84f415213217`.
- [MLXL3-Desktop-v3.0.0-beta.11-b130-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.11/MLXL3-Desktop-v3.0.0-beta.11-b130-Apple-Silicon.dmg.sha256) · 118 bytes · SHA-256 `43c9b92d959c9da05a19b23a753b519c4109199b60e14c88621375c7e72295c0`.
- [MLXL3-Desktop-v3.0.0-beta.11-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.11/MLXL3-Desktop-v3.0.0-beta.11-Windows-x64-setup.exe) · 26,016,160 bytes · SHA-256 `04289f8bdb41d85b728d34709bda5949d2027d19a8b2454029ecfb083482a8f0`.
- [MLXL3-Desktop-v3.0.0-beta.11-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.11/MLXL3-Desktop-v3.0.0-beta.11-Windows-x64-setup.exe.sha256) · 116 bytes · SHA-256 `21e6bb5d01396ab30b346c22b26c39af026fff29e4c246864d3d8bb6419a3b93`.
- Bundled `MLXL3Studio` · 57,755,648 bytes · SHA-256 `762cd162141c8a0e9295da6f9cdcf34f1bd4fd7625dd36a60596a61dfc1188bc`.

## Verification and limits

- The [Windows build and upload](https://github.com/0xZKnw/mlxl3/actions/runs/49053778025) passed. The workflow passed 55 worker tests with a simulated backend, 96 UI tests and 136 Rust tests on Linux, plus 134 Rust tests on Windows. The sizes and SHA-256 digests of all four downloads matched GitHub's metadata. Both downloaded checksum files verified their installers. The downloaded DMG passed hdiutil verification.
- The regression test failed on the old layout and passed with the fix. At 820 and 1505 points wide it checks the reserved area, the junction between both dividers, the title and the expanded sidebar. The local Rune suite passed 348 tests with 31 opt-in tests ignored. Rustfmt, Clippy with warnings denied and test-target type checking passed.
- Kani 0.68.0 checked the same Rust geometry code in both home and conversation states. The desktop harness at unwind 4 passed 117 checks and reached all 12 coverage goals. The divider starts at 42 or 54 points, clear of the reserved top 32 points. This verifies the geometry calculation only.
- The DMG passed integrity checks. The mounted app passed signature, architecture, version and runtime manifest checks. Comparing 1505 × 864 Rune captures with Beta 10 showed changes confined to a one-pixel-wide segment above the divider in each view. These headless captures exclude the native macOS buttons. A live upgrade, native button interaction, physical Windows GPU testing and new model inference remain unverified. The build reported missing psm and blake3 debug objects, which may affect crash reports, and deprecated hdiutil commands. No performance gain is claimed.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for reporting the overlap and maintaining Trellis Desktop, [Anomaly](https://github.com/anomalyco/rune) for Rune's native rendering and layout testing tools, and [Lucas Bauduin](https://github.com/HENK0O) for the Qwen4 work in the reused engine.
