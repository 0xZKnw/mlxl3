# MLXL3 Desktop 2.2.1

**Brings the Windows installer of the 2.2 release.** The Windows build of [Desktop 2.2.0](https://github.com/0xZKnw/mlxl3/releases/tag/v2.2.0) failed in CI, so 2.2.0 shipped without a Windows installer. This release fixes the cause and attaches it. Everything new in 2.2 is described in the [2.2.0 notes](https://github.com/0xZKnw/mlxl3/releases/tag/v2.2.0).

Desktop **2.2.1 / build 92** bundles MLXL3 engine **2.0.40** (engine sources unchanged since [`engine-v2.0.40`](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.40); the bundled binary is rebuilt from this source).

## Fixed

- **Windows: saving the model library no longer fails when two saves overlap.** Windows refuses to replace a file while another replacement of it is in flight (`Access is denied`). The save is now retried briefly (up to about 6.4 s) instead of failing. This is what made the Windows build's tests fail.

The Mac app is otherwise identical to 2.2.0.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, or check for updates in Settings. The DMG is ad-hoc signed; first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release.

## Verification and limits

- The fix: `cargo fmt --check`, strict Clippy and the library tests of the Windows core crate pass on macOS, where the failure does not occur; the Windows CI run of the pushed commit is the check on Windows.
- **Not run:** the Desktop suite, Rust engine suites, GPU tests; the app of this DMG was not launched.

## Source and download

- Source: [`54d03b5bf`](https://github.com/0xZKnw/mlxl3/commit/54d03b5bf) (tag `v2.2.1`).
- `MLXL3-Desktop-v2.2.1-b92-Apple-Silicon.dmg`: 255,131,528 bytes, SHA-256 `6f8adb4d7667413e8a2fb4bcf7ab9dae026b72896bed5179a4a6dc71271a3a63`.
- `MLXL3-Desktop-v2.2.1-b92-Apple-Silicon.dmg.sha256`: 109 bytes.
- This DMG: `hdiutil verify` valid, `codesign --deep --strict` passed on the app of the mounted DMG, version 2.2.1 / build 92, `build-info` has commit `54d03b5bf` with no tracked changes, MLX 0.32.2 and engine 2.0.40 (`engine-v2.0.40`). The bundled `mlxl3` is rebuilt from this source (SHA-256 `cf71bc486bf93cc1c7176fd08147aae6d6dd44c688f422c88fc0923be1827213`, `runtime-info` 2.0.40, commit `54d03b5bfddd`), so it is not byte-identical to the binary of the published engine archive (same engine sources, different build stamp).

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the request to publish.
- Contributors of 2.2.0: see the [2.2.0 notes](https://github.com/0xZKnw/mlxl3/releases/tag/v2.2.0).
- [tempfile](https://github.com/Stebalien/tempfile), [Tauri](https://tauri.app), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Apple MLX](https://github.com/ml-explore/mlx).
