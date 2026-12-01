# MLXL3 Desktop 2.2.2

**Built with Xcode 27 and the macOS 27 SDK, and now released under the GPL.** The Mac app is compiled against the macOS 27.2 SDK and records it, so on macOS 27 AppKit and SwiftUI apply their macOS 27 behavior to it. Settings gain a License section, and the app can be installed with Homebrew.

Desktop **2.2.2 / build 93** bundles MLXL3 engine **2.0.40** (engine sources unchanged since [`engine-v2.0.40`](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.40) apart from the license field of `Cargo.toml`; the bundled binary is rebuilt from this source).

## Changed

- **Mac app built with Xcode 27.2 and the macOS 27.2 SDK** ([#241](https://github.com/0xZKnw/mlxl3/pull/241)). Earlier DMGs were compiled with the macOS 26.5 SDK, and their binary recorded SDK 26.0, so macOS treated them as macOS 26 apps. This one records SDK 27.2: on macOS 27, system frameworks enable the behavior they reserve for apps built with the macOS 27 SDK. The minimum system stays **macOS 26.2**. The build now refuses an app binary whose recorded SDK differs from the one it was built with.
- **MLXL3 is now free software under the GNU General Public License, version 3 or later** (`GPL-3.0-or-later`), instead of MIT ([#239](https://github.com/0xZKnw/mlxl3/pull/239)). Third-party components and model weights keep their own licenses.

## New

- **License notice in Settings.** Mac: a License section with the copyright, the GPL notice, buttons that open the license shipped in the app and the source code of the running version (its `v2.2.2` tag), and the MTPLX attribution. Windows: the same notice and License / Source code buttons under Settings → Updates.
- **Homebrew** ([#240](https://github.com/0xZKnw/mlxl3/pull/240)): `brew install --cask 0xzknw/mlxl3/mlxl3-desktop` for the app, `brew install 0xzknw/mlxl3/mlxl3` for the command-line engine only. The tap is bumped when a release is published.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew. The DMG is ad-hoc signed; first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release.

## Verification and limits

- Build change ([#241](https://github.com/0xZKnw/mlxl3/pull/241) and `e2b6631c8`, which also records the SDK version in `build-info`, since Xcode's SDK folder is named `MacOSX.sdk`), on an Apple M5 with macOS 27.2 and Xcode 27.2: 48 Python tests of the toolchain selector and the bundle manifest pass, and four deliberate mutations are each caught. A release build records `minos 26.0` / `sdk 27.2`, and a binary recording SDK 26.0 is rejected.
- Desktop suite (`scripts/check-desktop.sh`) built with the macOS 27.2 SDK: it stops at the known Lab check `Reject two identical targets` after 14 passing stages. Unmodified `main` built with SDK 26.5 stops at the same place, and main CI fails on it since 2026-11-30: a pre-existing issue, not fixed in this release. The stages after it did not run.
- `main` CI: `native-coverage` fails since `95b4c7d7b` (the `native/src/tokenizer.rs` coverage inventory was not updated) and `desktop-and-protocol` on the Lab check above; both predate this release and are not fixed here.
- **Not verified:** the app of this DMG was not launched, and macOS 27 framework behavior with the new SDK was not reviewed visually. Rust engine suites and GPU tests were not run (engine unchanged). CI for the Desktop jobs now runs on GitHub's `xcode-27` image, on macOS 27, and no longer on macOS 26.

## Source and download

- Source: [`e2b6631c8`](https://github.com/0xZKnw/mlxl3/commit/e2b6631c8) (tag `v2.2.2`).
- `MLXL3-Desktop-v2.2.2-b93-Apple-Silicon.dmg`: 243,339,532 bytes, SHA-256 `2dcef41711147e3c043f93aea37a503c7346d1d64f8309405f14499f34044938`.
- `MLXL3-Desktop-v2.2.2-b93-Apple-Silicon.dmg.sha256`: 109 bytes.
- This DMG: `hdiutil verify` valid; on the app of the mounted DMG, `codesign --deep --strict` passed, version 2.2.2 / build 93, minimum macOS 26.2, arm64, `vtool` shows `minos 26.0` / `sdk 27.2` for `MLXL3Studio`. `build-info` has commit `e2b6631c8` with no tracked changes, `swift_sdk_version` 27.2, MLX 0.32.2 and engine 2.0.40 (`engine-v2.0.40`). The bundled `mlxl3` is rebuilt from this source (SHA-256 `11efe008326b5e24a3eae731520babbd8566a7fe73f0dfb796269c2d26f83bd5`, `runtime-info` 2.0.40, bridge protocol 1, MLX and chat enabled), so it is not byte-identical to the binary of the published engine archive. The app carries `LICENSE` (GPL-3.0), `LICENSES/` and `THIRD_PARTY_NOTICES.md`.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the request to publish, the GPL relicensing and the Homebrew tap.
- [Youssof Altoukhi / MTPLX](https://github.com/youssofal/mtplx) for MTP speculative decoding, credited in Settings.
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
