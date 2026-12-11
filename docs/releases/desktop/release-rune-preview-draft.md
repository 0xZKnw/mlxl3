# MLXL3 Desktop with the Rune interface (draft, not released)

**Status: draft.** No build of this app has been released, signed for distribution or offered by the updater. The Rune interface replaces the SwiftUI one only once the port reaches full parity ([port ledger](../../rune-desktop-port.md)); this note is kept ready for that release and must be completed with the real version, artifacts and checks before it is published.

## What changes

- **The same app, a new interface layer.** MLXL3 Desktop's window, sidebar, chat, Agent mode, Decision, Server, Image, Lab, Models and Settings are drawn by [Rune](https://github.com/anomalyco/rune), a native Rust UI toolkit, instead of SwiftUI. The engine, the converter, the Image21 worker and the pi agent are the same components as in the SwiftUI app.
- **Everything you have is kept.** The bundle keeps the identifier `io.mlxl3.desktop`, the executable name `MLXL3Studio`, the `mlxl3://` link scheme, `runtime/engine.json` and the same files under `~/Library/Application Support/io.mlxl3.desktop` (history, projects, models, managed engines, preferences). Updating from the SwiftUI app keeps conversations, settings and downloaded models.
- **Agent mode** still drives the bundled pi agent against the model served on a loopback port; HTML answers can still be previewed in their code block, in full screen and side by side in the Lab.
- **Lower idle cost.** Rune draws only when something changes. Measurements against the SwiftUI app: **not measured for this build**; any figure must come from the same machine, model and protocol before it is quoted here.

## Known differences from the SwiftUI app

The ledger lists every deviation per area. The main ones visible to users:

- The menu bar item is a native menu (state, model, speeds, memory, Open/Unload/Quit), not the aurora panel.
- One HTML preview runs at a time in a conversation (the block that asked last).
- Full-screen code is an overlay inside the window, not a separate Space.
- If pi were missing from the bundle, Agent mode would have no fallback: the SwiftUI app's built-in agent tools are not ported. Every packaged app includes pi.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Built with `scripts/build-rune-app.sh` into `dist/rune/MLXL3 Desktop.app`, and as `dist/rune/MLXL3-Desktop-v<version>-b<build>-Apple-Silicon-Rune.dmg` by `scripts/build-rune-dmg.sh`. The bundle is ad-hoc signed; first launch may require approval in System Settings → Privacy & Security.

## Verification and limits

To be completed for the release build. Known at the time of this draft:

- The Rune app's unit and integration tests run locally and in the `Rune Desktop checks` workflow (`.github/workflows/rune-desktop.yml`); its Swift oracles (ignored tests that compare against code compiled from the SwiftUI app) run locally only; the GPU paths (real model loads and generations) are not covered by CI.
- **Not verified:** an update installed from the SwiftUI app onto this bundle, pi against a real served model on this bundle, VoiceOver across the app.

## Source and download

- Compiled source: **not built**.
- DMG name, size and SHA-256: **not built**.
- Engine: the bundled engine of the release source (version and `mlxl3` SHA-256 to be recorded from `build-info.json`).

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the port decision and the parity requirement. Thanks to [Rune](https://github.com/anomalyco/rune) for the UI toolkit, [pi](https://github.com/earendil-works/pi) for the coding agent, [Apple MLX](https://github.com/ml-explore/mlx) for the runtime and [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for the model format.
