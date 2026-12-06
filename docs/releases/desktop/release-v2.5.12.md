# MLXL3 Desktop 2.5.12

**MTP can be turned on again in Agent mode for Qwen4-35B-A3B. On a freshly installed Qwen4 build the MTP button stayed greyed out, so Agent tasks ran without MTP.**

Desktop **2.5.12 / build 111** bundles MLXL3 engine **[2.0.56](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.56)** (no functional change from 2.0.55) and pi **1.8.0** (unchanged).

## Fixed

### MTP in Agent mode with Qwen4-35B-A3B

- **What happened.** In Agent mode the model runs in the app's model server for pi. The MTP button of the toolbar was disabled for Qwen4-35B-A3B there, and the server only started with the model's MTP head when MTP had already been turned on for that exact model in Chat mode. A newly installed build, such as one of the Mia-AiLab builds added in 2.5.11, therefore had no way to get MTP in Agent mode, and decoded without it.
- **Now.** The MTP button is usable in Agent mode for Qwen4-35B-A3B. Turning MTP on or off there reloads the model so the server starts with or without the head built into the checkpoint; the choice is remembered per model, as before. If the server cannot load the head, it starts without MTP and the MTP panel says so.
- In Agent mode MTP runs at depth 1 (the server's default, and the fastest depth measured on Qwen4), and Tune is not offered there.
- Chat mode is unchanged.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change: this fix is Mac only.

## Verification and limits

Details: `opti.md`, entry `APP-2026-12-06-MTP-AGENT-QWEN4-MOE`.

- **Real model, Agent mode** (MacBook Pro M5, 24 GB, Mia-AiLab 2.0 bpw, engine 2.0.55 binary, app code of this release): with no saved MTP choice the server starts without MTP and the MTP control is usable; turning MTP on restarts the server, which then reports MTP; real pi turns (file written and run, streaming, Stop, new task) then pass. 112 checks.
- **App checks:** `scripts/check-desktop.sh --skip-preferences` passed on this change (640 s).
- **Not verified for this release:**
  - a speed measurement with MTP in Agent mode (the check is functional; no tok/s figure is claimed);
  - external MTP heads (Qwen 3.5/3.6) toggled in Agent mode on a real model: same code path, not run;
  - `scripts/check-desktop.sh --preferences-only` and a GPU smoke test of the packaged app. The CI of this commit is the reference.

## Source and download

- Source: [`f8655226b`](https://github.com/0xZKnw/mlxl3/commit/f8655226bfaf3e5ca74b0926a8985818f6b46f66) (tag `v2.5.12`).
- `MLXL3-Desktop-v2.5.12-b111-Apple-Silicon.dmg`: 147,469,257 bytes, SHA-256 `3c2af897cfd59b44b1c579e16b9fdc3cee6f6267153ea864341bcf547979e92d`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the app inside the DMG;
  - version 2.5.12, build 111; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `f8655226b`, engine 2.0.56, the macOS 27.2 SDK and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.56, commit `f8655226bfaf`, SHA-256 `8d273f5b1b08f46ede5af94462978c6b824cb9adb2eb82630ac2132ab45c98a2`, identical to the binary in the engine 2.0.56 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which the problem was found and the fix checked.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the report and the maintainer work on this release.
