# MLXL3 Desktop 2.5.7

**Qwen4 35B can draft with its built-in MTP head (+24.9 % greedy decoding with one draft token). The Agent can now use the toolchains installed on your Mac, look at the pictures and web pages it makes, and its timeline shows how long each step really took.**

Desktop **2.5.7 / build 106** bundles MLXL3 engine **[2.0.51](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.51)**. See the engine notes for the MTP details and its checks.

## New

### Qwen4 MTP

- Qwen4-35B-A3B carries its own MTP head. When the engine reports it, the speculative decoding settings say "The MTP head is part of the model": there is no draft folder to choose or download.
- MTP stays **off until you turn it on**, and uses one draft token by default. Depths 2 and 3 can still be chosen, but they were not faster in our measurements.
- Speed on turboderp's 2.65 bpw build (MacBook Pro M5 24 GB, one series of three runs): greedy 34.0 → **42.5 tok/s** with the same text; sampled, as the app does by default, 30.7 → 34.6 tok/s, a gain that is likely but not established (the runs spread widely).

### Agent

These changes come from reading long Agent turns in real conversations: models that could not find `cargo` or `node`, shipped games and 3D scenes they had never seen, or waited on commands whose errors were hidden.

- **Your installed toolchains.** Commands now find the tools installed in your home folder: `~/.cargo/bin`, `~/.local/bin`, `~/.bun/bin` and the newest Node.js from nvm (or its `default` alias), after the system folders. `RUSTUP_HOME` and `CARGO_HOME` point to your own Rust install when it exists, so no task downloads a second toolchain. Your home folder stays read-only to the Agent.
- **`view_image`** (new tool): describes a picture for the many models that cannot read images (Qwen4, MiniCPM5 and others). It decodes the image inside the task's sandbox, and returns its size, main colours, a brightness grid, a colour grid, and whether it looks blank. Its description explains how to take a screenshot of a pygame game without a display.
- **`preview`** (new tool): opens an HTML page in an off-screen web view and reports, as text, the JavaScript errors with their file and line, refused storage, the canvases and the visible text, plus pictures of the page. The model can give it **steps**: wait past a loading screen, press or hold keys, click a point or an element, type text, and take up to four snapshots. It then reports how much of the picture changed between them. A preview lasts up to 29 seconds.
- **`glob`** skips files ignored by `.gitignore` in a Git repository, and says how many it skipped. Before, a `*` pattern could return thousands of `target/` paths.
- **Commands keep their errors:** a failing command piped into another (`cargo build | tail`) now fails too (`pipefail`), and the result says so.
- **Longer waits on background jobs:** `job_output` with `wait` now waits up to 32 seconds instead of 25.
- **The system prompt** names the project's absolute path and the tools that are really available.

### Timeline

- Each step of a turn now keeps its own row and clock: reading the context, preparing a tool call, and stopping. Before, a new step renamed the running row and kept its start time. "Stopping generation…" could show 302 s, and "Preparing tool call" could include the time spent reading the context before it. Stop itself was not slow.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. The Windows app has no change in this release.

## Verification and limits

- **Engine:** see the engine 2.0.51 notes.
- **Agent changes** (CPU, no model):
  - `tests/agent-sandbox-check.swift`: 722 checks, including the tool folders, `glob` in a Git repository, `pipefail`, `view_image` on PNG and BMP files, a wide image, fake data and refused paths, and the preview steps and their limits;
  - `tests/check-agent-protocol.py`: 161 checks over the MCP tool server, with the new tools and their schemas;
  - `tests/check-agent-preview.py`: 12 checks on the real app. A small canvas game is played through `preview` steps (wait for its loading screen, Enter, hold an arrow key, Space, click a field and type), and its colours, errors with their lines, storage and visible text are read back. A temporary change that removed the key codes from the synthetic key events made this check fail; it was then removed;
  - three bugs were found while testing and fixed before release: the first `view_image` used `sips`, which could never run inside the sandbox; JavaScript errors were reported only as "Script error." (opaque origin); two flat colour halves were called "blank".
- **Timeline:** the chat timeline self-check covers the new phase rows (a new phase starts its own clock, Stop closes the step it interrupts, older saves without phases still load). It fails when the phase split is removed, and passes on the shipped app.
- **`scripts/check-desktop.sh`** (macOS 27.2 SDK) passed on the Agent changes before the merge ("Desktop E2E checks passed in 756 s"). It was not run again after merging the MTP changes; the MTP app change is small (the built-in head label and depth).
- **Not verified:** the Agent changes were not tried with a real model in the app, so their effect on how long Agent turns take is not measured. `view_image` and `preview` were checked on synthetic images and pages only. The app's own HTML preview in chats still reports JavaScript errors only as "Script error.". A stopped turn still has no statistics (the engine sends none).

## Source and download

- Source: [`0a1f05114`](https://github.com/0xZKnw/mlxl3/commit/0a1f0511460db0863155c0d684914ac3e85818d2) (tag `v2.5.7`).
- `MLXL3-Desktop-v2.5.7-b106-Apple-Silicon.dmg`: 99,035,598 bytes, SHA-256 `e53a00dbfafd100e9db42b2b05d6d8ba45ae2ecceb3706c9dbd3ae89f4976a26`.
- `MLXL3-Desktop-v2.5.7-b106-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes;
  - version 2.5.7, build 106;
  - `build-info.json` names commit `0a1f05114`, with no tracked changes, engine 2.0.51 and the macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.51, commit `0a1f0511460d`, SHA-256 `308e37207fc013c5e8e5524ad9a641213f87506afddf7c83deb2e5bde000ace8`. It is identical to the binary in the engine 2.0.51 archive.

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the Qwen4 2.65 bpw build.
- [Apple](https://developer.apple.com) for WebKit and ImageIO, which the new Agent tools use, and [Apple MLX](https://github.com/ml-explore/mlx).
- [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
