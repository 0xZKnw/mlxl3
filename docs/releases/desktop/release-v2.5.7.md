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

DESKTOP_CHECKS_PLACEHOLDER

## Source and download

ARTIFACTS_PLACEHOLDER

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the Qwen4 2.65 bpw build.
- [Apple](https://developer.apple.com) for WebKit and ImageIO, which the new Agent tools use, and [Apple MLX](https://github.com/ml-explore/mlx).
- [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
