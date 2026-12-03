# MLXL3 Desktop 2.5.2

**MiniCPM5 no longer fills the RAM as a conversation grows, answers follow-up turns without prefilling the whole conversation again, and writes about 14 % faster with its default settings. The Windows app gets a set of security and robustness fixes.**

Desktop **2.5.2 / build 101** bundles MLXL3 engine **[2.0.46](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.46)**. See the engine notes for the protocol and the full measurements.

## Performance (Mac)

On an Apple M5 (24 GB), on AC power, with MiniCPM5-15B-A2.5B (EXL3 4.55 bpw):

- **Memory.** The peak memory footprint at 16,000 tokens of context goes from 18.4 GB to **10.7 GB**; at 8,000 tokens, from 13.8 to 10.5 GB. The generated text is unchanged.
- **Follow-up turns.** The next turn of a conversation resumes the K/V cache of the previous one. On a 16,000-token conversation, the second turn's prefill takes 0.5–1.4 s instead of about 26 s. The generated tokens are identical with and without the cache.
- **Sampling.** With the default **Thinking · general** preset (temperature 1.0, top-p 0.95), decoding goes from 38.1 to 43.4 tok/s on average (≈ +14 %), with identical tokens drawn. The same change helps every model sampled with top-p and no top-k.

## Fixes

### Mac

- The engine's local servers (the OpenAI-compatible server and the decision API) now speak HTTP/1 only. Ordinary clients are not affected.
- Chat templates from downloaded checkpoints run with an instruction budget, so a hostile template cannot keep the engine busy.

### Windows

- **Local server:** a client that sends its request one byte at a time can no longer hold every connection slot. The whole request must arrive within 30 s (else 408), and a client that stops reading a response is disconnected after 30 s.
- **Images:** the ExLlamaV3 worker accepts only PNG, JPEG and WebP, and refuses pictures over 64 megapixels from their header, before decoding them.
- **File names:**
  - Agent and Hub paths refuse every Windows reserved device name, including `COM¹`–`COM³`, `LPT¹`–`LPT³`, `CONIN$`, `CONOUT$` and names like `nul .txt`.
  - Hub paths also refuse trailing dots or spaces and control characters.
- **Markdown links:** a `*` inside a link address no longer turns into emphasis, which opened a different page.
- **Stability:** a command that fails in the middle of an update no longer breaks every later command until the app restarts. Shared state now survives a panic.
- **Locked runtimes:**
  - Every package of the CUDA and ROCm ExLlamaV3 runtimes is now pinned, and CUDA packages are checked against their SHA-256.
  - Existing installs build one fresh runtime on first launch (from the local uv cache when present).
- **Dependencies:** `url` 2.5.9 (RUSTSEC-2026-0592) and `cookie` 0.18.3 (RUSTSEC-2026-0594) in the Windows shell.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release.

## Verification and limits

- **Engine:** see the engine 2.0.46 notes. The prompt cache and the sampler are identical to the bit to the previous path in their tests; the engine suite passes (`mlx,chat`).
- **Windows, on macOS:**
  - Core: `cargo test` 125 + 9 passed.
  - Shell: `cargo check` is clean.
  - UI: `node --test`, 96 passed.
  - The shell's `cfg(windows)` code, the NSIS build and the locked runtimes are checked only by the Windows CI.
- **Not verified:**
  - A long MiniCPM5 conversation driven by hand in the built app. The cache and the sampler were measured through the engine's bridge, the same process the app starts.
  - A real runtime install on a Windows machine.
  - Kani was not run.

## Source and download

To be completed after the build.

## Acknowledgements

- [OpenBMB](https://huggingface.co/openbmb) for MiniCPM5-15B-A2.5B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [uv](https://github.com/astral-sh/uv), [Homebrew](https://brew.sh), the [RustSec](https://rustsec.org) advisory database.
- [0xZKnw](https://github.com/0xZKnw) for the memory report on MiniCPM5 and the pull requests [#258](https://github.com/0xZKnw/mlxl3/pull/258), [#259](https://github.com/0xZKnw/mlxl3/pull/259) and [#260](https://github.com/0xZKnw/mlxl3/pull/260).
