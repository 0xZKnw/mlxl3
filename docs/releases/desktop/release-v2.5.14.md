# MLXL3 Desktop 2.5.14

**Qwen4-35B-A3B: prompts are processed about 16% faster, and going back to a conversation (even after quitting the app) shows the first token in about 1 s instead of about 5 s.**

Desktop **2.5.14 / build 113** bundles MLXL3 engine **[2.0.58](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.58)** and pi **1.8.0** (unchanged). The app itself has no functional change; everything below comes from the engine.

## Faster

- **Qwen4 prompt processing:** about +16% from 2k to 16k tokens (2,246 tokens: 524 → 606–621 tok/s; 8,300 tokens: 511 → 598–602 tok/s; 16,486 tokens: 479 → 555–562 tok/s). Outputs are bit-identical; peak memory is 0.24 GB lower at 16k. Decoding and MTP are unchanged.
- **Qwen4 conversations resume from disk:** the engine now saves where a Qwen4 conversation stopped and reuses it when you come back to it, open a new conversation with the same system prompt and tools, or restart the app. Time to first token on a 2,738-token conversation: 4.80 → 0.98 s on a second turn, 5.33 → 1.08 s after restarting the engine, 4.82 → 3.11 s for a new conversation sharing the system prompt. Replies are the same as without it.
- Figures and method: [engine 2.0.58 notes](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.58).

## Disk use

- Saved Qwen4 conversations use up to **4 GB** in `~/Library/Caches/io.mlxl3.engine/qwen4-prefix` (about 85 to 120 MB each, oldest removed first). macOS may clear this folder; deleting it is safe. To turn the feature off, set `MLXL3_QWEN4_PREFIX_STORE=0` in the engine environment.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change: Qwen4 is Mac only.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-06-ENGINE-2.0.58-DESKTOP-2.5.14`, and the engine notes.

- **Bundled engine:** the engine binary inside this app is the one of the engine 2.0.58 archive. It passed the prefix-store bridge check (same replies with and without the store, plain and with MTP) and the MTP depth check with the speed comparison (see the engine notes). A first build of this release failed every Qwen4 request; it was fixed and rebuilt before publication.

- **Not verified for this release:**
  - the packaged app was not opened on a real model: only its bundled engine was run (see above), and the app code is unchanged since 2.5.13;
  - the CI job `desktop-and-protocol` has been failing on `main` since before 2.5.11 on a rendering check of the Lab total; it is unrelated to this release and was not fixed here;
  - only the Mia-AiLab 2.0 bpw build was measured.

## Source and download

- Source: [`70d31209a`](https://github.com/0xZKnw/mlxl3/commit/70d31209a4c1b01de2a4f40bc2046a23033e0b65) (tag `v2.5.14`).
- `MLXL3-Desktop-v2.5.14-b113-Apple-Silicon.dmg`: 147,655,139 bytes, SHA-256 `8bd4979a42515ddc5976c1ceaa3f220ee26a1712149f9b0adb06bdebb36f8a7b`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the built app;
  - version 2.5.14, build 113; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `70d31209a`, engine 2.0.58, the macOS 27.2 SDK and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.58, commit `70d31209a4c1`, SHA-256 `995a535665458307cbf2bace26fb91f3a0bed463ab50b0efbd134d6b75e1ed05`, identical to the binary in the engine 2.0.58 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which this work was measured.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for asking for these prefill boosts and the prefix cache on by default, and for the maintainer work on this release.
