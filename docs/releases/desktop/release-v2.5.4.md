# MLXL3 Desktop 2.5.4

**Qwen4-35B-A3B is in the catalog: download it from the Qwen family and chat with it, about 27 tokens per second on an M5 with 24 GB.**

Desktop **2.5.4 / build 103** bundles MLXL3 engine **[2.0.48](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.48)**. See the engine notes for the details and the checks.

## New

- **Qwen4 in the catalog.** The Qwen family now lists **Qwen4 · 35B · A3B · 2.0 bpw · Engram SSD**.
  - It points to [SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw](https://huggingface.co/SourceHat-Labs/Qwen4-35B-A3B-EXL3-2.0bpw), pinned at revision `d97dfcd4`.
  - The download is about 56 GB. 41 GB of it is the Engram n-gram table, which stays on the SSD and is read on every token. The weights the engine keeps in memory take about 13 GB.
  - The memory estimate on the model page counts the whole download. It therefore overstates what Qwen4 needs in memory.
- **Sampling presets** from the Qwen4 model card:
  - Thinking: temperature 1.0, top-k 20, top-p 0.95.
  - Non-thinking: temperature 0.7, top-k 20, top-p 0.8, presence penalty 1.5.
- **Reasoning effort.** The selector offers the levels the Qwen4 template accepts: off, low, high and xhigh.

## Performance

Apple M5, 24 GB, macOS 27.2, through the engine bridge the app starts:

- **Decoding:** about 27 tok/s on a code prompt.
- **Prefill:** 400–490 tok/s up to 16 k tokens; a 31 k-token prompt takes 83 s to the first token.
- **Memory:** process footprint 13.2–13.9 GB, peak 15.5 GB at 31 k tokens.

Protocol and limits are in the engine notes.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. The Windows app has no change in this release.

## Verification and limits

- **App checks on the source of this change:** `scripts/check-desktop.sh` (full, preferences included) passed in 752 s, including:
  - new checks:
    - the catalog lists Qwen4 in the Qwen family with a pinned 40-character revision, and opening it never starts a download;
    - its presets match the Qwen4 card;
    - the reasoning selector reads the real Qwen4 template as off, low, high and xhigh, with high as the default;
  - Studio modes: 2,631 checks. Desktop preferences: 492. Speculative sampling: 10,067. Workspace: 317. Agent sandbox: 635. Agent protocol: 153. Python suite: 97 passed.
  - Not run: live network checks (`MLXL3_NETWORK_TESTS` unset) and the SVG vectorizer end-to-end check (no model).
- **Earlier runs, kept in the evidence:**
  - the first run stopped on a recommended-model count that this change had to raise from 11 to 12;
  - the second run passed every Swift check, then stopped because the Python it found had no pytest.
- **Engine:** see the engine 2.0.48 notes. Qwen4 was checked through the real bridge and server with sampling:
  - the reasoning levels work, and thinking stays apart from the answer;
  - a client tool call was parsed.
- **Not verified:**
  - a Qwen4 download from the app (56 GB). The hub selection was checked against the real file list of the pinned revision;
  - a conversation driven by hand in the built app.

## Source and download

- Source: [`649efb881`](https://github.com/0xZKnw/mlxl3/commit/649efb881fe2eba3c2fb8aae581dc84ef8ccc799) (tag `v2.5.4`).
- `MLXL3-Desktop-v2.5.4-b103-Apple-Silicon.dmg`: 99,132,305 bytes, SHA-256 `c41befe21454ec27e893adcc84f09ef9af964f9aae1202ae1b84bdbfffbb8ebc`.
- `MLXL3-Desktop-v2.5.4-b103-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes.
  - Version 2.5.4, build 103.
  - `build-info.json` names commit `649efb881`, with no tracked changes, engine 2.0.48 and the macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.48, commit `649efb881fe2`, SHA-256 `c1cb95f1907f7d3020f9f900c188019763febab9f783605ae7e6677053fc294f`. It is identical to the binary in the engine 2.0.48 archive, which passed the Qwen4 smoke test.

## Acknowledgements

- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for the EXL3 conversion of Qwen4-35B-A3B in the catalog.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its sampling guidance.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
