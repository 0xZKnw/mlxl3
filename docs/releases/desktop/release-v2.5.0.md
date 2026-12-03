# MLXL3 Desktop 2.5.0

**Memories, `mlxl3://` model links, shareable Lab benchmark cards, and a Quantization Studio that converts Qwen 3.5, Inkling 2 Mini and Qwen3.8 Flash Next, then publishes to Hugging Face.**

Desktop **2.5.0 / build 99** bundles MLXL3 engine **[2.0.44](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.44)**, which also adds the Anthropic and Ollama APIs and embeddings to `mlxl3 serve` (see the engine notes).

## New

- **Memories** (Mac, off by default): Settings → Conversations.
  - Turn it on, then add, edit or delete memories, or use **Remember** (brain icon) under one of your messages. Limits: 500 characters per memory, 4,000 in total, 64 memories.
  - Memories are added to the system prompt, right after yours. The model is told it cannot save or forget anything itself.
  - A conversation keeps the memories that existed at its first message, so a memory added later does not change a running conversation and its prompt cache stays valid. Edits and deletions apply everywhere.
  - Memories are saved in the workspace file, exported with it and merged on import.
- **`mlxl3://` model links** (Mac and Windows). A link such as `mlxl3://models/download?repo=turboderp/Qwen3.8-27B-exl3` opens that repository in **Models**. You check the variant and its size; nothing downloads until you click **Download**. Repositories without a complete EXL3 checkpoint, or with an architecture MLXL3 does not run, are refused.
- **Lab benchmark cards** (Mac). On a Lab generation or a finished comparison, a button renders a 2400 × 1350 image in the MLXL3 style: model and bpw, chip and memory, engine version, decode and prefill speed, time to first token, token counts and drafter acceptance. **Copy**, **Save…** and **Share…**. Only measured values appear (a missing one shows "—"); no prompt text or file path.
- **Quantization Studio:**
  - Converts **dense Qwen 3.5** (Qwen 3.5 / 3.6 / 3.8 dense) on the Mac, besides LFM2 and LFM3.
  - Converts the **routed experts of Inkling 2 Mini** from the original ModelOpt checkpoint; the other weights keep their source precision.
  - Converts the **routed experts of Qwen3.8 Flash Next** from the original BF16 checkpoint at 2, 4 or 6 bits (default 4 bits, 128 calibration rows per expert), and checks free space on the download, job and output volumes first. At full size, expect about 145, 176 or 206 GB of output and about 37 GB of temporary calibration files.
  - **Publish to Hugging Face**: one click, after a confirmation, creates the repository (private by default) and uploads the model with a generated model card. The token is kept in the macOS Keychain (or taken from `hf auth login`) and never written to logs or job files.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. It gains `mlxl3://` model links (the scheme is registered by the installer; a second launch forwards its link to the open window). Memories, benchmark cards and the Quantization Studio are Mac-only.

## Verification and limits

- **Per feature**, before merging (details in each pull request and in `opti.md`):
  - Memories: 48 checks driving the real send path through the test engine, including the prompt-cache rule; the full Desktop suite passed.
  - `mlxl3://` links: 6,597 assertions, a 20,000-input fuzz and killed mutations; on a built app, a cold launch from a link, three refusals (non-EXL3, unsupported architecture, `..%2F..%2Fetc/passwd`), and no download started. Windows core, Tauri and UI tests passed; **not run on a real Windows machine**.
  - Benchmark cards: 90 assertions (rendering, privacy, missing values); the **Save…** panel's final file write and a card from a live GPU comparison were not checked.
  - Qwen 3.5 conversion: **4.0 bpw quality does not yet meet the gates** on Qwen3.5-0.8B (see the engine notes); a real Hugging Face upload and a full convert-and-publish from the Studio were not exercised.
  - Inkling 2 Mini and Flash Next conversion: qualified on miniature checkpoints only.
- **This release's integration:** the six pull requests were merged together, with conflicts resolved by hand in the Studio view, its Python worker and the converter. On the merged source, the Mac app builds (Xcode toolchain, macOS 27.2 SDK) and the Studio Python tests pass (187 passed, 77 Linux-only skips). The full `scripts/check-desktop.sh` suite was **not** rerun on the merged source, at the maintainer's request for a quick release; the CI of `main` is read after publication below.
- Live network checks were not run (`MLXL3_NETWORK_TESTS` unset), as in previous releases.

## Source and download

- Source: [`1e0374492`](https://github.com/0xZKnw/mlxl3/commit/1e0374492) (tag `v2.5.0`).
- `MLXL3-Desktop-v2.5.0-b99-Apple-Silicon.dmg`: 99,474,963 bytes, SHA-256 `96736fc6f74408177315725f4d19d6e1dfd4f812a3b5335a7cabef55db648749`.
- `MLXL3-Desktop-v2.5.0-b99-Apple-Silicon.dmg.sha256`: 109 bytes.
- Checks on the DMG and app: `hdiutil verify` valid; `codesign --verify --deep --strict` passes; version 2.5.0, build 99; `build-info.json` names commit `1e0374492`, no tracked changes, engine 2.0.44, macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.44, commit `1e0374492d92`, bridge protocol 1, MLX and chat enabled, SHA-256 `e734bf7913c30d95484ccf4036d785e64b2f97f8af26f6d3c50964384f55c6b8`, identical to the binary in the engine 2.0.44 archive.

## Acknowledgements

- [Henko (HENK0O)](https://github.com/HENK0O) for Inkling 2 Mini ([#250](https://github.com/0xZKnw/mlxl3/pull/250)) and Qwen3.8 Flash Next ([#251](https://github.com/0xZKnw/mlxl3/pull/251)) conversion in the Quantization Studio.
- [0xZKnw](https://github.com/0xZKnw) for memories ([#252](https://github.com/0xZKnw/mlxl3/pull/252)), Qwen 3.5 conversion and publishing ([#253](https://github.com/0xZKnw/mlxl3/pull/253)), links and benchmark cards ([#254](https://github.com/0xZKnw/mlxl3/pull/254)) and the server APIs ([#255](https://github.com/0xZKnw/mlxl3/pull/255)).
- [Open WebUI](https://github.com/open-webui/open-webui) and [LibreChat](https://github.com/danny-avila/LibreChat), whose memory designs were studied for this one.
- [Hugging Face](https://huggingface.co) for the Hub and `huggingface_hub`; [Qwen](https://huggingface.co/Qwen) and [Liquid AI](https://huggingface.co/LiquidAI) for the models.
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app) (including `tauri-plugin-deep-link` and `tauri-plugin-single-instance`), [Homebrew](https://brew.sh).
