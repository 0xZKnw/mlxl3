# MLXL3 Desktop 2.5.1

**MiniCPM5-15B-A2.5B joins the recommended models: a 15B mixture of experts with 2.5B active parameters, thinking mode and tool calls, at about 49 tok/s on an M5.**

Desktop **2.5.1 / build 100** bundles MLXL3 engine **[2.0.45](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.45)**, which adds the MiniCPM5 architecture (see the engine notes).

## New

- **MiniCPM5 in the catalogue** (Mac). It appears under **Models → Recommended → MiniCPM**.
  - Checkpoint: [`0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw`](https://huggingface.co/0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw), pinned at revision `abdd8e7`, 9.1 GB.
  - Weights: experts in 4 and 5 bits, attention, shared expert and head in 8 bits.
  - Quality: KL 0.0117 and 95.96 % top-1 against the original model in FP32.
- **Recommended settings**, from the [model card](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B):

  | Preset | Temperature | Top-p | Top-k | Penalty |
  | --- | --- | --- | --- | --- |
  | Thinking · general (default) | 1.0 | 0.95 | — | — |
  | Instruct · non-thinking | 0.7 | 0.8 | 20 | presence 1.5 |
  | Thinking · creative writing | 0.7 | 0.95 | — | repetition 1.05 |

- **What the model can do in the app:**
  - Thinking can be turned off.
  - Native tool calls with MCP servers and the agent.
  - Model comparisons in the Lab.

## Performance

On an Apple M5 (24 GB), on AC power, in the engine CLI:

- Decode: 49 tok/s.
- Prefill: 461 tok/s on a prompt of about 3,000 tokens.
- Peak memory: 10.9 GB.

See the engine notes for the protocol and for the routing kernel behind the speed.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. MiniCPM5 is not in the Windows catalogue: the bundled ExLlamaV3 release does not include this architecture yet.

## Verification and limits

- **Quality and correctness of the engine.** On 1,020 positions, MLXL3 measures KL 0.01125 against the original model in FP32; ExLlamaV3 measures 0.01128 on the same checkpoint. Tool calls were exercised end to end through the engine's server. Details: engine 2.0.45 notes and `opti.md` (`ENGINE-2026-12-03-MCPM5`).
- **App.**
  - The catalogue and preset tests now include MiniCPM5: values checked against an independent table, matching of downloaded folder names, family order.
  - The full `scripts/check-desktop.sh` suite passes on the source of this release: `--skip-preferences` in 628 s and `--preferences-only` in 200 s. The first full run caught two stale test expectations (eleven recommended models, the MiniCPM5 repository in the fake Hub), fixed in test-only commits after the build commit; the shipped app is unchanged.
  - Python suite: 3,065 passed, 130 skipped.
  - CI of pull request [#257](https://github.com/0xZKnw/mlxl3/pull/257): the same five jobs fail as on `main` before this change (`native (macos-26)` dead-code lint of the suspended engine, Kani shard 3/12 and its summary, `test_kani_ci`, a Lab rendering check in `desktop-and-protocol`); every other job passes, including Linux, MLX packaging, SDK 27 and Desktop preferences.
- **Not verified in the app:**
  - A long conversation with MiniCPM5 and an MCP tool, driven by hand in the built app.
  - **Prompt cache.** MiniCPM5 has no prompt cache yet, so each turn prefills the whole conversation again; long chats get slower to start.

## Source and download

- Source: [`38830badd`](https://github.com/0xZKnw/mlxl3/commit/38830badd441a47e28fa33628913cab56b9454db) (tag `v2.5.1`).
- `MLXL3-Desktop-v2.5.1-b100-Apple-Silicon.dmg`: 99,728,416 bytes, SHA-256 `0361a277cac5ea28b94c4f8a64bfa57142540a7ca79fd54919a7241431cc3837`.
- `MLXL3-Desktop-v2.5.1-b100-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app: `hdiutil verify` valid; `codesign --verify --deep --strict` passes; version 2.5.1, build 100; `build-info.json` names commit `38830badd`, no tracked changes, engine 2.0.45, macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.45, commit `38830badd441`, bridge protocol 1, MLX and chat enabled, SHA-256 `d63d91c280453981b82f05cd37f9e8c8893b60fcb8a3ee386b8aae2d6fa59986`, identical to the binary in the engine 2.0.45 archive.

## Acknowledgements

- [OpenBMB](https://huggingface.co/openbmb) for MiniCPM5-15B-A2.5B and its recommended sampling settings.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format.
- [Hugging Face](https://huggingface.co) for the Hub; [Modal](https://modal.com) for the GPU time of the conversion.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the MiniCPM5 request.
