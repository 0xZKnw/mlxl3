# Trellis Desktop 3.0.0 Beta 1

The macOS app now runs on Rune and uses the Trellis name and T mark. Existing MLXL3 conversations, model registrations and preferences are available when the beta opens. This is Desktop build **120** with the bundled native engine **2.0.65**.

## Models and downloads

- On Apple Silicon, Trellis runs supported EXL3, QTIP, GLQ trellis, EXLR8 and FITQ checkpoints directly from packed weights. The catalogue opens pinned variants for Llama 2 7B QTIP, SmolLM2 360M GLQ, Qwen3.8 27B EXLR8 and LFM3 1.7B FITQ. Model details and the local library identify the format. [Format and architecture coverage](https://github.com/0xZKnw/mlxl3/blob/fbf43ad4b5a48ecdaaec1797384e407bff726bf0/native/README.md#native-checkpoint-formats)
- The 2 bpw Qwen4 and Cyber-Frost cards select Mia-AiLab’s v2 checkpoints. Each model gets its own Engram file through the downloader. The app preserves the sampling presets and the other available bit rates. [Qwen4 v2](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB), [Cyber-Frost v2](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-v2-12GB)
- The Mac app accepts both `mlxl3://` and `trellis://` model links. It opens the model details for confirmation before starting a download.

## Qwen4 performance

- Qwen4 prefill reuses Engram file-size checks within a batch and builds the sparse mask from a single sort. In the contributor’s Apple M5 test on the earlier Qwen4 2 bpw checkpoint, median prefill on an 8,238-token code prompt went from 357.8 to 368.1 tok/s across six runs per build. The 2k and 16k results were mixed. [PR #279 and benchmark protocol](https://github.com/0xZKnw/mlxl3/pull/279)
- Eligible Mia MCG layers share the gate/up input transform on M5. Layers with different scales continue to use their previous path. The one-row median preparation time over 40 layers went from 0.628 to 0.347 ms in the contributor’s measurements. End-to-end MTP1 results varied between runs. [PR #280 and measurements](https://github.com/0xZKnw/mlxl3/pull/280)

## Installation and compatibility

- **Mac** requires Apple Silicon and macOS 26.2 or later. Open the DMG and drag **Trellis Desktop.app** into Applications, or select the beta update channel in Desktop. The bundle is ad-hoc signed and macOS may ask for first-launch approval.
- **Windows** uses the x64 installer and the existing EXL3 backend. The additional native formats in this beta require the Mac backend.
- The GitHub repository, Homebrew cask, public installer filenames and stable update channel keep their existing MLXL3 identifiers. LoRA adapters are still under development in [PR #263](https://github.com/0xZKnw/mlxl3/pull/263).

## Verification

- The mounted DMG passed disk-image verification and a strict, deep code-signature check. The build manifest reports a clean source tree. The engine and converter report the same source revision, and every runtime file matches its manifest. The bundled pi version is 1.8.0.
- On an Apple M5 with 24 GiB, the mounted engine generated on six checkpoints through the Desktop bridge. QTIP, GLQ, EXLR8 and FITQ reproduced the reference token hashes. Both 2 bpw v2 models answered “Paris”. FITQ also produced three finite rows of 128,000 logits. QTIP was tested on a base Llama 2 checkpoint, which continues the prompt.
- The local Rune suite passed 289 tests. Its 29 opt-in tests were skipped in that invocation. The Windows UI passed 96 tests, and the Python packaging and quantizer suites passed 128. The catalogue selector passed bounded Kani verification for valid UTF-8 input up to six bytes. The app catalogue was rendered at widths of 920 and 1,180 pixels.
- The Mac package has an ad-hoc signature. The Windows installer is verified by the release workflow. Interactive Windows GPU inference was not tested for this release.

- The release was published after local validation, before the full GitHub integration suite finished.

## Source and downloads

- Source [`fbf43ad4b5a4`](https://github.com/0xZKnw/mlxl3/commit/fbf43ad4b5a48ecdaaec1797384e407bff726bf0), tag `v3.0.0-beta.1`.
- [`MLXL3-Desktop-v3.0.0-beta.1-b120-Apple-Silicon.dmg`](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.1/MLXL3-Desktop-v3.0.0-beta.1-b120-Apple-Silicon.dmg) — 164,378,690 bytes, SHA-256 `ec227db8f107289d51c0c48350f7cc7d9d00e8c8fdce958a7352c51326a50ca8`.
- [`MLXL3-Desktop-v3.0.0-beta.1-Windows-x64-setup.exe`](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.1/MLXL3-Desktop-v3.0.0-beta.1-Windows-x64-setup.exe) — 25,995,930 bytes, SHA-256 `0ade311a18a15c2a8c29ee410589c610f6ec93d79585dc306d090fb7bb04dd04`. [Checksum file](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.1/MLXL3-Desktop-v3.0.0-beta.1-Windows-x64-setup.exe.sha256)

## Acknowledgements

- HENK0O contributed the Qwen4 prefill changes and their M5 measurements. [HENK0O](https://github.com/HENK0O), [PR #279](https://github.com/0xZKnw/mlxl3/pull/279)
- 0xZKnw maintained the Rune port, the multi-format engine, the catalogue and the beta integration. [0xZKnw](https://github.com/0xZKnw), [Rune port and v2 cards](https://github.com/0xZKnw/mlxl3/pull/282), [native formats](https://github.com/0xZKnw/mlxl3/pull/281)
- Thanks to Anomaly for Rune, Apple for MLX, the format authors for their implementations and reference data, and Mia-AiLab for publishing the two v2 checkpoints. [Rune](https://github.com/anomalyco/rune), [MLX](https://github.com/ml-explore/mlx), [third-party credits](https://github.com/0xZKnw/mlxl3/blob/fbf43ad4b5a48ecdaaec1797384e407bff726bf0/THIRD_PARTY_NOTICES.md), [Mia-AiLab](https://huggingface.co/Mia-AiLab)
