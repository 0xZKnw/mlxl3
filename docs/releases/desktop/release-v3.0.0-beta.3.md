# Trellis Desktop 3.0.0 Beta 3

Build 122 brings the folded-steel T to the macOS Dock and Windows installer and updates the bundled Apple Silicon inference engine.

## Changes

- The Dock icon uses two intersecting metal plates. The menu bar uses the monochrome silhouette. Windows includes the new mark in the app and executable icons.
- The Mac bundle ships the qualified 2.0.65 engine variant with optimized MUL1 decoding and fused two-row Qwen4 verification. Desktop enables the latter with MLXL3_MIA_V2_HC=1. The engine checks the hardware and tensor layout before selecting it. The MTP setting is still per model.

## Performance and limits

On an Apple M5 with 24 GB, Mia-AiLab Qwen4 35B A3B EXL3 v2 at MTP depth 1 decoded a 3,243-token Agent prompt with 3,072 cached tokens at a median **35.94 tok/s**, up from **32.21 tok/s** with the baseline engine. The comparison used 16 timed requests per engine, four seeds and up to 48 output tokens. Output token hashes and acceptance counts matched. These are bridge measurements for one checkpoint and prompt. [Protocol and results](https://github.com/0xZKnw/mlxl3/blob/v3.0.0-beta.3/docs/measurements/mia-v2-decode-20261211/README.md)

## Installation

On Apple Silicon with macOS 26.2 or later, select the beta update channel or open the DMG and drag Trellis Desktop to Applications. The Mac app is ad-hoc signed. Windows x64 uses the setup executable and its existing ExLlamaV3 backend.

## Source, artifacts and verification

The mounted DMG passed deep signature verification and runtime-manifest checks. Its executable and engine are arm64. The packaged Dock icon matched a fresh ICNS generated from the approved artwork. The engine started with MLX and chat enabled, and pi reported 1.8.0. Windows UI tests passed (96). Kani passed 115 checks and reached three covers on the CPU dispatch contract with unwind bound 12. CBMC verified the MUL1 pair-sum identity for every 32-bit input.

- [Desktop source](https://github.com/0xZKnw/mlxl3/commit/1da3bc7c2a6e12572bdbd846e3487c766cc1b913) `1da3bc7c2a6e12572bdbd846e3487c766cc1b913`.
- The embedded engine reports `2.0.65` and `cc7987469daf-dirty`. Its SHA-256 is `ae85fd6de1c0722ec9dc38fcbe288cce4527c0ca41ab5d08092b79d683dc1339`. It is the exact qualified engine C binary. The tagged source includes its changes.
- [MLXL3-Desktop-v3.0.0-beta.3-b122-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.3/MLXL3-Desktop-v3.0.0-beta.3-b122-Apple-Silicon.dmg) · 164,282,720 bytes · SHA-256 `d2cb6de4734c5b7c6c26cdc78c2a1488c546b6fefcf88d0d8ef2de383e067a16`.

The public DMG was downloaded and matched the tested image byte for byte. The local Rune suite passed 292 tests (30 skipped), the engine CPU suites passed 935 (25 skipped), and the MLX/chat suites passed 990 (515 skipped). Strict engine Clippy passed.

CI on the release source reported two stale reference inventories. The documentation-only follow-up refreshes them, and its hosted pytest job passed. [Inventory follow-up](https://github.com/0xZKnw/mlxl3/commit/2190b6d7c438b7eadf2f8d50450cb94fff4a961a), [pytest result](https://github.com/0xZKnw/mlxl3/actions/runs/48808544264/job/150065459352).

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the engine work and visual direction, [Mia-AiLab](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB) for the qualification checkpoint, and [Anomaly](https://github.com/anomalyco/rune) for the Rune desktop framework.
