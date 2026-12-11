# Trellis Desktop 3.0.0 Beta 3

Build 122 brings the folded-steel T to the macOS Dock and Windows installer and updates the bundled Apple Silicon inference engine.

## Changes

- The Dock icon uses two intersecting metal plates. The menu bar uses the monochrome silhouette. Windows includes the new mark in the app and executable icons.
- The Mac bundle ships the qualified 2.0.65 engine variant with optimized MUL1 decoding and fused two-row Qwen4 verification. Desktop enables the latter with MLXL3_MIA_V2_HC=1. The engine checks the hardware and tensor layout before selecting it. The MTP setting is still per model.

## Performance and limits

On an Apple M5 with 24 GB, Mia-AiLab Qwen4 35B A3B EXL3 v2 at MTP depth 1 decoded a 3,243-token Agent prompt with 3,072 cached tokens at a median **35.94 tok/s**, up from **32.21 tok/s** with the baseline engine. The comparison used 16 timed requests per engine, four seeds and up to 48 output tokens. Output token hashes and acceptance counts matched. These are bridge measurements for one checkpoint and prompt. [Protocol and results](https://github.com/0xZKnw/mlxl3/blob/v3.0.0-beta.3/docs/measurements/mia-v2-decode-20261211/README.md)

## Installation

On Apple Silicon with macOS 26.2 or later, select the beta update channel or open the DMG and drag Trellis Desktop to Applications. The Mac app is ad-hoc signed. Windows x64 uses the setup executable and its existing ExLlamaV3 backend.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the engine work and visual direction, [Mia-AiLab](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB) for the qualification checkpoint, and [Anomaly](https://github.com/anomalyco/rune) for the Rune desktop framework.
