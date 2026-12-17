# Trellis Desktop 3.0.1 · build 137

On Apple Silicon, open **Models → Hugging Face → Recommended → Mistral → Mistral 5 Nano** to download [Henk0o’s NemoChonk Nano 95B-A7B Preview](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962). Clear the search field to see recommendations. Select the model in chat after the download finishes. The card points to the tested EXL3 2.045 bpw revision. It leaves your current model and first-run recommendations unchanged.

## What’s new

- The bundled [Engine 2.0.67](https://github.com/0xZKnw/trellis/releases/tag/engine-v2.0.67) downloads the Tekken tokenizer and model configuration with the weights. Allow about 24.4 GB of disk space. The engine reads selected experts from storage on demand.
- Text replies stream into the conversation. The engine replays the history each turn. The experimental limit is **2,048 tokens in total**, including instructions, chat history and the reply. Start a new conversation if the history fills the available space.
- This preview supports plain text chat. Disable MCP tools for this model. Images, agent tools, structured output, MTP and HTTP serving are unavailable.

## Fixes

Upgrading from Desktop 3.0.0 also brings the [Qwen4 EXL3 v3 Engram import fix](https://github.com/0xZKnw/trellis/releases/tag/engine-v2.0.66).

## Installation and compatibility

Requires Apple Silicon and macOS 26.2 or later. Use the Desktop updater from 3.0.0 or [download the DMG](https://github.com/0xZKnw/trellis/releases/download/v3.0.1/MLXL3-Desktop-v3.0.1-b137-Apple-Silicon.dmg). The app is ad-hoc signed and macOS may ask for approval. Users of v2 or earlier previews should follow the [manual upgrade instructions](https://github.com/0xZKnw/trellis/releases/tag/v3.0.0).

The [Windows x64 installer](https://github.com/0xZKnw/trellis/releases/download/v3.0.1/MLXL3-Desktop-v3.0.1-Windows-x64-setup.exe) uses the existing Windows runtime. Mistral 5 Nano requires the Mac MLX engine.

## Verification and limits

On an Apple M5 with 24 GB of memory, the Hub verified all 73 cached weight shards and downloaded the companion files into a separate library. The mounted DMG passed signature verification. Its French catalog showed the recommendation, and the Rune chat bridge used the bundled engine and registered checkpoint to answer “What is two plus two?” with `4`. The same engine recalled a project code on the second turn and handled cancellation.

The local Rune suite passed 373 tests with 32 opt-in tests skipped. The packaged chat test ran separately and passed. The catalog check used the app’s built-in preview scene; the Hub import used the real repository.

The [Windows release workflow](https://github.com/0xZKnw/trellis/actions/runs/50162538105) passed on its second attempt after a timeout in the MCP streaming test. The downloaded installer matched its checksum. No Windows GPU inference was tested for this release.

The download size describes files on disk. Peak memory, long conversations and numerical agreement with the original model have not been established. No Desktop speed comparison is available.

## Artifacts

- Source: [`6a555eddeef06a9c6d9dc04aa24f17880504b16a`](https://github.com/0xZKnw/trellis/commit/6a555eddeef06a9c6d9dc04aa24f17880504b16a), tag `v3.0.1`.
- `MLXL3-Desktop-v3.0.1-b137-Apple-Silicon.dmg` (165,286,697 bytes), SHA-256: `aa4c1adb4dafc54117a3708994af00b007ba9db28227cf76ba191ddc50978ecd`.
- `MLXL3-Desktop-v3.0.1-b137-Apple-Silicon.dmg.sha256` (110 bytes), SHA-256: `e215c5efd1e7614164aa6b5494858b98a8666248b37769a3f134590ebd6692c2`.
- `MLXL3-Desktop-v3.0.1-Windows-x64-setup.exe` (26,014,317 bytes), SHA-256: `8a865987fcb1466fd6519b0dc95e688fe68c5fd9f3051b47f030471383ec4f22`.
- `MLXL3-Desktop-v3.0.1-Windows-x64-setup.exe.sha256` (108 bytes), SHA-256: `7882437b7e60982ad6ed663c488a48ed9c2893c8bed571548383de832957d4ba`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the Mac integration and testing, [Henk0o](https://huggingface.co/Henk0o) for the EXL3 checkpoint, [Mistral AI](https://huggingface.co/mistralai) for NemoChonk and Tekken, [Rune](https://github.com/anomalyco/rune) for the Mac interface and [Apple MLX](https://github.com/ml-explore/mlx) for inference.
