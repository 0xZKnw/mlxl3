# Trellis Desktop 3.0.0 Beta 2

Desktop build **121** fixes the Agent experience on Apple Silicon. It ships native engine **2.0.65** and pi **1.8.0**.

## Changes and fixes

- The app opens on **New task**. Selecting a conversation in the sidebar restores its messages, draft and attachments.
- The **Unload model** button beside the model selector releases the Agent server and its model. It becomes available when the current turn finishes. Long conversation titles shrink to keep both Unload and MTP visible in a narrow window.
- The activity view shows **Reading context** as soon as prefill starts. Elapsed time advances between tokens, completed phases stay visible, and tool calls expand to show their arguments and results.
- Switching **MTP** on or off restarts the Agent model server with the requested configuration. Qwen4 uses its built-in head. The badge shows activation in progress until the server confirms its state. If the head fails to load, the app reports the fallback. This setting is saved per model.
- The light T mark is optically centred on the macOS Dock icon. The packaged artwork was checked at 16, 32, 128 and 1,024 pixels.

## Qwen4 performance

On an Apple M5 with 24 GB running on battery, the Agent server streamed Mia-AiLab’s Qwen4 35B A3B EXL3 v2 12GB with a 44-token prompt and 96 generated tokens. Across four timed requests per mode in ABBA order, median decode was **34.35 tok/s** with MTP off and **40.97 tok/s** with MTP on. Median time to first token was 0.283 s and 0.287 s respectively. A separate greedy check produced the same 96 tokens in both modes. [Protocol and samples](https://github.com/0xZKnw/mlxl3/blob/cc7987469dafddd01f253183fc55295ae0dd9c32/docs/measurements/rune-beta2-qwen4-agent-server.json)

Two complete Desktop Agent turns with roughly 2,960 prompt tokens reached **30.89 tok/s** with MTP off and **32.62 tok/s** with it on. The replies had different lengths and took 10.59 and 13.10 s overall. These are single-turn observations. Throughput and time to first token vary with context and sampling.

## Installation and compatibility

- **Mac** requires Apple Silicon and macOS 26.2 or later. Open the DMG and drag **Trellis Desktop.app** to Applications, or use the beta update channel. The bundle is ad-hoc signed and macOS may ask for first-launch approval.
- **Windows** uses the x64 installer and the existing EXL3 backend. The Agent UI changes in this build apply to macOS.

## Verification and limits

- The mounted DMG passed disk-image, signature and runtime-manifest checks. The public DMG matched the tested image byte for byte. The packaged app opened on New task at 920 and 1,180 pixels, reopened a saved conversation, and returned to New task from the sidebar.
- The Windows release workflow passed its worker, UI and installer checks. The three downloaded assets matched GitHub’s reported sizes and SHA-256 digests. [Windows release workflow](https://github.com/0xZKnw/mlxl3/actions/runs/48757750770)
- The Rune suite passed 292 tests with 30 opt-in tests skipped in the default run. The physical Qwen4 test was run separately. It exercised two real turns, server-confirmed MTP, prefill and unload. The UI test also exercised a disabled unload during generation and expanded a completed tool result.
- Nine of ten source PR checks passed, including the Rune build, tests and Kani. The legacy Swift app suite stopped at its catalogue sampling-preset assertion, with the same error as beta 1. The Swift sources and that check are identical at the two tags. [Beta 2 source checks](https://github.com/0xZKnw/mlxl3/pull/285/checks), [beta 2 Swift run](https://github.com/0xZKnw/mlxl3/actions/runs/48757379622), [beta 1 Swift run](https://github.com/0xZKnw/mlxl3/actions/runs/48749810991)
- Kani checked the model-control rules with 95 checks and four reached coverage conditions for symbolic flags, three representative model types and loop unwinding bound 12. The proof covers these selection rules. Repository-wide Rune formatting and strict Clippy still report pre-existing issues. Interactive Windows GPU inference was not exercised.

## Source and downloads

- Desktop source `cc7987469dafddd01f253183fc55295ae0dd9c32`. The embedded engine and converter report `fbf43ad4b5a4`. The engine executable SHA-256 is `c5ed95809b69f6d86344244cbc832b355e8f89ad67d4b7bd2a5a690516a66704`. [Desktop source](https://github.com/0xZKnw/mlxl3/commit/cc7987469dafddd01f253183fc55295ae0dd9c32), [engine and converter source](https://github.com/0xZKnw/mlxl3/commit/fbf43ad4b5a48ecdaaec1797384e407bff726bf0)
- **MLXL3-Desktop-v3.0.0-beta.2-b121-Apple-Silicon.dmg** · 163,502,080 bytes · SHA-256 `57030a18958a05199f6584be87cac5630b425735b4b6330e33e224ec61c8358a`. [Download for Apple Silicon](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.2/MLXL3-Desktop-v3.0.0-beta.2-b121-Apple-Silicon.dmg)
- **MLXL3-Desktop-v3.0.0-beta.2-Windows-x64-setup.exe** · 25,995,186 bytes · SHA-256 `41cccf521a2aaf58d16b09d929feb2d34dee195f0f2695e12d5ad089adea0ec0`. [Download for Windows x64](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.2/MLXL3-Desktop-v3.0.0-beta.2-Windows-x64-setup.exe)
- **MLXL3-Desktop-v3.0.0-beta.2-Windows-x64-setup.exe.sha256** · 115 bytes · SHA-256 `15de38a12bab95a2d9ff9b52d54a071f661f40a35d05f84d48fa1c5a720caf0f`. [Download the installer checksum](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.2/MLXL3-Desktop-v3.0.0-beta.2-Windows-x64-setup.exe.sha256)

## Acknowledgements

Thanks to 0xZKnw for reporting the regressions and maintaining the Desktop integration, to Anomaly for Rune, to the pi contributors for the Agent runtime, and to Mia-AiLab for the Qwen4 checkpoint used for validation. [0xZKnw](https://github.com/0xZKnw), [Rune](https://github.com/anomalyco/rune), [pi](https://github.com/earendil-works/pi), [Mia-AiLab Qwen4 v2](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB)
