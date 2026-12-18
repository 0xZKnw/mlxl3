# Trellis Desktop 3.0.4 · build 140

**Mistral 5 Nano gets the same thinking menu as Qwen in Agent.** This Mac release includes [Engine 3.0.0](https://github.com/0xZKnw/trellis/releases/tag/engine-v3.0.0).

## Thinking and tools

- Load Nano, then choose **No thinking**, **Low**, **High** or **Max** beside the message field. **Auto thinking** uses High. Trellis remembers your choice for that model. Returning to Auto also resets the active pi session to High.
- Nano's thinking appears separately from the final reply. Agent still handles client tools, including reading and editing files. **Read the context** measures prompt processing.
- Earlier releases closed the thinking block before the model could generate it. Desktop now recognizes Nano even though its tokenizer ships without a Jinja chat template.

## Recommended settings

In the right sidebar, open **Sampling** and click **Recommended settings** once. The Mistral profile uses [Mistral's recommended values](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) of temperature **1**, Top P **1** and Min P **0.005**. It sets Top K to **0** (disabled), repetition to **1** and presence to **0**. Min P appears and applies while the five controls match this profile. Adjusting a slider to a custom value removes the filter. The button preserves your thinking level and context.

## Installation and compatibility

Use **Settings → Updates → Search** or [download the Apple Silicon DMG](https://github.com/0xZKnw/trellis/releases/download/v3.0.4/MLXL3-Desktop-v3.0.4-b140-Apple-Silicon.dmg). The Mac app requires macOS 26.2 or newer. It is ad-hoc signed and not notarized. Reload Nano after updating. No new model download is needed. The Mac MLX engine keeps the automatic **131,072-token** context, the existing memory budget and MTP off for Nano. Windows uses its existing separate runtime.

## Verification and limits

On an M5 Mac with 24 GB and the [Henk0o 2.045 bpw checkpoint](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962), the Agent integration test used pi 1.8.0 and the engine from the mounted DMG. At temperature zero it checked two different French replies, a separate thinking stream, a real `read` and `edit` in a temporary directory, the resulting file on disk and a final response with thinking off. The archive and DMG contain the same engine executable.

The Rune suite passed 377 tests with 34 skipped by default. The physical Agent test ran separately. Headless checks at 980 × 720 and 1280 × 900 showed the sampling preset and thinking control. A loopback check observed the four effort values and the recommended sampling parameters sent by pi. Kani checked Nano and Qwen4 model selection with an unwind bound of 16. The [Windows packaging workflow](https://github.com/0xZKnw/trellis/actions/runs/50371375254) passed. The downloaded installer matched its checksum. Windows inference was not tested.

A repeated greeting reported on 2.0.69 did not recur in the controlled follow-up with or without cached context. The original cause remains unconfirmed. This release makes no performance claims. Longer thinking can delay the final answer. Nano's direct bridge MCP setting, images and structured response schemas remain unavailable.

## Artifacts

- Source [`34311748d3502c9c2e110510a65276566421ac7f`](https://github.com/0xZKnw/trellis/commit/34311748d3502c9c2e110510a65276566421ac7f), tag `v3.0.4`.
- `mlxl3` (18,264,752 bytes), SHA-256 `e7aec3cedebd582800afd709ffa6e63db8a53c4b9fbb02f4782b3a3bc73e90c9`.
- `MLXL3-Desktop-v3.0.4-b140-Apple-Silicon.dmg` (165,287,312 bytes), SHA-256 `a957b4f9af8da6f896752159704a57d13f94ab71c36c88ac5e20ae20d492791e`.
- `MLXL3-Desktop-v3.0.4-b140-Apple-Silicon.dmg.sha256` (110 bytes), SHA-256 `7a8749b18ce5d465c2f73fbf970b67df7579d26fed3a707a6094f3b0fb88de57`.
- `MLXL3-Desktop-v3.0.4-Windows-x64-setup.exe` (26,011,828 bytes), SHA-256 `4b9dfa33d168bfad798f4f18cbef0e0551d780d50fac75560f0eccc6ff163d1f`.
- `MLXL3-Desktop-v3.0.4-Windows-x64-setup.exe.sha256` (108 bytes), SHA-256 `7b99eeddc9cca368064acc4502886d7aab2aa86ad5dd018820758d871024f82e`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the Trellis integration and Mac testing, [Henk0o](https://huggingface.co/Henk0o) for the quantized model, [Mistral AI](https://huggingface.co/mistralai) for Nano and its settings, [Rune](https://github.com/anomalyco/rune) for the Mac interface, [pi](https://github.com/earendil-works/pi) for Agent and [Apple MLX](https://github.com/ml-explore/mlx) for inference.
