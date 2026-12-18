# Trellis Engine 3.0.0

**Mistral 5 Nano now streams thinking separately from its answer in Agent.** Pair this engine with [Desktop 3.0.4](https://github.com/0xZKnw/trellis/releases/tag/v3.0.4) to get the thinking selector and the Mistral sampling preset.

## Changes

- Nano advertises four choices to Trellis. Auto uses the checkpoint's **High** default. **Low**, **High** and **Max** use native Tekken v15 settings. **No thinking** supplies a closed thinking block for direct answers.
- The model receives its effort setting with or without tools. When a client returns reasoning on earlier assistant messages, the engine encodes it separately from the answer. Switching thinking off uses the direct-answer prefix for earlier replies as well.
- The streaming parser recognizes thinking and tool boundaries by reserved token ID. Literal marker text cannot launch a tool. Calls inside a thinking block are rejected. Only the answer goes into the final answer field.

## Installation and compatibility

Use **Settings → Updates → Search** on Apple Silicon with macOS 26.2 or newer. Desktop 3.0.4 bundles this engine. Reload Nano after updating. Existing model files are unchanged. Bridge protocol **1** remains compatible with the 2.x engine updater. The standalone engine is ad-hoc signed.

Nano's automatic context remains **131,072 tokens** including the prompt, reasoning, tool results and answer. MTP stays off for Nano in Agent. The configured memory budget, FP8 cache and sparse attention are unchanged. The standalone `nemo` command still uses its own `--think` flag.

## Verification and limits

On an M5 Mac with 24 GB and the [Henk0o 2.045 bpw checkpoint](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962), the Agent integration test used pi 1.8.0 and the engine from the mounted DMG. At temperature zero it checked two different French replies, a separate thinking stream, a real `read` and `edit` in a temporary directory, the resulting file on disk and a final response with thinking off. The archive and DMG contain the same engine executable.

The local engine and transport suites passed 1,156 tests with 575 skipped by default. Rune passed 377 with 34 skipped by default. The physical Agent test and the Tekken comparison with mistral-common 1.13.1 ran separately. Kani checked control transitions over all five parser states and symbolic token IDs. These checks do not prove GPU inference or model quality.

Thinking can consume much of a short output budget. A model may also answer directly. The number of thinking tokens varies by prompt. This release makes no speed or memory claim. Nano supports client-provided functions. Images, bridge-managed MCP servers, custom stop sequences and structured response schemas remain unsupported.

## Artifacts

- Source [`34311748d3502c9c2e110510a65276566421ac7f`](https://github.com/0xZKnw/trellis/commit/34311748d3502c9c2e110510a65276566421ac7f), tag `engine-v3.0.0`.
- `MLXL3-Engine-v3.0.0-arm64.tar.gz` (70,568,900 bytes), SHA-256 `3a49444c2b0e9a54e97f6a3b33706b3fd2e099f0ac24ee573f1d34e69ccb0798`.
- `mlxl3` (18,264,752 bytes), SHA-256 `e7aec3cedebd582800afd709ffa6e63db8a53c4b9fbb02f4782b3a3bc73e90c9`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the Agent integration and Mac validation, [Henk0o](https://huggingface.co/Henk0o) for the checkpoint, [Mistral AI](https://github.com/mistralai/mistral-common) for the tokenizer reference, [pi](https://github.com/earendil-works/pi) for the Agent runtime and [Apple MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference.
