# Trellis Engine 2.0.69

**Mistral 5 Nano can now use tools in Trellis Agent.** This fixes the “NemoChonk supports plain text chat only” error that interrupted even a greeting in Desktop 3.0.3. Agent sends its tools with each request, including when the MCP preference is off.

## Installation

On **Trellis Desktop 3.0.3** for Apple Silicon, open **Settings → Updates → Search** and install **Engine 2.0.69**. Reload Nano if it was already running, then retry the failed message. No new app or model download is needed. The Mac engine requires macOS 26.2 or later.

## Changes

- Nano now receives the tools offered by pi. It returns structured function calls to pi, which runs the tools and supplies their results to the next model turn. The model can also reply without calling a tool.
- Tekken v15 special token IDs separate tool calls from ordinary text. The engine rejects unknown functions, incomplete calls and malformed argument objects. It matches results to their calls before rebuilding the conversation.
- The local server receives the expected completion reasons, timing data and reused prompt counts.
- **Automatic** context remains **131,072 tokens** including the tool catalog, history, results and answer. FP8 caching, sparse attention and the 12 GB engine memory budget carry over from Desktop 3.0.2. MTP stays off for Nano in Agent.

## Verification and limits

On an M5 Mac with 24 GB of memory and the [Henk0o 2.045 bpw checkpoint](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962), the Desktop Agent test reproduced the failure with Engine 2.0.68. With this release archive and pi 1.8.0 from Desktop 3.0.3, Agent answered a greeting, called `read` on a temporary file and returned its value, then used `edit` to replace it. The test checked the final contents on disk. An earlier build failed on the third turn with an invalid router score. Prompt suffixes now use the same FP16 overflow recovery as decoding.

Before the suffix fix, local tests passed 1,155 engine and transport cases (575 skipped by default) and 376 Rune cases (34 skipped by default). All four targeted suffix and projection tests passed after the fix. The Agent test and a token comparison with [mistral-common](https://github.com/mistralai/mistral-common/blob/c248fdd74e853aef67227b1e5c542168c2f6fb8a/src/mistral_common/tokens/tokenizers/instruct.py) 1.13.1 ran separately. Kani checked control token transitions for all three parser phases and symbolic token IDs. That check does not cover JSON parsing, GPU inference or tool execution.

Only client-provided functions are supported. Images, bridge-managed MCP servers, custom stop sequences and structured response schemas remain unsupported on Nano. Tool selection and argument quality depend on the model. The context limit and memory budget are unchanged. This release adds no speed claims.

## Artifacts

- Source [`a4acc5e36f4e27c5feb9719862f0e6556ccc6c5f`](https://github.com/0xZKnw/trellis/commit/a4acc5e36f4e27c5feb9719862f0e6556ccc6c5f), tag `engine-v2.0.69`.
- `MLXL3-Engine-v2.0.69-arm64.tar.gz` (70,565,318 bytes), SHA-256 `669c3ebf20f95896dd1efc34d48d3147e79ee7cbba8dcf0198cef6a6ee6517bc`.
- `mlxl3` inside the archive (18,248,192 bytes), SHA-256 `a8a93ddd5fe41e8f49c480ddac022682d9b3d60b24322a1de7a9599c4c00bfeb`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the Agent integration and Mac validation, [Henk0o](https://huggingface.co/Henk0o) for the quantized checkpoint, [Mistral AI](https://github.com/mistralai/mistral-common) for the Tekken reference implementation, [pi](https://github.com/earendil-works/pi) for the Agent runtime and [Apple MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference.
