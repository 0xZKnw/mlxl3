# Trellis Engine 2.0.67

Trellis now runs [Henk0o’s NemoChonk Nano 95B-A7B Preview, EXL3 2.045 bpw](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962) on Apple Silicon. Support is experimental and limited to text.

## What’s new

- The Hub fetches `tekken.json` and `params.json` with the checkpoint. The engine uses Tekken v15, GDP recurrence and causal attention, reading the selected EXL3 experts from storage on demand.
- The Desktop bridge streams answers, applies sampling settings and replays conversation history each turn. **2,048 tokens** cover the instructions, history and reply together. A shorter requested context also limits the reply.
- From a source build, run `trellis nemo /path/to/checkpoint -p "What is the capital of France?" -n 24`. This single-turn command uses greedy decoding and starts with an empty thinking block. `--think` lets the model generate that block; `--raw` accepts an unwrapped prompt. The separate `plan-nemochonk` command estimates memory for a different experimental layout.

## Installation and compatibility

Requires Apple Silicon and macOS 26.2 or later. Install the engine update in Trellis Desktop or use Desktop 3.0.1 for the new **Mistral 5 Nano** recommendation. The model is a separate download of about 24.4 GB. Existing model choices and sampling defaults are unchanged. This archive contains the Mac engine only.

## Verification and limits

On a Mac with an Apple M5 and 24 GB of memory, the Hub verified 73 cached weight shards, downloaded the companion files and registered 28,985 modules in an isolated library. The engine extracted from the archive recalled `CEDAR-42` on the second turn and capped a 4,096-token context request at 2,048.

Local tests passed 990 CPU/chat cases (26 ignored) and 1,152 MLX/chat cases (561 ignored). The first MLX integration run picked up a concurrent CPU build. After isolating the runs, all 23 contract tests passed, including the codec test that had failed. Two opt-in GPU tests also passed separately with the actual checkpoint. The archived engine cancelled a streaming response, then answered a French geography question correctly in the same process.

Kani checked the CPU reply budget with symbolic prompt lengths, context limits and requested output lengths. An accepted reply always fits the requested context and the 2,048-token ceiling. This check covers the arithmetic only.

The preview excludes vision, tools, structured output, speculative decoding and HTTP serving. Full numerical parity, peak memory and long-context behavior remain unverified. No speed improvement is claimed.

## Artifacts

- Source: [`6a555eddeef06a9c6d9dc04aa24f17880504b16a`](https://github.com/0xZKnw/trellis/commit/6a555eddeef06a9c6d9dc04aa24f17880504b16a), tag `engine-v2.0.67`.
- `MLXL3-Engine-v2.0.67-arm64.tar.gz` (70,346,384 bytes), SHA-256: `0dd1a188e807676b20ebb67feda24721a97d4962e684f2f6f70c3ceffc084165`.
- `mlxl3` inside the archive (17,761,600 bytes), SHA-256: `9de32bce6b14a1c554f394e57f72a26e33ce01c7ee33976407bc3aa55ae1946c`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the engine integration and Mac testing, [Henk0o](https://huggingface.co/Henk0o) for the quantized checkpoint, [Mistral AI](https://huggingface.co/mistralai) for the model and Tekken tokenizer, [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for EXL3 and [Apple MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference.
