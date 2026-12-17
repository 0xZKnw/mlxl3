# Trellis Engine 2.0.66

Trellis can now import [Mia-AiLab’s Qwen4-35B-A3B EXL3 v3 12GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB) on Apple Silicon with its original configuration.

## What changed

Engine 2.0.65, bundled with Trellis Desktop 3.0.0, could finish downloading the model and then stop with `invalid EXL3 trellis …ngram_embedding.shard_0`. The checkpoint lists the same Engram rows both in their table and as individual EXL3 entries. The importer now recognizes matching entries and checks their packed row layout. Conflicting declarations still fail validation.

If you are upgrading from the previous standalone engine, [2.0.64](https://github.com/0xZKnw/trellis/releases/tag/engine-v2.0.64), this package also includes the changes shipped with Desktop 3.0.0: support for additional packed formats including EXLR8 and FITQ, Qwen4 prefix reuse when prompt caching is enabled, and `min_p` and `frequency_penalty` on the local server.

## Installation and compatibility

- In Trellis Desktop 3.0.0 on Apple Silicon, check for updates and install the engine update. If the model download stopped during validation, resume it. Keep the original `quantization_config.json` and model weights.
- The engine requires macOS 26.2 or later. Users on Desktop 2 or early previews should [upgrade Desktop](https://github.com/0xZKnw/trellis/releases/latest) first because older updaters may miss releases after the repository rename.
- The archive contains the Mac engine only. Desktop and the Windows runtime are unchanged. This fix leaves sampling and MTP defaults unchanged.

## Verification and limits

- Tested [checkpoint revision `0a125942`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB/tree/0a125942053ed822540e696ea10b7980718c32bc) on a MacBook Pro with an Apple M5, 24 GB of memory and macOS 27.2. The Hub import used a prefilled download cache and a separate registry. Trellis verified the files and registered the original checkpoint with 31,759 projection modules.
- Compared 384 rows across all 128 Engram shards with [ExLlamaV3’s reference decoder](https://github.com/turboderp-org/exllamav3/blob/ca5270c4b842876ddbe9a28594fbb6eac516cdf2/exllamav3/modules/quant/exl3_lib/ngram_codec.py). All 49,152 sampled FP16 values matched bit for bit.
- Local Rust suites: 741 CPU tests passed, 14 ignored; 1,033 MLX/chat tests passed, 542 ignored. The Engram reference test ran separately. Kani verified the packed row calculation for every machine-word count at widths 128 and 0. This check covers the arithmetic only.
- The engine installed from the release archive answered both text prompts correctly with a 4,096-token context and greedy decoding. With MTP off and with MTP at depth 1, the token hashes matched the corresponding 2.0.65 runs with the duplicate entries removed.
- No new throughput, long-context or vision measurements. The [variable response times reported for Kindling EXLR8 2.50 bpw](https://github.com/0xZKnw/trellis/blob/main/docs/releases/desktop/release-v3.0.0-beta.16.md) remain unverified in this release.

## Artifacts

- Source: [`7eca66ff723ad152cf88b304711174e56541e127`](https://github.com/0xZKnw/trellis/commit/7eca66ff723ad152cf88b304711174e56541e127), tag `engine-v2.0.66`.
- `MLXL3-Engine-v2.0.66-arm64.tar.gz` (70,272,928 bytes), SHA-256: `172262d7078a98510866796daaa9c726feee0c539c65df0841c75724fa9cabc7`.
- `mlxl3` inside the archive (17,576,640 bytes), SHA-256: `1c207f7c020f82d0949b4dce871c7043a36fc95dc7d55fcf34b9e5927eb7dd5d`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the importer fix and Mac validation, [Lucas Bauduin](https://github.com/HENK0O) for Qwen4 inference and memory improvements, [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the EXL3 checkpoint, [Qwen](https://huggingface.co/Qwen) for the base model, [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for the format and reference codec, and [Apple MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference.
