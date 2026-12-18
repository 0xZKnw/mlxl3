# Trellis Desktop 3.0.2 · build 138

Mistral 5 Nano now supports **131,072 tokens** in Mac text chat, including the conversation history and the reply. **MTP is off for this model**. If you already downloaded the recommended 2.045 bpw checkpoint, select it in chat and set the context to **Automatic**. No additional weights are needed.

## What’s new

- Bundled Engine 2.0.68 stores keys, values and index keys in FP8 for long conversations. Beyond 2,048 positions the DSA indexer selects up to 2,048 earlier or current positions for each attention query.
- On compatible M5 Macs, long prompts run in blocks. The engine can reuse complete 128-token blocks from the previous successful turn when the prefix still matches.
- On an M5 with at least 24 GiB of memory and the recommended expert layout, automatic decoding prepares projections, schedules independent work earlier and adjusts the expert cache as the conversation progresses.

## Fixes

- The Mac chat launcher ignores experimental NemoChonk MTP settings inherited from a shell. A missing draft file can no longer prevent this model from loading in Desktop. Other models retain their own MTP settings.
- Long conversations no longer stop at the old 2,048-token limit. A smaller manually saved context still applies.

## Performance

On an Apple M5 with 24 GiB and MLX 0.32.2, we compared two local 128K builds using the same Henk0o EXL3 2.045 bpw weights, French prompt, sampling settings and 64-token replies without MTP. Four process runs in ABBA order produced identical text between builds. The table shows median decode rates across four warmed replies per configuration.

| Prompt | Earlier 128K build | Automatic M5 settings |
|---|---:|---:|
| 26 tokens | 18.42 tok/s | 21.68 tok/s |
| 8,222 tokens with 8,192 reused | 17.34 tok/s | 21.04 tok/s |

Peak engine footprint increased from 4.98 to 6.14 GB in this comparison. Reading 8,222 tokens without prefix reuse took about 35–38 seconds in both builds.

In a separate single run with 131,006 input tokens, mostly repeated text, the optimized build took 692.42 seconds to produce its first token. It decoded 64 tokens at 19.77 tok/s with a 6.80 GB peak engine footprint. The 12 GB engine budget includes memory checks and reserves. macOS does not enforce a hard limit. These measurements preceded packaging and do not establish full-context model quality.

## Installation and compatibility

Use the Trellis Desktop updater or [download the Apple Silicon DMG](https://github.com/0xZKnw/trellis/releases/download/v3.0.2/MLXL3-Desktop-v3.0.2-b138-Apple-Silicon.dmg). Requires macOS 26.2 or later. The Mac app is ad-hoc signed and not notarized. Users of v2 or earlier previews should follow the [manual upgrade instructions](https://github.com/0xZKnw/trellis/releases/tag/v3.0.0).

To install the model, open **Models → Hugging Face → Recommended → Mistral → Mistral 5 Nano**. Clear the search field to see recommendations. The [pinned checkpoint](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962) requires about 24.4 GB of storage.

The [Windows x64 installer](https://github.com/0xZKnw/trellis/releases/download/v3.0.2/MLXL3-Desktop-v3.0.2-Windows-x64-setup.exe) uses the existing Windows runtime.

## Verification and limits

NemoChonk is an experimental Mac text-only integration. Disable MCP tools for this model. Images, agent tools, structured output and HTTP serving are unavailable. The Windows runtime does not include the Mac MLX path.

The local Rune suite passed 374 tests with 32 opt-in tests skipped. Kani checked the Desktop MTP selection for the tested model families and all reported support states. The development engine matched all 16,777,216 FP32 logits bit for bit across a 64-token sparse decoding test against the earlier grouped path. This comparison checks the optimization against the same quantized model.

The mounted DMG passed image and signature verification. The Rune bridge generated `4` for two plus two with all four experimental NemoChonk MTP environment settings present and a missing draft file. The packaged engine reported a 131,072-token context and MTP unavailable. It produced no draft proposals when explicitly asked to use MTP, recalled `CEDAR-42` after 2,314 input tokens and answered `42` on a follow-up that reused 2,304 tokens.

The [Windows release workflow](https://github.com/0xZKnw/trellis/actions/runs/50357434134) passed. Both the downloaded installer and the Mac DMG matched their published SHA-256 checksums. Windows GPU inference was not tested.

## Artifacts

- Source [`35a94ac3766d9d23da5e5e705cd30ea5fd598d4d`](https://github.com/0xZKnw/trellis/commit/35a94ac3766d9d23da5e5e705cd30ea5fd598d4d), tag `v3.0.2`.
- `MLXL3-Desktop-v3.0.2-b138-Apple-Silicon.dmg` (165,274,140 bytes), SHA-256 `8dfbd41c6e553e80afb7098fbfc332877e0d5acaad41f88ffea0ba3d7472d5be`.
- `MLXL3-Desktop-v3.0.2-b138-Apple-Silicon.dmg.sha256` (110 bytes), SHA-256 `12457f6fae838b64f3cdfebae99d150e78ffbff82e346687f23b39a3b569735c`.
- Bundled Engine 2.0.68 executable `mlxl3` (18,227,264 bytes), SHA-256 `f56e64e3a904bb43accbb33061ecc9348493e9dd1738bf5f09095219139525c4`.
- `MLXL3-Desktop-v3.0.2-Windows-x64-setup.exe` (26,013,461 bytes), SHA-256 `c8e6b5dc37359693c47b7e19014fb7080c79915254cf05dbae4da29834d33961`.
- `MLXL3-Desktop-v3.0.2-Windows-x64-setup.exe.sha256` (108 bytes), SHA-256 `01ce1f23b6cfef3d6b03495753f1de19c41b753a65b4aba0fae7b076f20129bd`.

## Acknowledgements

Thanks to [HENK0O](https://github.com/HENK0O) for the [quantized checkpoint](https://huggingface.co/Henk0o) and the [batched prompt reader](https://github.com/0xZKnw/trellis/pull/321), [prefix reuse](https://github.com/0xZKnw/trellis/pull/322) and [on-demand embedding reads](https://github.com/0xZKnw/trellis/pull/323). Thanks to [0xZKnw](https://github.com/0xZKnw) for the FP8 and DSA integration, M5 decoding work and Mac validation, [Mistral AI](https://huggingface.co/mistralai) for NemoChonk and Tekken, [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for EXL3, [Apple MLX](https://github.com/ml-explore/mlx) for inference and [Rune](https://github.com/anomalyco/rune) for the Mac interface.
