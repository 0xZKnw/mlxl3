# Trellis Engine 3.0.1

**Mistral 5 Nano can now read missing expert weights while the GPU processes weights already in memory.** This mode is optional. On an Apple M5 with 24 GB, the development build averaged 20.96 tokens/s in a five-turn Agent test, compared with 20.03 for Engine 3.0.0. A separate check of the packaged engine reached 19.18 tokens/s. The regular scheduling policy remains the default.

## Changes and fixes

- At temperature 1 with top-k disabled and min-p of at least 0.001, the sampler skips candidates that cannot survive the cutoff. The final filter still uses double precision and preserves candidate order. This optimization is automatic.
- The optional `concurrent` policy starts up to four readers after the router selects ten experts. When two to eight experts are cached, the GPU can process them while reads finish. The engine restores router order before the weighted sum and propagates read errors before admitting weights to the cache.
- The engine now accepts `scheduled` with `MLXL3_NEMO_DECODE=budget`. This experimental combination retains more experts. It was slower in our long-prompt test and remains off by default.

## Installation and compatibility

On Apple Silicon with macOS 26.2 or newer, use **Settings → Updates → Search** in [Trellis Desktop 3.0.4](https://github.com/0xZKnw/trellis/releases/tag/v3.0.4), install the engine update and reload Nano. This standalone, ad-hoc signed update keeps bridge protocol 1 and existing model files. The 131,072-token automatic context, FP8 cache, 12 GB engine budget and Agent's autoregressive mode are unchanged.

To try the measured profile on an M5, quit Trellis Desktop after updating and run this command in Terminal. Launching the app normally after quitting restores the default policy.

```sh
open -a "/Applications/Trellis Desktop.app" \
  --env MLXL3_NEMO_DECODE=32 --env MLXL3_NEMO_PIPELINE=concurrent \
  --env MLXL3_NEMO_DENSE=both --env MLXL3_NEMO_GDP=1 \
  --env MLXL3_NEMO_EXPERT_ROTATIONS=1
```

## Performance and limits

The [measurement report](https://github.com/0xZKnw/trellis/blob/04cf650e8105759bc6ba9569adf3ad5d4c1aa8de/docs/performance/general/nano-agent-ar-20261218.md) covers the development build before packaging. The test used [Henk0o's 2.045 bpw checkpoint](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw/tree/9ae5d759dc913e1477eb2f6b006c8bad473cc962), MLX 0.32.2 and Desktop's Agent integration with pi 1.8.0, real file reads and edits, temperature zero and MTP off. This path bypasses the min-p optimization.

- Two runs per engine in reversed order produced identical responses, reasoning and token counts. Over 1,554 decode intervals per engine, the optional mode was 4.6% faster. Average time for the five turns fell from 113.82 to 111.45 seconds. Peak engine footprint was 6.71 GB with the optional mode and 6.73 GB with 3.0.0.
- A separate fixed-input replay ending at 17,135 input tokens averaged 19.98 versus 19.78 tokens/s. Slower prefill increased total engine time from 152.99 to 158.72 seconds. Two Agent runs cannot establish a general speedup. Neither workload sustained 25 tokens/s.
- The larger cache reached 9.26 GB and increased memory decompression. Keeping more experts resident can reduce throughput.

## Verification

The local Rust suite passed 1,076 tests with 572 ignored by default. Five selected physical GPU tests then passed, including bitwise logits comparisons across scheduling policies. Fourteen Kani harnesses checked sampling guards, scheduling and capacity decisions. They do not prove GPU execution, I/O concurrency or full-model equivalence.

The packaged engine passed the macOS updater checks for signature, installation, relocation, execution and fallback. Both the default and optional policies matched the reference on 64 CLI token IDs and a 48-token bridge stream. A five-turn Agent check using the extracted engine and the optional policy reproduced the reference outputs, reasoning and token counts, including the file read and edit. That single run averaged 19.18 tokens/s with a 6.71 GB peak engine footprint. It was not paired with a fresh baseline and does not establish a speedup for the archive.

## Artifacts

- Source [`04cf650e8105759bc6ba9569adf3ad5d4c1aa8de`](https://github.com/0xZKnw/trellis/commit/04cf650e8105759bc6ba9569adf3ad5d4c1aa8de), tag `engine-v3.0.1`.
- `MLXL3-Engine-v3.0.1-arm64.tar.gz` (70,569,752 bytes), SHA-256 `baa76203c1c87ba7491177c6d95c009702ca74643d1a09ff6139a10abdc23504`.
- `mlxl3` (18,264,272 bytes), SHA-256 `abec43df77a997b70bb5a651d35c8f3275cc5f1c0aa3bf60ca37b46d80be3937`.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for the engine changes and Mac validation, [Henk0o](https://huggingface.co/Henk0o) for the checkpoint, [Flash-MoE](https://github.com/danveloper/flash-moe) for work on parallel expert reads, [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-sampler.cpp) for the min-p reference, [pi](https://github.com/earendil-works/pi) for Agent tooling and [Apple MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference.
