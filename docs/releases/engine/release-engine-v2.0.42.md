# MLXL3 Engine 2.0.42

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **`mlxl3 svg` no longer fills the Mac's memory while it writes an SVG: peak memory drops from 17 GB to 6.5 GB, with the same output byte for byte.**

## Fixed

- **Image → SVG made the whole Mac lag.** While Unlimited-SVG wrote an SVG, the engine's memory kept growing until it hit the system's GPU memory ceiling: **17 GB on a 24 GB Mac**, after only about 450 tokens. macOS then swapped, and every app slowed down. The model itself is only 4.1 GB.
  - Cause 1: each layer's attention keys and values were grown by concatenation. Every new token allocated a new full-length copy for all 12 layers, about 67 MB per token at 1,100 positions.
  - Cause 2: no allocator cache limit was set for this model, unlike the others. MLX kept every freed copy in its cache, and since each copy had a new size, none could be reused.
  - Now keys and values live in buffers that grow 256 positions at a time, and each token is written in place. The pipeline also sets the same 512 MiB cache limit as the other models; `MLXL3_ALLOCATOR_CACHE_MIB` still overrides it.

## Performance

One alternated pair of runs, `chart-eval-000` (greedy, 1,926 tokens), Apple M5 with 24 GB, machine otherwise idle. These are indicative, not a repeated benchmark:

| | Engine 2.0.41 | Engine 2.0.42 |
|---|---|---|
| Peak memory (process footprint) | 17 GB | 6.5 GB |
| Memory during decoding | grows by ~2 GB per 100 tokens | flat at 5.6–5.7 GB |
| Decoding | 33.3 s (57.8 tok/s) | 19.4 s (99.4 tok/s) |

A long run of the new engine (screenshot image, temperature 0.6, `--max-tokens 31708` as Desktop 2.3.1 and later use) wrote 3,252 tokens with the same 6.5 GB peak. The remaining memory is mostly the weights: the language model (3.3 GB) and the vision tower, kept in FP32 for accuracy.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.3.2](https://github.com/0xZKnw/mlxl3/releases/tag/v2.3.2) bundles this engine.

## Verification and limits

- **Numerical identity** (details: `opti.md`, `DIAG-2026-12-02-USVG-LAG`):
  - A new GPU test compares the new key/value buffers with the old concatenation. Over 532 appends (a 300-token prefill, 230 single tokens, one 3-token masked block, across two buffer growths), the stored keys and values and the attention outputs are **bit-identical**. A deliberate bug (one position dropped when a buffer grows) made it fail; it was then reverted.
  - The five existing Unlimited-SVG GPU tests passed with exactly the same figures as for 2.0.41.
  - `mlxl3 svg` wrote the same SVG, byte for byte, as engine 2.0.41 on the chart (1,926 tokens).
- On the released sources: `cargo fmt`; Clippy `-D warnings` for `mlx,chat` (all targets), `chat` (all targets) and `direct-metal,chat`; the native MLX coverage inventory is updated for the new calls.
- **Not run:** Kani, and full `cargo test` suites beyond the targeted ones above. Speed comes from a single pair of runs.

## Artifacts

Filled in after the build.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for reporting that the Mac lagged during Image to SVG.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [turboderp](https://github.com/turboderp-org) for [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx).
