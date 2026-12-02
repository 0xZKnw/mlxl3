# MLXL3 Engine 2.0.42

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **`mlxl3 svg` no longer fills the Mac's memory while it writes an SVG: peak memory drops from 17 GB to 6.5 GB, with the same output byte for byte.** This release also carries the native EXL3 converter commands.

## New

- **Native EXL3 conversion commands** ([#249](https://github.com/0xZKnw/mlxl3/pull/249)). The engine can now run the EXL3 conversion pipeline itself, without Python, PonyExl3 or Python MLX:
  - `capture-calibration` runs a BF16 LFM2/LFM3 checkpoint over a text and saves per-module calibration rows;
  - `convert-model` turns a dense checkpoint and those rows into an EXL3 bundle (families `generic`, `lfm2`, `lfm3`, `lfm2_moe`, `ling`);
  - `teacher-logits` writes the FP32 next-token logits of a BF16 source, used as the teacher for quality validation;
  - `quantize-module`, `prepare-ldl`, `ldlq-matrix` and `ldlq-worker` expose the individual steps (one module, Hessian and LDL factor, the whole-matrix LDLQ recursion, and a resident LDLQ service).
  - The trellis search kernels are ported from the MLX production search and are bit-identical to it. On the shapes measured, the native path is still 2–4 % slower than that search.
  - Desktop 2.3.2 converts LFM2 and LFM3 with these commands (see its notes).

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
- **Native converter** ([#249](https://github.com/0xZKnw/mlxl3/pull/249) and `opti.md`, `CONVERT-NATIVE-20261202-*` and `CONVERT-RUST-20261202`): ported kernels and LDLQ paths showed 0 differing words against the production search (2.5 M and 19.2 M words). The LFM2 conversion was byte-identical to PonyExl3. An LFM3-1.7B conversion at 4.49 bpw passed its quality gates (mean KL 0.040 against the FP32 teacher) but trails the published ExLlamaV3 conversion (KL 0.019); the cause is not established. `teacher-logits` matched a NumPy FP32 oracle (mean KL 9.9e-6).
- **Not run:** Kani, and full `cargo test` suites beyond the targeted ones above. Speed comes from a single pair of runs. MoE (`lfm2_moe`) and `ling` conversion through these commands was not run on real models.
- **CI of `main` for this source had not finished when this release was published** (published without waiting, at the maintainer's request). `EXL3 conversion contracts` had passed; `Native Rust checks` and `Regression checks` were still running.

## Artifacts

- Source: [`3f5392cc0`](https://github.com/0xZKnw/mlxl3/commit/3f5392cc0) (tag `engine-v2.0.42`).
- `MLXL3-Engine-v2.0.42-arm64.tar.gz`: 69,582,129 bytes, SHA-256 `eb80cf11dd99046f962acd63e3e296d6f8fa6465963c5f22d8fa447d6b1d107d`.
- `MLXL3-Engine-v2.0.42-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder: `mlxl3` passes `codesign --verify --strict`, arm64, 16,174,928 bytes, SHA-256 `7ad3922ba4ca1525af3ca9739bdf42f1fda0748d08f735244638dbe1f76339de`. `runtime-info`: 2.0.42, commit `3f5392cc0b89`, bridge protocol 1, MLX and chat enabled. The five files are identical to the runtime bundled in Desktop 2.3.2.
- `mlxl3 svg` from **this archive** on the chart: same SVG, byte for byte, as engine 2.0.41; 6.3 GB peak, 102.7 tok/s (one run).

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for reporting that the Mac lagged during Image to SVG, and for the native converter ([#249](https://github.com/0xZKnw/mlxl3/pull/249)).
- [PonyExl3](https://github.com/0xZKnw/mlxl3/tree/main/apps/MLXL3Studio/Vendor/PonyExl3) (Apache-2.0), whose conversion pipeline the native converter ports.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [turboderp](https://github.com/turboderp-org) for [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx).
