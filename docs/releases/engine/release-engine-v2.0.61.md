# MLXL3 Engine 2.0.61

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4-35B-A3B builds that keep their vision tower in BF16 can now read images.**

## Fixed

- **Qwen4 images with a BF16 vision tower.** The engine only recognised the Qwen4 vision tower when its projections were quantized to EXL3 (the turboderp builds). The Mia-AiLab 2.0 bpw build stores the tower as byte-exact BF16, so the engine reported `images_supported: false`: Desktop treated the model as text only and, in Agent mode, pi never sent the pictures to the model (it fell back to OCR and pixel scans). The tower is now found in both forms; its BF16 projections load through the existing dense path (converted to F16, like the other dense weights). Text-only generation is unchanged.

## Verification and limits

Details: `opti.md`, entries `ENGINE-2026-12-07-QWEN4-BF16-VISION` and `RELEASE-2026-12-07-ENGINE-2.0.61-DESKTOP-2.5.17`.

- **Real server, packaged engine** (extracted from the archive), Mia-AiLab Qwen4-35B-A3B 2.0 bpw, MacBook Pro M5 24 GB, on battery: `mlxl3 serve --mtp-head` (as Desktop's Agent mode starts it) reports `api.images: true`. A sampled request with MTP (temperature 0.7, top-k 20, top-p 0.8, seed 7) carrying a photographed exam page with a Git commit graph (1190×1684 px, 2,009 prompt tokens) named all six branches and the Git Flow workflow.
- **Bridge, development build of the same source:** `images_supported: true`; 12/12 correct answers on synthetic pictures (dominant colour, the number 42, a square on the left or right; plain and MTP depth 1). Greedy text-only outputs are bit-identical to engine 2.0.59 (2 prompts × plain/MTP1, 96 tokens), also after the image requests in the same process.
- **Tests:** new test `vision_tower_is_found_quantized_or_bf16` (quantized, BF16, missing tower); it fails with the previous rule and passes with the fix. `cargo fmt`, strict clippy (`mlx,chat` and `chat`), 67 Qwen4/vision library tests.
- **Not verified:** no numerical reference for the BF16 vision encoder (no PyTorch oracle; checks are semantic); the packaged app was not opened on a model; the CI was not awaited; Kani was not run.

## Artifacts

- Source: [`6595e3060`](https://github.com/0xZKnw/mlxl3/commit/6595e306063536b5969d913d93027567e5fcb8d4) (tag `engine-v2.0.61`).
- `MLXL3-Engine-v2.0.61-arm64.tar.gz`: 69,917,900 bytes, SHA-256 `3a2aaebce925b4a2252490bed6c240495ab0bceb373ff333abf62eaec5d72ff8`.
- Extracted: `mlxl3` passes `codesign --verify --strict`; 16,806,752 bytes, SHA-256 `3f3205207ef6fd56bd1fc0a877f4d973dbbfb29363d54452c8832a619561b0a8`, identical to the runtime bundled in Desktop 2.5.17; `runtime-info` reports 2.0.61, commit `6595e3060635`.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build with its BF16 vision tower.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B, its vision encoder and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for reporting the unread image in Agent mode and for the maintainer work on this release.
