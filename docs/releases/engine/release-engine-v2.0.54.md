# MLXL3 Engine 2.0.54

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4-35B-A3B now reads images, its sparse-attention indexer uses the same rotary embedding as the reference implementations, and a common slip in Qwen4 tool calls is repaired.**

## New: images with Qwen4

- Qwen4-35B-A3B checkpoints that carry the vision tower (`model.visual.*`, as turboderp's EXL3 builds do) accept images: `image_url` parts with PNG, JPEG or WebP data URLs, over the bridge and `mlxl3 serve`. The bridge's `ready` reports `images_supported: true` for them, and `serve` advertises images in its capabilities.
- The vision encoder (27 blocks, 2D rotary positions, 2×2 patch merger to the language model's width) is loaded on the first image only: a text-only conversation costs no extra memory.
- Pictures are prepared as the Qwen2-VL processor does (sides rounded to 32 pixels, at least 65,536 pixels), after a cap of 1920 × 1080 pixels; a 960 × 640 picture is 600 image tokens. The chat template's `<|image_pad|>` is expanded to one token per merged patch, and the text after an image takes the interleaved M-RoPE positions of the reference (sections 11, 11, 10).
- MTP works with images. A turn with images is not saved in, nor resumed from, the prompt cache (as with the other vision models).

## Fixed: Qwen4 sparse-attention indexer

- The QSA indexer rotated its queries and block keys over 32 dimensions with its own frequencies. The reference implementations (transformers `qwen4_exp` and ExLlamaV3) use the attention's rotary embedding: 64 dimensions, the attention's frequencies. The engine now does the same.
- The indexer only chooses blocks once a request sees more than 2,048 tokens: shorter prompts give exactly the same output as before. Longer prompts (Agent sessions, long documents) select their attention blocks as the reference does.

- Checked on turboderp's 2.65 bpw (greedy, MacBook Pro M5): two short prompts keep the token hashes of 2.0.53 (AR and MTP depth 1); a recall test on a document of 21,752 tokens (8 questions on facts spread through it) gave 8 of 8 correct answers both before and after the change, with 3 answers worded differently. The test is too easy to show a gain: this is an alignment with the reference implementations, not a measured improvement.

## Fixed: tool calls

- Qwen4 sometimes writes a JSON key in an XML tool-call parameter with a space instead of the colon (`"newText "…` instead of `"newText":…`). The parameter then arrived as a string, and pi refused the `edit` call ("expected object, got string"). The engine now repairs this exact slip when the result is valid JSON, and leaves every other value unchanged.

## Verification and limits

Details: `opti.md`, entries `ENGINE-2026-12-05-QWEN4-VISION`, `ENGINE-2026-12-05-QWEN4-INDEX-ROPE` and `AGENT-2026-12-05-MINECRAFT-FIXES`.

- **Images:** through the real bridge with turboderp's Qwen4-35B-A3B 2.65 bpw (MacBook Pro M5, 24 GB), greedy: 12 of 12 correct answers on synthetic pictures (dominant colour red, green, blue; the number 42; a red square on the left or the right of a 640 × 256 picture), AR and MTP depth 1. Unit tests check the patch order, the interpolation of the learned positions, the M-RoPE axes and positions after an image, and the picture sizes against an independent computation of the Qwen2-VL `smart_resize`.
- **Text unchanged:** greedy outputs of two text-only prompts (AR and MTP depth 1, 96 tokens) have the same token hashes as engine 2.0.53, also after image turns in the same process.
- **Not verified:** no numerical comparison of the vision encoder with the reference model (no PyTorch reference run); the semantic checks use simple pictures.
- **Tool calls:** unit tests with the three slipped calls of a real session, exact cases and 500 random arrays (text containing quotes, braces, commas and backslashes); removing the repair makes them fail.
- **CPU checks on this source:** `cargo fmt --check`; `cargo clippy -D warnings` for `mlx,chat` (all targets); `cargo test` for the Qwen4, vision and tool-call modules (`chat` and `mlx,chat`; 26 physical GPU tests are ignored there and were not run). The CI of this commit is the reference for the full suites. On the tagged commit, two inventory checks failed (the lists of environment variables and MLX call sites, which the CI compares with the source); they are regenerated in the next commit on `main`, without code changes.

## Artifacts

- Source: [`109eb99c2`](https://github.com/0xZKnw/mlxl3/commit/109eb99c251cf2d00c698f6554a610c345df1556) (tag `engine-v2.0.54`).
- `MLXL3-Engine-v2.0.54-arm64.tar.gz`: 69,840,326 bytes, SHA-256 `e73dcf7d1255925c77ba913f2ff6a45548003f20a895b208109061a312292434`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,630,208 bytes, SHA-256 `9c5b703f647619828765ff42f3c433a4a703bd2909a62f72d5327ebf6b4ec5d4`;
  - `runtime-info`: 2.0.54, commit `109eb99c251c`, bridge protocol 1, MLX and chat enabled;
  - the binary is identical to the runtime bundled in Desktop 2.5.10.

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B, its vision tower and MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the 2.65 bpw build, whose indexer showed the rotary width.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for the `qwen4_exp` reference implementation.
- [pi](https://github.com/earendil-works/pi) by Earendil Inc. and Mario Zechner: Desktop's Agent mode, whose sessions showed the slipped tool-call keys.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release and its GPU validation.
