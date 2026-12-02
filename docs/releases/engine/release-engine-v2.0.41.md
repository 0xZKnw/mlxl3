# MLXL3 Engine 2.0.41

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **New `mlxl3 svg` command that turns an image into an editable SVG on the GPU, and OpenAI tool calling in `mlxl3 serve`.**

## New

- **Image → SVG with Unlimited-SVG.** `mlxl3 svg <model> --image <file> [--output out.svg]` runs [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) natively, from its 8-bit EXL3 quantization [`0xzknw/Unlimited-SVG-EXL3-8bpw`](https://huggingface.co/0xzknw/Unlimited-SVG-EXL3-8bpw) (4.1 GB).
  - What runs natively:
    - the DeepSeek-V2 mixture-of-experts language model (12 layers, 64 experts, top-6 + 2 shared) on the existing EXL3 kernels;
    - the DeepEncoder vision tower (SAM ViT-B at 2048 px + CLIP-L + projector) in MLX;
    - the official image preprocessing, reproduced byte for byte.
  - It prints JSON lines: `loaded`, `progress` (tokens and text so far), then `done` (SVG, token count, timings) or `error`.
  - `--temperature 0` (default, greedy) suits icons, logos, illustrations and charts; `--temperature 0.6` suits photos.
  - `--max-tokens` (default 7,132) keeps prompt + SVG within the 8,192 tokens the quantization was calibrated and checked on.
- **OpenAI tool calling in `mlxl3 serve`** ([#248](https://github.com/0xZKnw/mlxl3/pull/248)).
  - `/v1/chat/completions` accepts `tools`, `tool_choice` (`auto`/`none`) and `parallel_tool_calls`.
  - It returns `message.tool_calls` with `finish_reason: "tool_calls"`, in whole and streamed responses. Calls are returned to the client, never executed.
  - Assistant `tool_calls` and `tool` messages in the history are rendered by the model's chat template.
  - `tool_choice: "required"`, a named function, and `response_format` together with tools are refused with a 400.
  - [`docs/integrations.md`](https://github.com/0xZKnw/mlxl3/blob/main/docs/integrations.md) covers OpenCode, Continue and Zed.

## Changed

- **License: GPL-3.0-or-later** ([#239](https://github.com/0xZKnw/mlxl3/pull/239)), instead of MIT, in `Cargo.toml` and the archive. Desktop 2.2.2 already shipped under the GPL. This is the first engine release under it.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). New request fields and the new command are optional. [Desktop 2.3.0](https://github.com/0xZKnw/mlxl3/releases/tag/v2.3.0) bundles this engine.

## Verification and limits

- **Unlimited-SVG** (details: `opti.md`, `FEAT-2026-12-02-USVG-NATIVE` and `QUANT-2026-12-02-USVG-EXL3-8`), on an Apple M5, against the official FP32 model:
  - Native language model vs ExLlamaV3 on the same weights: mean KL 1.5e-4 / 8.0e-5 nat, top-1 99.4 % / 100 %.
  - Full native pipeline (pixels → native vision → native LM): mean KL 4.5e-4 / 3.9e-4, top-1 99.2 % / 100 % (2 images × 512 positions).
  - Native preprocessing: byte-identical to PIL on 12.6 M values.
  - Native vision: closer to FP32 than the official BF16 pipeline (projector relative error 2.9e-2 / 2.2e-2 vs 7.2e-2 / 9.0e-2). MLX's FP32 matrix products on Apple GPUs run at reduced internal precision, so the vision does not match FP32 exactly.
  - The quantization itself (ExLlamaV3, 32 held-out images, 97,660 positions): mean KL 2.6e-4 vs 1.2e-2 for the official model in BF16.
  - A real run on an icon: 691 tokens to `</svg>`, well-formed XML, rendered identically to the source. Indicative timings from one unrepeated run: vision 2.9 s, image prefill 2.8 s, about 72 tok/s decoding, 1.1 GB peak RSS.
- **Tool calling:** see [#248](https://github.com/0xZKnw/mlxl3/pull/248). It was tested with a scripted model, a fake bridge and template oracles against `transformers`. It was not run with tools on a loaded model or with the agent clients themselves.
- On the released sources: `cargo fmt`; Clippy `-D warnings` for `mlx,chat`, `chat`, `direct-metal,chat` and `hybrid-dispatch`; the five Unlimited-SVG GPU tests (selected explicitly, alone on the GPU) passed with the figures above; `mlxl3 svg` from **this archive** on the icon gave the same SVG, byte for byte, as the development build.
- **Not run:** Kani, and full `cargo test` suites beyond the targeted ones above.
- **CI of `main` for this source had not finished when this release was published** (published without waiting, at the maintainer's request).

## Artifacts

- Source: [`7a38291c0`](https://github.com/0xZKnw/mlxl3/commit/7a38291c0) (tag `engine-v2.0.41`).
- `MLXL3-Engine-v2.0.41-arm64.tar.gz`: 69,517,641 bytes, SHA-256 `a3a6db331980401065c3a3b6ae135eb1b933be26c0a72791e7c4161b31f7b227`.
- `MLXL3-Engine-v2.0.41-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder: `mlxl3` passes `codesign --verify --strict`, arm64, 16,001,056 bytes, SHA-256 `4ee7bb0d15bc320c646e714d2bae640ab434a7f7032f969d86ca58a7978233d7`. `runtime-info`: 2.0.41, commit `7a38291c0c43`, bridge protocol 1, MLX and chat enabled. The five files are identical to the runtime bundled in Desktop 2.3.0.

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the requests, OpenAI tool calling ([#248](https://github.com/0xZKnw/mlxl3/pull/248)) and the GPL relicensing ([#239](https://github.com/0xZKnw/mlxl3/pull/239)).
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT). The DeepSeek-V2 and DeepSeek-OCR (DeepEncoder) architectures it builds on are by DeepSeek.
- [turboderp](https://github.com/turboderp-org) for [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and the EXL3 format.
- [Apple MLX](https://github.com/ml-explore/mlx).
