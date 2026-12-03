# MLXL3 Engine 2.0.45

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **The engine now runs OpenBMB's MiniCPM5-15B-A2.5B natively, with thinking mode and tool calls, at about 49 tok/s on an M5.**

## New

### MiniCPM5 (`model_type: minicpm5_moe`)

- **New architecture**: [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B). It is a 15B mixture-of-experts model with 2.5B active parameters. The checkpoint to use is [`0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw`](https://huggingface.co/0xzknw/MiniCPM5-15B-A2.5B-EXL3-4.55bpw) (9.1 GB).
  - The engine implements every part of the model: gated attention (GQA 32/2, a sigmoid gate per head, NeoX RoPE with θ 5·10⁶, no q/k norm), a dense first layer, then 27 layers of 160 routed experts (top-16) plus a shared expert.
  - The router follows DeepSeek-V3: FP32 logits, sigmoid, selection on score + `e_score_correction_bias`, and unbiased weights renormalised × 3.66.
  - The residual stream is FP32. Variants the engine does not implement are refused at load time, not approximated (other RoPE scaling, several router groups, q/k norm, a tied head).
- **Thinking and tools.** The model's chat template renders exactly as in `transformers`.
  - Thinking is on by default; `enable_thinking: false` closes it.
  - Tool calls use MiniCPM5's own format (`<function name="…"><param name="…">…</param></function>`, with CDATA for multi-line values). They are parsed in chat, in the Desktop agent and in `mlxl3 serve`, including several calls after some text.
  - The call markup never reaches the visible stream. OpenAI clients receive `tool_calls`.
- **Prefill and cache.** Prefill runs in 256-token batches. The K/V cache grows in place in blocks of 256 positions.
- **Hub.** The Hub preview recognises the architecture and estimates its K/V cache: 28,672 bytes per token.

### Speed

- **Grouped router for 160 experts.** MiniCPM5 now uses the threadgroup-parallel routing kernel, which was so far used only for 128 experts; before, each row was routed by a single thread. The result is identical to the bit. Decode goes from 24.0 to 49.2 tok/s on an M5.
- **Since 2.0.44, already on `main`:**
  - The expert reduction of the segmented prefill path is one fused Metal kernel, on by default (`MLXL3_EXPERT_FUSED_REDUCE=0` restores the MLX chain).
    - Outputs are identical to the bit.
    - A 1,024-token Inkling 2 Mini prefill goes from 327 to 359 tok/s (+9.8 %, in-process harness, on battery). Through `mlxl3 run` the gain is +7 to +11 % in medians, likely but not established.
    - MiniCPM5 prefill uses the same path.
  - The native converter's trellis search stores 2- or 4-bit backpointers for K2–K4 by default (`MLXL3_QUANT_KERNEL=ported` restores the previous kernels).
    - Its output is identical (0 different words out of 25.6 M on the 7 LDLQ shapes).
    - On 6,144 MCG tiles it takes 1.076 → 0.780 s (K2), 0.938 → 0.756 s (K3) and 0.807 → 0.637 s (K4).

## Performance

MiniCPM5-15B-A2.5B, EXL3 4.55 bpw, Apple M5 (24 GB), on AC power, `mlxl3 run`, greedy:

| | Before (router change only) | 2.0.45 |
| --- | --- | --- |
| Decode, 197-token answer (3 runs each, alternated) | 24.0 / 23.9 / 23.9 tok/s | **49.3 / 49.2 / 49.0 tok/s** |
| Time to first token, short prompt | 1.20–1.70 s | 0.71–0.78 s |

- A prompt of about 3,000 tokens (French text): prefill 461 tok/s, decode 43.7 tok/s, peak memory footprint 10.9 GB.
- The generated text is identical with and without the router change.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.5.1](https://github.com/0xZKnw/mlxl3/releases/tag/v2.5.1) bundles this engine and lists MiniCPM5 in its catalogue.

## Verification and limits

Details: `opti.md`, entries `QUANT-2026-12-03-MCPM5-EXL3`, `ENGINE-2026-12-03-MCPM5` and `SPEED-2026-12-03-MCPM5-ROUTER`.

- **Quality against the original model.** The reference is the official model in `transformers`, FP32, computed on an H100: four 256-token rows (English, French, code, and a thinking chat written by the model itself), 1,020 predicted positions.

  | Run | Mean KL |
  | --- | --- |
  | MLXL3, token by token | 0.01125 |
  | MLXL3, batched prefill | 0.01124 |
  | ExLlamaV3, same checkpoint | 0.01128 |

  The engine matches the reference runtime: the KL between MLXL3 and ExLlamaV3 is 0.0003–0.0055 per row. On the full 59-row evaluation, the checkpoint measures KL 0.0117 and 95.96 % top-1 against FP32 (see its model card).
- **Engine tests.**
  - Serial prefill equals token-by-token decode to the bit: logits and K/V, 1 to 257 tokens.
  - Batched prefill against serial: same top token, KL 4.5·10⁻⁵, mean K/V error 1.9 %. A deliberately non-causal mask (KL 4.5) and a shifted RoPE (K/V 7.9 %) both fail this test.
  - Bad configurations are refused; the router equals the serial kernel to the bit, with ties, and an independent CPU selection; a mutated tie rule is caught.
- **Tools.**
  - Tool-call parsing, at every chunk boundary of the stream filter.
  - Rendering of the real chat template, compared byte for byte with `transformers` 5.16.1. Calls rendered by the template are parsed back unchanged.
  - Through `mlxl3 serve` with the model: two parallel calls (plain and streamed); after the results, a final answer.
- **Not verified:**
  - **Prompt cache.** MiniCPM5 has no prompt cache yet, so every turn prefills the whole conversation again, like Ling.
  - **No MTP or DFlash2 drafter.**
  - **Value types in tool calls.** A tool argument written as a bare number or `true` comes back as a JSON value even if the tool's schema says string. The template writes both the same way; the Qwen XML format has the same limit.
  - Desktop sampling defaults (temperature 1.0, top-p 0.95) were not run through the app on a long conversation.
  - Long-context quality and speed beyond about 3,000 tokens.
  - Kani was not run for this change.

## Artifacts

- Source: [`38830badd`](https://github.com/0xZKnw/mlxl3/commit/38830badd441a47e28fa33628913cab56b9454db) (tag `engine-v2.0.45`).
- `MLXL3-Engine-v2.0.45-arm64.tar.gz`: 69,980,869 bytes, SHA-256 `e5501000a9b387b7f483bbbd82d72e2bdce54653a3db3493a2d081cf52167ff0`.
- `MLXL3-Engine-v2.0.45-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder: `mlxl3` passes `codesign --verify --strict`, 17,143,584 bytes, SHA-256 `d63d91c280453981b82f05cd37f9e8c8893b60fcb8a3ee386b8aae2d6fa59986`. `runtime-info`: 2.0.45, commit `38830badd441`, bridge protocol 1, MLX and chat enabled. The binary is identical to the runtime bundled in Desktop 2.5.1.
- CI of pull request [#257](https://github.com/0xZKnw/mlxl3/pull/257): the same five jobs fail as on `main` before this change (`native (macos-26)` dead-code lint of the suspended direct-Metal engine, Kani shard 3/12 and its summary, `test_kani_ci`, a Lab rendering check); every other job passes. The source tag is the build commit; the three later commits on `main` only touch tests and documentation.
- Smoke test of the extracted binary: `mlxl3 run` on the MiniCPM5 checkpoint (French question, thinking on) answers correctly at 45.7 tok/s decode (cold start, first run after the build).

## Acknowledgements

- [OpenBMB](https://huggingface.co/openbmb) for MiniCPM5-15B-A2.5B, its chat template and its reference implementation in `transformers`.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format. The checkpoint was converted with ExLlamaV3 1.6.9 and an out-of-tree MiniCPM5 architecture published with it.
- [Hugging Face](https://huggingface.co) for `transformers` and the Hub; [Modal](https://modal.com) for the H100 time of the conversion and of the reference logits.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the MiniCPM5 request, the fused expert reduction and the packed trellis search; the packed backpointers idea comes from [MiaAI-Lab/exl3-fast-quant](https://github.com/MiaAI-Lab/exl3-fast-quant).
