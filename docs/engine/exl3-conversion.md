# EXL3 conversion on a Mac

Making an EXL3 checkpoint normally takes an NVIDIA GPU: ExLlamaV3's converter is CUDA
only. MLXL3 converts on Apple Silicon instead, with its own Rust + MLX + Metal pipeline
(calibration through the engine's forward pass, Hessian and block-LDL on Accelerate,
LDLQ trellis search in Metal). The output is a standard EXL3 folder: trellis, `suh`/`svh`
scales and codebook markers per module, Hugging Face shards and a
`quantization_config.json`.

## Supported sources

| `model_type` | Family flag | Notes |
|---|---|---|
| `lfm2` (dense) | `lfm2` | tied embeddings; byte-identical to the PonyExl3 reference converter |
| `lfm3` (dense) | `lfm3` | sliding attention counted, per-head gate kept in FP16 |
| `qwen3_5` (dense: Qwen 3.5 / 3.6 / 3.8 dense checkpoints) | `qwen3_5` | language model only; the vision tower stays FP16 and the MTP head is left out; a tied head (0.8B, 2B, 4B) is quantized from the embeddings as `lm_head`, as ExLlamaV3 stores it |

Not convertible yet, though the engine runs them: `qwen3_5_moe`, `gemma4` (the engine's
Gemma 4 path is the 26B-A4B MoE), `lfm2_moe` and Ling in Desktop. Calibration keeps the
whole source model in memory, so those large MoE sources (52–70 GB in BF16) do not fit a
24 GB Mac; they need a layer-streaming capture first. Plain Qwen3 (`qwen3`) is not an
engine architecture.

## Quantization Studio

Models → Quantization Studio: pick a local folder or a Hugging Face link, choose a target
(3, 4 or 6 bpw, or expert settings), and convert. Optional validation compares the
converted model with its source on a held-out text (perplexity and KL divergence).

When the conversion is done, **Publish to Hugging Face** creates the repository (private
by default), uploads the shards and a generated model card in one commit. The card states
the EXL3 format and codebook, target and measured bits, the source model, its license, the
quality measurements that were actually made (or says none were), and "Converted with
[MLXL3](https://github.com/0xZKnw/trellis)". The token is your own write token: saved in the
macOS Keychain from the studio, or the one `hf auth login` stored. It is passed to the
uploader through `HF_TOKEN` and never written to logs, job records or the card. The
repository must be new or empty.

## Command line

The converter is the `mlxl3-convert` binary in the app bundle
(`MLXL3 Desktop.app/Contents/Resources/quantizer/`), or `mlxl3-rs` built from source with
`--features mlx,direct-metal,chat`.

```bash
# 1. Calibration rows through the engine's forward pass (F16 safetensors)
mlxl3-convert capture-calibration ./Qwen3.5-0.8B calibration.safetensors \
    --text wikitext2.txt --rows 250 --seq-len 2048
# 2. Measure, allocate bits and write the EXL3 folder
mlxl3-convert convert-model ./Qwen3.5-0.8B ./Qwen3.5-0.8B-EXL3-4.0bpw \
    --calibration calibration.safetensors --bits 4.0 --head-bits 6 --family qwen3_5
# 3. Optional: source logits for a quality check
mlxl3-convert teacher-logits ./Qwen3.5-0.8B teacher.npy --text heldout.txt
```

Publishing from the command line (dry run first: it checks the folder and prints the card
without any network access):

```bash
mlxl3-quantize publish ./Qwen3.5-0.8B-EXL3-4.0bpw --repo you/Qwen3.5-0.8B-EXL3-4.0bpw \
    --base-model Qwen/Qwen3.5-0.8B --dry-run --card-out README.md
mlxl3-quantize publish ./Qwen3.5-0.8B-EXL3-4.0bpw --repo you/Qwen3.5-0.8B-EXL3-4.0bpw \
    --base-model Qwen/Qwen3.5-0.8B --quality quality.json --private
```

From a source checkout, `python scripts/mlxl3_publish.py` takes the same arguments.
`--quality` reads a JSON object (`ppl`, `teacher_ppl`, `kl`, `delta_nll`,
`argmax_agreement`, `tokens`, `scope`); only finite values that are present appear in the
card.

## Measurements

See `opti.md` (`CONVERT-QWEN-20261203`) and
[`docs/measurements/convert-qwen-20261203/`](../measurements/convert-qwen-20261203/) for
the Qwen3.5-0.8B conversion and its comparison with the ExLlamaV3 checkpoint.

Status (2026-12-03): Qwen3.5 conversion works end to end, but its quality is not validated
yet. On one 473-token held-out passage against an FP32 `mlx_lm` teacher, the 4.0 bpw
conversion (250 calibration rows) scored mean KL 0.066 and ΔNLL +0.109 (perplexity 26.5
vs 23.8 for BF16), above the pre-registered gates (KL ≤ 0.05, ΔNLL ≤ 0.1), while the
ExLlamaV3 4.00 bpw checkpoint run by the same engine scored KL 0.029 and ΔNLL +0.019
(perplexity 24.3). A larger calibration (8192 rows) is converted but not measured yet.
