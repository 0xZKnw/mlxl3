# MLXL3 Engine 2.0.55

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **The engine loads EXL3 releases that ship no `quantization_config.json`, which opens Mia-AiLab's six Qwen4-35B-A3B builds, and Qwen4 MTP at depth 2 decodes its weights once instead of three times.**

## New: EXL3 releases without `quantization_config.json`

- Some EXL3 releases keep the quantizer's summary inside `config.json` (`quantization_config`: `quant_method: exl3`, bits, codebook) and ship no separate descriptor. [Mia-AiLab's Qwen4-35B-A3B builds](https://huggingface.co/Mia-AiLab) are made this way. The engine refused them; it now reads them.
- The EXL3 modules of such a checkpoint are found from its own tensors (one module per `<name>.trellis`, with the same checks on the scales, the codebook marker and half-integer widths as a declared module). The width shown by `inspect` comes from the embedded summary. An embedded summary that names another method is refused, and a `quantization_config.json`, when present, is used as before.
- `mlxl3 hub details` and `hub download` offer such a repository as one variant per folder holding `config.json` and `model.safetensors.index.json`, and only when the downloaded `config.json` says EXL3: a dense repository is still reported as having no EXL3 checkpoint.
- The six Mia-AiLab builds use the `mcg` codebook everywhere. Weights in memory, as published by their author: 2.0bpw 11.2 GB, 2.5bpw 13.3 GB, 16GB 14.0 GB, 3.0bpw 15.8 GB, 3.5bpw 17.9 GB, 24GB 19.9 GB. Each repository is 53 to 62 GB on disk, of which 41 GB is the BF16 n-gram table that the engine reads from the SSD.

## Faster: Qwen4 MTP verification of three rows

- With MTP at depth 2 the engine verifies three rows at once. The quantized weights of the hybrid layers were decoded three times for those rows (one row per group); they are now decoded once for the three rows. Each row is bit-identical to the previous path.
- Measured on turboderp's 2.65 bpw build (MacBook Pro M5, 24 GB, greedy, 3 prompts of 400 tokens, 128 generated tokens, 2 rounds): a 3-row verification went from 54–57 ms to about 50 ms, and MTP depth 2 from 37.0–37.5 to 40.2–40.3 tok/s (about +8%); depth 3 gains 2–3%. Depth 1 (about 46 tok/s, still the fastest setting) and plain decoding (about 35 tok/s) are unchanged.

## Verification and limits

Details: `opti.md`, entries `ENGINE-2026-12-06-EXL3-NO-DESCRIPTOR`, `SPEED-2026-12-06-QWEN4-MIA-2BPW` and `SPEED-2026-12-06-QWEN4-VERIFY-MB`.

- **Mia-AiLab 2.0bpw** (revision `6d944388`, MacBook Pro M5, 24 GB): five physical GPU tests pass on the checkpoint (3-row verification equal to serial decoding, greedy MTP session equal to greedy decoding, bit-identical mixed GEMV decode, batched/chunked/serial prefill agreement, prefix resume equal to a cold prefill). A real prompt through `mlxl3 run` gave a coherent reasoning and answer.
- **Speed of the 2.0bpw** (greedy, same test, 12 samples per depth): plain decoding 37.0 tok/s, MTP depth 1 48.8, depth 2 44.7, depth 3 38.5. No paired run of the 2.65 bpw build exists in that session, so no speed comparison between the two builds is claimed.
- **3-row verification:** rows compared bit for bit with the previous layout; `verify_rows_match_serial_decode`, `mtp_greedy_session_matches_greedy_decode` and the mixed GEMV bit-identity tests pass.
- **Not verified:** the five other Mia-AiLab builds (not downloaded; their file lists and tensor layouts were read and match the 2.0bpw); image input with these builds; any quality measurement (the KL figures are the author's); process memory; sampling (all speed figures are greedy).
- **CPU checks on this source:** `cargo fmt --check`; `cargo clippy -D warnings` for `chat` and for `mlx,chat` (all targets); `hub` tests (20) and `checkpoint` tests (2). The full `cargo test` and Python suites were not rerun: the CI of this commit is the reference.
- **Windows:** unchanged. Repositories without a descriptor are not offered there (Qwen4 only, and the Windows engine has no Qwen4 path).

## Artifacts

- Source: [`6977ae242`](https://github.com/0xZKnw/mlxl3/commit/6977ae2429b268779be79951c08d9898662c19c9) (tag `engine-v2.0.55`).
- `MLXL3-Engine-v2.0.55-arm64.tar.gz`: 69,851,335 bytes, SHA-256 `a794e0a41fefd51325e165d3e146e9e7d1f5d5134fd18ec4b02f6ef74de9f443`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,652,512 bytes, SHA-256 `22ea581aebc5fa0acf267295c9df9191fa19d80f3a2883fccffe0569f77afc41`;
  - `runtime-info`: 2.0.55, commit `6977ae2429b2`, bridge protocol 1, MLX and chat enabled;
  - the binary is identical to the runtime bundled in Desktop 2.5.11.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the six Qwen4-35B-A3B EXL3 `mcg` builds and their published measurements.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the 2.65 bpw build used for the MTP measurements.
- [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release and its GPU validation.
