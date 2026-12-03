# Native Qwen Flash Next conversion on miniature checkpoints

**4 bits per routed-expert weight was the smallest tested profile to pass both synthetic checkpoints.** The 6-bit profile also passed. At 2 bits the exported models loaded, matched the independent EXL3 decoder and completed a greedy chat turn. Their relative logit errors against the BF16 sources exceeded the pre-registered maximum of 0.30. [Full numerical results and artifact hashes](validation.json)

The published `Qwen/Qwen3.8-Flash-Next` index records **359,999,963,128 tensor bytes** across 1,658 tensors and 131 shards. Only the public configuration and index were retrieved at revision `21a7c3ca68484a9987d62fd51b78130d9b9a11f8`. All weights used below were generated locally. [Source configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/21a7c3ca68484a9987d62fd51b78130d9b9a11f8/config.json) · [Source index](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/21a7c3ca68484a9987d62fd51b78130d9b9a11f8/model.safetensors.index.json)

The full configuration declares 48 target layers, one MTP layer, 512 routed experts per layer and three expert matrices per expert. Their BF16 geometry accounts for an estimated 246,625,075,200 bytes. Subtracting that amount from the published tensor total leaves an estimated 113,374,887,928 bytes for other parameters and buffers. These figures come from metadata. Actual space consumed by a full conversion remains unmeasured.

## Held-out results

Each row scores all 96 logits at 40 imposed positions. Relative L2 is the norm of the logit difference divided by the reference norm. Mean KL is measured in nats as KL(reference ∥ candidate). The source quality gates were relative L2 ≤ 0.30 and mean KL ≤ 0.05. For both the native source teacher versus Transformers and the reloaded engine versus the independently decoded EXL3 model, the gates were ≤ 0.035 and ≤ 0.001 respectively.

| Routing | Expert bits | L2 vs BF16 | KL vs BF16 | Top-1 vs BF16 | L2 vs EXL3 oracle | KL vs EXL3 oracle | Source quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Top-2 | 2 | 0.599775 | 0.002179 | 30.0% | 0.001682 | 1.74e−8 | Failed L2 |
| Top-2 | 4 | 0.166129 | 0.000166 | 77.5% | 0.001692 | 1.72e−8 | Passed |
| Top-2 | 6 | 0.043249 | 0.0000113 | 97.5% | 0.001716 | 1.77e−8 | Passed |
| Top-1 + MTP | 2 | 0.648562 | 0.002620 | 35.0% | 0.001707 | 1.77e−8 | Failed L2 |
| Top-1 + MTP | 4 | 0.246312 | 0.000377 | 75.0% | 0.001661 | 1.71e−8 | Passed |
| Top-1 + MTP | 6 | 0.042659 | 0.0000113 | 87.5% | 0.001705 | 1.80e−8 | Passed |

The six-profile campaign was repeated with rebuilt release binaries and the final Studio worker. The rebuild produced identical executable SHA-256 digests. Both campaigns produced identical exported safetensors shards, native teacher logits, native EXL3 logits, independently decoded logits, strict routing results and bridge tokens for every corresponding profile. The table therefore applies to both campaigns. The JSON retains all twelve run records, including the four failed K2 quality checks.

Across the six profiles, the reloaded engine and independent EXL3 oracle agreed on the top token at all 40 positions. The 40-token bridge prompt produced token 44 for top-2 and token 67 for top-1 at every width, matching the corresponding native forward output. Native source teacher versus Transformers relative L2 was 0.000909 on top-2 and 0.000802 on top-1. The JSON also includes all four full-distribution comparisons, Studio's held-out perplexities, MTP draft comparisons, every projection's relative weight error, and SHA-256 digests of the binaries, shards and logit arrays. [Measurement data](validation.json)

## What the fixtures exercise

Both fixtures contain a 128-wide, two-layer text model with two experts, a Gated DeltaNet layer, a QSA indexed-attention layer, four hyper-connection streams, a two-shard n-gram PLE table and a small vision encoder. The source matches the published tensor naming and fused BF16 gate/up and down layouts. The top-2 fixture selects both experts. The top-1 fixture selects one expert per token and adds a one-layer QSA multi-token-prediction head (MTP). Its held-out QSA masks dropped blocks at 21 target and 20 draft positions.

| Source fixture | Directory bytes | Source tensor count | Protected tensors | Protected bytes | Exported expert projections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top-2 | 1,459,836 | 85 | 81 | 1,043,424 | 12 |
| Top-1 + MTP | 2,094,366 | 116 | 110 | 1,474,912 | 18 |

The checker compared every protected tensor's dtype, shape and bytes with the original, including PLE buffers, vision weights and the language-model head. It verified the per-projection manifest, tile dtype and dimensions, consecutive offsets of all 12 pieces of each expert, and the published shard index. It then reconstructed every routed projection with the vendored CPU NumPy EXL3 reference and supplied those weights to Transformers. The Rust/Metal converter uses its own encoder. [Physical harness](../../../tests/physical_qwen_flash_conversion.py) · [Native exporter](../../../native/src/flash_export.rs)

The seeded calibration corpus contained 768 tokens in 64-token sequences. Capture stopped after 2 sequences on top-2 and 5 on top-1. For each expert the checker matched all 128 sampled gate/up inputs with their corresponding down inputs from distinct visits to the same expert in Transformers. The worst paired relative L2 was 0.001734 for top-2 and 0.004395 for top-1, below the limit of 0.04. A deliberately short corpus exercised failure before an incomplete capture could be published. A separate 41-token text supplied the 40 held-out inputs and next-token labels.

## Earlier failures retained

- Before implementation, Studio declined the indexed BF16 fixture. The first top-2 K2 export subsequently passed reloading and the bridge but failed source fidelity with relative L2 **0.615605**. Independently decoding the same artifact reproduced that loss (0.615626).
- The first top-1 K2 run stopped during calibration. Exactly one sampled row, MTP expert 0 slot 26, belonged to expert 1 in the CPU reference. The expert-1-minus-expert-0 router margin changed from +0.00003898 on the reference input to −0.00024014 on the captured input. Recomputing the down activation independently gave relative L2 0.00163 for the expert the native run selected and 1.42865 for the other expert.
- The source path was updated to retain FP32 precision and to widen large dense source projections in bounded blocks. The same fixture and strict same-expert check then passed at all three widths. The subsequent K2 source-quality failures remain in the table. [Historical reports and margin calculation](validation.json)

## Reproduction and limits

The release binaries identify as MLXL3 2.0.43, commit `43deef5f8fd4-dirty`, on Apple M5 with 24 GiB unified memory and macOS 27.3 (26C5056a). The converter used `mlx,direct-metal,chat`, the inference engine `mlx,chat`, with MLX 0.32.2 and Cargo 1.100.0. Builds ran serially. The CPU oracle used Python 3.12.15, Torch 2.15.0, Transformers 5.24.0, NumPy 2.5.5, safetensors 0.8.0 and tokenizers 0.23.3.

With these dependencies and an offline Cargo cache, build and preserve the two binaries under different filenames. Set `MLXL3_MLX_ROOT` to the installed MLX package as required by the local build.

```sh
export CARGO_BUILD_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=1 CARGO_INCREMENTAL=0
mkdir -p build/flash-repro
cargo build --release --locked --offline --no-default-features --features mlx,direct-metal,chat --bin mlxl3-rs
cp "${CARGO_TARGET_DIR:-target}/release/mlxl3-rs" build/flash-repro/mlxl3-convert
cargo build --release --locked --offline --no-default-features --features mlx,chat --bin mlxl3-rs
cp "${CARGO_TARGET_DIR:-target}/release/mlxl3-rs" build/flash-repro/mlxl3

export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python tests/physical_qwen_flash_conversion.py \
  --engine build/flash-repro/mlxl3-convert --inference-engine build/flash-repro/mlxl3 \
  --variant sparse --bits 4 --rows 128 --output build/flash-repro/sparse-4
```

Use a new output directory for each combination of `all` or `sparse` and `2`, `4` or `6`. The harness expects a nonzero exit on a failed quality threshold and preserves the report. `--fixture-only` generates and evaluates a source offline on CPU. The physical run invokes the Studio worker, the native CLI and a one-token autoregressive bridge request. [Harness](../../../tests/physical_qwen_flash_conversion.py) · [Worker](../../../scripts/quantization_studio.py)

The first grid's largest sampled process-tree RSS was **399,704,064 bytes (381.19 MiB)**. The repeat peaked at **393,560,064 bytes (375.33 MiB)**. Both used a 1,536 MiB guard. Sampling summed the harness and descendants roughly every 0.2 s. Shared pages can be counted more than once, and shorter-lived peaks can fall between samples. System swap usage was unchanged between the start and end of every run. AC power at 74% charge was observed after the first grid. Each combination ran once per grid. Throughput, full-checkpoint memory and storage consumption, trained-model quality, image inference and speculative MTP generation were unmeasured. MTP evidence covers teacher-forced routing, exported draft weights and independently reconstructed draft logits. These fixtures qualify the tested text path and profiles on small synthetic inputs.

## Regression checks

The full local Rust test runs passed with CPU `chat` (799 passed, 19 ignored) and the release converter feature set `mlx,direct-metal,chat` (949 passed, 564 ignored). The targeted Python suites passed 137 tests and skipped 77 Linux-specific Kani runner tests on macOS. Studio compiled against SDK 26.5 with one Swift build job, and its 65 Studio, 631 sandbox and 153 protocol checks passed. Optional live network checks were skipped.

Five focused Kani harnesses checked source projection ranges, capture offsets, MTP declaration consistency, next-token boundaries and supported bit widths. All 15 coverage targets were reached. The machine-readable report records the domains, unreachable internal obligations and an initial timeout. CrossHair returned four confirmations for the byte-count and extent contracts. Local checks also covered formatting, strict Clippy for three feature sets, Ruff and the MLX call-site inventory. The full Kani suite was not run locally. [Check details](validation.json)
