# MLXL3 Engine 2.0.58

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **Qwen4-35B-A3B: prompt processing is about 16% faster from 2k to 16k tokens, and returning to a conversation (or restarting the engine) no longer reprocesses the whole prompt: the first token of a second turn arrives in about 1 s instead of about 5 s.**

## Faster

### Qwen4 prompt processing (prefill)

- The hyper-connection glue of each layer (stream norm, stream mix and write-back) now runs as one Metal kernel per operation instead of chains of MLX operations over 4 × 2,048-wide F32 rows. The gated-delta (GDN) layers do the same for their prompt-side preparation and gate on full 512-token chunks.
- The mixture-of-experts step of the prefill no longer copies its intermediate buffers three times: the expert kernels read gate and up directly, write their own padding rows, and the final reduction adds the shared expert itself.
- Outputs are **bit-identical** to the previous path: model states, prompt logits and the following decode steps, with and without the MTP head.
- Measured on the Mia-AiLab 2.0 bpw build, MacBook Pro M5 (24 GB), on AC power, through the real bridge, runs ordered old / new / new / old, for the two glue kernels together:

| Prompt | Before | After |
|---|---|---|
| 2,246 tokens | 524 tok/s | 606–621 tok/s |
| 8,300 tokens | 511 tok/s | 598–602 tok/s |
| 16,486 tokens | 479 tok/s | 555–562 tok/s |

- The copy-free MoE glue adds −1.7% on a 2,048-token group (8 of 8 alternated rounds faster, on battery); it was not measured separately through the bridge.
- Peak MLX memory: −0.24 GB at 16k tokens. Decoding and MTP speeds are unchanged.
- `MLXL3_QWEN4_HC_GLUE=0`, `MLXL3_QWEN4_GDN_GLUE=0` and `MLXL3_EXPERT_DIRECT_GLUE=0` restore the previous paths.

### Qwen4 prompt cache on disk

- Qwen4 now saves complete resume points (recurrent states, attention keys and values, block keys, the MTP head cache) to disk when a conversation is switched or the engine stops, and restores them when a prompt starts with a saved prefix. A shared prefix of at least 512 tokens (for example the same system prompt and tools in a new conversation) is saved too.
- **On by default.** Entries live in `~/Library/Caches/io.mlxl3.engine/qwen4-prefix` (`MLXL3_QWEN4_PREFIX_STORE_DIR` to move it), with a 4,096 MiB budget by default (`MLXL3_QWEN4_PREFIX_STORE_MIB`, 64 to 65,536) and least-recently-used eviction; one entry takes about 85 to 120 MiB. Each file carries a SHA-256 checksum and is tied to the engine binary, the checkpoint files and the `MLXL3_*` settings, so a rebuilt engine or another model never reuses it. `MLXL3_QWEN4_PREFIX_STORE=0` turns it off.
- Time to first token through the real bridge (greedy, 2,738-token conversation):

| Case | Before | After |
|---|---|---|
| Second turn after another conversation | 4.80 s | 0.98 s |
| New conversation sharing the system prompt | 4.82 s | 3.11 s |
| Same conversation after restarting the engine | 5.33 s | 1.08 s |

- Writing an entry costs about 0.25 s; a prompt with no matching entry is not faster.

## Verification and limits

Details: `opti.md`, entries `SPEED-2026-12-06-QWEN4-MIA-HC-GLUE`, `SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE`, `SPEED-2026-12-06-QWEN4-MOE-DIRECT-GLUE`, `SPEED-2026-12-06-QWEN4-PREFIX-STORE`, `DECISION-2026-12-06-QWEN4-PREFILL-BOOSTS` and `RELEASE-2026-12-06-ENGINE-2.0.58-DESKTOP-2.5.14`.

- **Packaged binary (on battery, nothing else on the GPU):** the `mlxl3` binary extracted from the 2.0.58 archive ran:
  - the prefix-store bridge check, plain and with MTP: the five requests return the same greedy text (SHA-256) as with the store off; time to first token 4.38 → 0.99 s on the second turn, 4.76 → 2.94 s for a new conversation sharing the system prompt, 5.21 → 1.05 s after restarting the engine (plain); the turn that writes two entries took 5.61 s instead of 4.40 s;
  - the MTP depth check with the prefix store off: depths 1 to 3 return the tokens of plain decoding, the prompt prefix cache and a cancellation behave as before, and the comparison completes (37.9 tok/s without MTP, 50.4 / 50.8 / 46.8 tok/s at depths 1 / 2 / 3, greedy). With the store on, the same check matched every output but stopped on its own assertion that a request from another conversation reuses nothing: the store restored 512 shared tokens, which is the intended behaviour; the check predates the store.
- **Fixed before release:** the first 2.0.58 build failed every Qwen4 request with "invalid fused SwiGLU dimensions": the copy-free MoE change required F16 input in a function that the decode and short-prompt paths call with F32. The check now only requires both inputs to share a type, as in 2.0.57; a GPU regression test compares F32 and F16 inputs bit for bit and fails on the faulty check.

- **Bit-identity:** physical GPU tests compare each new kernel with the MLX chains it replaces (80 hyper-connections at 1 to 512 rows; 30 GDN layers over two chunks; 80 MoE outputs of 2,048 and 700 rows) byte for byte, then the full prefill, the prompt logits and four decode steps. Deliberately wrong builds (fast instead of precise exponential; swapped gate and up; missing shared-expert term) were caught.
- **Prefix store:** a restored entry gives byte-identical states, logits and decode steps to a cold prefill (dense and sparse attention, with and without the MTP head); the bridge returns the same greedy text as without the store over five requests, with and without MTP. Truncated, corrupted or foreign entries are refused (CPU tests).
- **CPU suites:** `cargo test --locked --release --features mlx,chat`: 854 library tests, 112 binary tests, 17 contract tests and 75 transport tests pass, none fail; GPU tests are ignored there and were run one by one. `cargo fmt --check`, `clippy -D warnings` (`mlx,chat` and `chat`, all targets), the environment-variable inventory and `cargo check` of the Windows core pass.
- **Not verified:**
  - only the Mia-AiLab 2.0 bpw build was measured; the bit-identity of the fused kernels depends on MLX 0.32.2's floating-point order (the switches above are the fallback);
  - the prefix store writes nothing when the engine is killed (only on a conversation switch or a clean stop); image, warm-start and DFlash states are not stored; it was not tested beyond 2,800 tokens through the bridge or under memory pressure;
  - the copy-free MoE glue was measured on battery, in one series;
  - the GPU oracles were not rerun with all new defaults on together before release; the packaged-binary checks above cover the bridge path;
  - Kani was not attempted on these changes.

## Artifacts

- Source: [`70d31209a`](https://github.com/0xZKnw/mlxl3/commit/70d31209a4c1b01de2a4f40bc2046a23033e0b65) (tag `engine-v2.0.58`).
- `MLXL3-Engine-v2.0.58-arm64.tar.gz`: 69,917,273 bytes, SHA-256 `46a9887aa6b77d2486f76f4bfb2db1f7573702d5011f35d11c6836c995ac7a3b`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,806,768 bytes, SHA-256 `995a535665458307cbf2bace26fb91f3a0bed463ab50b0efbd134d6b75e1ed05`;
  - the binary is identical to the runtime bundled in Desktop 2.5.14; `runtime-info` reports 2.0.58, commit `70d31209a4c1`, bridge protocol 1, MLX and chat enabled.
- CI of the pull request ([#268](https://github.com/0xZKnw/mlxl3/pull/268)) at publication: not awaited. On the notes commit `a255c9836` (same code as `70d31209a`), `agent-trailers`, `inkling-fixtures`, `packing-proof` and `qwen-flash-fixtures` passed and the other jobs (native builds and tests, Kani contracts, Desktop and protocol checks, conversion contracts) were still running. On `486fd29a7`, `desktop-sdk27`, `python-tools` and the conversion contracts had passed before that run was superseded. The `desktop-and-protocol` job has been failing on `main` since before this release, on a Desktop UI precondition unrelated to the engine.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which this work was measured.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the direction of this work (prefill boosts, prefix cache on by default) and the maintainer work on this release.
