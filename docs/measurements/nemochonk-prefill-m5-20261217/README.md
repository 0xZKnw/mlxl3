# NemoChonk Nano prefill on M5

This experiment targets the text-only [Henk0o EXL3 MCG export](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw) at 2.045 bits per weight. The 73 local weight shards match revision `9ae5d759dc913e1477eb2f6b006c8bad473cc962`. The current local config spells the summary field `avg_bits`. Route data, the Tekken vocabulary and the quantization sidecar are unchanged.

## Implementation and limits

The default path is sequential. To opt in on a supported Mac, set
`TRELLIS_NANO_BLOCK=128` on the process running `nemo` or `bridge`.
The engine checks its existing M5 cooperative tensor policy first. The
setting is local to NemoChonk. The input and generation budget stays at
2,048 tokens. Small prompts may see little benefit.

- Blocked projections share work across input rows. The three ordered GDP
  updates remain sequential for each position. The attention mask covers
  the previous KV cache and the causal part of the current block.
- The router consumes the pre-attention shortcut, selects ten experts
  from 512 and uses the original unbiased scores. Four readers fetch only
  the selected W1 and W2 spans using the file descriptor kept by the
  checkpoint reader. Reads complete before dispatch. The implementation
  synchronizes once per routed layer and exchanges latent vectors with MLX.
- Below 64 rows the GPU uses one route per product. Otherwise the GPU
  groups routes by expert and dispatches products with 1, 8, 16 or 32 rows.
  The two products share the routing plan. Reduction follows original slot order.
- The format guard requires one complete expert-only shard for each routed
  layer, with all 512 pairs, K2 W1 and K1 or K2 W2, aligned MCG tiles,
  and 768 / 4,096 dimensions. The staging buffer reserves the size of the
  largest shard encountered per calling thread, in addition to the MLX model
  and scratch memory. Other layouts should use the default path.
- The final four prompt positions for inputs under 32 tokens, or eight
  otherwise, use ordinary single-token steps. A partial block of one to three
  extra positions also runs sequentially. Generation uses the original loop.
  Different floating-point reductions can affect routing and generated text.

## Reproduction

Base `aaddc84608ef840d60942ec3ab9d9ee14ee7258e`. Apple M5, 24 GiB,
macOS 27.3, AC power, Rust 1.100, MLX 0.32.2. The system had a local
snapshot in the Trellis registry. Set `NEMO_TEST_SNAPSHOT` to its absolute
path and `MLXL3_MLX_ROOT` to the MLX installation. From the repository root
run the following commands.

```sh
cargo test --locked --lib --features mlx,chat nemochonk:: -- --test-threads=1
cargo test --locked --lib --features mlx,chat nemochonk:: -- --ignored --nocapture --test-threads=1
cargo kani --lib --no-default-features --harness 'nemochonk::nano_'
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    cargo build --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
TRELLIS_NANO_BLOCK=128 target/release/mlxl3-rs nemo "$NEMO_TEST_SNAPSHOT" \
    -p 'Quelle est la capitale de la France ?' -n 16
```

The ignored M5 regression test compares greedy token IDs and all 262,144
first-position logits against sequential execution. The predeclared gate is
a relative L2 distance of at most 0.02 and identical nonempty generated IDs.
Three prompts were used for selecting the suffix policy. The English
arithmetic prompt was a separate check. This small sample does not
establish general quality or context-length parity.

## Chat measurement

Compare the distributed 2.0.67 engine from Desktop 3.0.1 with the release
build of this change. For each run, start a fresh process with
`bridge "$MODEL_NAME" --context-length 2048` using the registered snapshot.
Pass the two lines from [request.jsonl](request.jsonl) to stdin. Leave the
block variable unset for the reference. Set it to 128 for the candidate.
Use the final `complete` event after `ready`, require the single-token
answer Paris, and record `stats.ttft_seconds` and `stats.prefill_tps`.
These exclude model loading and include the first logits projection. The
OS file cache was not flushed. The prompt has 66 tokens including controls.
Use one warm-up per engine, then three pairs in AB, BA, AB order.

The 66-token prompt leaves 58 rows for blocked projections and exercises
the short expert path. A separate 184-token recall test crosses a block
boundary and exercises adaptive grouping. This comparison measures the
whole change, including the reader and dense projections. It cannot
attribute the observed speedup to a specific kernel.

## Results

| Engine | Time to first token, seconds | Median, seconds | Median input tokens/s |
| --- | --- | ---: | ---: |
| 2.0.67 | 15.518, 14.236, 14.214 | 14.236 | 4.64 |
| Block size 128 | 5.702, 4.981, 4.940 | 4.981 | 13.25 |

The median ratio was **2.86×** on this prompt. All eight runs returned
`Paris`. Both engines improved after warm-up, especially on the first
pair. See the [per-run records](bridge.jsonl), including the warm-ups.
The experiment compares two different builds on one machine with a
shared OS file cache. The ratio is descriptive. Cold starts, peak memory,
generation throughput, other hardware and longer prompts need separate
measurements.

SHA-256 of the measured `mlxl3` reference and `mlxl3-rs` candidate,
respectively, from the distributed app and the modified base above.

```text
9de32bce6b14a1c554f394e57f72a26e33ce01c7ee33976407bc3aa55ae1946c
6de1757ffcfbf8616fe6d532adea11e1e9653d6afc933683aececa616eef0e21
```

### Numerical checks on the physical M5

| Input tokens | First logits, relative L2 | Matching greedy IDs |
| ---: | ---: | ---: |
| 13 | 0.003931 | 9 of 9 |
| 19 | 0.016257 | 1 of 1 |
| 31 | 0.019420 | 4 of 4 |
| 66 | 0.016402 | 1 of 1 |

A separate `nemo` run with `-n 12` and block size 128 returned `CEDAR-42`
in four tokens on the following 184-token input. This checks recall
across a block boundary. Logit parity on the grouped path remains untested.

```python
prompt = ("Remember the key CEDAR-42. Here is a list of colors. "
          + "Red green blue orange purple. " * 25
          + "What was the key at the beginning? Reply with only the key.")
```

### Earlier local experiments and decision

The following exploratory variants preceded this change. Local prefill prototypes 08a
through 08e missed the 0.02 threshold on the 66-token case.

| Prototype | Relative L2 |
| --- | ---: |
| 08a, batched projections | 0.02583 |
| 08b, closer FP16 rotation | 0.03031 |
| 08c, forcing QMV | 0.05127 |
| 08d, one sequential position and sparse reads | 0.03132 |
| 08e, blocks of 64, 32, 16, 48 respectively | 0.02945, 0.02058, 0.03395, 0.02040 |

In 08f, four sequential positions missed on 66 tokens (0.02032) and
eight missed on 31 tokens (0.02218). The length-dependent suffix from
08g passed the four checks above on the revised implementation. These
results support keeping the option experimental. Smaller block sizes
have no equivalent validation.

### Scope of local validation

The release CLI and bridge built with `mlx,chat`. Rust formatting, strict
Clippy, the native inventory and the Objective-C++ syntax check passed.
All 928 non-ignored library tests passed across two invocations. The
first invocation passed 912 and the 16 requiring unrestricted local
sockets, sysctl or Metal passed on a targeted host rerun. The CLI passed
119 tests with 21 ignored. Of the 527 ignored library tests, the six
NemoChonk tests were run separately and passed on device.

Kani 0.68.0 verified both CPU harnesses with 77 checks and five cover
properties. They check row and buffer bounds for accepted batches of
1–128 tokens and prefix arithmetic for inputs of 1–2,048 tokens, block
sizes of 0–128 and tails of 1–16. File I/O, FFI, GPU indexing and
numerical equivalence remain outside these proofs. The Linux-only Kani
CI suite was skipped on macOS. Its manifest and duration checks were
also exercised directly.

### Known generation failure

The [upstream decode investigation](../../performance/general/nemochonk-decode-20261217.md)
documents a failure on a French explanation of rainbows. After that report
landed, the same release binary measured here was checked with the prompt
below, first with the block setting unset and then with it set to 128.

```sh
target/release/mlxl3-rs nemo "$NEMO_TEST_SNAPSHOT" \
    -p 'Explique en français, en trois paragraphes détaillés, comment se forme un arc-en-ciel.' -n 64
```

Both runs emitted the same 111 bytes before exiting with status 2 and
`invalid NemoChonk logits`. This remains a known limitation. The prefill
change preserves the rejection of non-finite logits.
