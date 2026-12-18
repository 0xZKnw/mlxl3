# Sharing NemoChonk expert reads across prompt blocks

The reference is the [first M5 pipeline](../nemochonk-prefill-m5-20261218/README.md)
at `025bb0ef099afdb7555bd0782af3d2c0069aaf82`, including its 128-token
prefix cache and stable routing. Both engines use `TRELLIS_NANO_BLOCK=128`.
The original sequential default, EXL3 MCG checkpoint and generation loop
remain unchanged.

## Implementation

- Visit a layer across all new prompt blocks, in order. The router sees
  the pre-attention shortcut of each block. Prepare the union of selected
  experts for the file reader. Each expert is read at most once per layer
  in this part of the prompt. Individual GPU dispatches keep their own
  128-row limit, original tail width and ordered reduction. Smaller block
  settings continue to run one block at a time.
- Save each mixer after the last complete block and before processing any
  partial block. A cache hit for all complete blocks keeps the incoming
  state intact. The scalar suffix and generated tokens are always replayed.
- Build expert offsets lazily from the existing checkpoint index. Verify
  the pinned file, header size, type, shape, alignment, gap-free partition,
  MCG markers and mixed W2 sizes. Keep one 16 KiB offset table per routed
  layer, 448 KiB for 28 layers, with no second JSON parse. Recheck the file
  length and modification time and bound the read spans again at the ABI.
- For the final prompt positions, batch the reads of unique experts using
  the existing parallel reader. Share each FP16 input cast across ten slots
  and keep the original QMV shape and output order. Skip the final stateless
  feed-forward layer for positions whose readout is discarded.

The largest host batch is 2,048 rows. The activated 128-row path can keep
16 blocks of residuals at a time. This trades more simultaneous activations
for fewer reads. An FP32 copy of 2,048 × 3 × 3,072 elements is 72 MiB.
This is a size calculation. Peak unified memory has not been measured.
The native code keeps the same one-shard staging buffer and GPU scratch.

## Byte counts and numerical checks

Separate diagnostic builds counted the selected weight bytes passed to
the reader before the suffix. This counts requested bytes even when macOS
can satisfy them from cache. It excludes suffix reads and header validation.
An invocation covers one routed layer for one or more blocks.

| Prompt | Reference calls | Shared calls | Reference GB | Shared GB |
| ---: | ---: | ---: | ---: | ---: |
| 66 | 28 | 28 | 5.366 | 5.366 |
| 184 | 56 | 28 | 10.268 | 6.988 |
| 199, follow-up | 28 | 28 | 5.339 | 5.339 |
| 424 | 112 | 28 | 18.458 | 8.096 |

[First-logit checks](parity.json) compare all 262,144 finite FP32 scores
as little-endian bytes using SHA-256. The two diagnostic builds agree on
all seven hashes, response texts and token counts. The six shorter prompts
also match the previous experiment. The 424-token recall input uses three
full blocks, a 32-token partial block and eight scalar positions.
The bridge test covers both cold inference and reuse from position 384.
Measurements use separate binaries with the probes removed.

## Protocol

Apple M5, 24 GiB, macOS 27.3, Rust 1.100, MLX 0.32.2. The system reported AC
power with a discharging battery. The same [EXL3 2.045 bpw export](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw)
is registered with Trellis. Its weight shards match revision
`9ae5d759dc913e1477eb2f6b006c8bad473cc962`.

Build both with the same MLX installation under `MLXL3_MLX_ROOT` and
the flags below. Set `MODEL_NAME` to the registered snapshot name.
Use the same [request file](requests.jsonl) for both builds.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    cargo build --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
TRELLIS_NANO_BLOCK=128 target/release/mlxl3-rs bridge "$MODEL_NAME" \
    --context-length 2048 < docs/measurements/nemochonk-expert-reads-m5-20261218/requests.jsonl
```

One fresh bridge per run, four prompts in a fixed order, seed 42,
temperature zero, 12-token output limit. The third prompt extends the
second. The fourth changes the prefix and cannot use its saved blocks.
Require one complete reply per request with the expected text and count.
Compare the reported time to first token, excluding model load. One
warm-up per engine, then three pairs in AB, BA, AB order. The OS file
cache was shared. The sessions never ran simultaneously.

SHA-256 of the reference and candidate binaries, respectively.

```text
76d8e7ce1f6a43d426c6de8f080ee2c5ea3fc982c6d006b0e516c8c5b20dcfd8
8776c0c52b7aac0f6659507c397370a447961dbccc9e328968850b2921404ba8
```

## Time to first token

| Input tokens | Pipeline median, s | Shared median, s | Ratio | Matched pairs faster |
| ---: | ---: | ---: | ---: | ---: |
| 66 | 3.130 | 2.574 | 1.22× | 3/3 |
| 184 | 3.659 | 2.705 | 1.35× | 3/3 |
| 199 | 2.399 | 1.823 | 1.32× | 3/3 |
| 424 | 4.949 | 3.857 | 1.28× | 3/3 |

See [all sessions](runs.jsonl) including both warm-ups. The 199-token
continuation reuses the first 128 positions. Its time includes the
71 new input positions and first logits. Full-context throughput would
count the saved prefix as new work. The other three inputs have no
reusable prefix. The independent 424-token prompt reached 109.9 input
tokens/s compared with 85.7 on the reference.

The warm-up sessions varied considerably. On 424 tokens the reference
took 7.83 seconds and the candidate took 5.91 seconds on those first runs.
The medians describe three paired sessions on this Mac with the same
synthetic prompts. They cannot establish cold-start performance,
throughput on unseen workloads, peak memory or general quality. A
shorter request may benefit even when requested weight bytes do not
change. The timings cover the entire combination of changes.

## Reproduction and limits

```sh
cargo test --locked --lib --features mlx,chat nemochonk:: -- --test-threads=1
NEMO_TEST_SNAPSHOT="$SNAPSHOT" cargo test --locked --lib --features mlx,chat \
    nemochonk:: -- --ignored --nocapture --test-threads=1
cargo kani --lib --no-default-features --harness 'nemochonk::nano_'
cbmc --cpp11 -I native/ffi/nano docs/measurements/nemochonk-expert-reads-m5-20261218/bounds.cpp \
    --bounds-check --pointer-check --unsigned-overflow-check --sat-solver cadical --slice-formula
```

All 19 host and eight explicitly selected GPU tests for NemoChonk
passed. The four short greedy comparisons with the original sequential
path stayed within the previous 0.02 relative L2 limit (maximum 0.019420).
Kani 0.68.0 verified both CPU harnesses with 107 checks and nine coverage
goals. These include the bounds on the grouped host buffers and per-block
slices. CBMC 6.11.0 verified the [span guard](bounds.cpp) against the six
individual reads and their contiguous combinations. The default solver
was interrupted after a minute. CaDiCaL completed all 81 checks. These
checks do not prove the FFI, I/O, synchronization or GPU computations.

The [previously reported failures](../nemochonk-prefill-m5-20261218/README.md#known-failures)
remain relevant. The non-finite score and logit checks are still enabled.

A separate three-request bridge run extended the cached prefix from
128 to 384 positions and reused it again. Both 424-token requests
matched the independent run in full first-logit hash and reply.
The installed local binary also returned CEDAR-42 in a clean environment.
The regression suites passed 934 library and 119 CLI tests, with 529
and 21 ignored, respectively. We reproduced both known failures.
The alternative 198-token follow-up failed at the layer 12 router.
The next independent request succeeded. The French rainbow generation
failed after the same 111 output bytes as in #321.
