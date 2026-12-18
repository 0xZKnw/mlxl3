# Faster NemoChonk prompt processing on Apple M5

This experiment compares the changes in this branch with the **already blocked**
prefill from [#321](https://github.com/0xZKnw/trellis/pull/321), commit
`091c9028c33b49e77fc460b992bd6053dcbf27e1`. Both engines used
`TRELLIS_NANO_BLOCK=128`. The unmodified default remains sequential.

## What changed

- Submit the pre-attention router and the 16-bit latent projection early.
  Start the shared branch before the native reader waits on expert I/O.
  If the validated trellises are adjacent, read them together. Apply the
  same rule to the four scale vectors. Reordered layouts retain separate reads.
- Assign an expert's activation rows in input order. The previous atomic
  scatter could send different tokens through a full 32-row tile and its
  shorter final tile on each run. Those kernels have different reductions.
  The final ten contributions still accumulate in the original slot order.
- Run all the GDP updates of a block in one kernel. The three ordered
  rank-one updates and the readout keep FP32 state. MLX 0.32.2 on this M5
  truncates the inputs of the rank-one product to ten mantissa bits.
  An initial version using the full mantissa differed in 196,560 of
  196,608 state entries after one position. The revised path reproduces
  the observed truncation and the matrix-vector reduction order. A small
  on-device comparison of both state and readout guards the fast path
  on first use. Other MLX versions use the previous recurrence.
- Run the final prompt positions one layer at a time in chronological order.
  Keep one-row projection shapes, defer evaluation of the histories and
  reuse selected expert projections within that layer only. At most 11
  positions and 110 pairs can be live in the lookup table.
- In the Desktop bridge, retain one in-memory checkpoint of the most recent
  complete 128-token blocks. Reuse it only for a matching token prefix
  on the same loaded model. Recompute the partial block, suffix and generated
  tokens. Successful decoding replaces the checkpoint. A cancelled decode
  never publishes partial state. There is no on-disk conversation cache.
  Standalone CLI requests do not create a checkpoint.

## Measurement protocol

Apple M5, 24 GiB, AC power, macOS 27.3, Rust 1.100, MLX 0.32.2. The checkpoint
is the [Henk0o 2.045 bpw EXL3 MCG export](https://huggingface.co/Henk0o/NemoChonk-Nano-95B-A7B-Preview-EXL3-2.045bpw)
from the [previous experiment](../nemochonk-prefill-m5-20261217/README.md).
The 73 local weight shards match revision
`9ae5d759dc913e1477eb2f6b006c8bad473cc962`.

Build both with the same toolchain and MLX installation. For each run,
send [the three requests and shutdown](requests.jsonl) to one new bridge
process. Use the same registered model name for both engines.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    cargo build --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
TRELLIS_NANO_BLOCK=128 target/release/mlxl3-rs bridge "$MODEL_NAME" \
    --context-length 2048 < docs/measurements/nemochonk-prefill-m5-20261218/requests.jsonl
```

The requests use temperature zero, seed 42, up to 12 generated tokens and
2,048 tokens of context. The first is independent of the second. The third
extends the second with the assistant's reply and a user follow-up.
The expected replies are `Paris`, `CEDAR-42` and `42`. Require a complete
event with the right token counts and answer for every request. Use the
engine's `stats.ttft_seconds` excluding model load. One warm-up session
per engine precedes three pairs in AB, BA, AB order. The file cache is
shared. A session always starts without a saved prompt.

SHA-256 of the measured reference and candidate binaries, in that order.

```text
015dc4746ac838a3d5fb9fb757ccd73c0560185498d4fc32ac1fdbe5fa98ad72
76d8e7ce1f6a43d426c6de8f080ee2c5ea3fc982c6d006b0e516c8c5b20dcfd8
```

## Numerical checks

The reference and the first candidate each produced three different logit
hashes in three runs of the 184- and 199-token cases. The answers matched
throughout. With stable route assignment as the **only** computational
change to the reference, the [first-logit hashes](parity.json) and answers
matched the optimized path at 13, 19, 31, 66, 184 and 199 input tokens.
The four short cases also match the unmodified reference. The diagnostic
builds hashed all 262,144 finite logits as little-endian FP32. Timing
binaries contain no such probes. Timing uses the original merged build.

```sh
cargo test --locked --lib --features mlx,chat nemochonk:: -- --test-threads=1
NEMO_TEST_SNAPSHOT="$SNAPSHOT" cargo test --locked --lib --features mlx,chat \
    nemochonk:: -- --ignored --nocapture --test-threads=1
cargo kani --lib --no-default-features --harness 'nemochonk::nano_'
```

The two Kani harnesses checked batch dimensions, suffix bounds and complete
block boundaries for prompt lengths up to 2,048 and block sizes up to 128
(88 checks and seven coverage goals). This does not verify the GPU, FFI
or arithmetic of inference. The 14 host tests and eight explicitly selected
GPU tests passed. The cache regression checks a 199-token continuation
with and without reuse, checking all first logits and output IDs, followed
by cancellation. The four short greedy comparisons with the original
sequential model remained within the earlier relative L2 limit of 0.02
(maximum 0.019420).

## Results

| Input tokens | Reference median, s | Candidate median, s | Ratio | Matched pairs faster |
| ---: | ---: | ---: | ---: | ---: |
| 66 | 4.032 | 2.884 | 1.40× | 3/3 |
| 184 | 5.650 | 3.616 | 1.56× | 3/3 |
| 199 | 6.395 | 2.271 | 2.82× | 3/3 |

See [all runs](runs.jsonl), including both warm-ups. The 199-token
continuation reuses the first 128 positions and processes 71 positions.
The ratio measures the user-visible wait. Dividing by the full context
length on this turn would count cached positions as new throughput.

The 66- and 184-token medians correspond to 16.37 → 22.89 and
32.57 → 50.88 input tokens/s respectively. Startup was variable. During
the excluded warm-up the candidate took 6.28 s and 6.31 s on the first
two requests, compared with 3.99 s and 5.76 s for the reference. Both
engines share the OS file cache. The machine reported AC power with a
discharging battery. Three pairs on one Mac do not establish cold-start,
sustained decode or general long-context performance. Peak memory and
the isolated contribution of each change were not measured.

## Known failures

- Replacing the final user message with `Repeat just that key, please.`
  gives a 198-token prompt. Both the original and the revised engine
  reject a non-finite router score at layer 12. The revised bridge then
  answered the next independent request correctly.
- Both engines still stop with `invalid NemoChonk logits` after the same
  111 output bytes on the [French rainbow case](../../performance/general/nemochonk-decode-20261217.md).
  The non-finite checks remain enabled.

Strict Clippy, Rust formatting, native and environment inventories,
Objective-C++ syntax and static analysis passed. CBMC 6.11.0 could not
parse the Objective-C++ translation unit. Kani covers the two Rust
harnesses described above.
