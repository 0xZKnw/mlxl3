# NemoChonk Nano on Apple M5, short expert groups and suffix GDP

The comparison starts at [Trellis #322](https://github.com/0xZKnw/trellis/pull/322),
commit `4b3d00f9a5d28e78ddede3f8473cd2f1dbcd30af`. The standard sequential
path remains the default. Both builds used `TRELLIS_NANO_BLOCK=128` on an
M5 with 24 GiB, macOS 27.3, Rust 1.100.0, MLX 0.32.2 and Henk0o EXL3 MCG
2.045 bpw revision `9ae5d759dc913e1477eb2f6b006c8bad473cc962`.

The direct path below 64 rows now shares each decoded weight fragment
among up to four rows of the same expert, retaining separate scalar
reductions. The suffix still uses single-row projections and convolutions.
Its GDP recurrence can use the existing on-device checked kernel once per
layer, keeping all three updates and the readout in order. The existing
sequential recurrence remains available when the check fails. The prefix
boundary, snapshot rules and decode path are unchanged.

## Measurements

Reproduce the [previous protocol](../nemochonk-expert-reads-m5-20261218/README.md)
with the [four requests](requests.jsonl). Each new bridge session gets
2,048 context positions and up to 12 generated tokens per request,
temperature zero, seed 42. A is the PR and B includes both changes.
One warmup AB, then AB BA AB. The [raw data](runs.jsonl) use the
historical labels `pipeline` for A and `shared` for B.

| Prompt tokens | A median TTFT, s | B median TTFT, s | Faster B pairs |
|---|---:|---:|---:|
| 66 | 3.227 | 2.837 | 2/3 |
| 184 | 3.745 | 3.316 | 3/3 |
| 199 with 128 reused | 2.778 | 1.966 | 3/3 |
| 424 | 5.330 | 5.124 | 1/3 |

The reference drifted from 2.592 to 3.626 s at 66 tokens and from
2.008 to 2.899 s on the continuation. There were two reversals on the
longest request. These are exploratory observations. A repeatable
end-to-end speedup has yet to be established. AC power, battery charging
76–78%, shared file cache, model loading excluded. Peak memory and
physical SSD traffic were not measured.

Measured SHA-256 values, A then B.

```text
8776c0c52b7aac0f6659507c397370a447961dbccc9e328968850b2921404ba8
9e913b0989d2aae7e547128ad0fb4b3f668cab1189f1214ea103e50cafb43312
```

## Validation

The [seven first-logit hashes and answers](gdp4.json) match the
[reference](../nemochonk-expert-reads-m5-20261218/parity.json).
Each diagnostic build hashed all 262,144 finite FP32 scores of the
first output in little-endian order. The timing builds omit the hash.
The four comparisons with sequential inference kept the same greedy IDs
and relative L2 distance at most 0.019420 within the existing 0.02 limit.
The 198-token router failure and French rainbow failure after 111 output
bytes remain reproducible. The bridge recovered on the next request.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --locked --release --no-default-features --features mlx,chat --bin mlxl3-rs
cargo test --locked --release --lib --bin mlxl3-rs --features mlx,chat -- --test-threads=1
cargo kani --lib --no-default-features --harness 'nemochonk::'
NEMO_TEST_SNAPSHOT="$SNAPSHOT" cargo test --locked --release --lib --features mlx,chat \
    nemochonk:: -- --ignored --nocapture --test-threads=1
```

Eight CPU Kani harnesses had 740 successful checks, one unreachable
standard-library formatting assertion and 26 reached coverage goals.
They cover shape and index bounds, including the 11-row suffix.
GPU arithmetic, I/O and FFI remain outside the proof.

The MLX/chat suite passed 934 library and 119 binary tests, with 530
and 21 ignored in that run. Nine ignored Nano GPU tests passed separately.
A tenth GPU test added afterwards checks both W2 rates at layer 5,
including the 63/64 boundary, against individual rows and repeated full
tiles. It passed separately, along with the 19 host tests for Nano.
The test-only addition leaves the timed production code unchanged.

## Layer 0 GDP timing

The [test-only harness](gdp-bench.rs.txt) uses a seeded state and eight
synthetic FP32 inputs on the same weights. Append it to
`native/src/nemochonk/prefill_gdp.rs` in a test copy and select
`measure_suffix_gdp` alone with the above GPU command. Compare eight
deferred single-row calls with one grouped call, including graph
construction and evaluation. All 271,872 values across outputs, state
and convolution histories matched bit for bit. [Raw times](gdp.csv)
are in nanoseconds. Exclude pairs 0 and 1 of each invocation, then use
12 alternating pairs. The first run after compilation drifted, with
medians 4.617 → 3.435 ms. A separate repeat excluded invocation 0 to
warm up the device. The following three invocations gave 3.912 → 2.875,
3.743 → 2.908 and 3.858 → 2.879 ms. The grouped call won 34 of 36 pairs.
These measurements only apply to this component.
