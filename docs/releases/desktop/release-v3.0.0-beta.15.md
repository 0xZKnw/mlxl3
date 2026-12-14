# Trellis Desktop 3.0.0 Beta 15 · build 134

Trellis for Mac now loads global skill instructions on demand, reuses more of the Qwen4 prompt when you switch projects and shows how much context the engine actually reused across Agent calls.

## Agent changes

- With more than three standard global skills and the read tool available, pi starts with a sorted list of names. It can read instructions when needed. This can change automatic skill selection. Project skills, explicit `/skill:` commands and tool permissions are unchanged.
- With prompt caching enabled, Qwen4 can save an early shared prefix of up to 2,048 tokens within the existing disk budget. Longer matching entries still take priority. Reuse requires matching tokens.
- Agent statistics separate the first call from follow-ups. Lab counts cached and newly processed prompt tokens across calls, while context occupancy reflects the last call. Trellis labels client estimates when it cannot match the engine timing to the request.

## Performance and limits

On an Apple M5 with 24 GB, we tested [Qwen4 35B A3B EXL3 v2, 2 bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB/tree/9dbd905998147feb5f9ffb3bb1f794cbd6d842a1) with MTP on, temperature 1, top-k 20, top-p 0.95, seed 42 and a 256-token limit.

- In one controlled switch between two test folders, the early snapshot raised reuse from 0 to 2,048 of 2,990 tokens. Time to the first streamed event fell from 7.08 to 2.76 seconds. Both calls produced the same 44-token tool request. The snapshot occupied 107.6 MiB. An exact repeat reused 2,560 tokens in both configurations and took 1.25 vs 1.26 seconds. This single comparison cannot establish a typical speedup.
- In a separate pi test with 40 global skills, the system prompt shrank from 5,494 to 1,319 tokens with the same eight tools. This measures prompt size only.
- In two conversations with the packaged engine, follow-ups reused 2,560 of 2,889 tokens with MTP off and 2,560 of 2,910 with MTP on. New prompts and tool output affect the hit rate. There is no guaranteed percentage.

## Installation and compatibility

- **Mac** requires Apple Silicon and macOS 26.2 or later. Back up your workspace. Select the beta update channel, or verify the DMG checksum, open the disk image and drag Trellis Desktop into Applications. The app is ad-hoc signed without Apple notarization.
- **Windows x64** uses the separate Tauri app and ExLlamaV3 backend. The Rune and MLX changes above apply to Mac. The [Windows workflow](https://github.com/0xZKnw/mlxl3/actions/runs/49184038926) attaches the installer and its SHA-256 file to [this release](https://github.com/0xZKnw/mlxl3/releases/tag/v3.0.0-beta.15). Verify the installer against its checksum before running it.
- The stable channel remains on MLXL3 Desktop 2.5.20. No separate engine update is published.

## Source and downloads

[Source 54081c27d5083367d52752ec9277d07794dcd118](https://github.com/0xZKnw/mlxl3/tree/54081c27d5083367d52752ec9277d07794dcd118) · Mac build 134 · bundled engine 2.0.65 · MLX 0.32.2 · pi 1.8.0

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [MLXL3-Desktop-v3.0.0-beta.15-b134-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.15/MLXL3-Desktop-v3.0.0-beta.15-b134-Apple-Silicon.dmg) | 164830937 | `90be98e9c6b9d3ed9729ae3da421838611c4bfb1ea5129b7012dd9655bc15475` |
| [MLXL3-Desktop-v3.0.0-beta.15-b134-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.15/MLXL3-Desktop-v3.0.0-beta.15-b134-Apple-Silicon.dmg.sha256) | 118 | `8a3f6304bd1d267a279c95cfe5e25e54901453c8f9912803e1129165cac1da45` |

## Verification and known limits

- The public Mac downloads match the local files byte for byte. The updater selected build 134 on the beta channel and 2.5.20 on stable.
- Windows release checks passed 55 simulated worker tests, 96 UI tests and 136 Rust tests on Linux. Installation and GPU inference on a physical Windows PC remain unverified.

- The mounted DMG passed image verification, strict deep signature checks, runtime manifest checks and an Agent integration test with MTP off and on. Missing psm and blake3 debug objects may limit crash symbolication.
- Local suites passed 1,403 Rust tests and two Bun tests. Of 574 tests skipped by default, three were run separately on the M5. Two GPU checks matched cold prefill logits and greedy output on the tested prefixes. Targeted Kani checks covered prefix boundaries and two-call accounting. These checks do not prove general GPU correctness.
- The Beta 14 timeout on Kindling Qwen4 EXLR8 2.50 bpw in Rune remains unresolved. This release was tested on the Mia-AiLab 2 bpw checkpoint.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for Trellis development and testing, [Lucas Bauduin](https://github.com/HENK0O) for the existing Qwen4 integration, [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the checkpoint, [pi contributors](https://github.com/earendil-works/pi) for the Agent runtime, [Anomaly](https://github.com/anomalyco/rune) for Rune and the [MLX contributors](https://github.com/ml-explore/mlx) for Apple Silicon inference.
