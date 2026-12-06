# MLXL3 Engine 2.0.56

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **No functional change from 2.0.55:** this version exists because the engine and Desktop are versioned and built together, and Desktop 2.5.12 fixes MTP in Agent mode on the app side.

## Changes

- None in the engine. No Rust, Metal or bridge source differs from [2.0.55](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.55); only the version number and the commit recorded in the binary change.

## Verification and limits

- The engine was not re-measured or re-tested for this version; the 2.0.55 notes describe its validation. The Agent-mode check of Desktop 2.5.12 ran against the 2.0.55 binary.
- The CI of this commit is the reference for the CPU suites.

## Artifacts

- Source: [`f8655226b`](https://github.com/0xZKnw/mlxl3/commit/f8655226bfaf3e5ca74b0926a8985818f6b46f66) (tag `engine-v2.0.56`).
- `MLXL3-Engine-v2.0.56-arm64.tar.gz`: 69,851,333 bytes, SHA-256 `cd2f44b5015f2f5f5a99932cf5833d20cbfaa0b133fc1c9bb922fe69b4aa6dbc`.
- Extracted into a fresh folder:
  - `mlxl3` passes `codesign --verify --strict`; 16,652,480 bytes, SHA-256 `8d273f5b1b08f46ede5af94462978c6b824cb9adb2eb82630ac2132ab45c98a2`;
  - the binary is identical to the runtime bundled in Desktop 2.5.12, whose `runtime-info` reports 2.0.56, commit `f8655226bfaf`, bridge protocol 1, MLX and chat enabled.

## Acknowledgements

- The [Qwen team](https://huggingface.co/Qwen), [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and [Apple MLX](https://github.com/ml-explore/mlx).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
