# MLXL3 Engine 2.0.43

Stable Rust/MLX engine for Apple Silicon, published independently from Desktop. **`mlxl3 svg` now stops when Unlimited-SVG gets stuck repeating itself, and keeps the drawing up to the loop.**

## New

- **Image → SVG stops on a repetition loop.** Unlimited-SVG can fall into a loop where it writes the same part of a path again and again until the token limit.
  - After each token, the engine checks whether the last 32 tokens already appeared earlier in the output. When at least **922 of the last 1,024 tokens** (90 %) repeat in this way, it stops.
  - It keeps a single copy of the repeated part and closes the SVG, as for a reply cut by the token limit.
  - The final `done` event now has a `stop_reason`: `eos`, `max_tokens` or `repetition`. `tokens` still counts every generated token.
  - `--no-repetition-stop` turns the check off.
  - Softer repetition (shapes that share edges, for example) stays well under the threshold and is not stopped, on purpose: it cannot be told apart from valid output.

## Installation and compatibility

Install the archive through the Desktop engine updater, or extract all its files into the same directory. It requires Apple Silicon and macOS 26.2 or later, and its manifest requires Desktop 1.4.0 or later. The archive is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The bridge protocol is unchanged (1). [Desktop 2.4.0](https://github.com/0xZKnw/mlxl3/releases/tag/v2.4.0) bundles this engine and shows when a drawing was stopped for repetition; older Desktop versions ignore the new field.

## Verification and limits

Details: `opti.md`, `FEAT-2026-12-02-USVG-REPEAT`.

- **Unit tests** of the stop rule (6 passed): an exact loop stops at a fixed token and keeps one copy (periods from 1 to 900 tokens); a near-loop under the threshold does not stop; 40,000 varied tokens do not stop. Three deliberate bugs (threshold, cut, non-sliding window) each made them fail; they were then reverted.
- **Replay of 184 reference outputs** (BF16 model, the 184 evaluation and calibration images) through the real stop function: **none of the 147 complete outputs was stopped**; of the 37 cut at the token limit, only the one real loop was stopped, with a single copy kept.
- **Real engine** on an Apple M5: the chart and an icon wrote the same SVG, byte for byte, as engine 2.0.42 (`stop_reason: eos`). The image whose reference output loops did **not** loop with the EXL3 model, so the stop path itself was not exercised on the real engine; it is covered by the unit tests and the replay.
- On the feature's sources: `cargo fmt --check`; Clippy `-D warnings` for `mlx,chat` and `chat` (all targets); `cargo test --lib unlimited_svg` (15 passed, 2 GPU tests ignored); the native MLX coverage inventory is updated.
- **Not run:** Kani, and no further tests for this release, at the maintainer's request.

## Artifacts

- Source: [`065263634`](https://github.com/0xZKnw/mlxl3/commit/065263634) (tag `engine-v2.0.43`).
- `MLXL3-Engine-v2.0.43-arm64.tar.gz`: 69,584,433 bytes, SHA-256 `0175c0acfbbfa0746ef9a7b5097f5b86595c19daf7a16caf129ad446d85d074e`.
- `MLXL3-Engine-v2.0.43-arm64.tar.gz.sha256`: 100 bytes.
- Extracted into a fresh folder: `mlxl3` passes `codesign --verify --strict`, 16,192,368 bytes, SHA-256 `c1e84ea68eb27aad963ef79fa6c25f12fca393a44b070e4ef626ad432e4f7aac`. `runtime-info`: 2.0.43, commit `0652636345b7`, bridge protocol 1, MLX and chat enabled; `mlxl3 svg --help` lists `--no-repetition-stop`. The five files are identical to the runtime bundled in Desktop 2.4.0.
- CI of `main` for this source had not finished when this release was published (published without waiting, at the maintainer's request).

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for reporting the loop.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [Apple MLX](https://github.com/ml-explore/mlx).
