# MLXL3 Desktop 2.5.13

**Qwen4-35B-A3B: "Compare speeds" now works with its built-in MTP and picks the fastest depth from 1 to 3; prompts are processed about 15% faster between 2k and 8k tokens.**

Desktop **2.5.13 / build 112** bundles MLXL3 engine **[2.0.57](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.57)** and pi **1.8.0** (unchanged).

## New

### Compare speeds for Qwen4 MTP

- In the MTP panel, **Compare speeds** is now available for Qwen4-35B-A3B in Chat mode. It measures decoding without MTP and MTP depths 1, 2 and 3 on two local prompts, then saves the fastest setting for that model. The automatic comparison that runs for other MTP models applies to Qwen4 as well.
- The depth picker (1 to 3) was already shown for Qwen4; the comparison button was disabled because the engine refused the request for this model.
- On the Mia-AiLab 2.0 bpw build (MacBook Pro M5, 24 GB, AC power), with sampling (temperature 0.7, top-p 0.8, top-k 20): 39.0 tok/s without MTP, 51.2 at depth 1, 52.5 at depth 2, 49.5 at depth 3. Depths 1 and 2 are within noise of each other, so the saved depth can differ from one comparison to the next.
- In Agent mode MTP still runs at depth 1 and the comparison is not offered there.

## Faster

- **Qwen4 prompt processing:** about +15% between 2k and 8k tokens (2,246 tokens: 461–469 → 534–539 tok/s; 8,283 tokens: at least +15%), +4 to +8% at 16k. Outputs are bit-identical. Peak memory rises by 0.05 to 0.16 GB.
- **Qwen4 MTP depths 2 and 3:** the draft is cut short when its confidence is low. Greedy, depth 2 goes from 43.6 to 49.1 tok/s and depth 3 from 39.0 to 46.6 tok/s; depth 1 and decoding without MTP are unchanged.
- Figures and method: [engine 2.0.57 notes](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.57).

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change: Qwen4 is Mac only.

## Verification and limits

Details: `opti.md`, entries `PRODUCT-2026-12-06-QWEN4-MTP-TUNE` and `RELEASE-2026-12-06-ENGINE-2.0.57-DESKTOP-2.5.13`.

- **Engine side of the comparison:** run through the real bridge on the Mia-AiLab 2.0 bpw build, greedy and sampled, including a cancellation in the middle of a comparison.
- **App checks:** in `scripts/check-desktop.sh`, the MTP automatic comparison (35 checks), the MTP panel layout (78), speculative sampling presets (10,142 assertions) and the app journeys (3,212 checks) pass.
- **Not verified for this release:**
  - the Compare speeds button was not clicked in the packaged app on a real model: the app code path is the one already used for Qwen 3.5/3.6, and only a help text changed in the app;
  - `scripts/check-desktop.sh` ended on a timeout of its inline-preview fixture (90-second limit), after the checks above; whether this predates this release was not checked;
  - `scripts/check-desktop.sh --preferences-only` was not run;
  - only the Mia-AiLab 2.0 bpw build was measured.

## Source and download

- Source: [`9fd233690`](https://github.com/0xZKnw/mlxl3/commit/9fd23369049308bc341d121128a6a5590c469165) (tag `v2.5.13`).
- `MLXL3-Desktop-v2.5.13-b112-Apple-Silicon.dmg`: 147,558,013 bytes, SHA-256 `c203ea3efc3d2de6360be4522508675a5aa9c8a2e735c4ade38874d3b6644ccd`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the built app;
  - version 2.5.13, build 112; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `9fd233690`, engine 2.0.57, the macOS 27.2 SDK and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.57, commit `9fd233690493`, SHA-256 `ee25194a3419272f55cce48ece64a4694994e94438224cbd01f69bcdc862d986`, identical to the binary in the engine 2.0.57 archive. That binary passed the MTP depth check and the speed comparison on the Mia-AiLab 2.0 bpw build (see the engine notes).

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 builds on which this work was measured.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for asking for EVICT by default and MTP depths 2 and 3 in the app, and for the maintainer work on this release.
