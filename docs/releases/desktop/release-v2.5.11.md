# MLXL3 Desktop 2.5.11

**Qwen4-35B-A3B is now one card with six builds by Mia-AiLab, from 11 GB to 20 GB in memory, chosen in the quantization picker. Qwen4 MTP at depth 2 is about 8% faster.**

Desktop **2.5.11 / build 110** bundles MLXL3 engine **[2.0.55](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.55)** and pi **1.8.0** (unchanged).

## New

### One Qwen4 card, six builds

- The catalog shows a single **Qwen4 · 35B · A3B** card. Its quantization picker lists [Mia-AiLab's](https://huggingface.co/Mia-AiLab) six EXL3 builds: **2.0 bpw, 2.5 bpw, 16 GB, 3.0 bpw, 3.5 bpw and 24 GB**. The card opens on 2.0 bpw.
- Weights in memory, as published by their author: 11.2 GB (2.0 bpw), 13.3 GB (2.5 bpw), 14.0 GB (16 GB), 15.8 GB (3.0 bpw), 17.9 GB (3.5 bpw) and 19.9 GB (24 GB). On a 24 GB Mac, 2.0 bpw, 2.5 bpw and 16 GB leave room for the context.
- Each download is 53 to 62 GB: 41 GB of it is the n-gram table, which stays on the SSD and is not loaded in memory.
- The three earlier Qwen4 cards (turboderp 2.65 bpw, 0xzknw 2.46 bpw, SourceHat 2.0 bpw) are no longer listed. Installed copies keep working, with their recommended sampling presets.

## Faster

- **Qwen4 with MTP depth 2:** about +8% (37.0–37.5 → 40.2–40.3 tok/s on the 2.65 bpw build, greedy, MacBook Pro M5); depth 3 gains 2–3%. Depth 1, the fastest setting, and decoding without MTP are unchanged. Outputs are bit-identical (engine 2.0.55).

## Fixed

- **Storage and deletion of models without `quantization_config.json`.** The storage view and "delete from disk" recognised an installed model by that file. Mia-AiLab's builds do not ship it, so a folder with `config.json` and the shard index is now recognised as well.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change: the Qwen4 card and these builds are Mac only.

## Verification and limits

- **Mia-AiLab 2.0 bpw:** loaded and run by engine 2.0.55 on a MacBook Pro M5 (24 GB): five physical GPU tests and a real prompt through the engine's command line (see the engine 2.0.55 notes). Greedy speed measured on it: 37.0 tok/s without MTP, 48.8 tok/s with MTP depth 1.
- **App checks:** `scripts/check-desktop.sh --skip-preferences` passed on the catalog and storage changes before the version was set (667 s), including the sampling presets (10,142 assertions) and the catalog journeys (317 checks).
- **Not verified for this release:**
  - the five other builds (not downloaded; same file layout as 2.0 bpw);
  - image input with these builds, and a whole conversation through the app's bridge;
  - sampling speed: every figure above is greedy, and the app samples by default;
  - `scripts/check-desktop.sh --preferences-only` and a GPU smoke test of the packaged app: not run. The CI of this commit is the reference.

## Source and download

- Source: [`6977ae242`](https://github.com/0xZKnw/mlxl3/commit/6977ae2429b268779be79951c08d9898662c19c9) (tag `v2.5.11`).
- `MLXL3-Desktop-v2.5.11-b110-Apple-Silicon.dmg`: 147,470,948 bytes, SHA-256 `92aae67e0b09eafdbf324eb07bb800075da317dd7fcddcb1e18f4cf0adf625a4`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the app inside the DMG;
  - version 2.5.11, build 110; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `6977ae242`, engine 2.0.55, the macOS 27.2 SDK and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.55, commit `6977ae2429b2`, SHA-256 `22ea581aebc5fa0acf267295c9df9191fa19d80f3a2883fccffe0569f77afc41`, identical to the binary in the engine 2.0.55 archive.

## Acknowledgements

- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the six Qwen4-35B-A3B EXL3 builds now offered in the catalog.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format, and with [0xzknw](https://huggingface.co/0xzknw) and [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for the earlier Qwen4 builds.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [Apple MLX](https://github.com/ml-explore/mlx), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
