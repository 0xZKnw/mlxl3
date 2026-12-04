# MLXL3 Desktop 2.5.6

**Qwen4 answers the next turn of a conversation in about a second instead of re-reading the whole conversation, and decodes 2 to 5 % faster. turboderp's Qwen4 2.65 bpw build now leads the Qwen family.**

Desktop **2.5.6 / build 105** bundles MLXL3 engine **[2.0.50](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.50)**. See the engine notes for the details and the checks.

## New

- **Qwen4 2.65 bpw by turboderp first in the Qwen family.** The catalog lists **Qwen4 · 35B · A3B · 2.65 bpw · Engram SSD** first.
  - It points to [turboderp/Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3), branch `2.65bpw_h4_ng8`, pinned at revision `195bf3c9`.
  - **Size.** About 34.4 GB to download:
    - 13.5 GB of weights (2.65 bits per weight on average, head in 4 bits, token embeddings in 6 bits);
    - a 20.8 GB Engram n-gram table, stored in 8 bits. It stays on the SSD and is read on every token.
  - **Memory.** 13.5 GB in use after load (the engine decodes the token embeddings to 16 bits once, at load), and a peak process footprint of 15.3 GB in our benchmark, against 12.95 GB and 14.3 GB for 0xzknw's 2.46 bpw build. It runs on a 24 GB Mac, with some swap on long prompts. turboderp's 3.17 bpw branch, with about 15.5 GB of weights in memory, was left out for that reason.
  - **Quality.** Measured with the same protocol as the 2.46 bpw build (ExLlamaV3 `model_diff.py`, 100 rows of 2,048 tokens of wikitext-2, against the original BF16 model on an H100):

    | | 2.46 bpw | 2.65 bpw |
    | --- | --- | --- |
    | KL divergence from the original | 0.175 | **0.153** (−13 %) |
    | Top-1 agreement with the original | 84.19 % | **84.49 %** |
    | Perplexity (original: 7.48) | **7.59** | 7.66 |

    The 2.65 bpw build follows the original model more closely; the 2.46 bpw build has the lower perplexity on this text. One measurement each, on one kind of text.
  - **Speed.** About 4 to 9 % slower to decode than the 2.46 bpw build (33.3 against 34.8 tok/s on a short prompt, 27.8 against 30.7 tok/s at 16k tokens, MacBook Pro M5 24 GB, greedy, one run each).
  - Its experts use 2.5 bits per weight, a format the engine did not support before 2.0.50 (see the engine notes).
  - 0xzknw's 2.46 bpw build (30 GB) stays in the catalog, right after it, and SourceHat's 2.0 bpw build further down.
  - It uses the Qwen4 sampling presets and reasoning levels.

## Performance

In the engine, for Qwen4:

- **Prompt cache.** From the second turn of a conversation, Qwen4 resumes where the previous turn's prompt ended instead of reading the whole conversation again. On 0xzknw's 2.46 bpw build, the wait before the first token of the next turn went from 8.8 s to 0.7 s at 2.2k tokens of conversation, from 20 s to 0.8 s at 8.4k, and from 66 s to 1.6 s at 16k. It works in Chat and Agent mode, and not with Memory saver.
- **Decoding** is 2 to 5 % faster, with the same output.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the installer is built by CI from this tag and attached to this release. The Windows app has no change in this release.

## Verification and limits

- **Engine:** see the engine 2.0.50 notes.
- **App changes:** one catalog entry, its sampling preset and the test fixtures that list the recommended models.
- **`scripts/check-desktop.sh`** (macOS 27.2 SDK):
  - the first full run stopped on the sampling-preset check. The turboderp repository name is the start of the two other Qwen4 repository names, so a foreign name that extends one of them falls back on turboderp's presets. Download names can contain dashes, so the matching was kept, and the check was made precise: a foreign name must never resolve to the repository under test, and each of the three Qwen4 download folders must resolve to its own repository. The check then passed (10,091 assertions);
  - `--skip-preferences`: passed ("Desktop E2E checks passed in 614 s");
  - `--preferences-only` (preferences, notifications, logo and response UI): it hung twice at the same point of the response UI check, after the inline-preview check. Then it passed on the release commit (236 s), and it passes on the 2.5.5 source. This release does not touch that view, so the hang looks intermittent; it is not explained;
  - after the catalog switched to the 2.65 bpw build, the full suite passed in one run ("Desktop E2E checks passed in 778 s", response UI included);
  - live network checks and the SVG vectorizer end-to-end check were not run (they need `MLXL3_NETWORK_TESTS=1` or a model).

## Source and download

- Source: [`d2dbfc996`](https://github.com/0xZKnw/mlxl3/commit/d2dbfc996f07fe778e4976d5f056961f25463fae) (tag `v2.5.6`).
- `MLXL3-Desktop-v2.5.6-b105-Apple-Silicon.dmg`: 99,120,053 bytes, SHA-256 `f72f75e81b4056599d0db0d72150a32c26a75f397823ff14181a9327df1d5a92`.
- `MLXL3-Desktop-v2.5.6-b105-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes;
  - version 2.5.6, build 105;
  - `build-info.json` names commit `d2dbfc996`, with no tracked changes, engine 2.0.50 and the macOS 27.2 SDK.
- Bundled engine: `runtime-info` 2.0.50, commit `d2dbfc996f07`, SHA-256 `5d2926e3dbb0fb80cd66247afc893e88b6a831b543d2d2724b521e43af965ad8`. It is identical to the binary in the engine 2.0.50 archive.

## Acknowledgements

- [turboderp](https://github.com/turboderp-org/exllamav3) for the Qwen4 2.65 bpw EXL3 build and its quality measurements, ExLlamaV3, the EXL3 format and the trellis embedding codec.
- [0xZKnw](https://github.com/0xZKnw) for the Qwen4 2.46 bpw conversion and the maintainer work on this release.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [SourceHat-Labs](https://huggingface.co/SourceHat-Labs) for their Qwen4 EXL3 build and its chat template.
- [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
