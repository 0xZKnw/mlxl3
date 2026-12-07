# MLXL3 Desktop 2.5.18

**Scanned PDFs can now be attached: their text is recognized on your Mac, and vision models also see the pages.**

Desktop **2.5.18 / build 117** bundles MLXL3 engine **[2.0.62](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.62)** and pi **1.8.0** (unchanged).

## New

- **Scanned and photographed PDFs.** A PDF without a text layer used to be refused with "This file has no readable text. Scanned PDFs need text recognition first." Now each page goes through Apple's on-device text recognition (Vision; nothing leaves the Mac), and the recognized text is attached with a note that it may contain errors.
- **Pages as pictures for vision models.** When the loaded model reads images (for example Qwen4-35B-A3B with engine 2.0.61 or later), the pages are also attached as JPEG pictures, so the model can read diagrams, graphs and handwriting that text recognition misses. They use the remaining attachment slots (8 files, 8 MiB of images per message). A text-only model receives the text only.

## Limits

- Text recognition reads up to 40 pages per PDF; the attachment says which pages were left out.
- The first recognition after launching the app can take noticeably longer while macOS loads its recognition models; the following pages take a fraction of a second.
- A page that is really empty still gives an error, now worded "This file has no readable text, even after text recognition."
- The Windows app is unchanged.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change.

## Verification and limits

Details: `opti.md`, entries `APP-2026-12-07-SCANNED-PDF` and `RELEASE-2026-12-07-ENGINE-2.0.62-DESKTOP-2.5.18`.

- **File import check** (app module compiled with `-warnings-as-errors`, Swift 6): a two-page PDF whose pages are only a picture of text is read by recognition (text and page markers), gives one JPEG per page when images are allowed, stays text only for a text-only model; a blank page is still refused. The image input check passes (85 checks).
- **Real document:** a five-page photographed exam PDF: the text of questions 1 to 4 was recognized and the five pages were attached as pictures (1.7 MB in total).
- **Not verified for this release:** the full Desktop check suite was not run; the packaged app was not opened on this document; pages with a rotation were not tested; the CI was not awaited.

- **Bundled engine smoke:** the engine extracted from the 2.0.62 archive ran `mlxl3 serve --mtp-head` (as Agent mode starts it) on the Mia-AiLab Qwen4-35B-A3B 2.0 bpw build, MacBook Pro M5 24 GB, on battery: `api.images: true`; a sampled request with MTP carrying the exam page with a Git commit graph named all six branches and Git Flow, with the same 357 tokens as engine 2.0.61 at the same seed.

## Source and download

- Source: [`5c58fd217`](https://github.com/0xZKnw/mlxl3/commit/5c58fd21738024fafddb0b2781384b1a22f5b45d) (tag `v2.5.18`).
- `MLXL3-Desktop-v2.5.18-b117-Apple-Silicon.dmg`: 147,664,468 bytes, SHA-256 `b6b55bb36a07a391d8c3a632b93bb3f5a5e0da8548e03167df2c6f7c84ffbf04`.
- `hdiutil verify` reports it valid; `codesign --verify --deep --strict` passes; version 2.5.18, build 117; pi 1.8.0; `build-info.json` names commit `5c58fd217` and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.62, commit `5c58fd217380`, SHA-256 `1f9cb1f628f3338547350ba6072fa005c1b27da5767c5c26ce08e6b83630b572`, identical to the binary in the engine 2.0.62 archive.

## Acknowledgements

- Apple's [Vision](https://developer.apple.com/documentation/vision) framework for on-device text recognition.
- [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the Qwen4-35B-A3B EXL3 build and the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for reporting the refused scanned PDF (with a screenshot) and for the maintainer work on this release.
