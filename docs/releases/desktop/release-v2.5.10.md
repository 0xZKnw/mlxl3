# MLXL3 Desktop 2.5.10

**Models that see images get a `screenshot` tool in Agent mode: they open the page or game they wrote, play keys and clicks, and look at the result. Qwen4-35B-A3B now reads images, long Agent replies are no longer cut at 32k tokens, and a failed update reopens the previous app and says why.**

Desktop **2.5.10 / build 109** bundles MLXL3 engine **[2.0.54](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.54)** and pi **1.8.0** (unchanged).

## New

### `screenshot` in Agent mode

- A model that reads images gets a `screenshot` tool. It opens an HTML file of the project in a 960 × 640 window of the app, optionally plays steps (waits, key presses, keys held for a time, clicks on a point or a CSS selector, typing), and receives each snapshot as an image (at most 4), with the page's JavaScript and console errors, the resources that failed to load and whether animation frames ran.
- The model is told to check a page or game this way before saying it is done. In a session where Qwen4 built a WebGL game, it spent about 35 minutes on an all-blue screen it could not see; it can now look.
- A model without vision does not get the tool: a picture described as text served it poorly.
- The tool is a pi extension written by the app; the page loads in the app's own web view, with network access, as the earlier preview.

### Images with Qwen4

- Qwen4-35B-A3B checkpoints with a vision tower (turboderp's EXL3 builds) accept pasted and attached images. The engine confirms it per checkpoint; a Qwen4 build without the tower stays text only.

## Fixed

- **Long Agent replies.** A reply that reasoned and then wrote a whole file in one `write` call could hit the 32,768-token output cap, and pi refused the cut call. A reply may now use half the context window (131,072 tokens at the default 262,144).
- **Tool calls with a slipped key.** Qwen4 sometimes wrote `"newText "` instead of `"newText":` inside an `edit` call, and pi refused it. The engine repairs that slip (engine 2.0.54).
- **Long contexts with Qwen4.** Its sparse-attention indexer now uses the reference rotary embedding past 2,048 tokens (engine 2.0.54); shorter prompts are unchanged.
- **Failed updates.** When the installer failed after the app quit, it restored the previous app but did not reopen it, and the app offered the same update again. It now reopens the previous app, and at the next launch Settings > Updates shows the reason, with the installer log and the release page one click away.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. Its only change is the repair of slipped keys in XML tool calls, ported from the engine; the `screenshot` tool and Qwen4 images are Mac only.

## Verification and limits

- **`screenshot`:**
  - the app's helper alone: a test page gave two 960 × 640 PNGs, the square moved after `ArrowRight`, and an uncaught JavaScript error was reported; a real WebGL game page rendered its title screen;
  - **the shipped pi 1.8.0** with the extension against a fake server: the tool is listed and in the system prompt, and the next request carries the PNG as an image.
- **Qwen4 images and long contexts:** see the engine 2.0.54 notes (12 of 12 correct answers on synthetic pictures; text-only output unchanged).
- **Not verified for this release:**
  - a whole Agent turn through the app with a vision model using `screenshot`, and the absence of the tool for a text-only model (the condition was read, not run);
  - clicking into a game that asks for pointer lock: the off-screen window does not grant it;
  - the full `scripts/check-desktop.sh` suite: not rerun for this release. The CI of this commit is the reference.

## Source and download

- Source: [`109eb99c2`](https://github.com/0xZKnw/mlxl3/commit/109eb99c251cf2d00c698f6554a610c345df1556) (tag `v2.5.10`).
- `MLXL3-Desktop-v2.5.10-b109-Apple-Silicon.dmg`: 147,555,984 bytes, SHA-256 `391a1e7050e8a9d2b74d623deed848fee45e01d801b529a30212e7dd40856e04`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the app inside the DMG;
  - version 2.5.10, build 109; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `109eb99c2`, engine 2.0.54, the macOS 27.2 SDK and `tracked_changes: false`.
- Bundled engine: `runtime-info` 2.0.54, commit `109eb99c251c`, SHA-256 `9c5b703f647619828765ff42f3c433a4a703bd2909a62f72d5327ebf6b4ec5d4`, identical to the binary in the engine 2.0.54 archive.

## Acknowledgements

- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode and its extension API, MIT licensed.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its vision tower.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the Qwen4 2.65 bpw build.
- [Apple MLX](https://github.com/ml-explore/mlx), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
