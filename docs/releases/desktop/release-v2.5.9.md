# MLXL3 Desktop 2.5.9

**Agent mode shows tool calls again while the model writes them ("Writing…", "Editing…"), long file writes no longer time out, the engine's memory is shown again in the menu bar, and streamed text is smooth again. Qwen4 runs faster with MTP and uses about 2 GB less memory.**

Desktop **2.5.9 / build 108** bundles MLXL3 engine **[2.0.53](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.53)** and pi **1.8.0** (unchanged).

## Fixed

### Tool calls in Agent mode

- **The call shows while it is written.** As soon as the model has written the tool's name, its row appears in the timeline in its running form ("Writing", "Editing", "Running", "Reading"…), as with the earlier agent. When pi runs the call, the same row gets its arguments (file name, command), then its result. Before, nothing appeared until the whole call was written, which can take minutes for a large file.
- **Long writes no longer time out.** The engine sent nothing while the model wrote a call. A large `write` could keep the connection silent for minutes, and pi cut the request after 10 minutes ("The operation timed out."), then started over: the timeline showed "Reading context" again and the file was never written. The engine now announces the call and sends signs of life while it is written and while the prompt is read.
- A call cut off while it is written (an error or Stop) ends as failed, with the reason, instead of staying "Writing".

### Menu bar and Lab

- **Engine memory is shown again in Agent mode.** Under pi the model runs in the engine's server process and its child; the menu bar and the Lab showed "Engine 0.00 GB". They now count the whole process tree. The suggested context length uses the same figure.
- The decode, prefill and first-token statistics of a conversation's first Agent turn still show "—" until the turn ends: pi reports usage at the end of each model request.

### Streamed text

- **Smooth text again in Agent mode.** pi's text arrived token by token and restarted the fade-in at each token, so the text flickered. It is now grouped every 50 ms before display, as in Chat mode.

## Performance

- **Qwen4-35B-A3B with MTP:** faster drafts and about 2 GB less memory (engine 2.0.53). turboderp's 2.65 bpw on a MacBook Pro M5 (24 GB), greedy: MTP depth 1 at 45.9 tok/s against 42.5 tok/s before (AR 34.8–35.0 tok/s), with identical output; memory 13–14 GB against 15 GB with the memory changes turned off (one series of four passes; details in the engine notes).

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows app has no change in this release.

## Verification and limits

- **pi integration** (`tests/pi-agent-check.swift`, 99 checks without a model), among them:
  - tool calls announced while written: one row by name, then the same row with its arguments when pi runs it; a call cut off by an error or Stop ends as failed; a call without a name yet keeps the "Preparing tool call" status;
  - **one real turn of the shipped pi 1.8.0** against a fake server that streams the call as the engine now does: the row appears before the model's reply ends, and a single row runs the command;
  - the text grouping (exact sequences and 300 random streams) and the memory of a process tree (a child process allocating 300 MiB is counted).
  - Temporary changes made the checks fail: no grouping (5 failures), no child processes in the memory (1), and a second row for a running announced call (2). They were removed.
- **Engine:** see the engine 2.0.53 notes.
- **Not verified for this release:**
  - an end-to-end GPU Agent turn with this build (Qwen4 writing a file through the app);
  - the full `scripts/check-desktop.sh` suite: not rerun for this release. The CI of this commit is the reference;
  - the app's window itself (views).

## Source and download

- Source: [`f03bca63a`](https://github.com/0xZKnw/mlxl3/commit/f03bca63ad66f9188a69f319a917f6d3352c285d) (tag `v2.5.9`).
- `MLXL3-Desktop-v2.5.9-b108-Apple-Silicon.dmg`: 147,108,673 bytes, SHA-256 `5898ff5b58ad785020234d93c2ad0e2f99dea7dbcd34f6fabe193166c86307d7`.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the app inside the DMG;
  - version 2.5.9, build 108; `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present;
  - `build-info.json` names commit `f03bca63a`, engine 2.0.53 and the macOS 27.2 SDK. It reports `tracked_changes: true`: these release notes and the optimization log were being written during the build; the code is that of `f03bca63a`.
- Bundled engine: `runtime-info` 2.0.53, commit `f03bca63ad66`, SHA-256 `5f6fd40d985c6475df59e12e1481baebc99ab90c453938aca5190e71d5dfb12a`, identical to the binary in the engine 2.0.53 archive.

## Acknowledgements

- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the Qwen4 2.65 bpw build.
- [Apple MLX](https://github.com/ml-explore/mlx), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release, and the Qwen4 MTP and memory changes ([#265](https://github.com/0xZKnw/mlxl3/pull/265)).
