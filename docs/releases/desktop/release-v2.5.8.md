# MLXL3 Desktop 2.5.8

**Agent mode now runs [pi](https://github.com/earendil-works/pi), an open-source coding agent, on your local model. pi replaces MLXL3's own agent loop and sandbox for now.**

Desktop **2.5.8 / build 107** bundles MLXL3 engine **[2.0.52](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.52)** and pi **1.8.0**. The engine now reuses its prompt cache across the requests pi sends, so each agent step no longer re-reads the whole conversation (see the engine notes).

## New

### Agent mode uses pi

- **Your model, pi's agent loop.** In Agent mode, the app loads the selected model in the engine's local OpenAI-compatible server (`mlxl3 serve`, on 127.0.0.1 only, with a private random key) instead of the chat bridge. It then runs pi in RPC mode in the task's folder. pi provides the agent loop, its tools (`read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`), context compaction and sessions. Chat mode is unchanged and still uses the bridge.
- **One pi session per task.** It is saved with the task (`agent-workspaces/<task>/pi-sessions`), so a task continues where it stopped, even after the app restarts. pi's settings live in a private folder (`~/Library/Application Support/io.mlxl3.desktop/pi/agent`): your own `~/.pi` configuration is never read or changed.
- **Same timeline.** Thinking, answers, tool calls with their arguments and output, "Reading context", "Preparing tool call", context compaction and retries appear in the usual chat timeline. Turn statistics (time to first token, prompt and generated tokens, cached tokens, tool calls) come from pi's usage reports.
- **Your settings carry over:** the reasoning level, sampling (temperature, top-k, top-p, penalties), your system prompt, memories and project instructions (appended to pi's own system prompt), the context length, the Qwen runtime profile and **MTP** (when it is on for the model, the server starts with the chosen MTP head, or the head inside a Qwen4 checkpoint; if it cannot start with it, it starts without).
- **Stop** asks pi to abort the turn. If pi does not settle within 5 seconds, or on a second Stop, pi is ended and the turn is marked stopped. The model stays loaded.
- **Faster steps.** pi sends the whole conversation again after every tool call. Engine 2.0.52 resumes what it already read instead of reading it again. With Qwen4 35B (2.65 bpw, MTP on, M5 24 GB), two short tasks with tool calls took 11.4 s and 5.5 s, against 37.1 s and 24.4 s with engine 2.0.51 (one run each). Generation ran at 37–45 tok/s.
- **No idle GPU work.** pi's prompt-cache warming requests are turned off, and pi never times out a long prompt read.
- **pi is pinned.** The app ships the official pi 1.8.0 macOS build, verified against its published SHA-256. It is not updated automatically: the engine accepts only request fields it knows, and the app reads pi's event stream. A new pi version arrives with a new app release, after the same checks.

### Access

- pi runs its commands **with your user rights**, outside MLXL3's sandbox, with Internet access. It can read and change files outside the task's folder, and it does not ask before deleting. The Agent's "Sandbox" panel is replaced by an "Access" note that says so, and the Internet switch is removed: the Agent always has Internet access.
- The app still saves the task's files before and after each turn, so they can be restored from the task's history as before.

## Changes and limits

- MLXL3's own agent loop, its MCP tools (`preview`, `view_image`, web search, background jobs), the sandbox and its approval prompts are **not used** in Agent mode in this release. Their code is kept and still tested.
- Agent tasks started before 2.5.8 do not carry their earlier turns into pi: pi starts a new session for them. The earlier messages stay visible.
- Regenerating or editing an earlier message in Agent mode does not rewind pi's session.
- Switching between Agent and Chat reloads the model, as before.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security. The app is about 107 MB larger: it contains pi.

**Windows:** the Windows app has no change in this release.

## Verification and limits

- **pi integration** (`tests/pi-agent-check.swift`, part of `scripts/check-desktop.sh`; 73 checks without a model):
  - pi's configuration (private key from the environment, sampling, thinking levels mapped to the model's template levels, no cache warming, no idle timeout, compaction scaled to the context);
  - the translation of pi's events into the timeline, statistics included, every event decoded as the app decodes engine events;
  - the RPC client against a scripted fake pi: records split on line feeds only, partial and invalid lines dropped, a pi that ignores SIGTERM is killed;
  - **one real turn of the shipped pi 1.8.0** against a fake OpenAI-compatible server: the `bash` call runs in the task's folder, the timeline is complete, exactly two model requests (no warming or title request), the private key on every request, the app's sampling and reasoning level, and only request fields the engine accepts.
  - Two temporary changes (cache warming turned on, tool errors forced) made the check fail; they were removed.
- **GPU trial** (Qwen4-35B-A3B 2.65 bpw, MTP on, the engine's `serve` and pi, same code as the app; one run on engine 2.0.51, two on 2.0.52): pi created and ran `hello.py`, edited it and ran it again, a long answer was stopped (pi settled in 0.06 s), and the model answered normally right after. 86 checks passed in each run.
- **End-to-end GPU trial through the app's model** (same model, engine 2.0.52, one run, the app's default sampling): Agent mode loaded the model in the server with MTP, pi created `hello.py` in the task's folder with tool rows and statistics in the timeline, a second turn of the same task edited the file (the pi session continued), a long answer was stopped and the model stayed loaded, the next turn answered normally, a new task reused the loaded model, and eject stopped the server. A first run failed only because the test sent its second message while the app was still saving the task's files, when the composer is disabled; the test now waits like a user would.
- **`scripts/check-desktop.sh`** on this source: every unit passed, among them the pi check above, the old agent sandbox (722 checks), its protocol (161) and preview (12) checks, and Studio modes (2,631). One exception: the main response-UI fixture ran all its checks but then hung while quitting, inside AppKit's saved-window-state wait. The same test app built from the previous release's source hangs the same way on this Mac, so it comes from this machine's environment, not this release. Its two other fixtures (long replies and scroll following) passed, and this job passes in CI on the previous release's commit.
- **Not verified:**
  - The app's window itself (views) was not driven: the trial drives the app's model directly.
  - Images sent to pi, long tasks with context compaction, and pi's retries.
  - Steering a running turn: queued guidance is sent as the next message once the turn ends.

## Source and download

- Source: [`0f24a4b30`](https://github.com/0xZKnw/mlxl3/commit/0f24a4b30e453318e7d65dcfcef9f9c3caba1bf1) (tag `v2.5.8`).
- `MLXL3-Desktop-v2.5.8-b107-Apple-Silicon.dmg`: 146,644,066 bytes, SHA-256 `79cfa7355c505a72891e6f62044455eb7f94941ed98d45eeb4edf712c7cc2d59`.
- `MLXL3-Desktop-v2.5.8-b107-Apple-Silicon.dmg.sha256`: 110 bytes.
- Checks on the DMG and app:
  - `hdiutil verify` reports it valid, and `codesign --verify --deep --strict` passes on the app inside the DMG;
  - version 2.5.8, build 107;
  - `build-info.json` names commit `0f24a4b30`, with no tracked changes, engine 2.0.52 and the macOS 27.2 SDK;
  - `Contents/Resources/pi/pi --version` prints 1.8.0, and `LICENSES/pi-MIT.txt` is present.
- Bundled engine: `runtime-info` 2.0.52, commit `0f24a4b30e45`, SHA-256 `996aa9b88b614e04432c7cd9397cf572cbf29784f73b013a4dee189bb36f7099`. It is identical to the binary in the engine 2.0.52 archive.
- GPU smoke with the engine and pi taken from this DMG: the test program drove pi 1.8.0 against `mlxl3 serve` with Qwen4-35B-A3B 2.65 bpw (MTP on, default context, one model at a time, MacBook Pro M5 24 GB). pi created and ran `hello.py` (28.9 s, first turn on a cold cache), edited it and ran it again (5.4 s, 7,680 prompt tokens reused), a long answer was stopped (pi settled in 0.06 s) and the next turn answered normally. 67 checks passed (one run; the times are an order of magnitude, not a measurement).

## Acknowledgements

- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- The [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its MTP layer.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3, the EXL3 format and the Qwen4 2.65 bpw build.
- [Apple MLX](https://github.com/ml-explore/mlx), [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for the maintainer work on this release.
