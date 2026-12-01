# MLXL3 Desktop 2.2.0

**Edit images with Qwen Image Turbo, preview and save the files an Agent turn wrote, attach audio to Agent, faster Flash Next Agent turns, and a security pass across the Mac and Windows apps.**

Desktop **2.2.0 / build 91** bundles MLXL3 engine **2.0.40**, built from this source. The engine is also published on its own as [`engine-v2.0.40`](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.40).

## New

- **Image editing.** Drop a local image into the Image tab (or pick it), select Turbo, describe the change and click **Edit**. Edits run at 512 × 512 px in 8 steps and are marked as edits in the gallery. The first edit downloads a 520 MB vision component, checked by SHA-256.
- **2048 × 2048 images** with Qwen Image 2.1 Base and Turbo (sizes 512, 768, 1024 and 2048). **Reduce memory use** lowers peak memory at 1024 px and above; 768 px applies it automatically.
- **Files from Agent responses.** Each Agent response lists the files added or changed during that turn, with **Preview** (Quick Look) and **Save…**, reading the exact version of that turn even after a later turn edits or deletes the file.
- **Audio in Agent.** Attach M4A, WAV or MP3 files (up to 5 minutes and 64 MiB each); they are transcribed on device in your dictation language, previewed with timestamps and passed to the model.
- **Thinking target per Agent message:** Auto, 256, 1,024 or 4,096 tokens, separate from the model's reasoning effort.
- **Lab:** comparisons default to no output limit, show each model's total time, token count and stop reason, keep the conversation engine unloaded while results are shown, and **Compare sites** opens both generated pages side by side at desktop or mobile width.

## Performance

- **Flash Next Agent turns reuse their prompt state between tool calls**, with or without DFlash2, when the engine announces it. On one three-tool task (Apple M5 24 GB, Qwen 3.8 Flash Next EXL3 2.05 bpw), the task went from 385 s to 96 s and evaluated prompt tokens from 1,859 to 459 ([#215](https://github.com/0xZKnw/mlxl3/pull/215)). Measured in the pull request, not again on this build.
- **Memory saving mode releases Inkling's vision encoder** after each image (about 650 MiB less during a following text request, [#221](https://github.com/0xZKnw/mlxl3/pull/221)).
- **History saves no longer rewrite the whole workspace file twice.** Unchanged content is not written and the backup is a hard link: macOS had reported up to ~2 GB of disk writes in under two hours.
- **Old engines are cleaned up.** Only the current and previous installed engines are kept (one Mac had 19 engines, 3.9 GB).

## Fixed

- An MCP `callTimeoutSeconds` the engine cannot read (text, fraction, out of 1–120) is refused in the editor instead of disconnecting every MCP server.
- Inkling 2 tool-call blocks written on a round with no tools are shown as readable code instead of raw markup.

## Security

- Chat markers typed in a message, a file, a tool result or an MCP description can no longer open a turn of their own (Mac and Windows engines).
- **Mac Agent sandbox:** commands can no longer launch apps outside the sandbox (`open`, Apple events, launchd) or read SSH keys, keychains and credential stores. As a consequence, SSH clones with your key, Docker and `gh` no longer work from Agent commands; HTTPS clone, curl, pip and npm still do.
- Local servers without an API key only answer this machine (`Host`/`Origin` checked).
- Windows: reviewed Agent files can no longer be written through a link outside the project, and links opened in Explorer are encoded safely.

## Windows

**Update, 2026-12-01:** the Windows build of this tag failed in CI (a library test, then a corrupted download), so no Windows installer is attached here. It ships with [Desktop 2.2.1](https://github.com/0xZKnw/mlxl3/releases/tag/v2.2.1), which fixes the cause.

The Windows installer of 2.2 adds:

- a clear refusal of NVIDIA GPUs older than compute capability 7.5 (GTX 10 series and older) instead of a CUDA error at load;
- an error instead of an endless spinner when the engine speaks an incompatible bridge protocol;
- tool results budgeted with the context the engine really allocated, and requests over the engine's 16 MiB line limit refused at once;
- the Agent 4,096-token limit notice shown again; Hub downloads keep their names in the library;
- stability fixes: reinstall, corrupt `library.json`, double eject, sends before the engine is ready, child processes ended with the app, a responsive window while MCP, Agent or documents work.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, or check for updates in Settings.

The DMG is ad-hoc signed. First launch may require approval in System Settings → Privacy & Security.

## Verification and limits

**Most checks were skipped at the maintainer's request to publish quickly.** Each change was checked in its own pull request before merge.

- On this build: the release script built the app and engine; the DMG was checked as described below.
- **Not run on this source:** the Desktop suite (`check-desktop.sh`), `studio-modes-check`, Rust test suites, GPU tests. The app of this DMG was not launched. CI of `main` for this source had not finished when this release was published, and `Regression checks` already failed on the two previous `main` commits (one Lab assertion of `studio-modes-check`, "Reject two identical targets"): two identical thinking targets may not be refused in Lab.

## Source and download

- Source: [`3a8f8d7cc`](https://github.com/0xZKnw/mlxl3/commit/3a8f8d7cc) (tag `v2.2.0`).
- `MLXL3-Desktop-v2.2.0-b91-Apple-Silicon.dmg`: 244,406,691 bytes, SHA-256 `519a927feb0c88c1a4489187e87c7687e49f4f96d1f372288de2694e6fdb70b8`.
- `MLXL3-Desktop-v2.2.0-b91-Apple-Silicon.dmg.sha256`: 109 bytes.
- Bundled engine: MLXL3 engine 2.0.40 (`engine-v2.0.40`).
- This DMG: `hdiutil verify` valid, `codesign --deep --strict` passed on the app of the mounted DMG, version 2.2.0 / build 91, `build-info` has commit `3a8f8d7cc` with no tracked changes, MLX 0.32.2 and engine 2.0.40 (`engine-v2.0.40`); the five engine files are identical to those of the engine archive (`mlxl3` SHA-256 `c8f0dc8e0c155491d305acdc4a88333ae719a3cd439f731e2e80d8419fe25008`).

## Acknowledgements

- [HENK0O](https://github.com/HENK0O) for image editing, 2K images and image memory ([#209](https://github.com/0xZKnw/mlxl3/pull/209), [#211](https://github.com/0xZKnw/mlxl3/pull/211), [#213](https://github.com/0xZKnw/mlxl3/pull/213)), Agent file previews ([#212](https://github.com/0xZKnw/mlxl3/pull/212)), audio attachments ([#214](https://github.com/0xZKnw/mlxl3/pull/214)), Flash Next prompt reuse ([#215](https://github.com/0xZKnw/mlxl3/pull/215), [#216](https://github.com/0xZKnw/mlxl3/pull/216)), thinking targets ([#217](https://github.com/0xZKnw/mlxl3/pull/217)), cold prefill ([#218](https://github.com/0xZKnw/mlxl3/pull/218)), Lab ([#219](https://github.com/0xZKnw/mlxl3/pull/219), [#220](https://github.com/0xZKnw/mlxl3/pull/220)) and the vision release ([#221](https://github.com/0xZKnw/mlxl3/pull/221)).
- [EnriqueGalindo](https://github.com/EnriqueGalindo) for `preserve_thinking` and `reasoning_effort` on the OpenAI server ([#222](https://github.com/0xZKnw/mlxl3/pull/222), [#223](https://github.com/0xZKnw/mlxl3/pull/223)).
- [0xZKnw](https://github.com/0xZKnw) for the MCP, history, engine-cleanup, Windows, stray-call and security fixes ([#226](https://github.com/0xZKnw/mlxl3/pull/226)–[#238](https://github.com/0xZKnw/mlxl3/pull/238)) and the request to publish.
- professorpalmer and [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) for the stray-call reading rules.
- Runtime and app: [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [PonyExl3](https://github.com/beamivalice/PonyExl3), [Qwen Image](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), [minijinja](https://github.com/mitsuhiko/minijinja), [Tauri](https://tauri.app).
