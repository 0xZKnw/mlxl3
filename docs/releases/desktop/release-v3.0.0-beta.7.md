# Trellis Desktop 3.0.0 Beta 7 · build 126

Prerelease for Apple Silicon and Windows x64. The Mac app now recommends a model on first launch and lets you search across your workspace from any page. The stable channel remains on MLXL3 Desktop 2.5.20.

## First launch and search

- With no tasks or chat models, the welcome page shows the Mac's chip, memory and a suggested model. It favors the smallest option under memory pressure. The model page opens before any download. Your draft stays in the composer.
- Press **⌘K** on any page to search tasks, projects, imported document text, filenames, memories, installed models and commands. Search ignores accents and case. Use the arrow keys and Return, or Escape to go back without changing pages or showing a hidden sidebar. The search stays local.
- The [migration guide](https://github.com/0xZKnw/mlxl3/blob/9c2ff1348e19046bd15af90c21fba6dee0a9a69d/docs/desktop/trellis-v3.md) explains the hardware thresholds, private task branches and workspace limits.

## Engine changes and fixes

- Qwen4 now includes EXLR8 and FITQ decode and loading changes. The first MTP level can avoid allocating a 311 MiB embedding table, which is still needed for wider chains on compatible checkpoints. The opt-in EXL3 reader, HC packing and prefill paths remain off by default. Experimental MTP changes from [#298](https://github.com/0xZKnw/mlxl3/pull/298) are excluded.
- For LFM3 when reasoning is explicitly disabled, an extra closing control token after answer text can end the response. The fix acts at generation time, before the duplicate reaches display or history. It is limited to already closed generation prompts without tools or continuation. A model emitting an unexpected close could still end a response early.

## Installation and compatibility

- **Mac** · Use the Apple Silicon DMG on macOS 26.2 or later. Back up your work before updating. If an earlier updater reports code 23, quit Desktop and install the verified DMG manually. The app is ad-hoc signed without Apple notarization.
- **Windows x64** · Download the x64 setup executable and check its SHA-256 before running it. Windows uses the existing Tauri app and ExLlamaV3 backend. The Rune and MLX changes above apply to macOS.
- **Agent access on Mac** · The bundled pi Agent can run commands with your account’s permissions, including outside the selected folder, and delete files without asking. Use trusted projects and keep independent backups. Task history excludes some files and has size limits.

## Downloads

- [MLXL3-Desktop-v3.0.0-beta.7-b126-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.7/MLXL3-Desktop-v3.0.0-beta.7-b126-Apple-Silicon.dmg) · 164,325,298 bytes · SHA-256 `95e71f4d0831a4667fae3fc937ef971ff8398a56d6b534812977412d73f7633a`.
- [MLXL3-Desktop-v3.0.0-beta.7-b126-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.7/MLXL3-Desktop-v3.0.0-beta.7-b126-Apple-Silicon.dmg.sha256) · 117 bytes · SHA-256 `b5275e1668d37501667763121eceefa14e222b022121e3861d8a914b86274e64`.
- [MLXL3-Desktop-v3.0.0-beta.7-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.7/MLXL3-Desktop-v3.0.0-beta.7-Windows-x64-setup.exe) · 26,012,853 bytes · SHA-256 `e8791813673827b38514dbed60cd2cec59811bec93aea1ead70cb7f42519341c`.
- [MLXL3-Desktop-v3.0.0-beta.7-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.7/MLXL3-Desktop-v3.0.0-beta.7-Windows-x64-setup.exe.sha256) · 115 bytes · SHA-256 `5cb8ade372a807015de4da24934b6dc0b7618446da5c725830761e691fb472ac`.

## Build and verification

- The Apple Silicon image and its checksum file were downloaded again from GitHub and matched the original files byte for byte. The downloaded image passed `hdiutil verify`.
- The [Windows build](https://github.com/0xZKnw/mlxl3/actions/runs/49039694319) passed its release gate, checks, installer build and upload. The downloaded installer matched its checksum. Installation and inference on a physical Windows PC remain untested.
- [Desktop source](https://github.com/0xZKnw/mlxl3/commit/42f4b45deae0f5ac15863f864a3e5c91874ee40c) `42f4b45deae0f5ac15863f864a3e5c91874ee40c`. Engine 2.0.65 reports `03b3c6fb2aac-dirty`, MLX 0.32.2, pi 1.8.0. The converter was reused from the previous beta. No experimental flags were enabled.
- `MLXL3Studio` · SHA-256 `b88a40d841c9cdc1f4e2a8df0e9e38416f0dc557c2fde443cdd1793e407cc33d`. Bundled `mlxl3` · SHA-256 `ff1e8a73455151a073af1fc04f3c2934bd20ff175acf8c87f1e8954fb0ca8b9f`.
- The mounted DMG passed integrity, deep strict signature, architecture, build and four runtime manifest checks. A disposable Beta 6 copy upgraded to 7, and a separate simulated launch failure restored the exact prior executable. The test used the app's headless renderer instead of LaunchServices. macOS reported a sandbox-extension warning while rendering. Two missing psm and blake3 objects may limit crash symbolication. A normal in-place Mac upgrade with LaunchServices remains untested.
- The Rune suite passed 318 tests, with 31 ignored before the separate GPU tests. All nine workspace tests passed. First launch, model suggestions, search and the global dialog were rendered at 820 × 600 and 1180 × 780. The Python workflow and inventory suite passed 39 tests plus two subtests. Of the engine support checks, 18 passed with 97 subtests, and 94 were skipped on macOS because they require Linux prlimit. Three pure inventory checks were also invoked directly and passed.
- All four pull request heads passed 15 GitHub checks each. The combined engine landed on [main](https://github.com/0xZKnw/mlxl3/commit/fb6af8f6112e1ced64c2784fc7891d827036607f). All five push workflows passed on that commit, including the six [Kani jobs and their final check](https://github.com/0xZKnw/mlxl3/actions/runs/49036969744). The additional Beta 7 changes were tested locally.
- Rust engine tests with MLX and chat enabled passed 907 library tests and 116 tests per CLI target, with 515 and 21 per CLI ignored. The CLI targets share tests. Strict Clippy and formatting passed. The tagged workflow adds strict Clippy and rustfmt checks for Rune. The release event does not run that workflow.
- Kani 0.68.0 verified the CPU recommendation, cursor, progress and context contracts at unwind 4 with 111 checks and 7 coverage goals. The LFM3 decision at unwind 12 passed with 376 checks including 18 unreachable standard-library checks and 2 coverage goals reached. These are bounded checks. They do not prove the GPU paths, native calls or end-to-end inference.
- On Apple M5, 24 GiB, the Qwen4 MTP test matched host proposals and cache contents for widths 1 to 3. LFM3 1.7B FITQ produced Paris, Rome and 9 on three short greedy prompts without reasoning. With reasoning enabled, 16 tokens ran out before an answer. A separate 256-token limit allowed the same question to finish in 70 tokens with Paris as the answer. These examples do not establish numerical parity across models.
- See [the experiment log](https://github.com/0xZKnw/mlxl3/blob/9c2ff1348e19046bd15af90c21fba6dee0a9a69d/opti.md) for measurements and limitations. No general speedup is claimed.

## Agent checks on Apple Silicon

Both opt-in tests passed with the packaged engine and pi on an Apple M5 with 24 GiB of memory. Qwen4 35B A3B EXL3 Mia v2 12GB used a 262,144-token context, temperature 1, top-p 0.95 and top-k 20 for the conversation test.

| MTP | Initial time to first token | Follow-up time to first token | Follow-up tokens reused / total |
| --- | ---: | ---: | ---: |
| Off | 19.392 s | 1.794 s | 6,656 / 7,048 |
| Depth 1 | 20.103 s | 1.758 s | 6,656 / 7,044 |

Each mode ran one conversation with two different prompts. The follow-up reused the same task's context. The measurements do not establish a speed difference between releases or MTP settings. A separate test at temperature 0 with MTP off verified that the Agent could edit and restore a temporary Python file without changing a neighboring file. The test did not run generated code.

## Acknowledgements

Thanks to [Lucas Bauduin (HENK0O)](https://github.com/HENK0O) for the [EXLR8 and FITQ changes](https://github.com/0xZKnw/mlxl3/pull/294), [optional EXL3 kernels](https://github.com/0xZKnw/mlxl3/pull/295), [MTP memory improvements](https://github.com/0xZKnw/mlxl3/pull/296) and [prefill options](https://github.com/0xZKnw/mlxl3/pull/297). Thanks to [0xZKnw](https://github.com/0xZKnw) for maintaining Desktop, [Anomaly](https://github.com/anomalyco/rune) for Rune and [Mia-AiLab](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB) for the Qwen4 checkpoint.
