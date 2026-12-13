# Trellis Desktop 3.0.0 Beta 14 · build 133

Trellis for Mac now remembers your window size and position, including when you fill the screen with the Dock visible. The Dock icon keeps its normal size after launch. To reopen your conversation, draft and generation panel, turn on **Settings → General → Reopen the last task**.

The bundled local server now accepts `min_p` and `frequency_penalty` on its OpenAI-compatible and Ollama routes.

**Known issue.** Kindling Qwen4 EXLR8 2.50 bpw timed out in the Mac app test on a 24 GB M5. It answered through the local server. The 2.25 bpw variant passed both paths.

## Window and session fixes

- Trellis saves the last usable windowed layout. Minimizing the window or entering a full-screen Space leaves that layout intact. On launch, wake, unlock or display changes, Trellis fits ordinary windows into the available work area.
- macOS now draws the bundled Dock icon throughout the session.
- Task restoration is off by default. When enabled, it restores the selected conversation and its draft. The generation panel reopens if it was visible. Starting a new task before quitting leaves you on the home screen. Interrupted replies take priority, and commands are never replayed automatically.

## Local server

- `min_p` accepts 0 to 1. It removes tokens whose probability falls below the requested fraction of the highest probability, before top-p selection.
- `frequency_penalty` accepts −2 to 2. It adjusts each token’s score for every previous occurrence in the generated text.
- Both controls default to zero. See the [request guide](https://github.com/0xZKnw/mlxl3/blob/d77cd948f5d5a3a06c8d94744d6c5c3d14344c77/docs/integrations.md).

## Installation and compatibility

- **Mac** requires Apple Silicon and macOS 26.2 or later. Back up your workspace. Select the beta update channel, or verify the DMG checksum, open the disk image and drag Trellis Desktop into Applications. The app is ad-hoc signed without Apple notarization.
- **Windows x64** uses the separate Tauri app and ExLlamaV3 backend. The Rune and MLX changes above apply to Mac. Verify the installer checksum before running it.
- The stable channel remains on MLXL3 Desktop 2.5.20. No separate engine update is published.

## Source and downloads

Built from [d77cd948f5d5a3a06c8d94744d6c5c3d14344c77](https://github.com/0xZKnw/mlxl3/commit/d77cd948f5d5a3a06c8d94744d6c5c3d14344c77). The Mac bundle includes a new build of engine 2.0.65 with MLX 0.32.2 and chat support.

- [MLXL3-Desktop-v3.0.0-beta.14-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.14/MLXL3-Desktop-v3.0.0-beta.14-Windows-x64-setup.exe) · 26,014,929 bytes · SHA-256 `33eee009da9210059bf3c452bf1624617367cfdf317eafcf6ca2d068dbd30111`.
- [MLXL3-Desktop-v3.0.0-beta.14-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.14/MLXL3-Desktop-v3.0.0-beta.14-Windows-x64-setup.exe.sha256) · 116 bytes · SHA-256 `d016a425c63ff4bc98c06cfd1e265a6a5d09519f49005c0e0e3fe9b95ad2beb7`.
- [MLXL3-Desktop-v3.0.0-beta.14-b133-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.14/MLXL3-Desktop-v3.0.0-beta.14-b133-Apple-Silicon.dmg) · 164,465,895 bytes · SHA-256 `ab5eb06aa0e9cca3eec0af81a93abf6331c8fd1540967a2da8f5443501ff21da`.
- [MLXL3-Desktop-v3.0.0-beta.14-b133-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.14/MLXL3-Desktop-v3.0.0-beta.14-b133-Apple-Silicon.dmg.sha256) · 118 bytes · SHA-256 `06e6fcfbf104e02387f45120b4b4cab59b3f2c96612729ba963769f2d3c70981`.

## Verification and limits

- Verified the mounted disk image, the app signature and the bundled executables. Local tests passed for Rune (370 passed, 32 ignored) and the engine (1,030 passed, 542 ignored). Targeted Kani checks covered window bounds and sampling decisions. They do not prove GPU execution or macOS behavior.
- Headless launches confirmed both settings for task restoration. Sleep and monitor changes were simulated. Physical display switching remains unverified.
- A short arithmetic prompt on an M5 with 24 GB returned the expected answer via Rune on Qwen4 EXL3 v2, Cyber-Frost EXL3 v2 and Kindling EXLR8 2.25 bpw. The 2.50 bpw Rune test exceeded 120 seconds, including a retry with the MLX allocator cache disabled. Memory pressure rose during the tests. The cause remains unconfirmed and cache defaults are unchanged.
- All four checkpoints answered the same prompt on the local server under two OpenAI configurations and one Ollama configuration. This checks basic generation only. No inference speedup or full-model numerical parity is claimed.
- The release updater selected build 133 on the beta channel and v2.5.20 on the stable channel using the public GitHub feed. All four public downloads matched the recorded file sizes and SHA-256 digests. Missing psm and blake3 debug objects may limit crash symbolication on Mac.
- The [Windows release workflow](https://github.com/0xZKnw/mlxl3/actions/runs/49178718330) passed 55 worker tests using a simulated backend, 96 UI tests, 136 Rust tests on Linux and 134 Rust tests on Windows. The installer was built and uploaded. Installation and GPU inference on a physical Windows PC remain unverified.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for Trellis Desktop and testing, [Lucas Bauduin](https://github.com/HENK0O) for the existing Qwen4 integration, [Kindling](https://huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4) and [Mia-AiLab](https://huggingface.co/Mia-AiLab) for the checkpoints, [Anomaly](https://github.com/anomalyco/rune) for Rune and the [MLX contributors](https://github.com/ml-explore/mlx) for Apple Silicon inference.
