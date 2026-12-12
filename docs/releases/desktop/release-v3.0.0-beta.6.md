# Trellis Desktop 3.0.0 Beta 6 · build 125

Prerelease for Apple Silicon and Windows x64. The stable channel remains on MLXL3 Desktop 2.5.20. The new Rune features apply to macOS. Windows continues to use the Tauri app.

## Changes

- The empty model library suggests three pinned variants based on installed RAM. Choosing one opens its details before any download.
- Press ⌘K to find tasks, projects, imported filenames, memories, models and commands. Return opens the first result.
- Agent Studio captures files before and after a turn. Compare revisions, restore one file or branch a private task at a saved revision. Tasks linked to the same external folder still edit that folder. Older messages may lack snapshots. See [limits and migration steps](https://github.com/0xZKnw/mlxl3/blob/v3.0.0-beta.6/docs/desktop/trellis-v3.md).
- An interrupted task keeps its partial answer. Review a proposed continuation before sending it. Prior tool calls are never automatically replayed on startup.
- Battery, Balanced and Performance profiles set context and built-in MTP per model. Selecting a profile samples memory pressure and changes app-wide idle unloading and memory saver preferences. The app does not continuously switch profiles.
- The private Agent server reports prompt counts. Time remaining appears only after two advancing samples.

## Updates and installation

The Rune installer starts in a separate session, closes inherited descriptors and checks the replacement before relaunching.

Use macOS 26.2 or newer on Apple Silicon. Back up your work before testing the DMG. The app is ad-hoc signed without Apple notarization. An older updater affected by code 23 may still require manual installation. The installation on the development Mac was left untouched.

## Source and downloads

- [Desktop source](https://github.com/0xZKnw/mlxl3/commit/195e732fd3d517f8545a177ca3d61a68ab5cf589) `195e732fd3d517f8545a177ca3d61a68ab5cf589`. The Mac binary was built from the working tree at `839a523805b84d194331d0d4a7f5d4e8c824717b` before the source commit. An additional opt-in coding test was added after packaging.
- [MLXL3-Desktop-v3.0.0-beta.6-b125-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.6/MLXL3-Desktop-v3.0.0-beta.6-b125-Apple-Silicon.dmg) · 164,752,830 bytes · SHA-256 `38cb736439993b400444c5d86896e529d3658fe81e6b709ea00bfdbcaac9dca6`.
- `Trellis Desktop.app/Contents/MacOS/MLXL3Studio` · SHA-256 `b7487389ce1042809f1da1d46334cef9a024428a981c66fd6c97baa1ac8ad9a5`.
- Bundled MLXL3 engine 2.0.65, `839a523805b8-dirty`, MLX 0.32.2, chat enabled · SHA-256 `129f6ff2ce8ac96ab3cb24ce4bcb11ff928dc82a2bc850736e66092478800ce8`. Reused pi 1.8.0 and converter from the prior beta runtime.
- [MLXL3-Desktop-v3.0.0-beta.6-b125-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.6/MLXL3-Desktop-v3.0.0-beta.6-b125-Apple-Silicon.dmg.sha256) · 117 bytes · SHA-256 `f60afb532b7840c37c11b5ad15e2c31e5fb1f366b7cbc0eba1e4b6f0a2890141`.
- [MLXL3-Desktop-v3.0.0-beta.6-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.6/MLXL3-Desktop-v3.0.0-beta.6-Windows-x64-setup.exe) · 26,014,914 bytes · SHA-256 `0810e7080a621d62a365a7756351d82a11bcbbce355ad1e8c9c7949cc248b25d`.
- [MLXL3-Desktop-v3.0.0-beta.6-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.6/MLXL3-Desktop-v3.0.0-beta.6-Windows-x64-setup.exe.sha256) · 115 bytes · SHA-256 `67207c530ea63b046565214517402159d286866d949b94f6b56a8288a120ba0b`.

## Physical checks

Apple M5, 24 GiB on battery. Qwen4 35B A3B EXL3 v2, context 262,144, one cold response per mode, temperature 1, top-p 0.95 and top-k 20. Both tests used the bundled engine and pi through the Rune test harness. They checked generation, prefill status, the requested MTP state and unloading.

| Mode | Prompt / generated tokens | First text | Prefill | Decode | Agent elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP off | 6,907 / 78 | 16.65 s | 421.21 tok/s | 25.19 tok/s | 19.70 s |
| MTP depth 1 | 6,905 / 86 | 16.83 s | 415.28 tok/s | 25.84 tok/s | 20.13 s |

The lengths differ and neither turn reused a prefix. These checks do not establish a speedup or a change in memory use.

A separate cold coding task allowed only read and edit, with MTP off and temperature zero. In two tool rounds Qwen4 corrected the subtraction in an addition function. The test verified the exact original and corrected files, the single-file diff and restoration while preserving a later edit to another file. No generated code was executed. This single task does not measure coding accuracy across projects.

On a one-question greedy bridge check with context 512 and a 16-token limit, Qwen3.8 27B EXLR8 returned `Paris`. LFM3 1.7B FITQ returned `Paris</think>Paris` with reasoning set to none. The FITQ output remains unresolved. Neither check establishes numerical parity.

## Verification and limits

- DMG integrity, deep strict signature, four runtime manifest entries, engine metadata and pi startup passed. Two missing debug objects for psm and blake3 may limit symbolication.
- Rune serial suite passed 316 tests with 30 ignored before the extra opt-in coding test. The final focused pi suite passed 16 with 3 ignored. The two physical tests above ran separately. Disposable data covered V2 history, rolling backup recovery and detached updater launch. No installed app was replaced.
- Engine library and both CLI targets passed 890 + 116 + 116 tests with 501 + 21 + 21 ignored, including duplicate CLI coverage. Engine formatting and strict binary Clippy passed. Rune still fails repository-wide formatting and strict Clippy (92 diagnostics on the test target). The four new modules pass rustfmt.
- Kani 0.68.0 verified the CPU context limits, MTP eligibility and prefill counter bounds with symbolic integers and unwind 4. All 91 checks passed and all four coverage goals were reached. This excludes the OS, Metal, concurrent execution and model output.
- The [Windows packaging workflow](https://github.com/0xZKnw/mlxl3/actions/runs/49036508631) passed and the downloaded installer matches its checksum. The Windows UI suite passed 96 tests on macOS. Windows installation and GPU inference remain unverified. Supporting Python checks passed 92 tests plus 6 inventory tests with 2 subtests.
- The [experiment log](https://github.com/0xZKnw/mlxl3/blob/v3.0.0-beta.6/opti.md) records the protocols and limitations under TRELLIS-V3.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for maintaining Desktop and the engine, [HENK0O](https://github.com/HENK0O) for the [Qwen4 quantization](https://github.com/0xZKnw/mlxl3/pull/292) and [prefill](https://github.com/0xZKnw/mlxl3/pull/293) work included in the engine, [Anomaly](https://github.com/anomalyco/rune) for Rune and its headless renderer, the pi contributors for the Agent runtime, and [Mia-AiLab](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB) for the Qwen4 checkpoint.
