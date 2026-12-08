# MLXL3 Desktop 2.5.20

**Agent tasks that produce large folders no longer fail with "The item couldn't be opened because it is too large."**

Desktop **2.5.20 / build 119** bundles MLXL3 engine **[2.0.64](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.64)** (no functional change from 2.0.63) and pi **1.8.0** (unchanged).

## Fixed

- **"The item couldn't be opened because it is too large."** At the end of each Agent turn, Desktop saves a version of the task's files so that the turn can be compared, restored or applied. When a task working in its own copy left files too large for that history (a file over 2 MiB, or more than 64 MiB / 4,000 files in total, for example a 210 MB website mirror), saving the version failed with this raw macOS message. The next message in the same task could not even be sent.
  - Those files are now left out of the task history instead of failing the turn. They stay in the folder, untouched.
  - A clear alert says how many files are not versioned and why, once, when that number grows. Agent Studio shows the count in its footer, with the details on hover.
  - Tasks working directly in one of your folders already behaved this way; they now show the same count (without the alert).
- **Large files are protected when applying or restoring.** A file that was versioned and then grows past 2 MiB looks deleted in the history. **Apply** now refuses to delete such a file from your original folder, and **Restore** refuses to overwrite its current content. Both name the file so you can move or shrink it first.
- Unchanged: attaching a project larger than 64 MiB to a task is still refused.

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

**Windows:** the Windows installer is built and attached to this release by the CI after publication. It has no functional change: this fix is in the Mac app's Agent task history.

## Verification and limits

Details: `opti.md`, entry `RELEASE-2026-12-08-ENGINE-2.0.64-DESKTOP-2.5.20`; change in [PR #276](https://github.com/0xZKnw/mlxl3/pull/276).

- `scripts/check-studio-workspace.sh`: 128 checks, 14 of them new (the 2 MiB boundary, more than 64 MiB, more than 4,000 files, no repeated alert, count cleared, Apply and Restore refusals, large attach still refused, a user's folder).
- Mutation checks: with the old behaviour restored, the suite fails with the exact reported error (code 263); without the Apply guard or the Restore guard, it fails too.
- `scripts/check-desktop.sh` passed on the change (Desktop E2E in 788 s).
- **Not verified for this release:** a real Agent turn with a model in the packaged app; the 3 live-network checks; the GitHub CI `desktop-and-protocol` and `python-tools` jobs fail on `main` before and after this change (an unrelated pending review of the Windows port of `native/src/hub.rs`), so the Swift workspace checks did not run in CI.

## Source and download

- Source: [`803ce68d8`](https://github.com/0xZKnw/mlxl3/commit/803ce68d84831859066198c16150325e8b9fe88a) (tag `v2.5.20`).
- `MLXL3-Desktop-v2.5.20-b119-Apple-Silicon.dmg`: 148,417,162 bytes, SHA-256 `5f2697e1d669059640bd7df2be520d9a975fe5642caf01141b1467d0496a207b`.
- `hdiutil verify` reports it valid; `codesign --verify --deep --strict` passes; version 2.5.20, build 119; pi 1.8.0; `build-info.json` names commit `803ce68d8` and `tracked_changes: false`; the app binary holds the new alert text.
- Bundled engine: `runtime-info` 2.0.64, commit `803ce68d8483`, SHA-256 `5fbb1c48a1fd40990565cbc938de02e973ad8a47ef3a0ee93f24b65c82d98e44`, identical to the binary in the engine 2.0.64 archive.

## Acknowledgements

- [pi](https://github.com/earendil-works/pi) by [Earendil Inc.](https://github.com/earendil-works) and [Mario Zechner](https://github.com/badlogic): the coding agent behind Agent mode, MIT licensed.
- [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and the EXL3 format; [Apple MLX](https://github.com/ml-explore/mlx); [Homebrew](https://brew.sh).
- [0xZKnw](https://github.com/0xZKnw) for reporting the error (with a screenshot) and for the maintainer work on this release.
