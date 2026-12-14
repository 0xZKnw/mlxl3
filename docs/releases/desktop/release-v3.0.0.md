# Trellis Desktop 3.0.0 · build 136

Trellis 3 is here. Run AI locally on your Mac, review code changes and turn photos into editable SVGs. You can start with a folder, ask for a plan, review edits and resume a draft after closing the app. **If you use v2 or a preview through Beta 16, plan on a manual upgrade.**

[Install with Homebrew](https://github.com/0xZKnw/homebrew-mlxl3#install) · [Website](https://trellis.0xzknw.tech/) · [Workspace guide](https://github.com/0xZKnw/trellis/blob/main/docs/desktop/trellis-v3.md)

## Installation and compatibility

- **Mac** requires Apple Silicon and macOS 26.2 or later. [Homebrew](https://github.com/0xZKnw/homebrew-mlxl3#install) is the recommended way to install the stable app. The [cask](https://github.com/0xZKnw/homebrew-mlxl3/blob/921e93afdaeff2a8d88ae13ca1f9ae58b8496635/Casks/mlxl3-desktop.rb) now installs build 136.
- **Upgrading** from v2 or a preview through Beta 16 requires special care. Those updaters check the previous GitHub address and can reject downloads after the move to `0xZKnw/trellis`. [Back up your workspace](https://github.com/0xZKnw/trellis/blob/main/docs/desktop/trellis-v3.md#move-a-workspace), quit Desktop and run `brew update` followed by `brew upgrade --cask --greedy 0xzknw/mlxl3/mlxl3-desktop` for an existing Homebrew install. For a first install, use `brew install --cask 0xzknw/mlxl3/mlxl3-desktop`.
- **Manual Mac install** · Download the [Apple Silicon DMG](https://github.com/0xZKnw/trellis/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-b136-Apple-Silicon.dmg), verify the disk image against the checksum below and drag Trellis Desktop into Applications. The app uses an ad-hoc signature without Apple notarization. macOS may request approval at first launch. Open one version at a time. Your conversations, model registrations and preferences use the existing storage locations.
- **Windows x64** uses a separate Tauri app and ExLlamaV3 runtime. Download the [Windows installer](https://github.com/0xZKnw/trellis/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-Windows-x64-setup.exe) and verify its checksum below. NVIDIA uses CUDA. AMD through WSL2 remains experimental.

## What’s new on Mac since v2

- **Workspace** · The Rust app uses Rune. New installations open in Woodcut, with a compact sidebar and a landscape that changes with local time. Existing appearance choices carry over. Press **⌘K** to find a task, document, model or command.
- **Projects and Agent** · Save project notes, choose Plan for a turn without tools and review the files changed by Agent. Use **Settings → Conversations → Recover history** to inspect saved copies before restoring one. Home-screen drafts and supported attachments survive relaunch within the [storage limits](https://github.com/0xZKnw/trellis/blob/main/docs/desktop/trellis-v3.md#recover-history).
- **Models** · Review a suggested model against available space and resume interrupted downloads. A link such as `trellis://models/download?repo=turboderp/Qwen3.8-27B-exl3` opens the model page and waits for you to choose **Download**.

## Fixes since Beta 16

- Memory pressure no longer interrupts the conversation with a persistent banner. Open **Activity** with **⌘⇧J** to check memory or stop a task.
- Desktop now validates release links against the renamed repository. Both `trellis://` and existing `mlxl3://` model links work. The website, Terminal installer and Homebrew tap follow the new repository address.

## Source and verification

[Desktop source](https://github.com/0xZKnw/trellis/tree/d0915a81ea157cdd8dfddb0158e630b8d47677d7) `d0915a81ea157cdd8dfddb0158e630b8d47677d7` · [bundled engine](https://github.com/0xZKnw/trellis/tree/54081c27d5083367d52752ec9277d07794dcd118) 2.0.65 from `54081c27d5083367d52752ec9277d07794dcd118` · [converter](https://github.com/0xZKnw/trellis/tree/15c3646a624bebe3d9d6739131b97c3aebc776a7) from `15c3646a624bebe3d9d6739131b97c3aebc776a7` · MLX 0.32.2 · pi 1.8.0. No separate engine release.

| Download | Bytes | SHA-256 |
| --- | ---: | --- |
| [MLXL3-Desktop-v3.0.0-b136-Apple-Silicon.dmg](https://github.com/0xZKnw/trellis/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-b136-Apple-Silicon.dmg) | 164956712 | `941ce6f737c86b13bbf7922a7dfebc60d0b4ec772b36999bb7aa597893d36565` |
| [MLXL3-Desktop-v3.0.0-b136-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/trellis/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-b136-Apple-Silicon.dmg.sha256) | 110 | `648faa4d8e0a1f80fdbe4b801fe3441613013e5c12c70052a963c23404ae6079` |
| [MLXL3-Desktop-v3.0.0-Windows-x64-setup.exe](https://github.com/0xZKnw/trellis/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-Windows-x64-setup.exe) | 26015729 | `6ff834ab9dd83d808227726d2c6d1c3f906bf630173508f47ff15ea60def7dbe` |
| [MLXL3-Desktop-v3.0.0-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/trellis/releases/download/v3.0.0/MLXL3-Desktop-v3.0.0-Windows-x64-setup.exe.sha256) | 108 | `684bf2a877601f7dc2098268e4ff33cde2a8300053e3b194998a1237ba7a89d2` |

- All four files downloaded from the public release match the sizes and SHA-256 values above.
- The disk image passed verification. The mounted app passed strict deep signature verification, all four engine file checks, both URL registrations and a headless home-screen render. The bundled engine, converter and pi reported their expected versions. Missing psm and blake3 debug objects may limit crash symbolication.
- Local tests passed 373 Rune cases with 32 opt-in cases skipped, 136 Windows core cases on Mac, 96 Windows UI cases, 41 Python cases with 74 subtests and 84 website and installer cases. The Windows [PR build](https://github.com/0xZKnw/trellis/actions/runs/49376209856) passed. The [Windows release workflow](https://github.com/0xZKnw/trellis/actions/runs/49383621880) passed its checks and attached the installer and checksum. Installation and GPU inference on a physical Windows PC remain unverified.

## Performance and limits

The Mac engine is unchanged from Beta 16. No new speed or model quality measurements were made for this build. The [Beta 16 results](https://github.com/0xZKnw/trellis/blob/main/docs/releases/desktop/release-v3.0.0-beta.16.md#verification-and-limits) document variable response times and earlier timeouts with Kindling Qwen4 EXLR8 at 2.50 bpw on a 24 GB M5. This build has no confirmed fix for those timeouts.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for Desktop development and Mac testing, [Lucas Bauduin](https://github.com/HENK0O) for Qwen4 inference and memory work, [Rune](https://github.com/anomalyco/rune) for the Mac interface toolkit, [MLX](https://github.com/ml-explore/mlx) for Apple Silicon inference, [Homebrew](https://github.com/Homebrew/brew) for distribution and the [Tauri](https://github.com/tauri-apps/tauri) and [ExLlamaV3](https://github.com/turboderp-org/exllamav3) teams for the Windows stack.
