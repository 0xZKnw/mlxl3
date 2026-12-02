# MLXL3 Desktop 2.4.0

**A new typeface for the whole app, OpenMono, with language and file icons. Image to SVG now stops when the model loops.**

Desktop **2.4.0 / build 97** bundles MLXL3 engine **[2.0.43](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.43)**.

## New

- **OpenMono everywhere.** The Mac app now uses [OpenMono](https://github.com/anomalyco/openmono), the open-source monospace family built on Iosevka. It is used for:
  - the interface, the titles and the numbers;
  - code blocks, inline code and the code editor;
  - the ASCII aurora.
  - Text reads **one weight heavier** than before (Medium for body text). The normal width at a Medium base was picked over the Regular base and the SemiCondensed and Condensed widths in a side-by-side comparison.
- **Model library:** the storage row now reads **Storage** next to its size (the longer "Manage storage" no longer fit in the sidebar with the wider font).
- **Messages use it too.** In Settings → Appearance, the conversation font **Standard** is now OpenMono. **Rounded** and **Serif** are unchanged. **Monospaced** now uses SF Mono, so it stays a different choice.
- **Icons from OpenMono Nerd.**
  - **Code blocks** show the language's icon in its colour (Rust, Python, Swift, TypeScript, shell and about 60 more, with the usual short names such as `rs`, `py`, `zsh` or `tsx`).
  - **Attachments** show the icon of their file type (code, PDF, image, audio, archive and more).
  - **Agent tool calls** show the file's own icon when the agent reads or writes a file (for example the Perl camel for `stats.pl`), and an action icon otherwise (shell, search, folder, web, tools).
  - A language or file the app does not know keeps the previous SF Symbol.
- **Image to SVG stops when the model loops.** With engine 2.0.43, a drawing where Unlimited-SVG keeps writing the same part over and over is stopped, and the drawing is kept up to the loop. The result line then says *stopped: the model was repeating itself*. See the [engine notes](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.43).

## Installation

Requires **Apple Silicon and macOS 26.2+**. Download the DMG below, check for updates in Settings, or use Homebrew (`brew install --cask 0xzknw/mlxl3/mlxl3-desktop`). The DMG is ad-hoc signed, so first launch may require approval in System Settings → Privacy & Security.

The fonts add about 10 MB to the app. If they are missing, the app falls back to SF Mono and SF Symbols.

**Windows:** the installer is built by CI from this tag and attached to this release. It has no change of its own: the new typeface is Mac-only for now.

## Verification and limits

- **Fonts and icons** (`MLXL3Studio --check-fonts`, now part of `scripts/check-desktop.sh`):
  - the 6 bundled OpenMono faces resolve by name, and the weight mapping is monotonic with Medium for body text;
  - all 67 icons are real glyphs of OpenMono Nerd, one cell wide, inside the Seti-UI or Codicons ranges;
  - 122 aliases name a known icon; 15 code-fence languages, 12 file names and 7 tool calls pick the expected icon.
  - The font has no glyph names, so a valid but wrong code point would pass this check. All 67 code points were checked once against the Nerd Fonts 3.5.1 glyph name list instead.
- **Full Desktop suite** (`scripts/check-desktop.sh`) passed on the Desktop sources of this release (before the engine version bump and an unrelated credits change merged meanwhile, which it did not re-run). Four pixel- or OCR-based interface checks needed changes for the wider font:
  - the library's storage row was cut off ("Manage stor…"), so it was renamed **Storage**;
  - Vision reads "Reuse settings" as two words in OpenMono, so the image history check clicks "reuse";
  - Vision dropped the last line of a dense code block, so the long-reply check also reads the lower half of each capture. On a capture without the marker this second read still does not find it.
  - the wider "Writing…" label reached the header area that must not change during a tool round, so that area now stops before it. A deliberately forced Code/Preview switch in that round still fails the check.
- **By eye**, in dark mode: the chat, code blocks with icons, attachments, an agent run with tool calls, the model library and the menu bar panel, through the app's preview fixtures.
- **Not verified:**
  - every page in light mode, by eye;
  - Windows, which keeps its own fonts.
- Live network checks were not run (`MLXL3_NETWORK_TESTS` unset), as in previous releases.
- **Loop stop:** checked when the feature was written (see the engine notes); no further tests for this release, at the maintainer's request.

## Source and download

- Source: [`065263634`](https://github.com/0xZKnw/mlxl3/commit/065263634) (tag `v2.4.0`).
- `MLXL3-Desktop-v2.4.0-b97-Apple-Silicon.dmg`: 98,329,184 bytes, SHA-256 `2792b912b197bb0e2112ec1f3a208acb7560697c2627a2a25c8d452d0a944c9e`.
- `MLXL3-Desktop-v2.4.0-b97-Apple-Silicon.dmg.sha256`: 109 bytes.
- Checks on the DMG and app: `hdiutil verify` valid; `codesign --verify --deep --strict` passes; version 2.4.0, build 97; `build-info.json` names commit `065263634`, no tracked changes, engine 2.0.43; the 8 font files and their licenses are in `Contents/Resources/Fonts`.
- Bundled engine: `runtime-info` 2.0.43, commit `065263634`, bridge protocol 1, MLX and chat enabled, macOS 26.2 minimum; the five runtime files are identical to the [engine 2.0.43 archive](https://github.com/0xZKnw/mlxl3/releases/tag/engine-v2.0.43).

## Acknowledgements

- [0xZKnw](https://github.com/0xZKnw) for the request, for choosing the width and weight, and for reporting the SVG loop.
- [Anomaly](https://github.com/anomalyco) for [OpenMono and OpenMono Nerd](https://github.com/anomalyco/openmono) (SIL OFL 1.1), and [Belleve Invis](https://github.com/be5invis) for [Iosevka](https://github.com/be5invis/Iosevka), which OpenMono is built on.
- [Nerd Fonts](https://github.com/ryanoasis/nerd-fonts) (Ryan L McIntyre), [Seti-UI](https://github.com/jesseweed/seti-ui) (Jesse Weed) and [Codicons](https://github.com/microsoft/vscode-codicons) (Microsoft) for the icons; each set's license ships with the app.
- [Baidu](https://huggingface.co/baidu) for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT).
- [Apple MLX](https://github.com/ml-explore/mlx), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Tauri](https://tauri.app), [Homebrew](https://brew.sh).
