# Trellis Desktop on Rune

The macOS app for Trellis 3.0 uses [Rune](https://github.com/anomalyco/rune). Windows uses Tauri. Build the macOS release with `scripts/build-rune-dmg.sh`.

- Trellis 3 defaults to **Woodcut** (Estampe). Preview the home screen with the `estampe`,
  `estampe-light` and `estampe-first` scenes. The compact rail expands to the full task list.
  Graphite and Aurora ASCII remain available in Appearance and as scenes.
- Rune pinned at `dev` rev `6365b8198c58fc295ca0a532d671b5c98f9c8cb3`, with `rune-kit` (markdown,
  sliders, segmented controls, switches, copy button); toolchain 1.99.1.
- Own `[workspace]`: Rune's `[patch.crates-io]` stays out of the engine workspace.
- Fonts embedded from `apps/MLXL3Studio/Resources/Fonts` (Schibsted Grotesk, OpenMono, OpenMono Nerd).

## What it covers

The Chat path end to end:

- **Engine** (`src/engine.rs`): the real `mlxl3` CLI (`list --json`, `bridge <model>`), JSON lines on
  stdin/stdout, `loading` / `ready` / `delta` (reasoning then answer) / `complete` / `cancelled` /
  `error`, SIGUSR1 to stop, stderr tail on a crash. Deltas are merged and reach the window at most
  every 50 ms, like the app. Sampling defaults match the app (T 0.2, top-K 80, repetition 1.05).
  Executable: `MLXL3_EXECUTABLE`, else the one inside `/Applications/MLXL3 Desktop.app`.
- **History** (`src/store.rs`): the app's `WorkspaceSnapshot` v2 (`conversations.json`), unknown
  fields kept on a round trip, atomic saves debounced at 1 s, future versions refused rather than
  overwritten. On first launch it copies the app's history (read-only) into
  `~/Library/Application Support/io.mlxl3.rune-prototype/`; `MLXL3_CONVERSATIONS_PATH` overrides.
- **Window** (`src/view.rs`): sidebar (new, search, modes, scope menu, history with pin/delete
  context menu, models/more/settings), toolbar with the model menu (native popup) and the
  generation inspector, home screen with the Woodcut landscape, conversation (user bubbles,
  collapsible reasoning "Thinking" / "Thought for N s", markdown with highlighted code and tables,
  stats line and copy button, error line), composer with send/stop, Models and Settings pages
  (style, theme, sampling, system prompt, data path).
- **Shortcuts**: ⌘N new, ⌘K search, ⌘, settings, ⌃⌘S sidebar, ⌘1–4 modes, Esc stops a reply.
- **Activity** (⌘⇧J) shows current operations, memory pressure and calibration. The global
  launcher (⌥⇧Space) opens a separate Rune panel while the app runs.
- **Agent** uses the bundled pi process and the local server. Direct generation uses the bridge.
  Plan disables tools for a single question. The Plan flag follows saved drafts and retries.

See [the desktop guide](../../docs/desktop/trellis-v3.md) for project notes, previews and the Lab.

## Run

```sh
cargo run --release                                   # window, your models, a copy of your history
MLXL3_EXECUTABLE=$PWD/bench/fake-engine.py MLXL3_CONVERSATIONS_PATH=/tmp/c.json cargo run --release   # no GPU
cargo run -- --snap target/s.png --scene streaming --at 1.0 --size 1180x780 --scale 2   # headless
cargo test
```

Scenes: `home`, `chat`, `streaming`, `long`, `light`, `light-home`, `aurora-ascii`, `inspector`,
`settings`, `models`, `search`, `error`. Demo scenes never write a file.

## Measurements (`bench/`)

- `fake-engine.py`: deterministic engine, no model. Speaks `bridge` (the prototype) and `serve`
  (the OpenAI-compatible server the 2.5.20 app drives through its pi agent), same tokens, same rate.
- `seed.py`: one history for both apps (home, a 6-message conversation, a 200-message one).
- `uibench.swift`: one run: launch → first window, then idle / stream / after phases with
  `proc_pid_rusage` (CPU, `ri_energy_nj`, footprint), AGX GPU time from `ioreg`, the app's helper
  processes, WindowServer against an 8 s baseline. Fails a run rather than click into another app.
- `campaign.sh`: warmup, then alternated repetitions; `summarize.py`: medians with ranges.

Protocol, results and limits: `opti.md`, entry `UI-RUNE-20261209`.
