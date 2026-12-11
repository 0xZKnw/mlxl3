# MLXL3 Desktop on Rune: porting plan and parity ledger

Trellis 3.0.0-beta.1 ships the Rune interface on macOS. The production bundle is
`Trellis Desktop.app`. Its public DMG keeps the `MLXL3-Desktop-` prefix for existing
updaters. The packaging names in the development log below describe earlier builds.


Started 2026-12-09 from `origin/main` 254859969 (Desktop 2.5.20 build 119, SwiftUI app in
`apps/MLXL3Studio`, 101 Swift files, about 39,700 lines). The Rune app lives in `apps/MLXL3Rune`
(Rust, its own Cargo workspace because of Rune's `[patch.crates-io]`). It started as the
prototype measured in `opti.md` (UI-RUNE-20261209, UI-RUNE-FIX F1–F7, UI-RUNE-CMP-2).

## Rules

- The reference is the SwiftUI app on `origin/main`: same screens, same French/English strings
  (`L(fr, en)`), same files on disk (`conversations.json`, preferences, agent projects), so a user
  can switch between the two apps without losing anything.
- The SwiftUI app stays the shipped app until every row below is **done** and checked against it.
  No Rune beta ships alongside it (decision of 2026-12-09): the Rune app replaces it at parity.
- Each lot: port, compare with captures of the SwiftUI app (same data), tests, the real engine
  path for anything that talks to it (bridge smoke: prefill + decode), then mark the rows.

## Parity ledger

Status: **done** (ported and compared), **partial**, **todo**.

### Shell
| SwiftUI source | Feature | Status |
|---|---|---|
| StudioView, SidebarDestination | Unified sidebar: Agent, Décision, Server, Image, project scope menu, pinned/recent sections, folder groups, row "…" menu, empty states, footer (Modèles, …, Réglages) | done (lot 1); download button leads to Models until downloads are ported |
| StudioView (WorkspaceHeader), AgentFolderMenu | Header: sidebar toggle, title, agent folder menu, model menu, generation settings | done (lot 1) |
| ConversationDisplayControl | Header display control (response width, text size) | done (lot 3) |
| MTP/DSpark/DFlash toolbar controls | Header acceleration controls | done (lot 4): badges, popovers, scrim and Escape; Tune state since lot 5 |
| WelcomeView, AgentTaskBar, ComposerAgentControls | « Nouvelle tâche » home, Agent placeholder, task bar, composer folder button | done (lot 12: the task bar opens Agent Studio, the folder chip opens its permissions) |
| Localization | French/English strings, French default | done (lot 3): language read from and saved to `studio.language`, switched live; `MLXL3_LANGUAGE` still overrides a launch without being saved |
| DesktopPreferences, AppearanceSettings, DesktopExperience, ModelIdleUnload | Persisted preferences shared with the SwiftUI app (domain `io.mlxl3.desktop`) | done (lot 3) except the soft Aurora style's coloured light (the style is selectable, draws no light yet) and the colour well (a hex field instead) |
| StudioAurora | Graphite texture (native layer), Aurora ASCII | done for Graphite home; ASCII on the compositor path |
| Theme, StudioPageKit, StudioFonts, NerdIcons | Tokens, page kit, bundled fonts, icons | partial (lot 19: every bundled font is loaded — Schibsted Grotesk and its italic, OpenMono Regular/Medium/SemiBold/Bold and both italics, OpenMono Nerd — and monospaced text takes `StudioFonts.style(for:)`'s one-step-heavier style; the tokens, page kit and icons came with lots 1–3 and were not re-audited line by line against `Theme.swift`) |
| MenuBarPanel, AppDelegate, CLICommand, HubDeepLink | Menu bar panel, app menu, short-lived engine commands, `mlxl3://` links | done (lot 16; `CLICommand` is the existing `engine::run_command`), with the deviations in its log entry: the menu bar item is a native menu, not the aurora panel |
| UpdateManager, SidebarUpdateBadge | Updater (download, verify, install) | done (lot 16), with the deviations in its log entry; the installer needs the bundle that lot 18 builds |
| CompletionNotifications | Notifications when a reply finishes | done (lot 16) |

### Conversations and agent
| SwiftUI source | Feature | Status |
|---|---|---|
| ConversationStore, Domain | `conversations.json` v2 read/write, backups | done (lot 19): the packaged app reads and writes the SwiftUI app's own history, validates on load and save, skips unchanged rewrites, keeps the previous file as `.backup`, never overwrites a history it cannot read; drafts per conversation with the Swift limits |
| MLXL3Bridge, EngineRuntimeStore, ModelIdleUnload | Engine bridge, runtime install, idle unload | done for the bridge and `EngineRuntimeStore` (lot 16: managed engines are verified, used when newer, disabled when they fail); idle unload since lot 3 |
| ChatComponents, MessageActionsView, MessageCopyButton | Messages, actions (copy, retry, edit, branch, read aloud), stats row | done (lot 2; « Mémoriser » in lot 14) except forking a task's own copy on branch (`AgentProjectStore.fork`) |
| MarkdownResponseView (+ SwiftMath), CodeFullscreen | Markdown, tables, code, math, full-screen code | done (lot 19: math through Rune's `math` feature; lot 2: code header with language icon, line numbers, copy, full screen; HTML Code/Aperçu in the block and in full screen since lot 17; full screen is an overlay in the window, not its own Space) |
| GenerationInspector, ReasoningEffort, SamplingPresets | Inspector, reasoning effort, presets | done (lot 2) and the MTP/DSpark/DFlash cards and greedy lock (lot 4), except Agent thinking targets (with the agent loop), the MCP card's live count (with MCP), the aurora behind the panel, and Escape closing the overlay; context lengths and reasoning choices are shared with the app since lot 3 |
| ChatAttachment, AudioFileTranscription, VoiceController | Attachments (images, PDF, OCR), audio transcription, voice | done (lot 11), with the deviations in its log entry; the microphone and speech usage strings come with packaging (lot 18) |
| AgentStudio, AgentStudioModel | Agent Studio: files, code editor, Aperçu, diff, history, permissions | done (lot 12), with the deviations in its log entry |
| PiAgent, PiScreenshot | Agent tasks driven by `pi` | done (lot 17: `pi.rs`, the model served by `mlxl3 serve`, pi in RPC mode, its events as the bridge's, the screenshot extension and the app's `--agent-screenshot` helper), with the deviations in its log entry |
| AgentJavaScript, AgentSandbox, AgentTools, AgentNetwork | Tool sandbox (JavaScriptCore), tools, network policy | not ported: the bridge's own agent tools are the app's fallback when pi is missing, and every packaged app carries pi (`build-macos-app.sh` and `build-rune-app.sh` run `fetch-pi.sh`); `AgentSandbox.canonicalRoot` is compiled in for the previews (lot 12) |
| AgentProjectStore, AgentFolderGroup, WorkspaceManagerView, WorkspaceFeatures | Projects, folders, workspace files | done (lot 12: `AgentProjectStore`, sidebar project filter, folder groups; lot 19: the Projects page — projects, profiles, library import, passage search — `DocumentSearch` against a Swift oracle, passages and project instructions in requests, source chips and citation links), with the deviations in the lot 19 log entry |
| AgentPreview, AgentPreviewSteps, HTMLPreview, UIPreview, AgentTurnResultRow | Web previews (WebKit), results, QuickLook | done (lot 13: AgentTurnResultRow and its QuickLook panel; lot 17: AgentPreview and AgentPreviewSteps compiled in for pi's screenshot helper, a reply's HTML block with Code / Aperçu and in full screen), except UIPreview (the SwiftUI app's visual-QA fixture; Rune has its demo scenes) |
| ToolCallPresentation, AgentImage | Tool call rows, images from tools | done (lot 13 for ToolCallPresentation; lot 17 compiles AgentImage in for the screenshot helper) |
| MCPManager, MCPManagerView, MCPConfiguration, MCPPreferenceCheck | MCP servers | done (lot 14), with the deviations in its log entry; the Inspector's live MCP count is not wired |
| Memories, MemorySettingsView | Memories | done (lot 14), with the deviations in its log entry |
| ContextMemoryProfile, ContextUsage | Context estimate, recommended limit, context used per task | done (lot 2) |

### Other modes
| SwiftUI source | Feature | Status |
|---|---|---|
| DecisionStudio | Decision mode (Playground, decide-serve server tab, model bar) | done (lot 7), with the deviations in its log entry |
| StudioModes (LocalServer, ServerWorkspaceView) | Server mode (OpenAI-compatible server) | done (lot 8), with the deviations in its log entry |
| ImageGeneration*, ImageHistoryView, GeneratedImageHistory, ImageModel* | Image generation, history, models, usage (SQLite) | done (lot 9), with the deviations in its log entry; Lab's image usage view comes with Lab |
| SVGVectorizer, SVGVectorizeView | SVG vectorizer | done (lot 10), with the deviations in its log entry |
| DFlash/DSpark/MTP settings, MTPTuningControls | Speculative decoding settings, depth picker, Tune and its rows | done (lots 4 and 5) |
| MTPAutoTuneLedger, `tune_mtp`/`tune_dflash` | Running Tune, automatic MTP tuning | done (lot 5) |
| Lab*, BenchmarkCard | Lab, comparisons, benchmarks | done (lot 15; lot 17 adds the « Comparer les sites » sheet), with the deviations in their log entries |
| QuantizationStudio | EXL3 quantization | done (lot 15), with the deviations in its log entry |
| ModelManager, ModelLibrary, ModelStorage*, ModelCardView, Download*, HuggingFaceToken | Models, downloads, storage, model cards, HF token (Keychain) | done (lot 6), with the deviations in its log entry |
| AppSettingsView | Settings (7 pages) | done (lot 19 wires conversation export and import; lot 6 wires the Hugging Face sign-in; lot 3: translated, saved, wired for language, appearance, reading, startup model, idle unload, memory saving, update channel, license links; lot 14 wires the memories and MCP pages; the native Qwen profile row is hidden as in the app (`EngineRuntimeStore.nativeEngineEnabled` is false), and its preference reaches the engine processes since lot 17; lot 16 wires the Updates page and the completion notifications switch) |

### Packaging
| Item | Status |
|---|---|
| `scripts/build-rune-app.sh` builds and bundles the Rune binary (the SwiftUI app's Info.plist, identifier, executable name, engine, converter, Image21 worker, pi, licenses and Dock icon), `scripts/build-rune-dmg.sh` its DMG, both under `dist/rune/` | done (lot 18), with the limits in its log entry |
| CI job (build, tests, snapshots) | done for build and tests (lot 18: `.github/workflows/rune-desktop.yml`, Xcode 27 runner); snapshots and Swift oracles stay local |
| Release notes and updater channel for a Rune beta | notes drafted in English for the release that replaces the SwiftUI app (`docs/releases/desktop/release-rune-preview-draft.md`, not released); no separate beta channel, per the 2026-12-09 decision: the Rune app takes the existing channels once it ships |

## Log

- 2026-12-09: prototype copied to `apps/MLXL3Rune`; ledger written.
- 2026-12-09, lot 1 (shell): unified modes (Agent is the conversation mode, every conversation
  adopted as a task), French/English strings, sidebar and header after `StudioView.swift`,
  `projectID`/`agentFolder` kept in `conversations.json`, folder picker and Finder via AppKit.
  `cargo test`: 28 passed. Compared with SwiftUI captures (home and a conversation, same window
  size): same structure and strings; differences left to later lots are the rows still open
  above (header display/acceleration controls, dictation, message actions, code block header).
- 2026-12-09, lot 2 (messages and inspector): actions under replies and on the user bubble
  (copy with a 1.4 s check, edit, regenerate, read aloud with AVSpeechSynthesizer, branch),
  stats row after `StatsRow`, code blocks after `CodeBlockView` (Nerd language icons, line
  numbers, copy, full screen), generation inspector after `GenerationInspector.swift` (context
  used, token limit with presets and validation, recommended limit, memory estimate, apply and
  reload, five sliders, recommended settings, engine details, system instruction, native
  sandbox, active model; beside the conversation from 1280 pt, over it below), reasoning menu
  in the composer, `ready` details and `context_usage` read from the engine, sliders saved in
  `conversations.json` (`topP`, `presencePenalty` too). `cargo test`: 45 passed, 2 ignored (the
  differential checks below). Differential checks against the app's Swift sources compiled as
  oracles: `ReasoningSupport.detect(modelPath:)` on 19 templates (the 2 installed models, 8
  Hugging Face cache folders, 9 synthetic templates): identical; `ContextMemoryProfile` on 400
  seeded cases (bytes at 4 lengths, recommended length): 0 mismatch, 142 cases with a
  recommendation. Mutation: removing the alias filter in `Support::choices` fails 2 tests.
  Snapshots: inspector wide and narrow, dark and light, user-bubble hover, code full screen.
  Not verified: the native reasoning and preset menus (headless runs do not draw native
  menus; their actions are unit-tested), a real bridge turn with the new `ready` fields (the
  installed app had a 35B model loaded on this 24 GB Mac), and a side-by-side capture of the
  SwiftUI inspector.
- 2026-12-10, lot 3 (preferences, Settings, display control): `defaults.rs` reads and writes
  the app's `UserDefaults` domain through Foundation (`io.mlxl3.desktop`, or
  `MLXL3_PREFERENCES_DOMAIN`), keeping its value types (a boolean is never read as a number nor
  the reverse). `prefs.rs` ports the keys, raw values, defaults and legacy mappings of
  `DesktopPreferences.swift`, `DesktopExperience.swift`, `ModelIdleUnload.swift` and the
  `StudioModel` setters (theme, style and its accent, accent and custom colour, density, sidebar
  width and visibility, message font, bubbles, reading width, text size, language,
  notifications, load on startup, startup model, idle unload, memory saving, MCP, memories,
  image auto-save, update channel, collapsed agent folders, context lengths, reasoning per model
  path). Loading writes nothing back; afterwards only changed keys are written, so a value set
  back to what is stored before the next write is not rewritten (the app's setters rewrite it;
  both load the same). Settings rewritten in the app's French and English. Live effects: accent
  on switches, sliders, selections, the reasoning glyph and tinted bubbles; Minimal drops the
  home texture; message font (the serif and rounded system designs are registered from
  `/System/Library/Fonts` on first use), text size × `textScale` on replies and the user bubble,
  bubble style, density, reading width on messages and composer, sidebar width; startup model
  (a missing one loads nothing, as in the app), idle unload timer, `memory_saver` sent only when
  the engine reports `memory_saver_supported`. Header display control and popover after
  `ConversationDisplayControl.swift`. Message spacing deviation: lot 1 calibrated 30 pt under a
  message at « Confort » (38 pt in the app's stack); other densities move by the app's
  differences. Demo scenes reset to default preferences and never open the real domain.
  `cargo test`: 56 passed, 3 ignored (differential checks). Differential check against the
  app's Swift readers compiled as an oracle (`DesktopPreferences.swift`,
  `ModelIdleUnload.swift`, the first 56 lines of `DesktopExperience.swift`): 300 seeded states
  saved through the window's path, 23 fields each, identical (142 states away from the
  defaults). Mutations: the legacy theme mapping (2 tests fail) and the idle unload (1 test
  fails). Scripted headless clicks: the popover opens, « Large » and « Étroite » apply, a press
  outside closes it. Snapshots: Appearance (fr, en), Models, Updates (en), reading settings,
  popover, Minimal home. Not verified: the native pickers (menus are not drawn headless; their
  actions are unit-tested), a real window reading the domain the SwiftUI app wrote (only test
  domains were used), and VoiceOver on the new controls.
- 2026-12-10, lot 4 (acceleration: MTP, DSpark/DFlash2, DFlash2): `accel.rs` ports the state,
  preferences and engine flow of `StudioModel`'s MTP/DFlash/DSpark parts and `MTPTuning.swift`:
  `ready` capabilities, `mtp_status`/`dflash_status`/`generation_mode` events, `set_mtp` and
  `set_dflash` with a 30 s acknowledgement timeout, `mlxl3 mtp-head` and `dflash-draft`
  (inspect, then download with progress lines, then configure; cancelable, stderr on failure),
  the DSpark drafter fetched once at ready, the per-model MTP choice (`studio.mtpEnabledByModel`,
  the legacy global switch claimed once), heads and drafts per model, and the saved Tune
  selections (`studio.mtpSelections`/`studio.dflashSelections`, latest 64, the app's JSON).
  Request fields: `mtp`, `mtp_head_path`, `mtp_depth`, `dflash2`, `dflash_draft_path`,
  `dflash_mode`, and `dspark` only when DSpark is on with its drafter installed (the prototype
  used to send `dspark: true` always). Greedy lock when the engine cannot sample with the active
  mode: the request is sent greedy, the inspector's sampling controls are disabled with the
  app's message, saved settings untouched. `accel_view.rs`: header badges (MTP, DFlash2 for
  DSpark, DFlash2) in `WorkspaceControlStyle`, popover « Accélération », inspector cards, depth
  picker, saved rows with the winner (3 % rule) and the saved setting; « Comparer les vitesses »
  is shown disabled (« Pas encore disponible ») until lot 5. The header display control now
  uses `WorkspaceControlStyle` too (lot 3 drew it with other fills). Fixes found on the way: an
  old bridge's exit no longer drops the new bridge after a model switch (events carry the pid);
  NSData `bytes` and `synchronize` were called with the wrong return types (they panicked once
  reached); popovers were drawn at 96 % opacity, which leaves bright text visible in linear
  blending, and are opaque now as in the app. Demo scenes never start a real command
  (`dry_run`): a first headless click ran the installed `mlxl3 mtp-head` before this guard.
  `cargo test`: 68 passed, 5 ignored (differential checks), stable over 3 runs; includes a
  recorder bridge (`tee`) checking the exact `set_mtp`/`set_dflash` requests, and the real
  command runner against a script (progress, last line, whole output, stderr, cancellation, no
  runtime). Differential checks against the app's Swift compiled as an oracle: configuration
  keys (`MTPConfigurationKey`: symlinks, `/tmp` vs `/private/tmp`, a missing path, packed
  drafts, a dangling link, a directory named `*.json`, 300 random files with nanosecond
  mtimes) identical; 3000 random selections decoded, re-encoded and decoded by Swift identical,
  and `MTPTuning.winner` identical on all 3000 (each outcome 0–3 and none covered;
  `serde_json`'s `float_roundtrip` was needed for that). Mutations caught: link metadata
  followed, naive mtime, the DSpark drafter condition, the MTP greedy lock, the old-bridge pid
  guard, the DFlash2 inspect fallback (caught after adding its test), the error prefix and the
  per-model write. Scripted headless clicks: badges open the popover, scrim and close button
  close it, switches, disclosures, Cancel preparation; snapshots in dark/French and
  light/English, DFlash2 download, inspector cards with an error. Not verified: a real head or
  draft download and configuration on a real engine (no GPU run was made for this lot), Tune,
  VoiceOver on the new controls, the native folder pickers headless, and clippy (not installed
  for toolchain 1.99.1).
- 2026-12-10, lot 5 (Tune and automatic Tune): « Comparer les vitesses » sends `tune_mtp` /
  `tune_dflash` with the head or draft, `memory_saver` and the effective sampling (greedy when
  the engine cannot sample with the mode), as `tuneMTP`/`tuneDFlash` and `TuneSampling`. Events
  `mtp_tune_progress`/`dflash_tune_progress` (status worded as the app: Échauffement, Mesure,
  Chargement de la tête MTP, « Auto · » for an automatic run) and
  `mtp_tune_complete`/`dflash_tune_complete`: the winner is kept only when the configuration is
  still the one tuned, the engine's tuning key matches, and `MTPTuning.winner` of the rows equals
  `best_depth`; otherwise « Test incomplet ou annulé. Réglage conservé. ». A DFlash2 baseline
  winner turns DFlash2 off in the engine (`set_dflash` off) as the app does. While a Tune runs it
  owns the engine (`isGenerating`): no message, depth, model switch or deletion; the composer's
  Stop stops a manual Tune (SIGUSR1, then after 3 s without answer the engine is replaced and the
  model unloaded). `MTPAutoTuneLedger` ported as `accel::Ledger`; the automatic MTP Tune is
  scheduled 3 s after ready, after a head without configure step, and after `mtp_status` active,
  20 s after a reply, only for the current load and only when every condition of
  `mtpAutoTuneEligible` holds (`studio.mtpAutoTune`, default on; never in demo scenes). A message
  sent during it preempts it, waits for the engine, then is sent if its conversation and text are
  unchanged; model switches and unloads interrupt it without an error; three interruptions or a
  failure stop retries for that configuration this run. Badges show the spinner and « En cours »
  during a Tune, a manual Tune closes its popover, and the inspector scrolls to the Tune card
  when it opens or a Tune starts or ends. Deviation: a `*_tune_complete` whose rows do not decode
  fails the Tune (the app's decoder drops the whole event and the Tune waits). Test-only change:
  the interface language is per thread under `cfg(test)` (parallel tests switched it for each
  other); the app keeps one global setting.
  `cargo test`: 77 passed, 6 ignored (differential checks), stable over 3 runs. Differential
  check against the app's own `MTPTuning.swift` compiled as an oracle: two random campaigns of
  500 ledger histories (records and decisions over 3 keys with random saved selections), 10 079
  and 10 028 decisions identical, all three outcomes covered. Mutations: 17 tried, all caught
  after two tests were strengthened (a stale-load test that could not start a Tune, and a held
  message edited or moved meanwhile); a race in the test recorder (a cancel could reach the
  shell before its `trap`) made one test pass without proving anything and is fixed. Scripted
  headless clicks: Compare speeds closes the popover and starts the Tune (the demo has no engine,
  so it ends with « Le moteur MLXL3 n’est pas prêt. »); snapshot of a Tune in progress in the
  inspector. Not verified: a Tune on a real engine (no GPU run for this lot), the timing of the
  engine's progress events, VoiceOver on the new controls, clippy (not installed for 1.99.1).
- 2026-12-10, lot 6 (model manager): `ModelManagerView` as a full window like Settings, its own
  sidebar (Ma bibliothèque with the model count, Hugging Face, Quantization Studio; Stockage with
  the total size; Retour/Escape) and the downloads button with its popover
  (`DownloadProgressCard`: phase, bytes, percent, MB/s during the transfer only, pause, resume).
  New modules `models.rs` (`ModelLibrary`), `storage.rs` (`ModelStorageInventory`,
  `ModelStorageView` actions) and `models_view.rs`. Library: interrupted downloads (resume,
  review), model rows (Loaded pill, Load or Open in Decision, menu Show in Finder / Locate folder
  / Review removal, the same menu on a secondary click), folder import with the app's name
  sanitising, registration with `register --force`, status notices. Hugging Face: 300 ms search,
  the latest query wins, 2-minute caches (30 searches, 20 cards), 60 more results up to 600, the
  recommended families copied from `ModelLibrary.recommendedFamilies` (13 cards, 18 pinned
  quantization choices; checked equal to the Swift table by script), details with revision,
  quantization and variant menus, size, Download, the Flash Next note or `ModelAdviceView` with
  its context stepper, gated and no-checkpoint notices, and the README as the model card.
  Downloads: `hub download --revision <commit> --folder`, `hub resume`, progress lines with
  their phase routed to the library (`hub:` operations) and the rest to the accelerations; a
  stopped download is paused; success reads the list again without loading. Storage: the scan
  runs off the main thread; Move to Trash and Remove from library re-check a fresh `list` /
  `pending` / scan, refuse during a reply or download, unload the model if selected, use
  `NSFileManager trashItemAtURL`, then `remove --expected-path`, and bring the folder back from
  the Trash if the registry refuses. Partial downloads are discarded with `hub discard` after the
  same checks. Settings › Connexions: sign in (a plausible `hf_` token only, passed on standard
  input, field cleared) and sign out, with the result as a notice. Decision models stay out of
  the chat model list and automatic loading. Engine: commands can take standard input, progress
  lines carry their phase, and a cancelled command reports `InstallCancelled` instead of a
  result (the accelerations already ignored the result of a command they cancelled: each cancel
  changes their operation id or clears their stage). `LocalModel` gains `installation_id`.
  Demo scenes run no command at all now: setup no longer lists models when `dry_run` is set (the
  `models` scene showed the Mac's real models before). New scenes `models`, `models-hub`,
  `models-detail`, `models-downloads`, `models-storage`, `models-removal`, `models-light-en`.
  Deviations: the model card is drawn by Rune's Markdown (no WKWebView/marked.js, no images,
  in-page `#` anchors do nothing); deep links to a repository are not ported; Quantization
  Studio and the Decision mode are not ported (Open in Decision opens the Decision page); menus
  have no item icons.
  `cargo test`: 98 passed, 7 ignored, stable over 3 runs; release build without warnings.
  Differential check against the app's own `ModelStorageInventory.swift` compiled as an oracle
  (with stubs for `LocalModel`, `PendingDownload`, the error type and `L`): 850 random fixture
  trees over 4 seeds (owned installations with receipts good and bad, legacy installations,
  external, hub-cache, nested and aliased folders, missing paths, `.git`, hidden folders, hard
  links inside and outside the scanned folders, APFS clones intact and diverged, symlinks to
  files, folders, nowhere and in cycles, unreadable folders, partial downloads with valid and
  invalid ids, the image model and its cache, duplicate names), 3 975 items: every item, size,
  owner list, removability and `validateRemoval` answer identical. The first run found one
  difference, fixed: Foundation leaves a path that does not exist as written (only standardized),
  where the port resolved its deepest existing ancestor; measured with a probe and kept as a
  test. Mutations: 9 on the scan and ownership checks, all caught once the generator also made
  hard links outside every scanned folder (two survived before); 13 on the library and removal
  flows, all caught once the discard test checked another download's failed answer (one
  survived before). Scripted headless clicks: Hugging Face, Storage, the downloads popover,
  Escape closes the popover then the page. Not verified: a real download, sign-in, removal to
  the Trash or discard against the engine and Hugging Face (no network or GPU run for this lot;
  tests never touch the real Trash, registry or defaults), VoiceOver on the new page, clippy (not
  installed for 1.99.1).
- 2026-12-10, lot 7 (Decision mode): `DecisionStudio` as the Decision page, with new modules
  `decision.rs` (draft, request, bridge lifecycle, result parsing, server body, preferences) and
  `decision_view.rs`. Header with the Playground / Server segmented control; empty state; model
  bar (decision models from the library, capabilities, Loaded pill, eject). Playground: examples
  menu, state editor (text or JSON, detected as the app does), media row (picker, drops, up to 8
  items, pictures as PNG/JPEG/WebP or converted to PNG, any other file normalised to a 16-bit PCM
  WAV through AVFoundation), recording (16 kHz mono, 5 minutes, microphone permission), questions
  (yes/no, choice, score, estimate, boxes, with their kind and microphone menus, spoken
  instructions), Décider and `mod+enter`. `decide-bridge <model>` is started on demand, loads the
  model, answers each run, stops when another model is chosen or the mode is left for Agent
  (Models and Settings keep it); late output of an older run is dropped by its ticket. Results:
  answer rows with bars, the headline, input tokens and time, excerpts with their marked span,
  boxes drawn over the picture, raw JSON. Server tab: `decide-serve` through `LocalServer`, port,
  Ce Mac / Réseau local, a fresh key passed on standard input, connection rows with copy, and the
  log. The draft, model, tab, port and access are saved under the app's own keys. Models › Open
  in Decision now opens the model there. New scenes `decision`, `decision-empty`,
  `decision-server`, `decision-light-en`; `LocalServer::demo` marks a scene server as running
  without a process.
  JSON follows Foundation rather than serde: `JSONSerialization` parses (trailing commas,
  Foundation's error messages, `-0`, big integers), NSNumber bridging (booleans read as 1/0 and
  0/1 as booleans), 17-digit doubles, `.sortedKeys` order, and `String` equality on the NFC form
  for duplicate names, all through `macos::json` and `macos::canonical`.
  `cargo test`: 117 passed, 9 ignored, stable over 3 runs; release build without warnings. The
  Decision tests (19) drive the real lifecycle against `tests/fake-decision-engine.py` (load then
  answer, engine error, crash with its status, broken model with its stderr, audio needing a
  model that hears, model change with late output ignored, mode changes, server start with a
  fresh key and stop by SIGTERM), imports into the draft, and the preferences in a disposable
  defaults domain; media go to a temporary folder.
  Differential check against the app's own `DecisionStudio.swift` compiled as an oracle (draft,
  errors, `objectKeys`, `parse`, `serverBody`, probabilities, headline): 6 000 random cases over
  4 seeds, 3 287 drafts, 723 requests, 653 server bodies, 2 170 result lines, 5 832 answer rows,
  417 excerpts, every request, error message, body, answer and excerpt identical. The other way,
  Swift decodes the drafts the port saves and builds the same requests: 3 168 drafts, 0
  differences. Differences found and fixed on the way: NSNumber bridging, `%.17g`, key order,
  trailing commas, parse error wording, `-0` and big integers, canonical names, the error order
  for an infinite estimate, and estimate bounds that Swift keeps as doubles (`-0`). Media import
  against `DecisionMediaImport` compiled with its folder moved: 24 files (WAV 8/16/24/32-bit
  float, 8 and 9 channels, 300 s and 301 s, AIFF, CAF, M4A, FLAC, PNG, JPEG, TIFF, GIF, BMP,
  HEIC, fake WebP, unreadable picture, text): kind, label, passthrough, converted bytes and
  messages identical. Mutations: 11 (canonical question and option names, booleans as numbers,
  answer order, excerpt width, trimming that keeps line breaks, stale ticket, infinite estimate,
  JSON state on one line, server SIGTERM, WAV passthrough), all caught; two survived at first
  (trimming, option names) until the generator made such names and a unit test checked them.
  Headless click on the Server segment switches the tab.
  Deviations: an infinite estimate value is refused with the range message where Swift traps;
  a score at or past 9.2e18 saturates where Swift traps; canonically equal answer keys stay apart
  (Swift merges them in hash order); file read errors use Rust's wording; an interval with fewer
  than two values is guarded; menus have no item icons; the recorder's start error wording may
  differ. Not verified: a real `decide-bridge` or `decide-serve` run with a decision model (no
  GPU run for this lot), the real microphone and its permission prompt, drag and drop from
  Finder in the live window, VoiceOver on the new page, clippy (not installed for 1.99.1).
- 2026-12-10, lot 8 (Server mode): `ServerWorkspaceView` and `StudioModel.startServer` as the
  Server page (new `server_view.rs`, the mode in `server.rs` beside `LocalServer`). Header with
  the status pill (Arrêté, Chargement / arrêt…, En ligne sur ce Mac / sur le réseau local);
  Configuration (the selected model or « Choisissez un modèle dans la barre du haut », context in
  tokens with empty meaning the model's saved length, Ce Mac / Réseau local, port 1024–65535,
  all locked while the server runs); the « Vérifiez le port et le contexte du modèle » notice;
  the server's error; Démarrer / Arrêter with its spinner; Connexion once online (base URL, API
  key masked with show and copy, a test `curl` command printed with the key hidden and copied
  with it, endpoints); the server log. Start checks the model, port, host and context (else
  « Vérifiez le modèle et les réglages du serveur. »), ejects the chat model, waits until its
  bridge process has gone (`stopAndWait`: `Bridge::stop` now reports when the process is
  reaped), then runs `mlxl3 serve <model> --host … --port … --api-key-stdin --context-length …`
  with a fresh key on standard input and 180 s to become ready. While it serves or starts, sends,
  model choice and loading, conversation selection and removal, automatic MTP tuning and storage
  removal wait, and the header's model menu is disabled; a new task keeps the Server mode.
  Decision and Models keep it running; Agent stops it first, the page staying until the process
  has gone, then loads the chat model. The Decision mode now also stops the chat server and waits
  for the chat engine to have gone before its model or its server starts
  (`releaseChatModelForDecision`), and storage removal now also waits for the Decision engine and
  its server (lot 7 missed both). Settings under `studio.server.port`, `.network` and `.context`.
  Demo scenes reset the Decision and Server settings read at launch (they showed the user's own
  before). New scenes `server`, `server-online`, `server-error`, `server-light-en`.
  `cargo test`: 124 passed, 11 ignored, stable over 3 runs; release build without warnings. The
  Server tests (7) run `tests/fake-mode-engine.py` as `serve`: the launch waits for a bridge that
  ignores SIGTERM until it is killed, the key opens the API over HTTP and another key gets 401,
  the ready line carries the model, host and context, a failing server shows its output, a silent
  one times out at 180 s and keeps that reason, Agent stops it and then loads the model with its
  saved context (a stand-in bridge records the command), Decision waits for it to go, and the
  settings round-trip in a disposable defaults domain. No real engine runs in tests: the bridge
  and the server take stand-ins.
  Differential checks against the app's own code: `LocalServer.consume` and `exited` compiled
  with a stand-in process, 1 600 random output streams over 4 seeds (ready lines with ports as
  integers, doubles, booleans, strings, out of range or huge, trailing commas, duplicate keys, a
  BOM, arrays, CRLF; invalid UTF-8, combining marks, flags and family emoji, lines past 64 KiB,
  random chunk boundaries, Stop pressed at random points, exit statuses), 5 936 steps: running,
  busy, port, error, log and key identical after every chunk and at the exit (267 streams became
  ready, 61 overflowed, 222 exited after ready, 836 before). The first run found two
  differences, fixed: the log and the error tail are cut in Characters as Swift counts them
  (extended grapheme clusters, `unicode-segmentation`; Rust counted scalars), and ready lines are
  read with `JSONSerialization` rather than serde. `Int(_:)` for the port and the context against
  Swift on 20 021 strings: identical. Mutations: 15 (launching before the bridge has gone, the
  page leaving before the server stopped, no reload after leaving, chat not held while serving,
  an exclusive context limit, an empty context refused, `serve` without its context, access
  flipped, the log cut by scalars, serde instead of Foundation, unchanged settings written,
  Decision keeping or not waiting for the chat server, storage ignoring the server, a load while
  serving), all caught. Headless click on the sidebar's Server row opens the page.
  Deviations: while a transition runs, a click on another mode is undone on the next frame
  rather than ignored; a Decision load or server start waiting for the chat engine is cancelled
  when the decision model is unloaded meanwhile (Swift would go on and start it); the speculative
  decoding options are not passed to `serve`, as in the app. Not verified: a real `mlxl3 serve`
  with a real model (no GPU run for this lot), a client on another device over the local
  network, VoiceOver on the page, clippy (not installed for 1.99.1).
- 2026-12-10, lot 9 (Image generation): `ImageGeneration.swift`, `ImageGenerationView.swift`,
  `ImageHistoryView.swift`, `GeneratedImageHistory.swift`, `ImageModelCatalog.swift`,
  `ImageModelDownload.swift` and `ImageGenerationUsage.swift` as the Images page (new
  `image.rs` for the state, the worker and its cancellation, `image_store.rs` for the history,
  usage count, catalog and download, `image_view.rs` for the page). The sidebar's Image row and
  the page exist only where `Image21Hardware` allows (GPU « Apple M5 », macOS 26.3 or later,
  `MLXL3_DISABLE_TENSOR_OPS` unset; low memory on the 24 GB M5 only). The page has its own
  sidebar (Générer, Image vers SVG, Historique with « … » while a render runs; the model with
  Turbo / Base, its lookup, installation state, download with progress, Annuler, Reprendre,
  Réessayer and « Choisir un dossier local… »; size menu or the locked 512 px of an edit, Réduire
  la mémoire, Base steps 2–50, seed with a new random one; Retour · esc). Generate shows the
  preview (the bundled Base example, the reference, the render, or the spinner with the
  worker's step), Afficher le PNG / Enregistrer…, and the composer with the edit reference
  (drop one file on the page or Choisir… / Remplacer…, Utiliser Turbo under Base, remove), the
  prompt, ⌘↩. A render runs `uv run --no-project --python 3.12 --script render.py --interpreter`
  (30 min) then the interpreter with `-I -u render.py --variant … --prompt=…` (1 h, renewed at
  each new step at 2048 px), reads tqdm progress from the log's last 4 KiB every 400 ms, checks
  the PNG with ImageIO at its size, saves it with its sidecar when automatic saving is on, and
  counts it in `Generated Images.usage.sqlite3`; Cancel sends SIGTERM, then SIGKILL after 2 s,
  and is ignored once the image is being finished. History: the grid (adaptive columns, 520 px
  thumbnails decoded off the main thread), the empty state with « Créer une image », the detail
  (wide from 640 pt, Télécharger le PNG to Downloads, prompt, settings, Réutiliser les réglages,
  Afficher le PNG), a scan read again when an image was saved meanwhile; thumbnails beyond the 160 last drawn are
  dropped and decoded again when needed. Models hides an idle
  Images page and returns to it otherwise; storage removal waits for a render. The SVG tab shows
  a placeholder until the vectorizer's lot. New scenes `images`, `images-running`,
  `images-base`, `images-edit`, `images-history`, `images-detail`, `images-light-en`; in demo
  scenes the page runs nothing (no lookup, render, download or import), whatever is pressed.
  Fixed outside the page: `decision::is_mode` counted Images as a mode, so opening it replaced
  the mode underneath and Back returned to Images (found by the headless click below).
  `cargo test`: 136 passed, 12 ignored (the Swift oracles), stable over 3 runs; release build
  without warnings (the test build keeps an older unused-method warning in `home_layer.rs`). The
  image tests (12, plus the ignored real render) run a stand-in `uv` and renderer through the
  production launch, validation and save path (after `tests/image-model-fixtures.swift`), with a
  throwaway catalog, history folder and defaults domain: low memory reaches the worker only at the
  sizes it applies to; an exact unsaved preview, a failed retry that keeps it, automatic saving
  with the prompt verbatim (Unicode, an option-like `--seed`), a history that reads back, a save
  refused by a read-only folder still shown and counted with a warning; Cancel kills the renderer
  within the second and nothing is saved or counted; progress statuses in order; the checks before
  any process; edits at 512 px with the reference's bytes (2048 asked, low memory not passed),
  refused files keeping the original, Base refusing edits; the stale history scan read again;
  installs that resume after a cancel, repair a damaged shard in place, refuse damaged bytes,
  stray staged files and invalid catalogs; and a download over a local HTTPS server (self-signed
  certificate through `--cacert`): Missing → Downloading → Installed, a missing file, an
  interrupted download found again as Paused, an untrusted certificate refused, a cancelled
  transfer, a chosen snapshot folder and its `4bit`, a wrong folder; Back returning to the mode
  under the page through the window's page followers (it fails on the old `is_mode`); demo
  scenes starting nothing; Cancel ignored while the image is being finished.
  Differential checks against the app's own code (`GeneratedImageHistory.records()`,
  `ImageGeneration.progress(in:steps:)` and `ImageEditReference.load` compiled from the Studio
  sources): two seeds, 2 100 history folders (some missing) with random names (seeds, UUIDs,
  extensions), PNG, JPEG, truncated and text files, symlinks, folders, dot files, 385 files with
  the Finder's hidden flag, and sidecars with random
  faults (versions, sizes, steps, seeds, `isEdit`, duplicate keys, numbers as 2.0 / 2e0 / strings,
  a BOM, trailing commas or text): 4 504 records (207 with settings) identical, dates to the bit
  for saved settings and to the microsecond for a file's own date; 70 000 random logs (Unicode digits and spaces, combining marks, CR, CRLF,
  U+2028, U+0085, vertical tab, loading lines) identical; 14 reference pictures (PNG, JPEG,
  TIFF, GIF, BMP, HEIC, wide, tall, small, truncated, empty, text, a symlink, a folder): the same
  PNG bytes or the same refusal. The first runs found two differences, fixed: Foundation's
  `CharacterSet.whitespaces` holds U+200B, and Swift's regex reads the tqdm bar one Character at
  a time (a class matches a Character by its first scalar, `\d` being `Character.isNumber`, which
  also takes numerals such as 三 or ½; a literal only the whole Character), now matched by hand
  with Swift's 235 number ranges. Mutations: 27 (the
  whitespace set, a four-digit percent, no spaces before the count, finishing a step early, a
  deadline renewed by the same step, low memory at any size, an edit at the text size, a retry
  discarding the unsaved preview, a stale scan accepted, Cancel while finishing, the status kept
  after a failure, Models hiding a render, storage ignoring a render, Back skipping the opened
  picture, dot files, Finder-hidden files, symlinks and non-canonical seeds listed, the sidecar's
  seed unchecked, unverified downloads, the HTTP status ignored, names differing only by case,
  Images counted as a mode, a demo rendering for real; and three below): 24 caught, three of
  them after tighter tests (Cancel while finishing, the status after a failure, names by case).
  Three are equivalent and documented as such: Cancel signalling the worker itself (the render's
  thread checks every 10 ms and sends the same SIGTERM), publishing with nothing pending (the
  destination then exists and the repair loop does nothing), and a Cancel arriving after a
  completed transfer (the SHA-256 check that follows reads Cancel at each block and stops). Headless clicks: the sidebar's Image row
  opens the page, Historique switches the tab, Retour closes it.
  Real render (2026-12-10, ignored test `real_turbo_render`, run alone with
  `MLXL3_IMAGE_REAL=<ImageModels/Qwen-Image-2.1-Turbo-EXL3-4bit>`): Apple M5 24 GB, macOS 27.2,
  worktree base 254859969 plus local changes, `render.py` SHA-256 f615ee15…a0e, uv 0.13.10, the
  installed Turbo 4-bit folder, 512 × 512, 8 steps, seed 1234, low memory, autosave on, history,
  usage and defaults in temporary places (the Desktop bridge stayed idle, about 5 MB resident).
  Through Rune's own launch (uv `--interpreter`, then `python -I -u render.py`): « Préparation du
  moteur… » 0 s, « Chargement du modèle… » 24.4 s, text encoder and VAE 37.8 s, « Étape 0 sur 8 »
  39.4 s to « Étape 7 sur 8 » 56.5 s, « Finalisation de l’image… » 58.1 s, done at 61.6 s, one run
  (first run of the day: times include uv's check and model loading, not a benchmark). The PNG is
  512 × 512 (378 612 bytes, mean level 159, 275 distinct 4-bit colours, a blue teapot matching the
  prompt), saved with its settings (512, 8 steps, seed 1234) and counted once in the usage table;
  the worker's temporary folder was removed. An edit and a Base render were not run on the GPU.
  Deviations: downloads go through `/usr/bin/curl` (HTTPS only, redirects too, 60 s timeouts)
  rather than URLSession, so transfer errors carry curl's wording; a response that is not 200
  reads « Réponse du serveur invalide. » and a body past the expected size « Le téléchargement a
  été annulé. », as the app's delegate cancels it. Sidecars are read by an emulation of
  `JSONDecoder` (checked above). Images stay a page of Rune's page model, under which Models and
  Settings return. The seed field applies a value as it is typed when it is all ASCII digits up
  to 4 294 967 295 (Swift's number field commits on Return or when it loses focus). The detail's
  picture height follows the window, not the scroll view. Not verified: a real download from
  Hugging Face, an edit or a Base render on the GPU, the save panels and alerts (not drawn
  headless), VoiceOver on the page, clippy (not installed for 1.99.1). Left for other lots: the SVG vectorizer, Lab's image usage view and its guards,
  the « Générer une image » menu command.
- 2026-12-10, lot 10 (Image vers SVG, after `SVGVectorizer.swift` 959fd6e1… and
  `SVGVectorizeView.swift` 1bd3d581…): `svg.rs` and `svg_view.rs`. The pinned Unlimited-SVG
  package (eight files, 4 094 853 210 bytes, managed folder, then the pinned hub snapshot, then
  other revisions in Swift's order; discovery checks exact sizes, links resolved), its download
  through the lot 9 installer, the partial document shown while the model writes (`SVGPartial`:
  grapheme-wise scan, shapes outside non-rendered containers, open tags closed), the engine's
  last line (`SVGEngineEvent` decoded as `JSONDecoder` would, with Foundation's error wording in
  both languages), the result's file name, summary and style. `mlxl3 svg` runs the way
  `CLICommand` does: one line at a time, progress coalesced so a fast engine never queues more
  than one update, 8 MB cap, stderr tail (8000 bytes) or the last line on failure, SIGTERM then
  SIGKILL after 2 s on Cancel, `MLXL3_OWNER_PID` for an overridden engine; Cancel keeps the
  document drawn so far as an incomplete result. The live drawing is redrawn only when a tag
  completes and the document paints, one drawing in flight and the latest waiting. The page: the
  sidebar block (model, installation, download size, Style d’image with its caption), the two
  panels (source picture, result picture or code, live code of the last 6000 characters), Aperçu
  or Code, Copier, Enregistrer… (save panel beside the source image), the composer (Choisir or
  Remplacer, the file name, summary or error, Vectoriser or Annuler), the drop target and ⌘↩,
  the busy « … » on the nav row; storage counts a run as active work.
  Checks: a Swift oracle compiled from the app's own sources (the scan, result parsing in French
  and English, file names and extensions) agrees on 600 scans, 3000 engine lines in each language
  and 600 paths, 0 differences for two seeds; calibrating it found that `URL(fileURLWithPath:)`
  decomposes names (a source named « é.png » saves as `e\u{301}.svg`), that a `null` line is a
  missing value rather than a format error, and that native Strings (not bridged NSStrings) match
  grapheme-wise. `cargo test`: 145 passed, 15 ignored (the oracles and real runs); the SVG tests
  run a fake engine through the production launch (streaming with the drawing, the arguments,
  owner pid and working folder, repetition, stderr, an unfinished line, no final event, an endless
  line, an engine that cannot start, Cancel with SIGTERM and the partial result), discovery with
  sparse files and links, a local HTTPS hub (checksum failure, Cancel), the accepted files, stale
  messages, redraw rules and demo scenes. Mutations (29 on `svg.rs`): 28 caught, three of them
  after tighter tests (the pinned revision preferred, a new image clearing the error, no redraw
  without a new tag) and one after the streaming test was made deterministic (a late drawing);
  one is equivalent (a progress message from an old run reads the current run's own progress).
  Snapshots: nine `svg*` scenes (installed, empty, running code, live drawing, result, code,
  download, failures, light English). Headless clicks: Code then the tabs Générer and Image vers
  SVG. Real run (2026-12-10, ignored test `real_vectorization`, run alone with
  `MLXL3_SVG_REAL=<ImageModels/Unlimited-SVG-EXL3-8bpw>` and a 256 × 256 logo, a blue disc and a
  yellow square on white): Apple M5 24 GB, macOS 27.2, worktree base 254859969 plus local
  changes, the installed app's `runtime/mlxl3` (SHA-256 5fbb1c48a1fd4099…), Graphic style, the
  Desktop bridge idle with no model loaded. « Chargement du modèle… » 0 s, « Lecture de l’image… »
  1.7 s, « Écriture du SVG… » from 9.9 s, the first drawing at 10.5 s (96 tokens), done at
  10.9 s: 141 tokens, « 141 tokens en 9,2 s · 84 tok/s », complete, 378 bytes (a white
  background, the disc as a 320-radius path in #2870E3, the square in #FFCC19), drawn again with
  17 distinct 4-bit colours. One run, not a benchmark.
  Deviations: SVG documents are drawn by `NSImage(data:)` into a bitmap at most 1400 px on their
  longer side, then shown as Rune pixels (SwiftUI draws the NSImage at the view's size); the
  download uses curl as in lot 9. Not verified: the save panel and Copy's pasteboard (not driven
  headless), a Photo-style run on the GPU, VoiceOver on the page, clippy (not installed for
  1.99.1). One full-suite run in 44 failed with one test (its output was not captured); 43
  further runs, 25 of them in a loop logging failures, passed: the failing test is not identified.
- 2026-12-10, lot 11 (attachments, audio transcription and dictation, after `ChatAttachment.swift`
  8349bfaac4e89ff0…, `AudioFileTranscription.swift` 92b3c0b1f18b9211… and `VoiceController.swift`
  c02c269baa5008f7…): `attachment.rs` (what a message carries, how a file becomes an
  attachment: UTF-8 and UTF-16 text with a BOM, a PDF's text or, for a scanned PDF, text recognized
  on this Mac and its first pages as pictures, PNG/JPEG/WebP pictures, the size, count, total-text
  and resolution limits, the prompt text a document adds), `attach_state.rs` (a draft per
  conversation, one import at a time on its thread, taken only while it is still the current
  import; Cancel, paste, remove), `attach_view.rs` (chips with thumbnails, the import line, the
  error, the preview popover, the dictation control), `speech.rs` and `swift/Speech.swift`
  (`libmlxl3speech.a`: SpeechAnalyzer for audio files, DictationTranscriber for the microphone;
  formatting and the dictation draft stay in Rust). Sent pictures show in the user's bubble and go
  to the engine as `images`; documents go as the app's prompt text.
  Checks: a Swift oracle compiled from the app's own `ChatAttachment.swift` and
  `AudioFileTranscription.swift` agrees on 9412 cases (reads of text, PDF and picture fixtures, edge
  files, paste, adding with the limits, prompt text, in French and English), 0 differences; speech
  parity with the app's recognizer on 5 audio files (French WAV, English M4A, a non-audio `.mp3`, a
  file past the length limit, silence), 5 compared, equal. Real transcription (ignored test
  `real_transcription`, `MLXL3_SPEECH_REAL=1`; `say` then `afconvert`, French): « [00:00] Bonjour à
  tous, nous livrons le portage rune la semaine prochaine », plus the cancelled and invalid-audio
  cases. The two speech tests pass run serially (`--test-threads=1`); run in parallel once, the
  parity test failed while the real transcription ran (both use the shared Speech service), so they
  are run alone. `cargo test`: 173 passed, 19 ignored (with lot 12's tests). Mutations: a first
  valid run of 43 mutants caught 33; after tighter tests and fixtures, 7 of the 10 survivors were
  caught (page limit note, unchecked resolution, page slots, a stale import accepted, clearing that
  kept the import, removing while importing, an empty `images` key); three are equivalent (an
  unchecked file size: the bounded read returns the same « too large »; a cancelled import kept: the
  token check drops it anyway; a deleted conversation: deleting clears its draft and cancels). An
  earlier run with two test filters was invalid and is kept apart
  (`mutate-invalid-two-filters.log`). Snapshots: `attachments`, `attachments-importing`,
  `attachments-sent`, `attachment-preview`, `attachments-dictation`, `attachments-light-en`.
  Deviations: the home screen's draft is kept under an empty key and moves to the conversation its
  message creates (the SwiftUI app creates the conversation at once); drafts are not saved across
  launches; the importing spinner is Rune's radar spinner; a file chip uses the codicon file glyph;
  the preview popover has no arrow. Not verified: the microphone with a real TCC prompt (the usage
  strings come with the bundle, lot 18), the paste panel, a real Finder drop, VoiceOver on the
  composer.
- 2026-12-10, lot 12 (Agent Studio, after `AgentStudio.swift` e5f77b818eb93bdf…, `AgentStudioModel.swift`
  3d221c202c98a421…, `AgentProjectStore.swift` 9011809c45641728…, `StudioCodeEditor.swift` a87415b81a09a1ad…,
  `HTMLPreview.swift` 8cd9237227f92375…, `AgentSandbox.swift` 85115b56a1a87f7e…): `agent_store.rs` (the task's
  history in its own git repository: snapshots, versions, contents, save, diff, apply to the user's folder,
  restore, ZIP export, materialized previews, permissions, turn results), `agent_studio.rs` (the model:
  one opening at a time, results taken only by the studio that asked, unsaved edits that ask before
  leaving, an older version read-only, the history, the diff, permissions and hosts), `agent_studio_view.rs`
  (the window over the Aurora), and `swift/Editor.swift` (the app's own `StudioCodeEditor` and
  `HTMLPreview` as native views, compiled into `libmlxl3editor.a`). The task bar's Agent Studio button
  and the composer's folder chip open it.
  Checks: a Swift oracle compiled from the app's own `AgentProjectStore.swift` runs 60 scenarios (1199
  operations: names in NFC and NFD, symlinks, hard links, too large files, ignored and unreadable files,
  cycles, restore, apply, export) against the Rust store, 0 differences. It found a real bug in the port:
  names were compared by bytes while git lists them precomposed, so a decomposed name read as unversioned
  and restore refused it; names now compare canonically (`canonical_name`, NFC), test
  `decomposed_names_are_the_names_git_lists`, and a mutation that brings the byte comparison back is
  caught. It also found a bug in the app: `FileManager.enumerator.skipDescendants()` called on a file or a
  symlink skips the next folder's contents; the oracle's copy of the Swift file is patched (marked
  « ORACLE PATCH (lot 12) », original kept beside it) so the comparison checks the intended behaviour, which
  Rune has. Other differences were normalized: commit SHAs, the `/private` prefix of temporary folders,
  error log names. 17 Agent Studio and store tests pass. `cargo test`: 185 passed, 20 ignored (with lot
  13's tests). Mutations: 27 mutants (24 on the model, 3 on the store), 19 caught at first; new tests
  (`guards_that_keep_the_studio_where_the_user_left_it`, `restore_never_overwrites_a_file_the_history_does_not_hold`)
  catch 7 of the 8 survivors (permissions reopening on reload, the history row that stayed, a stale
  materialized preview taken, restoring the current version, « Toutes les modifications » ignored, Aperçu
  offered for any file, restore over a file grown past the history's limit); « save while busy » is
  equivalent (`studio_mutate` refuses while busy). Snapshots: `studio`, `studio-history`, `studio-diff`,
  `studio-permissions`, `studio-confirm`, `studio-empty`, `studio-light-en`, `studio-preview`; a real window
  (`screencapture` of `--scene studio` and `--scene studio-preview`) shows the native editor (syntax colours,
  line numbers, OpenMono) and the WebKit Aperçu loading its CSS. Deviations: dialogs are Rune modals, not
  `NSAlert`; no full-screen Aperçu button yet (lot 17); « Actions de l’agent » waits for the agent runtime;
  `refreshAgentPermissions` is not ported; `pi_agent_active` is false; the native editor and preview are
  not drawn in headless snapshots. Not verified: VoiceOver, the ZIP save panel, the reveal and folder
  panels driven live.
- 2026-12-10, lot 13 (tool calls and turn results, after `ToolCallPresentation.swift` 02ca53e09a36c2f2…,
  `AgentTurnResultRow.swift` 9f284d9b7941a414…): `tool_call.rs` (what a tool call shows: title, target,
  icon, summary, the reading/acting/finished wording, file names and line counts), `live_parts.rs` (the
  streaming turn split into thinking, tool and answer parts, with a new phase closing the previous reading
  and a failure interrupting it), `turn_result.rs` (the files a turn produced, with QuickLook), and the
  transcript rows in `timeline.rs`. Checks: a Swift oracle compiled from the app's own
  `ToolCallPresentation.swift` runs 12,024 cases against `tool_call.rs`, 0 differences after fixes (the
  `NSString` descriptions of numbers and arrays that the app prints inside summaries). Mutations: 15
  mutants, 13 caught at first; the two survivors (an empty bare property list, an interrupted reading
  left hidden) are caught by tests added since. Snapshots: `agent-transcript`, `agent-transcript-light`.
  Deviations: no shimmer on the running row; QuickLook opens Apple's panel rather than an inline preview;
  file names sort with a collation close to, not identical to, Finder's; a missing file shows a « Fichier
  indisponible » overlay drawn by Rune. Left for lot 17: AgentImage, AgentPreview, AgentPreviewSteps,
  UIPreview and the inline HTMLPreview. Not verified: VoiceOver on the rows, QuickLook with a real
  agent turn.
- 2026-12-10, lot 14 (MCP and memories, after `MCPManager.swift` 59704a293112b288…, `MCPManagerView.swift`
  213344faf4c213fd…, `MCPConfiguration.swift` 7b5778ea19615b65…, `MCPPreferenceCheck.swift` a53306e650426fc1…,
  `Memories.swift` 91577156ea1dc747…, `MemorySettingsView.swift` 267aff4dc019d551…): `mcp.rs` (the servers
  file, its form and JSON views kept in step, private atomic saves, the Exa default, the headless check),
  `mcp_view.rs` (Settings › Connections), `memories.rs` (the store, the prompt block, « Mémoriser » and the
  Settings page). A turn sends `mcp_enabled` and its memories. Checks: two Swift oracles compiled from the
  app's own files, 4,000 memory cases and 6,028 MCP configuration cases, 0 differences each after fixing
  the bugs they found in the port (escaped slashes in saved JSON, whitespace trimming, the Exa server added
  to files it must leave alone). Mutations: 17 mutants, 15 caught at first, 1 skipped (pattern: « slashes »,
  covered by the exact-text test on `\/`); the two survivors are caught by tests added since
  (`memories_freeze_only_before_the_first_message`, and the Exa test now checks that version-2,
  array-server and versionless files are not rewritten). Snapshots: `mcp`, `mcp-light-en`, `remember`,
  `settings-connections`, `settings-conversations`. Deviations: `mcp_enabled` follows only the user's
  switch; « Mémoriser » is a modal sheet; confirmations are inline dialogs; the Inspector's MCP count is
  not wired; a project's tool permissions are kept in the workspace's `extra`; the headless check refuses
  under `dry_run`. Not verified: a real `mlxl3 mcp check`, a real `set_mcp` round trip with the engine,
  VoiceOver on the pages.
- 2026-12-11, lot 15 (Lab, benchmark card, comparison and Quantization Studio, after `LabUsage.swift`
  851947b7f3420424…, `LabUsagePeriod.swift` 0da60f8e10f93b9a…, `LabResponseMeasurements.swift`
  fe4e931739ef091e…, `LabWorkspaceView.swift` 543bec45c6f4a211…, `LabDetails.swift` df0b5654d7cf7a5f…,
  `LabImageUsageView.swift` 7d52022ba3ea7eb6…, `LabComparison.swift` 2fa83a6724ae7a37…,
  `LabComparisonView.swift` 1938cd3a13790b99…, `BenchmarkCard.swift` e3bb03ac4d4bf8ec…,
  `QuantizationStudio.swift` cd793104b89c855f…): `lab_usage.rs` and `lab_view.rs` (the ledger of
  generations per day and model, the periods, the hardware and image pages, the chart), `benchmark.rs`
  (the shareable card, rendered to PNG by the app's own binary in headless mode), `lab_compare.rs` (two
  models answer the same prompt one after the other, greedy, each in its own engine process started once
  the previous one has exited, with a watchdog for a silent engine) and `quantize.rs` (the
  `mlxl3-quantize` worker: probe, conversion with streamed progress and log, stop marking the job
  interrupted, add to library, publish to Hugging Face with the write token kept in the Keychain).
  Checks: two Swift oracles compiled from the app's own files, the Lab ledger and the benchmark card
  (6,000 cases, 0 differences after fixing the port: ICU's half-even rounding of the shortest decimal,
  a leading-dash engine version, a `+5 B` memory, grouping past 18 digits, and the sign of a negative
  value that rounds to zero, « -0 », found by a mutant). Unit and integration tests drive a fake bridge
  for the comparison (two runs, a process that dies before `ready`, two that die, a silent engine, Stop
  and leaving the Lab) and a fake worker for the Studio (probe, Simple and Expert requests, Flash Next's
  profile, a worker error, a stop, publishing with and without a saved token, a non-Hub address
  refused). Mutations, three runs: 29 mutants on the Lab, comparison and card (22 caught, 5 survived, 2 skipped
  for a pattern that matched nothing); 23 on the second run (the earlier misses with fixed patterns or new
  tests, plus the Studio: 18 caught, 4 survived, 1 skipped for a pattern that matched twice); the last 5
  (`wait on a dead process`, `q lines after stop`, `q log uncapped`, `q simple keeps expert`,
  `q host suffix`) all caught on the third run after the tests added for them. Snapshots: `lab`,
  `lab-today`, `lab-empty`, `lab-generations`, `lab-hardware`, `lab-images`, `lab-light-en`,
  `benchmark-card`, `lab-card`, `lab-compare`, `lab-compare-runs`, `lab-compare-done`,
  `lab-compare-empty`, `quantize`, `quantize-expert`, `quantize-running`, `quantize-done`,
  `quantize-confirm`, `quantize-light-en`. Deviations: the « Comparer les sites » sheet (WebKit) waits for
  lot 17; the image usage summary is computed synchronously; a Lab sample takes the configuration at
  completion; the chart's top corners are fully rounded; the PNG goes to the pasteboard as `public.png`
  only; the comparison's unavailability is a subset of Swift's checks, and under `dry_run` it does not
  check that model folders exist; the BPW slider is a 0.1 stepper; the token is stored with the legacy
  `SecKeychain*` calls (the item's access list is the default one, not SwiftUI's); confirmations are
  inline dialogs, not `NSAlert`. Not verified: a real conversion and a real publish (no worker in this
  checkout; no GPU run), a comparison with real models, VoiceOver on these pages.

- 2026-12-11, lot 16 (deep links, managed engines, completion notifications, menus and menu bar,
  updates, after `HubDeepLink.swift` b106b57cd17693f3…, `EngineRuntimeStore.swift` bfccbb1efa585c63…,
  `CompletionNotifications.swift` 358e37255b7b3a52…, `MenuBarPanel.swift` a73f4a28d6356969…,
  `AppDelegate.swift` 47929c190cf51f24…, `UpdateManager.swift` ef014215f27be604…,
  `SidebarUpdateBadge.swift` 7789616535068b92…, `MLXL3StudioApp.swift` 1b412bb732d2c20c…,
  `ModelLibrary.swift` 12bd730ba2cdc441…, `StudioModes.swift` 338b9d92256fc5b3…,
  `AppSettingsView.swift` 58ab58686f5bc84a…): `deep_link.rs` (`mlxl3://models/download` links open
  the repository in Models › Hub, wait for a running Lab comparison, and say why a link or an
  unsupported repository is refused; nothing downloads before the user's click), `engine_store.rs`
  (the managed engines under `Engines/`: manifest and pointer checks, SHA-256 of every file,
  `runtime-info`, a newer engine used over the bundled one, staging and publishing an archive,
  pruning; a managed engine that cannot be executed, or that answers `ready` on another bridge
  protocol, is disabled and the model loads again with the bundled engine, as `MLXL3Bridge` does), `notify.rs` (a notification when a complete reply finishes in the
  background, after macOS allows it), `menus.rs` (File › New conversation ⌘N and Restore deleted
  conversation, Settings… ⌘,, View › Agent/Decision/Server/Lab ⌘1–⌘4, Window › Generate an image, the
  menu bar item with the engine state, model, last speeds and memory, Open/Unload/Quit, and the
  quit hook that stops downloads, conversions, servers and the bridge and saves the history) and
  `updater.rs` (GitHub releases of the app and the engine on the stable or beta channel, download
  with progress and a verified cache, SHA-256 against the release digest, the app's own installer
  script run detached after the DMG's app is validated, the engine installed and the model
  reloaded, the installer's failure record shown once; the Settings › Updates page and the
  sidebar badge). Checks: a Swift oracle compiled from `UpdateManager.swift`'s own types
  (`SemanticVersion`, `EngineReleaseIdentity`, `selectRelease`, `trustedURL`, `validDigest`,
  `UpdateInstallFailure`): 6,120 cases, 0 differences after two fixes it found
  (`String.range(of:options: .regularExpression)` anchors `$` at the very end, not before a final
  newline; `URL.path` drops every trailing slash, decoded ones too); a second one compiled from
  `HubDeepLink.swift` checks the link parser (6,057 cases, 0 differences). Unit and integration tests drive a fake GitHub transport
  (check, download, cache reuse, a checksum mismatch, a GitHub failure, an engine release, a channel
  switch, a stale answer, progress, installing outside a bundle, a read-only folder, a tampered
  DMG), real engine folders in a temporary directory (a verified newer engine, tampering, disabling,
  a mismatching `runtime-info`, publishing and pruning), a fake notification client, and the
  state for links, menus, the menu bar and the restore; the installer script parses with
  `zsh -n`; helper processes are bounded (time, output). Mutations, four runs: 36 mutants on the updater, managed engines, links, menus and notifications (31 caught,
  4 survived, 1 skipped for a pattern that matched four times); the 5 again after new tests (`last max`, `reject
  other`, `link under settings`, `agent replacement discarded`, and `channel keeps latest` with a unique pattern), all
  caught; 4 on the managed engine's quarantine, wired after the first run (3 caught; `quarantine after ready`
  survived), and that one caught after a test of an engine that says `ready` before a bad line. Snapshots:
  `settings-updates`, `settings-updates-ready`, `update-badge` (the sidebar's badge),
  `settings-updates-downloading`, `settings-updates-failed`, `models-link`. Deviations: the menu
  bar item is a native menu (state, model, speeds and memory as disabled rows; Open, Unload, Quit),
  not the aurora panel with its memory bar; menu names are Rune's (File, View, Window); the View
  menu has ⌘1–⌘4 for the four modes while the window's own keys still cover ⌘1–⌘3; restoring a
  conversation does not restore a per-conversation text draft (Rune keeps one draft); the
  « Decoding » error text is Foundation's generic one; `hdiutil`'s plist is read with a pattern;
  updates are never checked or downloaded outside an app bundle (a development run never reads or
  removes the installer's failure record); notifications do not wait for queued agent guidance
  (that comes with the agent runtime, lot 17); the Dock icon comes with packaging (lot 18). Not
  verified: a real update installed over an app (needs the lot 18 bundle, which must keep the
  executable name `MLXL3Studio`, the bundle id `io.mlxl3.desktop`, `runtime/engine.json` and the
  `mlxl3` URL scheme), a real GitHub request from this build, a notification shown by macOS, a
  link opened from a browser, VoiceOver on these pages.

- 2026-12-11, lot 17 (agent runtime and web previews, after `PiAgent.swift` 337bbc8b5317ffb2…,
  `PiScreenshot.swift` 65f6278a35c59321…, `AgentPreview.swift` ff48d8b37539a21c…,
  `AgentPreviewSteps.swift` 566fcce95eb2b958…, `AgentImage.swift` 19dd8eda60d92c99…,
  `StudioModel.swift` 1e1682fc3fff432c…, `MLXL3Bridge.swift` 71b295c5b785b1f6…,
  `HTMLPreview.swift` 8cd9237227f92375…, `MarkdownResponseView.swift` 2768049b226c86af…,
  `CodeFullscreen.swift` 8bcb483810186658…, `LabComparison.swift` 2fa83a6724ae7a37…,
  `LabComparisonView.swift` 1938cd3a13790b99…, `AppDelegate.swift` 47929c190cf51f24…): `pi.rs`
  (Agent mode as the app runs it: the model is served by `mlxl3 serve` on a free loopback port with
  a key on standard input, with its MTP head first and again without it when that fails; its
  `/v1/capabilities` become the ready engine; pi starts in RPC mode with the app's `models.json`
  and `settings.json`, the session per task, offline, the thinking level and, for a model that
  reads images, the screenshot extension; pi's records become the bridge's events, joined every
  50 ms; Stop sends `abort` and cancels by force after 5 s; extension dialogs are cancelled; a
  crash ends the turn with the last 1,500 characters pi wrote; a server that dies fails the
  engine), `pi_screenshot.rs` (the extension, installed once), the app's `--agent-screenshot`
  helper (AgentPreview, AgentPreviewSteps and AgentImage compiled in by build.rs; the executable
  answers one JSON line and exits), the native Qwen profile variable on the bridge and on the Agent
  model server, and `html_page.rs` (a reply's complete HTML block gets Code / Aperçu and runs in
  the app's sandboxed WebKit page, in the block or in full screen; the Lab's « Comparer les
  sites » sheet shows both answers' pages at desktop or phone width; the bundle's Dock icon is set
  as `AppDelegate` does). Fixed on the way: sending while no model was loaded ended the turn it
  had just started (the load now runs under the pending send). Checks: a Swift oracle compiled
  from `PiAgent.swift`'s own translator, buffer, configuration and capability code (5,000 turns,
  800 configurations, 600 version sorts: 6,400 cases, 0 differences after the fixes it found:
  `JSONSerialization` casts — a boolean is an `Int`, `0`/`1` are `Bool`s, a list with one
  non-string is no `[String]` —, a call without id or name, and the 20,000-character cap counted
  in grapheme clusters); a second one compiled from `HTMLPreview.isDocument` and `canRun`
  (3,000 cases, 0 differences after two fixes it found: `.whitespacesAndNewlines` also trims
  U+200B, and Swift skips and compares whole grapheme clusters, so a space carrying a combining
  accent is white space and `<html ` followed by one is no match); tests drive a fake `mlxl3 serve` and a fake pi (a turn with a
  tool, a refused prompt, a crash and a long crash, Stop, a pi that never answers Stop, an MTP
  head that fails, capabilities that cannot be read, a server that exits, a dry run, ejecting),
  throwaway defaults domains, the screenshot extension against the Swift literal, and the page
  state (blocks, full screen, conversation change, stale page reports, the Lab's two pages);
  a real `--agent-screenshot` run on a test page returned `ok: true` and a 960 × 640 PNG.
  Mutations, three runs: 35 mutants on the translator, the session and the wiring (24 caught,
  11 survived); 10 of them again after new tests (9 caught; `mcp with pi` is equivalent: the
  bridge is gone while pi serves the model, so `mcp_update` returns at once); 16 mutants on `html_page.rs`, the
  block state and the Lab's page (13 caught; `backtick info` and `any block to fullscreen` survived
  weak tests, and `first fragment over page` survived a test that copied the computation instead of
  calling it — now `html_page::page_of`, also asserted by the Lab's integration test against its
  fake engine); those 3 and a new `lab page not kept` again, all caught. Snapshots:
  `code-preview` (a reply's HTML block on « Aperçu »), `lab-sites` (the Lab's sheet); the pages themselves are blank in a snapshot, which has no window for WebKit. Deviations: the bridge's own agent tools
  (AgentSandbox, AgentJavaScript, AgentTools, AgentNetwork) are not ported — they only run when pi
  is missing, and every packaged app carries pi; the other helper modes (`--agent-command`,
  `--agent-js`, `--agent-preview`, `--agent-tools`, `--agent-image`) belong to that path; one reply
  page runs at a time (the block that asked last); the full-screen view is an overlay, made a Rune modal so the reply page under it (a native view,
  drawn above Rune's layer) is hidden while it is open, as the Lab's sheet is; the Lab
  sheet's format switch is two buttons, not a segmented picker; UIPreview (the SwiftUI app's QA
  fixture) is replaced by Rune's demo scenes. Not verified: a real pi binary against a real served
  model on the GPU, a reply page and the Lab's pages in a real window (the inline page passes no
  workspace file and the Lab zooms its pages: new calls into the same WebKit code as the studio's
  page, which lot 12 checked in a window), a page loading CDN imports, VoiceOver on these views.

- 2026-12-11, lot 18 (packaging, CI and release notes, after `scripts/build-macos-app.sh`
  cd0cee3df1a400d9…, `scripts/build-macos-dmg.sh`, `apps/MLXL3Studio/Resources/Info.plist`
  3f053c8fef6a02e4…, `.github/workflows/desktop.yml`): `scripts/build-rune-app.sh` builds the
  Rune binary in release and bundles it as the SwiftUI app is bundled — the same `Info.plist`
  (identifier `io.mlxl3.desktop`, executable `MLXL3Studio`, the `mlxl3` URL scheme, the
  microphone and speech usage strings, version and build), the engine runtime with its
  `engine.json`, the converter, the Image21 worker, pi from `fetch-pi.sh`, the licenses and
  notices, `build-info.json` and the `MLXL3DockV2.icns` Dock icon (also set at launch, as
  `AppDelegate` does) — into `dist/rune/`, never over `dist/MLXL3 Desktop.app`; it signs ad hoc,
  verifies the signature, and checks that the bundle answers as the app (identifier and
  executable read back, `mlxl3 list --json`, `pi --version`, and the app's own
  `--agent-screenshot` helper answering a bad step with its JSON error, compared decoded: like the
  SwiftUI app's, it serialises a Swift dictionary, whose key order changes per process — the first
  check compared the string, passed once and failed on the next run). The release build keeps line
  tables (`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`) so the dSYM has symbols; `strip -x`
  keeps them out of the shipped binary.
  `scripts/build-rune-dmg.sh` makes `MLXL3-Desktop-v<version>-b<build>-Apple-Silicon-Rune.dmg`
  and runs `hdiutil verify`. `.github/workflows/rune-desktop.yml` builds and runs the Rune
  tests on pull requests and pushes to `main` that touch the Rune app, the SwiftUI sources it
  compiles, or these scripts (Xcode 27 runner, the pinned Rust toolchain, `--locked`, no
  credential), and parses both scripts with `zsh -n`. English release notes are drafted in
  `docs/releases/desktop/release-rune-preview-draft.md`, marked unreleased, with every artifact
  field « not built ». Checks: the script ran end to end in a throwaway mirror of this worktree (the main checkout's
  built engine runtime, its `engine.json` rewritten by this checkout's `package_engine.py` because
  that runtime predates the `notices` field, and stand-ins for pi and the converter): bundle 253 MB,
  executable 47 MB, ad hoc signature verified, every bundle check passed; the bundle-check reply
  test accepts both key orders and rejects `{"ok":true}`, non-JSON and an empty reply, also under
  `PYTHONOPTIMIZE`; `zsh -n` on both scripts; `pytest tests/test_workflows.py` 29 passed with the
  new workflow registered (daily run, equal push and pull request path filters). dsymutil warns
  that two assembly objects (psm, blake3) have no debug map: those functions stay unsymbolicated.
  Suite after lots 17 and 18: 261 passed, 28 ignored (Swift oracles and GPU tests, run on demand).
  One full run failed `image::tests::installs_resume_and_verify` (the reinstall after the stray
  staged file is removed, `src/image_tests.rs:587`); its error message was not captured, the test
  passed alone 5 times and the suite passed 36 times after it (11 `cargo test` runs, 25 direct
  runs of the test binary). Open: an intermittent failure of unknown cause, not fixed. Not verified: a full build with a freshly built
  engine and converter and the pinned pi download (the check used the main checkout's engine
  runtime and stand-ins for pi and the converter), the DMG script end to end, the workflow on
  GitHub's runner (no push), an update installed from the SwiftUI app onto this bundle.
- 2026-12-11, lot 19 (remaining partial rows). **ConversationStore**: the packaged app
  (`<x>.app/Contents/MacOS/MLXL3Studio`) now reads and writes the SwiftUI app's own
  `conversations.json`; development runs keep `io.mlxl3.rune-prototype` and import the SwiftUI
  history once, as before. `store::validate` checks what `ConversationStore` refuses (unique
  conversation and message IDs as UUIDs, roles, `labUsage`, drafts, projects, profiles, documents
  and their limits) on load and on save; `store::save` skips a rewrite when the digest is unchanged
  and the file is still the one it wrote (inode, size, mtime), decodes a file it did not write
  before replacing it (an unreadable history is never overwritten: « Échec de sauvegarde » and the
  file stays), and keeps the previous file as `conversations.json.backup` (hard link through a
  staged name, else a copy). Drafts are per conversation (`drafts` with the Swift limits: 64 KiB of
  text, 8 attachments, 128 drafts, 16 MiB; a draft over them is left out with a warning, never
  cut), swapped on selection, kept through delete and undo. **Settings export/import**: export
  writes the workspace with its drafts through `NSSavePanel`; import merges as
  `StudioModel.importConversations` (new conversations first, unknown drafts, projects, profiles,
  documents and memories appended), validates, then saves at once; refused while generating.
  **Projects** (`WorkspaceManagerView`): Projets (active project, new, name, instructions, profile on
  opening, remove), Documents (files or folder imported off the main thread — 4000 entries, hidden
  files and links skipped, the same file with the same text skipped, 128 documents and 16 MiB —
  `n / 128`, passage search, passage sheet) and Profils (save the current model, context,
  instruction, sampling and JSON schema; apply with the Swift range checks, which also turns MTP
  and DFlash off; delete, which frees the projects using it). `chooseProject` opens the project's
  latest task and applies its profile. A question in a project carries the passages
  `DocumentSearch` finds (stored as `sources` on the question and the reply) inside
  `<document_excerpts>`, and the bridge's system message now holds the project instructions (pi
  already had them) and, when there are passages, the citation rule. Answers show the source
  chips; a `mlxl3-source://ID` link opens that passage, http(s) links open in the browser, other
  links do nothing (before lot 19 chat links were not clickable). **Fonts**: all bundled styles are
  loaded and monospaced text uses `StudioFonts.style(for:)`'s heavier step.
  Deviations: the passage sheet shows the saved text only (no PDF page view); the passage search
  for a question runs on the main thread when the message is sent (Swift: a cached background
  worker) — at the 16 MiB library limit this can pause the send; the project's `allowedTools` are
  kept but not edited (the SwiftUI page does not edit them either).
  Checks: `DocumentSearch` against the Swift oracle (`WorkspaceFeatures.swift` lines 26–127
  compiled as is, 2500 generated cases: words, passages, search, context): 2495 identical; the 5
  others differ only in `words` for a combining accent after a Roman numeral or a CJK ideograph
  (Foundation keeps the accent, Rune drops it). Getting there needed full Unicode case folding
  (a table from `CaseFolding.txt` via Python's `casefold`, Unicode 13), passage lengths counted on
  the joined string (`\r` then `\n`, a letter then a combining accent), and Foundation's line
  split (`\n` with a combining mark does not end a line, `\r\n` does). No Swift oracle for
  `validate` (`ConversationStore` pulls in too much of the app); its cases are tests written from
  the Swift source. New tests: `store_tests` (5), `drafts_tests` (6), `history_tests` (3),
  `documents_tests` (3 + the ignored oracle), `projects_tests` (7). Full suite: 286 passed, 0
  failed, 29 ignored. Mutations (each reverted after): 6 of 6 killed by `projects::`/`documents::` — eight-passage cap, PDF-only page markers, profile range check, a removed project's documents, the citation rule in the system message, the already-imported skip. Snapshots of the three tabs (`--scene projects`,
  `projects-documents`, `projects-profiles`) looked at. **Math** (after the user's go-ahead to
  download `wasmi` 1.1.0 and `wasmparser` 0.239.0 from crates.io): `rune-kit`'s `math` feature
  (ratex compiled to wasm, run in `wasmi` with fuel and memory caps on a background worker) renders
  inline `$…$` and `\(…\)` and display `$$…$$`, ```` ```math ```` and ```` ```latex ```` blocks
  in answers; prices (`$5`) and shell variables stay text, broken TeX shows its source. The chat's
  row memo now takes `math::version` and builds rows under `math::collect`, and the frame loop
  commits when `math::Client::changed()`: without it the formulas stayed as source (seen on the
  first snapshot). Checked on the `math` scene's snapshot; suite 287 passed, 0 failed, 29
  ignored. Deviations: Swift's 4096-character limit per formula and its SwiftMath fonts are
  Rune's own (ratex KaTeX fonts); the binary grows to 88 MB (debug). Not
  verified: a real import through `NSOpenPanel`, a real generation with passages through the
  bridge and pi, the packaged app on the real history (tests and scenes never touch it).
