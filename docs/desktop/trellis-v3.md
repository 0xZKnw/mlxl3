# Moving from MLXL3 2 to Trellis 3

Trellis 3 for Apple Silicon uses Rune. It needs macOS 26.2 or later. The macOS build uses an ad-hoc signature and has no Apple notarization. Windows still uses the separate Tauri app and its ExLlamaV3 backend.

## Models and downloads

### Choosing a model

Open Models to review a variant before download. Trellis compares the reported size with space on the model volume. Resuming a download takes retained bytes into account. If there is too little space, free up space and retry. A missing size or unknown architecture leaves the assessment incomplete. Only the engine can inspect the downloaded tensors.

The selector uses the catalog rate when available. For example, **Qwen4 35B A3B · 2 bpw** identifies the nominal quantization. The measured mean across weights can differ. The model directory, registry identifier, installed files and saved settings keep their original names.

![Trellis model picker showing Qwen4 35B A3B at 2 bpw in an 820-point window](assets/trellis-beta13-model-selector.png)

Temperature, top K, top P, repetition and presence penalties follow the selected installation. Use the generation inspector to change them. Project settings can override the model settings. Open Lab for the existing per-model activity and speed history.

### Continuing work

When context fills up, choose **Prepare summary** with an empty composer. Review the Plan prompt before sending. Sending the suggested prompt unchanged makes the completed summary available as a draft for a new task. Check it before continuing. The original conversation remains in history.

Trellis saves the question before dispatch and checkpoints the streaming response. After an unexpected exit, the last interrupted task opens with its saved text. Recent unsaved tokens can be missing. Review any changes in the working folder before resuming. Trellis does not automatically retry commands or undo file changes.

### Recovering space and diagnosing problems

Review partial downloads and possible duplicates in Storage. Matching sizes and labels are hints. Check the paths before removing anything. Folders with a model configuration outside the registry can be revealed in Finder for inspection. Trellis leaves them in place.

Activity shows a suggested action for a failed load. The diagnostic summary includes platform, memory pressure, engine status, context limit and a failure category. It excludes prompts, model paths and raw errors. Review any additional logs or screenshots separately before sharing them.

## Navigate Trellis on macOS

- Press **⌥⇧Space** while Trellis is running to search, open Activity or prepare a draft. The panel never sends a message. If the Agent composer is busy, already contains a draft or has attachments, the draft action opens search instead. Turn the shortcut off in **Settings → General** and relaunch.
- Select **Plan** in the Agent menu or Tools to ask for a plan without giving the model tools for that turn. A new follow-up uses Agent again. Editing or regenerating the Plan question retains its mode. You can also resume an interrupted plan.
- In **Projects**, add one note per line. Trellis selects up to three notes from the conversation’s project using shared words. Notes over 1,024 bytes are skipped. These are explicit project instructions, independent of the general memory setting.
- **⌘⇧J** opens Activity. Memory pressure appears here without moving the conversation. Stop a running operation, pause a model download or resume a partial one. Enable background notifications here. Copy a local diagnostic report to the clipboard when needed. It omits prompts, paths, model names and error text. Trellis does not upload the report.
- Under memory pressure, use **Reduce** when available. It applies the Battery preset, reloads the model with a smaller context, disables MTP and sets memory saver and a one-minute idle timeout. In **Settings → General**, automatic MTP calibration runs on compatible idle configurations. Activity offers manual calibration for supported MTP or DFlash configurations.
- Preview complete Markdown, JSON, CSV and TSV code blocks up to 64 KiB. Markdown supports basic headings and list items. Simple tables with two columns and non-negative numbers in the second column include a collapsible chart. Complex CSV falls back to text.
- In **Lab → Compare**, review speed and reported memory when available. Mark your preferred answer for the current pair. The vote is local to this comparison.

- **Resume** on the home screen opens the most recently active Agent task with messages in the current project. A pencil in the sidebar marks a draft in another task. Start a new task with **⌘N** to clear the sidebar filter and go back to your home draft.
- Press **⌘K** with an empty query to jump to projects, settings, models, Lab, Decision, the local server, MCP servers or image generation on a supported Mac. With a query, matching workspace items come first. The list includes at most 100 results.
- In compact Agent windows, open **Generation settings** at the top right for available MTP and DFlash controls. The inspector appears over the conversation below 1,280 points and beside it in wider windows.
- New installations start in **Woodcut** (**Estampe** in French). If you already picked a style, switch under **Settings → Appearance**. Use the sidebar button below the logo to show the full task list. The clock icon opens recent tasks. The **Agent** menu beside the microphone switches modes and manages MCP tools. To unload a model, open the model menu in the toolbar.
- Woodcut draws a mountain landscape on the home screen. The orange sun appears from 06:00 to 20:00 local time, with a crescent at night. No location access is required. **Reduce Motion** in macOS freezes the water and hides the animated backgrounds of the other styles. Graphite, Minimal and both Aurora styles remain available. The retired Iris preset loads as Neutral. Custom hex colours remain available.

## Move a workspace

1. Finish active tasks, export your conversations and quit Desktop. Back up your projects and the Desktop data directory in `~/Library/Application Support/io.mlxl3.desktop`. A conversation export does not contain every working file.
2. Install manually once the [stable release](https://github.com/0xZKnw/trellis/releases/latest) shows version 3. MLXL3 2 and Trellis previews through Beta 16 validate the previous GitHub path and can miss the update after the rename.
   - **Homebrew** users can run `brew update` and `brew upgrade --cask --greedy 0xzknw/mlxl3/mlxl3-desktop` once the [cask](https://github.com/0xZKnw/homebrew-mlxl3/blob/main/Casks/mlxl3-desktop.rb) lists 3.0.0 or later.
   - **Manual installs** can use the Apple Silicon DMG from [Releases](https://github.com/0xZKnw/trellis/releases). Compare its SHA-256 with the release, then drag Trellis Desktop into Applications. If the old updater reported code 23, use this method too.
3. Open Trellis Desktop. Its local history, models and preferences use the existing identifiers. Open a previous task from the sidebar and check your draft, source folder and selected model. Keep only one version running at a time.
4. To go back, quit Trellis before reopening the previous app. Restore the data backup if necessary. Desktop keeps the last readable history as `conversations.json.backup` at each save. It is a rolling copy, not a permanent migration snapshot.

## Recover history

Open **Settings → Conversations → Recover history → View copies**. Trellis also offers recovery at startup when the history is unreadable or missing and a copy is available. If a newer app wrote the file, use that version or a later one. Trellis will refuse to replace a newer schema.

- **Previous save** is the rolling backup. **First v3 backup** stores the history found before this version first replaces an existing readable file. If you already used an earlier v3 beta, this may contain data from that beta. It cannot reconstruct an older v2 history.
- **Other file** lets you select an exported workspace. Check the date and counts for conversations, projects and drafts. **Import a backup** remains a separate action that adds conversations missing from the current workspace.
- Select a copy and press **Restore and quit**. Reopen Trellis. Restoring replaces the workspace, including drafts. It leaves project folders and installed models untouched. Keep a separate copy of external folders, project files and attachments.
- Trellis rechecks the selected file and current history before writing. It keeps a readable workspace as an undo copy, or archives a damaged original beside the history with a `.damaged-…` suffix. If the file changed during preview, cancel and reopen recovery.

A draft on the home screen now survives relaunch, including its supported attachments. Text is limited to 64 KiB per draft. Home and conversation drafts share the limit of 128 drafts and 16 MiB. If a draft is too large to save, copy it elsewhere before quitting. The updater blocks a restart when saving fails or a draft is omitted.

## Start a task

With no tasks or installed chat models, the Beta 7 welcome page shows the Mac's chip, installed memory and a suggested model. **View model** opens the pinned model page. It does not start a download. **More models** opens the model library to browse other options or import an existing folder. Drafts are preserved while you choose.

| Installed memory | Suggested starting point |
| --- | --- |
| Unknown or below 12 GiB | LFM3 1.7B, 4 bpw |
| 12 to under 24 GiB | LFM3 1.7B, 8 bpw |
| 24 GiB or more | Qwen4 35B A3B, Mia v2 12GB |

Elevated memory pressure selects the smallest option. These are starting points. Check the estimated cache and disk space on the model page. The catalogue does not predict speed from RAM.

Press **⌘K** to open global search. An empty field lists commands. Type part of a task title, message, project name, imported filename or document, memory or installed chat model. Case and accents are ignored. Use **↑** and **↓** to select a result and **Return** to open it. **Escape** or a second **⌘K** closes the dialog without changing pages. Search stays local and does not scan arbitrary folders. Navigation is paused during generation, while the server holds a model or while Studio has unsaved changes.

From Beta 8 onward, matches in message text and imported files show highlighted excerpts with project names when available. Choose a message to jump to it even in a long conversation. Imported documents can have multiple results, each pointing to a specific passage. The first 100 results are displayed. Refine the query to narrow them down.

## Protect your work

The Agent records file versions before and after each pi turn. In Agent Studio, choose an older version to compare it or restore a single file. Files larger than 2 MiB, excluded paths and files beyond the 4,000-file or 64 MiB snapshot limits may be absent. Keep independent backups.

A branch of a private task starts at the saved file revision. Older tasks may have no checkpoint for the requested message. Tasks connected directly to a folder continue to share that folder. Restoring there changes real files.

Opening a task that was streaming when the app quit offers to prepare a continuation. Review the draft and files before sending. Trellis does not repeat interrupted commands automatically.

## Runtime settings

Open the context menu and choose **Presets** to apply a profile. This may reload the model. Context and MTP are saved per model. The idle timeout and memory saver are app preferences.

| Profile | Context target | Built-in MTP when eligible | Idle unload | Memory saver when supported |
| --- | ---: | --- | ---: | --- |
| Battery | 4,096 | Off | 1 min | On |
| Balanced | 8,192 | On | 5 min | Off |
| Performance | 32,768 | On | 15 min | Off |

The choice respects the model maximum and available context estimates. It samples memory pressure when selected. Elevated pressure limits the target to 4,096 and disables MTP. A preset that cannot hold the current usage is unavailable. The Agent server uses depth one. The chat bridge can tune compatible heads and retain its measured selection.

During long prompts, supported engines report token counts. A remaining-time estimate needs two advancing samples from the same prefill. The first count can include cached tokens. Loading phases without counters remain indeterminate.
