# Moving from MLXL3 2 to Trellis 3

Trellis 3 for Apple Silicon uses Rune. It needs macOS 26.2 or later. The macOS build uses an ad-hoc signature and has no Apple notarization. Windows still uses the separate Tauri app and its ExLlamaV3 backend.

## Move a workspace

1. Finish active tasks, export your conversations and quit Desktop. Back up your projects and the Desktop data directory in `~/Library/Application Support/io.mlxl3.desktop`. A conversation export does not contain every working file.
2. Get the Mac DMG from the [release list](https://github.com/0xZKnw/mlxl3/releases) and check the SHA-256 against the release. A beta may require choosing the beta channel. If an earlier updater reports code 23, quit Desktop and use the verified DMG.
3. Open Trellis Desktop. Its local history, models and preferences use the existing identifiers. Open a previous task from the sidebar and check your draft, source folder and selected model. Keep only one version running at a time.
4. To go back, quit Trellis before reopening the previous app. Restore the data backup if necessary. Desktop keeps the last readable history as `conversations.json.backup` at each save. It is a rolling copy, not a permanent migration snapshot.

## Start a task

When the library is empty, the Mac app suggests pinned variants based on installed memory. Smaller Macs get a vision option instead of a large model. These are starting points. Check the estimated cache and disk space on the model page before downloading. The catalogue does not predict speed from RAM.

Use **⌘K** to search tasks across projects, project names, imported filenames, memories, installed chat models and commands. Press Return for the first result or Escape to clear. The search stays local.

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
