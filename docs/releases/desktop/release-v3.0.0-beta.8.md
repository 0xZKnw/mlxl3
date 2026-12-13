# Trellis Desktop 3.0.0 Beta 8 · build 127

Prerelease for Apple Silicon and Windows x64. Trellis now helps you recover your workspace, saves drafts before you send your first message and jumps to matching passages with **⌘K**. The stable channel remains on MLXL3 Desktop 2.5.20.

## Recover a workspace

- Before first replacing an existing readable history, Trellis keeps a separate initial snapshot. It also keeps the previous save. Upgrading from an earlier beta preserves the history present at upgrade time. It cannot reconstruct a lost v2 history.
- Open **Settings → Conversations → Recover history**. Review dates, conversation, project and draft counts and choose a local copy or an exported workspace. Choose **Restore and quit**, then reopen Trellis. Regular import still adds missing conversations.
- Trellis checks both files again before restoring and refuses to replace a newer schema. A damaged history is archived before replacement. The restore operation covers the workspace file. Back up external folders separately. See the [migration guide](https://github.com/0xZKnw/mlxl3/blob/043346ed8ae91274ad4db6065b73090d8b64cb40/docs/desktop/trellis-v3.md).
- Unsent home drafts and supported attachments now survive a relaunch. Drafts share a budget of 128 entries and 16 MiB, with up to 64 KiB of text per draft. Save oversized text separately before quitting.

## Search and reliability

- Press **⌘K** to see highlighted excerpts in messages and imported documents. Open a matching message in a long conversation or jump to the precise document passage. Search ignores accents and case. It shows one result per matching message and up to 100 results overall.
- The updater now checks the actual save outcome before starting installation and again before restart. It also guards against a second click while preparing the installer. An unsaved draft or a failed write blocks restart.
- Extra space below long drafts keeps the caret in view with attachments in a small window. Workspace writes use a private temporary file, synchronize its contents and then replace the destination.
- The bundled pi Agent retains its existing access. Its commands can affect files outside the selected folder and delete files without confirmation. Keep backups. Experimental PR #298 remains excluded.

## Installation and compatibility

- Back up your work before testing the beta. On Mac, open the verified DMG and drag Trellis Desktop to Applications. Use the beta channel for prerelease updates.
- Windows x64 uses the separate Tauri app and ExLlamaV3 backend. Download the x64 setup executable and check its SHA-256 before running it. The Rune and MLX changes above apply to macOS.
- Apple Silicon with macOS 26.2 or newer. Ad-hoc signing, without Apple notarization. Source `7a1fa11cbc9cc0746bfff034de8922139e1d91f6`. The engine, converter and pi were reused from the Beta 7 build.
- `MLXL3Studio` · SHA-256 `e94d727bc89d20a20e2ff90b822fb43974dbab60d8ad631779e280629dac8c02`. Engine 2.0.65 reports `03b3c6fb2aac-dirty` with SHA-256 `ff1e8a73455151a073af1fc04f3c2934bd20ff175acf8c87f1e8954fb0ca8b9f`, matching the Beta 7 engine. MLX 0.32.2 and pi 1.8.0.

## Downloads

- [MLXL3-Desktop-v3.0.0-beta.8-b127-Apple-Silicon.dmg](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.8/MLXL3-Desktop-v3.0.0-beta.8-b127-Apple-Silicon.dmg) · 164,493,076 bytes · SHA-256 `752826e4ca726adef12ee68414830f0830b82a287877ca67542b3faea5647c86`.
- [MLXL3-Desktop-v3.0.0-beta.8-b127-Apple-Silicon.dmg.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.8/MLXL3-Desktop-v3.0.0-beta.8-b127-Apple-Silicon.dmg.sha256) · 117 bytes · SHA-256 `d39ae5875c8d92cc7556e377a552f7a7c0d10ef6ed7dc34003db2e6f8741f92b`.
- [MLXL3-Desktop-v3.0.0-beta.8-Windows-x64-setup.exe](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.8/MLXL3-Desktop-v3.0.0-beta.8-Windows-x64-setup.exe) · 26,014,214 bytes · SHA-256 `d1307a426bf9e79353e20db142c44da9a7b5aa75df72e45fa3c8fb882723b534`.
- [MLXL3-Desktop-v3.0.0-beta.8-Windows-x64-setup.exe.sha256](https://github.com/0xZKnw/mlxl3/releases/download/v3.0.0-beta.8/MLXL3-Desktop-v3.0.0-beta.8-Windows-x64-setup.exe.sha256) · 115 bytes · SHA-256 `025ca9177372ae3d2d532ebc2fab6d52bcc2e25fb3b2680a65afc5ae48f2781d`.

## Verification and limits

- The [Windows build and upload](https://github.com/0xZKnw/mlxl3/actions/runs/49045537408) passed. All four downloads matched the published sizes and SHA-256 digests. Both checksum files verified the corresponding installers. The downloaded DMG also passed hdiutil verification.
- Rune passed 329 tests. The default serial run ignored 31 opt-in tests. The suite includes temporary histories, malformed and changed files, a future schema, a simulated failed save, a 200-message conversation and navigation to a second document match. Rustfmt, Clippy with warnings denied and the test-target type check passed.
- Kani 0.68.0 verified draft count and byte limits and the checked end of a search range at unwind 4, with 67 successful checks and four coverage goals reached. This does not prove Unicode normalization, filesystem operations, concurrent writes or GPU execution. The local CI workflow includes the new harness. The Rune checks ran locally. The release event does not trigger the Rune test workflow.
- The starter recommendation test checked nine simulated RAM sizes with and without memory pressure, including 8, 16 and 24 GiB. It checked the selected catalogue identifier and pinned revision. These tests do not establish that the models load on 8 or 16 GiB machines. Windows sources are unchanged from Beta 7. A real Windows GPU test remains outstanding.
- Both packaged Agent checks passed on an Apple M5 with 24 GiB, in separate runs. Qwen4 35B A3B EXL3 Mia v2 12GB edited a temporary Python file and restored its exact contents while preserving a neighboring file. The conversation test initially timed out twice during other work on the Mac, once with MTP on and once with it off. A later run completed in 51.09 seconds with the same binaries and 150-second limit per phase. The cause of the earlier timeouts remains uncertain.
- In the successful conversation run, the follow-up reused 6,656 of 7,009 prompt tokens with MTP off and 6,656 of 7,017 with MTP depth one. Time to first token was 1.759 s and 1.664 s respectively. Each mode ran one two-turn conversation with a 262,144-token context, temperature 1, top-p 0.95 and top-k 20. This checks context reuse. A single run with different response lengths cannot establish a speed advantage.
- The mounted package passed checksum, architecture, strict code signature and four engine manifest checks. A temporary copy of Beta 7 successfully upgraded to Beta 8. A separate simulated launch failure restored the exact prior executable. This test substituted a background render for LaunchServices. A normal user installation and a full v2 migration remain untested. The build reported two missing debug objects for psm and blake3, which may affect crash reports. The current disk image creation command emitted a deprecation warning.
- The [experiment log](https://github.com/0xZKnw/mlxl3/blob/043346ed8ae91274ad4db6065b73090d8b64cb40/opti.md) includes test conditions, failures and follow-up checks.

## Acknowledgements

Thanks to [0xZKnw](https://github.com/0xZKnw) for maintaining Trellis Desktop, [Lucas Bauduin](https://github.com/HENK0O) for the Qwen4 work in the reused engine, [Anomaly](https://github.com/anomalyco/rune) for Rune's text highlights and virtual lists, and [Mia-AiLab](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB) for the Qwen4 checkpoint.
