# Desktop resources

`Info.plist` describes the app; `AppIcon.png`, `AppDockIcon.png`, and `LogoDark.png` provide its visual identity. `marked.umd.js` and `marked.LICENSE` support Markdown rendering. Both scripts also copy the project `LICENSE` (GPL-3.0-or-later), `THIRD_PARTY_NOTICES.md` and `LICENSES/` into the bundle; Settings shows the license notice and links to them. The [build-macos-app.sh](../../../scripts/build-macos-app.sh) and [build-desktop-test.sh](../../../scripts/build-desktop-test.sh) scripts select which files to bundle.
