#!/bin/zsh
# MLXL3 Desktop with the Rune interface (apps/MLXL3Rune), packaged as the SwiftUI app is
# (scripts/build-macos-app.sh): same Info.plist, bundle identifier, executable name
# (`MLXL3Studio`), engine, quantizer, Image21 worker, pi and licenses, so the updater, the
# `mlxl3://` links and the preferences keep working when one replaces the other.
#
# The bundle goes to dist/rune/ and never replaces dist/MLXL3 Desktop.app: Rune ships only
# once the port reaches full parity (docs/rune-desktop-port.md).
#
# MLXL3_RUNE_REUSE_RUNTIME=1 reuses build/rust-runtime, build/quantizer and build/pi when
# they exist instead of rebuilding them (a local check of the interface only).
set -euo pipefail

script_dir="${0:A:h}"
repo_dir="${script_dir:h}"
rune_dir="${repo_dir}/apps/MLXL3Rune"
swift_resources="${repo_dir}/apps/MLXL3Studio/Resources"
dist_dir="${repo_dir}/dist/rune"
app_dir="${dist_dir}/MLXL3 Desktop.app"
runtime_dist_dir="${repo_dir}/build/rust-runtime"
python_bin="${MLXL3_BUILD_PYTHON:-${repo_dir}/.venv/bin/python}"
reuse="${MLXL3_RUNE_REUSE_RUNTIME:-0}"

if [[ "${app_dir}" != "${repo_dir}/dist/rune/MLXL3 Desktop.app" ]]; then
    print -u2 "Refus de remplacer un chemin d’application inattendu."
    exit 2
fi

if [[ "${reuse}" != 1 || ! -x "${runtime_dist_dir}/mlxl3" ]]; then
    "${script_dir}/build-engine.sh"
fi
if [[ "${reuse}" != 1 || ! -d "${repo_dir}/build/quantizer/mlxl3-quantize" ]]; then
    MLXL3_BUILD_PYTHON="${python_bin}" "${script_dir}/build-quantizer.sh"
fi
if [[ "${reuse}" != 1 || ! -x "${repo_dir}/build/pi/pi/pi" ]]; then
    # Agent mode drives the pi coding agent (pinned release, see fetch-pi.sh).
    "${script_dir}/fetch-pi.sh"
fi

# build.rs compiles the app's own Swift (speech, code editor, HTML preview, screenshot helper)
# with Xcode's toolchain.
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
# Line tables feed the dSYM below; `strip -x` keeps them out of the shipped binary.
(cd "${rune_dir}" && CARGO_PROFILE_RELEASE_DEBUG=line-tables-only cargo build --release --locked)
binary="${rune_dir}/target/release/mlxl3-rune-prototype"
[[ -x "${binary}" ]]

rm -rf "${app_dir}" "${dist_dir}/MLXL3Studio.dSYM"
install -d "${app_dir}/Contents/MacOS" "${app_dir}/Contents/Resources"
install -m 755 "${binary}" "${app_dir}/Contents/MacOS/MLXL3Studio"
# Symbols stay beside the app, outside any DMG, for crash reports.
dsymutil "${binary}" -o "${dist_dir}/MLXL3Studio.dSYM"
strip -x "${app_dir}/Contents/MacOS/MLXL3Studio"
install -m 644 "${swift_resources}/Info.plist" "${app_dir}/Contents/Info.plist"
install -m 644 "${swift_resources}/AppIcon.png" "${app_dir}/Contents/Resources/"
# GPL-3.0-or-later: every distributed app carries the license and notices.
install -m 644 "${repo_dir}/LICENSE" "${repo_dir}/THIRD_PARTY_NOTICES.md" "${app_dir}/Contents/Resources/"
ditto "${repo_dir}/LICENSES" "${app_dir}/Contents/Resources/LICENSES"
sh "${repo_dir}/scripts/copy-image21-resources.sh" "${app_dir}/Contents/Resources/Image21"
ditto "${runtime_dist_dir}" "${app_dir}/Contents/Resources/runtime"
ditto "${repo_dir}/build/pi/pi" "${app_dir}/Contents/Resources/pi"
ditto "${repo_dir}/build/quantizer/mlxl3-quantize" "${app_dir}/Contents/Resources/quantizer"
[[ -f "${app_dir}/Contents/Resources/quantizer/mlx.metallib" ]]
"${app_dir}/Contents/Resources/quantizer/mlxl3-convert" runtime-info >/dev/null
"${python_bin}" "${script_dir}/build_manifest.py" "${app_dir}/Contents/Resources/build-info.json"
"${script_dir}/build-app-icon.sh" "${swift_resources}/AppDockIcon.png" "${app_dir}/Contents/Resources/MLXL3DockV2.icns"

codesign --force --deep --sign - --no-strict "${app_dir}"
codesign --verify --deep --strict "${app_dir}"

# The bundle answers as the app does.
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "${app_dir}/Contents/Info.plist")" == MLXL3Studio ]]
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "${app_dir}/Contents/Info.plist")" == io.mlxl3.desktop ]]
"${app_dir}/Contents/Resources/runtime/mlxl3" list --json >/dev/null
# Signing the app re-signs pi: it must still start.
"${app_dir}/Contents/Resources/pi/pi" --version >/dev/null
# pi's `screenshot` tool runs the app itself: a bad call answers one JSON line, no window.
reply="$("${app_dir}/Contents/MacOS/MLXL3Studio" --agent-screenshot /nonexistent index.html '[{"x":1}]' '' /nonexistent)"
# JSONSerialization orders a Swift dictionary's keys per process: compare the decoded object.
"${python_bin}" -c 'import json, sys; sys.exit(json.loads(sys.argv[1]) != {"ok": False, "error": "step 1 must have exactly one of wait, press, hold, click, type or snapshot"})' "${reply}"

print "Application Rune créée : ${app_dir}"
