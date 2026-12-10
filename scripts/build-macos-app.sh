#!/bin/zsh
set -euo pipefail

script_dir="${0:A:h}"
repo_dir="${script_dir:h}"
package_dir="${repo_dir}/apps/MLXL3Studio"
app_dir="${repo_dir}/dist/Trellis Desktop.app"
legacy_app_dir="${repo_dir}/dist/MLXL3 Studio.app"
runtime_dist_dir="${repo_dir}/build/rust-runtime"
python_bin="${MLXL3_BUILD_PYTHON:-${repo_dir}/.venv/bin/python}"
"${script_dir}/build-engine.sh"

# Selects Xcode and the macOS 27 SDK, or the SDK named by MLXL3_MACOS_SDK.
source "${script_dir}/desktop-swift-toolchain.sh"
swift_args=(--configuration release --package-path "${package_dir}" "${mlxl3_swift_build_args[@]}")
swift build "${swift_args[@]}"
binary_dir="$(swift build "${swift_args[@]}" --show-bin-path)"
# The SDK recorded in the binary decides AppKit/SwiftUI linked-on-or-after behavior.
recorded_sdk="$(vtool -show-build "${binary_dir}/MLXL3Studio" | awk '$1 == "sdk" { print $2; exit }')"
expected_sdk="$(plutil -extract Version raw -o - "${MLXL3_DESKTOP_SDK}/SDKSettings.plist")"
if [[ "${recorded_sdk}" != "${expected_sdk}" ]]; then
    print -u2 "MLXL3Studio enregistre le SDK ${recorded_sdk:-absent} au lieu de ${expected_sdk} (${MLXL3_DESKTOP_SDK})."
    exit 1
fi
MLXL3_BUILD_PYTHON="${python_bin}" "${script_dir}/build-quantizer.sh"

if [[ "${app_dir}" != "${repo_dir}/dist/Trellis Desktop.app" ]]; then
    print -u2 "Refus de remplacer un chemin d’application inattendu."
    exit 2
fi

rm -rf "${app_dir}" "${legacy_app_dir}"
install -d "${app_dir}/Contents/MacOS" "${app_dir}/Contents/Resources"
install -m 755 "${binary_dir}/MLXL3Studio" "${app_dir}/Contents/MacOS/MLXL3Studio"
# Local symbols are two thirds of the binary (15 MB). Keep them in a dSYM beside the
# app, outside the DMG, so crash reports can still be symbolicated; code is unchanged.
rm -rf "${repo_dir}/dist/MLXL3Studio.dSYM"
dsymutil "${binary_dir}/MLXL3Studio" -o "${repo_dir}/dist/MLXL3Studio.dSYM"
strip -x "${app_dir}/Contents/MacOS/MLXL3Studio"
install -m 644 "${package_dir}/Resources/Info.plist" "${app_dir}/Contents/Info.plist"
install -m 644 "${package_dir}/Resources/marked.umd.js" "${package_dir}/Resources/marked.LICENSE" "${package_dir}/Resources/AppIcon.png" "${app_dir}/Contents/Resources/"
# GPL-3.0-or-later: every distributed app carries the license and notices.
install -m 644 "${repo_dir}/LICENSE" "${repo_dir}/THIRD_PARTY_NOTICES.md" "${app_dir}/Contents/Resources/"
ditto "${repo_dir}/LICENSES" "${app_dir}/Contents/Resources/LICENSES"
sh "${repo_dir}/scripts/copy-image21-resources.sh" "${app_dir}/Contents/Resources/Image21"
ditto "${runtime_dist_dir}" "${app_dir}/Contents/Resources/runtime"
# Agent mode drives the pi coding agent (pinned release, see fetch-pi.sh).
"${script_dir}/fetch-pi.sh"
ditto "${repo_dir}/build/pi/pi" "${app_dir}/Contents/Resources/pi"
ditto "${repo_dir}/build/quantizer/mlxl3-quantize" "${app_dir}/Contents/Resources/quantizer"
# The converter loads libmlx.dylib and mlx.metallib from this runtime (see build-quantizer.sh).
[[ -f "${app_dir}/Contents/Resources/quantizer/mlx.metallib" ]]
"${app_dir}/Contents/Resources/quantizer/mlxl3-convert" runtime-info >/dev/null
"${python_bin}" "${script_dir}/build_manifest.py" "${app_dir}/Contents/Resources/build-info.json"

"${script_dir}/build-app-icon.sh" "${package_dir}/Resources/AppDockIcon.png" "${app_dir}/Contents/Resources/MLXL3DockV2.icns"

# Keep LaTeX fonts in the app's standard signed Resources directory. SwiftMath
# is vendored only to make this release layout independent of SwiftPM's build
# directory conventions.
math_bundle="${package_dir}/Vendor/SwiftMath/Sources/SwiftMath/mathFonts.bundle"
ditto "${math_bundle}" "${app_dir}/Contents/Resources/mathFonts.bundle"
# OpenMono (SIL OFL 1.1) is registered at launch by StudioFonts.swift.
ditto "${package_dir}/Resources/Fonts" "${app_dir}/Contents/Resources/Fonts"

codesign --force --deep --sign - --no-strict "${app_dir}"
codesign --verify --deep --strict "${app_dir}"

"${app_dir}/Contents/Resources/runtime/mlxl3" list --json >/dev/null
# Signing the app re-signs pi: it must still start.
"${app_dir}/Contents/Resources/pi/pi" --version >/dev/null

print "Application créée : ${app_dir}"
