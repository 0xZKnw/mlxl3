#!/bin/zsh
set -euo pipefail

script_dir="${0:A:h}"
repo_dir="${script_dir:h}"
package_dir="${repo_dir}/apps/MLXL3Studio"
app_dir="${repo_dir}/dist/MLXL3 Desktop.app"
legacy_app_dir="${repo_dir}/dist/MLXL3 Studio.app"
runtime_dist_dir="${repo_dir}/build/rust-runtime"
python_bin="${MLXL3_BUILD_PYTHON:-${repo_dir}/.venv/bin/python}"
if [[ -z "${MLXL3_MACOS_SDK:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
    export MLXL3_MACOS_SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
"${script_dir}/build-engine.sh"

swift_args=(--configuration release --package-path "${package_dir}")
if [[ -n "${MLXL3_MACOS_SDK:-}" ]]; then
    swift_args+=(--sdk "${MLXL3_MACOS_SDK}")
fi
swift build "${swift_args[@]}"
binary_dir="$(swift build "${swift_args[@]}" --show-bin-path)"
MLXL3_BUILD_PYTHON="${python_bin}" "${script_dir}/build-quantizer.sh"

if [[ "${app_dir}" != "${repo_dir}/dist/MLXL3 Desktop.app" ]]; then
    print -u2 "Refus de remplacer un chemin d’application inattendu."
    exit 2
fi

rm -rf "${app_dir}" "${legacy_app_dir}"
install -d "${app_dir}/Contents/MacOS" "${app_dir}/Contents/Resources"
install -m 755 "${binary_dir}/MLXL3Studio" "${app_dir}/Contents/MacOS/MLXL3Studio"
install -m 644 "${package_dir}/Resources/Info.plist" "${app_dir}/Contents/Info.plist"
install -m 644 "${package_dir}/Resources/marked.umd.js" "${package_dir}/Resources/marked.LICENSE" "${package_dir}/Resources/AppIcon.png" "${app_dir}/Contents/Resources/"
# GPL-3.0-or-later: every distributed app carries the license and notices.
install -m 644 "${repo_dir}/LICENSE" "${repo_dir}/THIRD_PARTY_NOTICES.md" "${app_dir}/Contents/Resources/"
ditto "${repo_dir}/LICENSES" "${app_dir}/Contents/Resources/LICENSES"
sh "${repo_dir}/scripts/copy-image21-resources.sh" "${app_dir}/Contents/Resources/Image21"
ditto "${runtime_dist_dir}" "${app_dir}/Contents/Resources/runtime"
ditto "${repo_dir}/build/quantizer/mlxl3-quantize" "${app_dir}/Contents/Resources/quantizer"
"${python_bin}" "${script_dir}/build_manifest.py" "${app_dir}/Contents/Resources/build-info.json"

"${script_dir}/build-app-icon.sh" "${package_dir}/Resources/AppDockIcon.png" "${app_dir}/Contents/Resources/MLXL3DockV2.icns"

# Keep LaTeX fonts in the app's standard signed Resources directory. SwiftMath
# is vendored only to make this release layout independent of SwiftPM's build
# directory conventions.
math_bundle="${package_dir}/Vendor/SwiftMath/Sources/SwiftMath/mathFonts.bundle"
ditto "${math_bundle}" "${app_dir}/Contents/Resources/mathFonts.bundle"

codesign --force --deep --sign - --no-strict "${app_dir}"
codesign --verify --deep --strict "${app_dir}"

"${app_dir}/Contents/Resources/runtime/mlxl3" list --json >/dev/null

print "Application créée : ${app_dir}"
