#!/bin/zsh
# Ship Rune under the public DMG filename recognized by existing Desktop updaters.
set -euo pipefail

script_dir="${0:A:h}"
repo_dir="${script_dir:h}"
app_dir="${repo_dir}/dist/rune/Trellis Desktop.app"
info="${repo_dir}/apps/MLXL3Studio/Resources/Info.plist"
version="$(/usr/libexec/PlistBuddy -c 'Print :MLXL3ReleaseVersion' "${info}" 2>/dev/null || /usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "${info}")"
build="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "${info}")"
dmg_path="${repo_dir}/dist/rune/MLXL3-Desktop-v${version}-b${build}-Apple-Silicon.dmg"

"${script_dir}/build-rune-app.sh"

staging_dir="$(mktemp -d)"
trap 'rm -rf "${staging_dir}"' EXIT
ditto "${app_dir}" "${staging_dir}/Trellis Desktop.app"
ln -s /Applications "${staging_dir}/Applications"
rm -f "${dmg_path}"
hdiutil create -volname "Trellis Desktop" -srcfolder "${staging_dir}" -format ULFO "${dmg_path}"
hdiutil verify "${dmg_path}"
print "DMG Rune créé : ${dmg_path}"
