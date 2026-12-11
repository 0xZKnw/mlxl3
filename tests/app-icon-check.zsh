#!/bin/zsh
set -euo pipefail
repo_dir="${0:A:h:h}"
source_image="${repo_dir}/apps/MLXL3Studio/Resources/AppDockIcon.png"
work_dir="$(mktemp -d)"
trap 'rm -rf "${work_dir}"' EXIT
expected_sha=f982ddd07735214c8bf9e97a64736cf619297dbdea8900aa804a4799d4d23cf7
[[ "$(shasum -a 256 "${source_image}" | cut -d ' ' -f 1)" == "${expected_sha}" ]]
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIconFile' "${repo_dir}/apps/MLXL3Studio/Resources/Info.plist")" == MLXL3DockV2.icns ]]
"${repo_dir}/scripts/build-app-icon.sh" "${source_image}" "${work_dir}/AppIcon.icns"
iconutil -c iconset "${work_dir}/AppIcon.icns" -o "${work_dir}/AppIcon.iconset"
sips -z 1024 1024 "${source_image}" --out "${work_dir}/expected.png" >/dev/null
sips -s format bmp "${work_dir}/expected.png" --out "${work_dir}/expected.bmp" >/dev/null
sips -s format bmp "${work_dir}/AppIcon.iconset/icon_512x512@2x.png" --out "${work_dir}/actual.bmp" >/dev/null
cmp "${work_dir}/expected.bmp" "${work_dir}/actual.bmp"
for size in 16 32 128; do
    sips -s format bmp "${work_dir}/AppIcon.iconset/icon_${size}x${size}.png" --out "${work_dir}/${size}.bmp" >/dev/null
done
python3 - "${work_dir}" <<'PY'
from pathlib import Path
import struct
import sys

root = Path(sys.argv[1])
for name in ("16", "32", "128", "actual"):
    data = (root / f"{name}.bmp").read_bytes()
    offset = struct.unpack_from("<I", data, 10)[0]
    width, height, _, bits = struct.unpack_from("<iiHH", data, 18)
    assert width == abs(height) and bits == 32
    # Centroid of the light mark in the packaged bitmap, including antialiased edges.
    weight = moment_x = moment_y = 0
    for y in range(width):
        for x in range(width):
            px = offset + 4 * (y * width + x)
            ink = max(0, data[px + 2] - 21) * data[px + 3]
            weight += ink
            moment_x += ink * (x + 0.5)
            moment_y += ink * (y + 0.5)
    assert weight > 0 and max(abs(moment / weight - width / 2) for moment in (moment_x, moment_y)) <= 1, name
PY
if "${repo_dir}/scripts/build-app-icon.sh" "${work_dir}/missing.png" "${work_dir}/invalid.icns" >/dev/null 2>&1; then
    print -u2 'Missing icon source was accepted'
    exit 1
fi
[[ ! -e "${work_dir}/invalid.icns" ]]
print 'App icon checks passed: supplied artwork, generated ICNS, missing source'
