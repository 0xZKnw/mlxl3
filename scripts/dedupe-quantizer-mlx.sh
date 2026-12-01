#!/bin/zsh
# Lighten the app bundle: the quantizer's Python MLX ships the same mlx.metallib
# (182 MB) and libjaccl.dylib as the engine runtime. Replace each byte-identical
# copy with a relative symlink into runtime/, and drop the build-only headers.
# A file that differs (MLX versions out of step) is kept as a real copy.
set -euo pipefail

resources="${1:?usage: dedupe-quantizer-mlx.sh <App.app/Contents/Resources>}"
runtime="${resources}/runtime"
mlx="${resources}/quantizer/_internal/mlx"
[[ -d "${runtime}" && -d "${mlx}/lib" ]] || { print -u2 "dedupe: runtime or quantizer MLX missing"; exit 2; }

rm -rf "${mlx}/include" "${mlx}/lib/cmake"
for name in mlx.metallib libjaccl.dylib; do
    copy="${mlx}/lib/${name}"
    shared="${runtime}/${name}"
    [[ -f "${copy}" && ! -L "${copy}" && -f "${shared}" && ! -L "${shared}" ]] || continue
    if [[ "$(shasum -a 256 < "${copy}")" == "$(shasum -a 256 < "${shared}")" ]]; then
        rm "${copy}"
        # quantizer/_internal/mlx/lib -> Resources/runtime
        ln -s "../../../../runtime/${name}" "${copy}"
        [[ -f "${copy}" ]] || { print -u2 "dedupe: broken link ${copy}"; exit 3; }
        print "dedupe: ${name} shared with runtime"
    else
        print "dedupe: ${name} differs from runtime, kept"
    fi
done
