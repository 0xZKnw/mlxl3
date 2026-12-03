#!/bin/zsh
# Desktop's EXL3 conversion package: the bounded JSON worker (`mlxl3-quantize`, PyInstaller)
# plus the native converter `mlxl3-convert` (mlxl3-rs built mlx,direct-metal,chat). No
# PonyExl3, Python MLX or mlx_lm ships: calibration, EXL3 search, quantization and the
# validation teacher all run in the engine. The converter loads libmlx.dylib and
# mlx.metallib from the app's bundled engine runtime (Resources/runtime), the same MLX
# build it was compiled against.
set -euo pipefail
cd "${0:A:h:h}"
repo_dir="$PWD"
python_bin="${MLXL3_BUILD_PYTHON:-$PWD/.venv/bin/python}"
cargo_bin="${MLXL3_CARGO:-${HOME}/.cargo/bin/cargo}"
[[ -x "${cargo_bin}" ]] || cargo_bin="$(command -v cargo)"
# The converter ports PonyExl3's conversion pipeline (Apache-2.0): its notices ship.
vendor="$PWD/apps/MLXL3Studio/Vendor/PonyExl3"
corpus="${vendor}/ponyexl3/convert/calibration_data"
package="build/quantizer/mlxl3-quantize"
converter_target="${MLXL3_CONVERTER_TARGET_DIR:-$PWD/build/converter-target}"

if [[ -z "${MLXL3_MACOS_SDK:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then
    export MLXL3_MACOS_SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
fi
mlx_root="${MLXL3_MLX_ROOT:-}"
if [[ -z "${mlx_root}" ]]; then
    mlx_candidates=("${repo_dir}"/.venv/lib/python*/site-packages/mlx(N))
    mlx_root="${mlx_candidates[1]:-}"
fi
if [[ ! -f "${mlx_root}/lib/libmlx.dylib" || ! -f "${mlx_root}/lib/mlx.metallib" ]]; then
    print -u2 "MLX natif introuvable. Définis MLXL3_MLX_ROOT vers le paquet MLX 0.32.2."
    exit 2
fi

# A separate target directory keeps the shipped inference engine (mlx,chat) untouched.
CARGO_TARGET_DIR="${converter_target}" MLXL3_MLX_ROOT="${mlx_root}" MACOSX_DEPLOYMENT_TARGET=26.2 \
    "${cargo_bin}" build --release --locked --no-default-features --features mlx,direct-metal,chat \
    --bin mlxl3-rs --manifest-path "${repo_dir}/Cargo.toml"

export PYTHONPATH="$PWD/scripts:$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
"${python_bin}" -m PyInstaller --noconfirm --clean --onedir --name mlxl3-quantize \
    --distpath build/quantizer --workpath build/quantizer-work --specpath build \
    --paths "$PWD/scripts" --paths "$PWD/benchmarks" \
    --hidden-import eval_lfm25_quality --hidden-import native_json_process --hidden-import mlxl3_publish \
    --hidden-import huggingface_hub \
    --exclude-module mlx --exclude-module mlx_lm --exclude-module ponyexl3 \
    --exclude-module mlxl3_quantizer --exclude-module torch --exclude-module transformers \
    --exclude-module scipy --exclude-module PIL \
    --add-data "${corpus}/wikitext2.txt:calibration" --add-data "${corpus}/NOTICE:calibration" \
    --add-data "${vendor}/LICENSE:PonyExl3Notices" --add-data "${vendor}/NOTICE:PonyExl3Notices" \
    scripts/quantization_studio.py

converter="${package}/mlxl3-convert"
install -m 755 "${converter_target}/release/mlxl3-rs" "${converter}"
# Only @executable_path and the app's engine runtime; never a build-machine path.
for rpath in $(otool -l "${converter}" | awk '$1 == "path" && $2 != "@executable_path" { print $2 }'); do
    install_name_tool -delete_rpath "${rpath}" "${converter}"
done
install_name_tool -add_rpath @executable_path/../runtime "${converter}"
ln -sf ../runtime/mlx.metallib "${package}/mlx.metallib"
codesign --force --sign - "${converter}"
lipo "${converter}" -verify_arch arm64
rpaths="$(otool -l "${converter}" | awk '$1 == "path" { printf "%s ", $2 }')"
if [[ "${rpaths}" != "@executable_path @executable_path/../runtime " ]]; then
    print -u2 "mlxl3-convert: unexpected rpaths: ${rpaths}"
    exit 3
fi
# The converter must start against the MLX it was built with (the app runtime ships it).
DYLD_LIBRARY_PATH="${mlx_root}/lib" MLXL3_METALLIB_PATH="${mlx_root}/lib/mlx.metallib" \
    "${converter}" runtime-info > build/quantizer/converter-runtime.json
for forbidden in ponyexl3 mlx mlx_lm mlxl3_quantizer torch transformers; do
    if [[ -e "${package}/_internal/${forbidden}" ]]; then
        print -u2 "mlxl3-quantize: ${forbidden} must not ship"
        exit 4
    fi
done
[[ -f "${package}/_internal/calibration/wikitext2.txt" && -f "${package}/_internal/calibration/NOTICE" ]]
[[ -f "${package}/_internal/PonyExl3Notices/LICENSE" && -f "${package}/_internal/PonyExl3Notices/NOTICE" ]]

"${python_bin}" - "${converter}" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
root = Path.cwd()
converter = Path(sys.argv[1])
paths = [
    root / "scripts/quantization_studio.py",
    root / "scripts/native_json_process.py",
    root / "benchmarks/eval_lfm25_quality.py",
    root / "apps/MLXL3Studio/Vendor/PonyExl3/ponyexl3/convert/calibration_data/wikitext2.txt",
]
metadata = {
    "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "converter": {
        "features": "mlx,direct-metal,chat",
        "sha256": hashlib.sha256(converter.read_bytes()).hexdigest(),
        "runtime": json.loads((root / "build/quantizer/converter-runtime.json").read_text()),
    },
    "files": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
}
(root / "build/quantizer/mlxl3-quantize/build-info.json").write_text(
    json.dumps(metadata, indent=2) + "\n"
)
PY
