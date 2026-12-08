#!/bin/zsh
set -euo pipefail
cd "${0:A:h:h}"
# Usage: check-e2e.sh [--pytest-only | check-desktop.sh arguments]
#   --pytest-only  only the Python suite (CI runs the Swift units in desktop.yml).
# Other arguments go to check-desktop.sh (--preferences-only, --skip-preferences).
pytest_only=0
if [[ "${1:-}" == --pytest-only ]]; then
    if (( $# != 1 )); then
        print -u2 "Usage: $0 [--pytest-only | --preferences-only | --skip-preferences]"
        exit 2
    fi
    pytest_only=1
    shift
fi

python_bin="${MLXL3_TEST_PYTHON:-}"
if [[ -z "${python_bin}" ]]; then
    if [[ -x .venv/bin/python ]]; then
        python_bin="$PWD/.venv/bin/python"
    else
        python_bin="$(command -v python3)"
    fi
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"${python_bin}" -c 'from pathlib import Path; import mlxl3_quantizer; assert Path(mlxl3_quantizer.__file__).resolve().is_relative_to((Path.cwd() / "src").resolve()), "Tests resolved a different checkout"'
"${python_bin}" -m compileall -q src
# Tests isolate their files and processes, so pytest-xdist (the dev extra) runs
# them on every core; without it the suite runs sequentially.
pytest_args=(-q)
if "${python_bin}" -c 'import xdist' 2>/dev/null; then
    pytest_args+=(-n "${MLXL3_PYTEST_JOBS:-auto}")
fi
"${python_bin}" -m pytest "${pytest_args[@]}"
if (( pytest_only )); then
    print "MLXL3 Python suite passed"
    exit 0
fi
export MLXL3_TEST_PYTHON="${python_bin}"
scripts/check-desktop.sh "$@"
print "MLXL3 full E2E suite passed"
