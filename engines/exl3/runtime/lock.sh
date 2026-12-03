#!/usr/bin/env bash
# Resolve the ExLlamaV3 runtimes into the complete files the Windows app installs.
#   cuda-windows.in -> cuda-windows.txt  every package pinned and SHA-256 checked
#   rocm-wsl.in     -> rocm-wsl.txt      every package pinned (AMD's index has no hashes)
# A changed .txt changes the runtime id (core/src/runtime.rs), so users get a fresh runtime.
# engines/exl3/tests/test_runtime_lock.py checks the .txt files still match the .in files.
set -euo pipefail
cd "$(dirname "$0")"
uv="${UV:-uv}"
"$uv" pip compile --quiet --python-version 3.12 --python-platform x86_64-pc-windows-msvc \
    --generate-hashes --custom-compile-command "engines/exl3/runtime/lock.sh" \
    cuda-windows.in -o cuda-windows.txt
"$uv" pip compile --quiet --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
    --index-strategy unsafe-best-match --emit-index-url \
    --custom-compile-command "engines/exl3/runtime/lock.sh" \
    rocm-wsl.in -o rocm-wsl.txt
