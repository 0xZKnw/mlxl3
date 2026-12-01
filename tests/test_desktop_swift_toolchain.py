"""Source the real Desktop toolchain selector with stubbed Apple tools."""

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/desktop-swift-toolchain.sh"
CLT = "/Library/Developer/CommandLineTools"
TARGET = "-target|arm64-apple-macos26.0"
ISYSROOT = [
    "-Xswiftc",
    "-Xclang-linker",
    "-Xswiftc",
    "-isysroot",
    "-Xswiftc",
    "-Xclang-linker",
    "-Xswiftc",
]

pytestmark = pytest.mark.skipif(shutil.which("zsh") is None, reason="the helper is zsh")

# Fake xcrun: the SDK path/version depend on the DEVELOPER_DIR it receives.
XCRUN = """#!/bin/sh
printf '%s\\n' "${DEVELOPER_DIR:-unset}" >> "$FAKE_LOG"
dir="${DEVELOPER_DIR:-$FAKE_SELECTED}"
case "$*" in
  "--sdk macosx --show-sdk-path") printf '%s/SDKs/MacOSX.sdk\\n' "$dir" ;;
  "--sdk macosx --show-sdk-version")
    if [ "$dir" = "$FAKE_XCODE" ]; then printf '%s\\n' "$FAKE_XCODE_VERSION"; else printf '%s\\n' "$FAKE_CLT_VERSION"; fi ;;
  *) exit 64 ;;
esac
"""


def executable(path: Path, text: str):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def select(
    tmp_path,
    *,
    selected=CLT,
    xcode_exists=True,
    clt_version="27.2",
    xcode_version="27.2",
    **environment,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    executable(bin_dir / "xcrun", XCRUN)
    executable(bin_dir / "xcode-select", f"#!/bin/sh\nprintf '%s\\n' '{selected}'\n")
    xcode = tmp_path / "Xcode.app/Contents/Developer"
    if xcode_exists:
        xcode.mkdir(parents=True, exist_ok=True)
    log = tmp_path / "xcrun.log"
    log.write_text("")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"DEVELOPER_DIR", "MLXL3_MACOS_SDK", "MLXL3_DESKTOP_SDK", "SDKROOT"}
    }
    env.update(
        PATH=f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}",
        FAKE_LOG=str(log),
        FAKE_SELECTED=selected,
        FAKE_XCODE=str(xcode),
        FAKE_CLT_VERSION=clt_version,
        FAKE_XCODE_VERSION=xcode_version,
        MLXL3_XCODE_DEVELOPER_DIR=str(xcode),
    )
    env.update(environment)
    script = (
        "set -euo pipefail\n"
        f"source {HELPER}\n"
        'print -r -- "${DEVELOPER_DIR:-unset}"\n'
        'print -r -- "$MLXL3_DESKTOP_SDK"\n'
        'print -r -- "${(j:|:)mlxl3_swift_build_args}"\n'
        'print -r -- "${(j:|:)mlxl3_swiftc_args}"\n'
    )
    result = subprocess.run(
        ["zsh", "-c", script], env=env, capture_output=True, text=True, timeout=20, check=False
    )
    lines = result.stdout.splitlines()
    return result, lines, str(xcode)


def test_command_line_tools_switch_to_xcode_and_record_the_real_sdk(tmp_path):
    result, lines, xcode = select(tmp_path)
    assert result.returncode == 0, result.stderr
    sdk = f"{xcode}/SDKs/MacOSX.sdk"
    assert lines == [xcode, sdk, "|".join(ISYSROOT + [sdk]), TARGET]


def test_explicit_developer_dir_is_never_overridden(tmp_path):
    other = str(tmp_path / "Other.app/Contents/Developer")
    result, lines, _ = select(tmp_path, DEVELOPER_DIR=other, FAKE_CLT_VERSION="27.0")
    assert result.returncode == 0, result.stderr
    assert lines[:2] == [other, f"{other}/SDKs/MacOSX.sdk"]


def test_selected_xcode_is_kept_when_xcode_select_points_to_it(tmp_path):
    xcode = str(tmp_path / "Xcode.app/Contents/Developer")
    result, lines, _ = select(tmp_path, selected=xcode)
    assert result.returncode == 0, result.stderr
    assert lines[0] == "unset" and lines[1] == f"{xcode}/SDKs/MacOSX.sdk"


def test_command_line_tools_without_xcode_stay_selected(tmp_path):
    result, lines, _ = select(tmp_path, xcode_exists=False)
    assert result.returncode == 0, result.stderr
    assert lines[0] == "unset" and lines[1] == f"{CLT}/SDKs/MacOSX.sdk"


@pytest.mark.parametrize("version", ["27", "27.0", "28.1", "100.0"])
def test_macos_27_and_later_sdks_are_accepted(tmp_path, version):
    result, lines, _ = select(tmp_path, xcode_version=version)
    assert result.returncode == 0, result.stderr
    assert lines[2].startswith("|".join(ISYSROOT))


@pytest.mark.parametrize("version", ["26.5", "9.0", "", "beta", ".27"])
def test_older_or_unreadable_sdks_stop_the_build(tmp_path, version):
    result, lines, _ = select(tmp_path, xcode_version=version)
    assert result.returncode != 0
    assert lines == []
    assert "SDK macOS 27" in result.stderr and "MLXL3_MACOS_SDK" in result.stderr


def test_explicit_sdk_override_uses_the_native_build_system(tmp_path):
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"
    result, lines, _ = select(tmp_path, MLXL3_MACOS_SDK=sdk, FAKE_XCODE_VERSION="26.5")
    assert result.returncode == 0, result.stderr
    assert lines == [
        "unset",
        sdk,
        "|".join(["--build-system", "native", "--sdk", sdk, *ISYSROOT, sdk]),
        f"{TARGET}|-sdk|{sdk}",
    ]
    # The override skips toolchain discovery entirely.
    assert (tmp_path / "xcrun.log").read_text() == ""


def test_fixture_target_matches_the_package_deployment_target():
    package = (ROOT / "apps/MLXL3Studio/Package.swift").read_text()
    major = re.search(r"\.macOS\(\.v(\d+)\)", package).group(1)
    assert f"-target arm64-apple-macos{major}.0)" in HELPER.read_text()
