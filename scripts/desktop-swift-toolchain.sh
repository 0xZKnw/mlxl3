# Sourced (zsh) by the scripts that build or check MLXL3 Desktop with Swift.
# Selects the toolchain and macOS SDK and sets two arrays:
#   mlxl3_swift_build_args  extra arguments for `swift build`
#   mlxl3_swiftc_args       extra arguments for direct `swiftc` compilations
#
# Default: the macOS 27 SDK of the active developer folder (DEVELOPER_DIR, else
# xcode-select). Command Line Tools ship no SwiftUI macro plugin
# (`SwiftUIMacros.StateMacro`), so when they are the active folder and
# /Applications/Xcode.app (or MLXL3_XCODE_DEVELOPER_DIR) exists, Xcode is used instead.
# MLXL3_MACOS_SDK=/path/to/MacOSX<version>.sdk keeps building with that SDK, through
# the native build system, which honors `--sdk`.

mlxl3_swift_build_args=()
# Direct swiftc fixtures compile the app's sources for the app's deployment target
# (platforms: [.macOS(.v26)] in apps/MLXL3Studio/Package.swift), not the host's
# version, so they see the same availability and deprecations as `swift build`.
mlxl3_swiftc_args=(-target arm64-apple-macos26.0)
if [[ -n "${MLXL3_MACOS_SDK:-}" ]]; then
    mlxl3_swift_build_args=(--build-system native --sdk "${MLXL3_MACOS_SDK}")
    mlxl3_swiftc_args+=(-sdk "${MLXL3_MACOS_SDK}")
    mlxl3_desktop_sdk="${MLXL3_MACOS_SDK}"
else
    mlxl3_xcode_developer_dir="${MLXL3_XCODE_DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
    if [[ -z "${DEVELOPER_DIR:-}" && "$(xcode-select -p 2>/dev/null)" == /Library/Developer/CommandLineTools* \
        && -d "${mlxl3_xcode_developer_dir}" ]]; then
        export DEVELOPER_DIR="${mlxl3_xcode_developer_dir}"
    fi
    mlxl3_desktop_sdk="$(xcrun --sdk macosx --show-sdk-path)"
    mlxl3_desktop_sdk_version="$(xcrun --sdk macosx --show-sdk-version)"
    if [[ ! "${mlxl3_desktop_sdk_version}" =~ '^[0-9]+' ]] || (( ${mlxl3_desktop_sdk_version%%.*} < 27 )); then
        print -u2 "MLXL3 Desktop se construit avec le SDK macOS 27 ; trouvé ${mlxl3_desktop_sdk_version} (${mlxl3_desktop_sdk})."
        print -u2 "Installe Xcode 27, définis DEVELOPER_DIR, ou MLXL3_MACOS_SDK pour un autre SDK."
        return 2
    fi
fi
# The SDK version recorded in the binary sets AppKit/SwiftUI linked-on-or-after behavior.
# Clang reads it from -isysroot or SDKROOT, not from the `--sysroot` Swift passes: Swift
# Build would record the deployment target (26.0), and the native build the SDKROOT of the
# xcrun shim (the default SDK) even with `--sdk`. `-isysroot` records the selected SDK.
mlxl3_swift_build_args+=(-Xswiftc -Xclang-linker -Xswiftc -isysroot -Xswiftc -Xclang-linker -Xswiftc "${mlxl3_desktop_sdk}")
export MLXL3_DESKTOP_SDK="${mlxl3_desktop_sdk}"
