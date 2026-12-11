#!/bin/zsh
set -u
parent_pid="$1"
source_app="$2"
destination_app="$3"
mount_path="$4"
log_path="$5"
backup_app="${destination_app}.mlxl3-backup"
staged_app="${destination_app}.mlxl3-stage-${$}"
expected_version="$6"
expected_build="$7"
failure_path="${8:-}"
replacing=0
cleanup() {
    # `status` is read-only in zsh: assigning it aborted cleanup and leaked mounts.
    local exit_code="$?"
    if (( replacing )); then
        /bin/rm -rf "$destination_app"
        [[ ! -e "$backup_app" ]] || /bin/mv "$backup_app" "$destination_app"
    fi
    /bin/rm -rf "$staged_app"
    /usr/bin/hdiutil detach "$mount_path" -quiet >/dev/null 2>&1 || true
    if (( exit_code != 0 )); then
        # The app has quit by now. A failure used to leave nothing running and no
        # message: the previous app is reopened and told why (it reads this record).
        echo "update failed with exit code $exit_code; previous application kept"
        if [[ -n "$failure_path" ]]; then
            print -r -- "$expected_version $expected_build $exit_code" > "${failure_path}.$$" \
                && /bin/mv -f "${failure_path}.$$" "$failure_path"
        fi
        # Without -n: a previous app that is still running is only brought forward.
        [[ ! -d "$destination_app" ]] || /usr/bin/open "$destination_app" \
            || echo "previous application could not be reopened"
    fi
    return "$exit_code"
}
trap cleanup EXIT
trap 'exit 23' HUP INT TERM

exec >> "$log_path" 2>&1
echo "[$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)] update start"
echo "source=$source_app"
echo "destination=$destination_app"

parent_is_alive() {
    local state
    state="$(/bin/ps -o stat= -p "$parent_pid" 2>/dev/null | /usr/bin/tr -d ' ')"
    [[ -n "$state" && "$state" != Z* ]]
}

for _ in {1..300}; do
    if ! parent_is_alive; then
        break
    fi
    /bin/sleep 0.1
done

if parent_is_alive; then
    echo "parent process did not terminate"
    exit 22
fi

# Copy and verify before moving the working application. A failed copy or
# signature/version check leaves both the installed app and its backup intact.
/usr/bin/ditto "$source_app" "$staged_app" || exit 21
/usr/bin/codesign --verify --deep --strict "$staged_app" || exit 24
/usr/bin/lipo "$staged_app/Contents/MacOS/MLXL3Studio" -verify_arch arm64 || exit 24
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$staged_app/Contents/Info.plist")" == "$expected_version" ]] || exit 24
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$staged_app/Contents/Info.plist")" == "$expected_build" ]] || exit 24
"$staged_app/Contents/Resources/runtime/mlxl3" runtime-info || exit 24

if [[ -e "$backup_app" ]]; then
    /bin/mv "$backup_app" "${backup_app}.previous-${$}" || exit 20
fi
if [[ -e "$destination_app" ]]; then
    /bin/mv "$destination_app" "$backup_app" || exit 20
    replacing=1
fi
/bin/mv "$staged_app" "$destination_app" || exit 21
/usr/bin/open -n "$destination_app" || exit 25
replacing=0
[[ -z "$failure_path" ]] || /bin/rm -f "$failure_path"
echo "new application installed; previous application retained"
# Keep a single backup: older ones, including any left by an interrupted
# update, are no longer needed (each one is a full copy of the app).
for stale in "${backup_app}".previous-*(N); do
    /bin/rm -rf "$stale"
done

/bin/rm -f "$0"
