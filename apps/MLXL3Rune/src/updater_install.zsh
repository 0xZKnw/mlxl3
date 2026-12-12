#!/bin/zsh
set -u
parent_pid="$1"
source_app="$2"
destination_app="$3"
mount_path="$4"
log_path="$5"
backup_app="${destination_app}.mlxl3-backup"
stage_dir=""
expected_version="$6"
expected_build="$7"
failure_path="${8:-}"
replacing=0
record_result() {
    [[ -n "$failure_path" ]] || return 0
    print -r -- "$expected_version $expected_build $1" > "${failure_path}.$$" \
        && /bin/mv -f "${failure_path}.$$" "$failure_path"
}
cleanup() {
    # `status` is read-only in zsh: assigning it aborted cleanup and leaked mounts.
    local exit_code="$?"
    trap '' HUP INT TERM
    if (( replacing )) && [[ -d "$backup_app" ]]; then
        if [[ -e "$destination_app" ]]; then
            /bin/mv "$destination_app" "$stage_dir/rejected.app" || echo "could not move failed replacement"
        fi
        if [[ ! -e "$destination_app" && ! -L "$destination_app" ]]; then
            /bin/mv "$backup_app" "$destination_app" || echo "restore failed; previous app at $backup_app"
        fi
    fi
    [[ -z "$stage_dir" ]] || /bin/rm -rf "$stage_dir"
    /usr/bin/hdiutil detach "$mount_path" -quiet >/dev/null 2>&1 || true
    if (( exit_code != 0 )); then
        # The app has quit by now. A failure used to leave nothing running and no
        # message: the previous app is reopened and told why (it reads this record).
        echo "update failed with exit code $exit_code; previous application kept"
        record_result "$exit_code" || echo "could not record installer failure"
        # Without -n: a previous app that is still running is only brought forward.
        [[ ! -d "$destination_app" ]] || /usr/bin/open "$destination_app" \
            || echo "previous application could not be reopened"
    fi
    return "$exit_code"
}
trap cleanup EXIT
trap 'echo "installer interrupted by SIGHUP"; exit 23' HUP
trap 'echo "installer interrupted by SIGINT"; exit 23' INT
trap 'echo "installer interrupted by SIGTERM"; exit 23' TERM

exec >> "$log_path" 2>&1
echo "[$(/bin/date -u +%Y-%m-%dT%H:%M:%SZ)] update start"
echo "source=$source_app"
echo "destination=$destination_app"
echo "target=$expected_version build=$expected_build"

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
stage_dir="$(/usr/bin/mktemp -d "${destination_app}.mlxl3-stage-XXXXXXXX")" || exit 21
staged_app="$stage_dir/new.app"
/usr/bin/ditto "$source_app" "$staged_app" || exit 21
/usr/bin/codesign --verify --deep --strict "$staged_app" || exit 24
/usr/bin/lipo "$staged_app/Contents/MacOS/MLXL3Studio" -verify_arch arm64 || exit 24
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$staged_app/Contents/Info.plist")" == "$expected_version" ]] || exit 24
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$staged_app/Contents/Info.plist")" == "$expected_build" ]] || exit 24
"$staged_app/Contents/Resources/runtime/mlxl3" runtime-info || exit 24

# A locked backup from an earlier installation must not block this one.
# Never move a bundle *into* an existing directory or follow a dangling link.
old_backup="${backup_app}.previous-$$"
[[ ! -e "$old_backup" && ! -L "$old_backup" ]] || exit 20
if [[ -e "$backup_app" || -L "$backup_app" ]]; then
    if ! /bin/mv "$backup_app" "$old_backup"; then
        backup_app="$old_backup"
        echo "older backup retained; using $backup_app"
    fi
fi
[[ -d "$destination_app" && ! -L "$destination_app" ]] || exit 20
# Arm rollback before mv: zsh may deliver a pending signal immediately after it.
replacing=1
/bin/mv "$destination_app" "$backup_app" || exit 20
/bin/mv "$staged_app" "$destination_app" || exit 21
# open returning zero only acknowledges the request. The next app consumes
# this record silently if its actual version/build meets the target.
record_result 26 || echo "could not record expected launch"
/usr/bin/open -n "$destination_app" || exit 25
replacing=0
echo "new application installed; launch requested; previous application at $backup_app"
for stale in "${destination_app}.mlxl3-backup".previous-<->(N); do
    [[ "$stale" == "$backup_app" ]] || /bin/rm -rf "$stale"
done

/bin/rm -f "$0"
