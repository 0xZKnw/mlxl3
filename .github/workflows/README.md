# GitHub Actions workflows

- `check.yml`: Python tooling lint and self-checks (`scripts/check-python-tools.sh`) with CrossHair searches, the full pytest suite in parallel and the Desktop/protocol checks.
- `rust.yml`: Rust tests and lint on Linux and macOS (MLX-feature CPU tests, Metal shader compilation, sanitizers), the shipped MLX package, and every Kani proof in 12 parts balanced by recorded durations (`scripts/kani_durations.json`).
- `windows-desktop.yml`: Windows core/UI checks and the NSIS installer, attached to Desktop releases.
- `quantization.yml`: conversion and quantization contracts.
- `commit-attribution.yml`: fails a pull request (and flags a push to `main`) whose commit messages carry a coding-agent `Co-authored-by` trailer or "Generated with" line, after linting and self-testing `scripts/git/`.
- `discord-release.yml`: release-related notifications.
- `telegram-release.yml`: posts each published release to the [t.me/mlxl3](https://t.me/mlxl3) channel (needs the `TELEGRAM_BOT_TOKEN` secret).
- `homebrew-tap.yml`: on each stable release, starts the version bump of the [Homebrew tap](https://github.com/0xZKnw/homebrew-mlxl3) (needs the `HOMEBREW_TAP_TOKEN` secret; otherwise the tap's three-hourly check picks the release up).

Check each file for its exact triggers, environments, versions, and jobs. Hosted checks do not replace numerical validation on a physical GPU.
