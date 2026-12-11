# GitHub Actions workflows

The check workflows (`check.yml`, `rust.yml`, `kani.yml`, `desktop.yml`, `quantization.yml`, `rune-desktop.yml`) run on pull requests and pushes only when a file they cover changes, and in full every day at 03:17 UTC (and on demand with `workflow_dispatch`) to catch what a path filter misses. `tests/test_workflows.py` checks that each filter covers the files its checks read and that every Swift check is run somewhere.

- `check.yml`: on any change except Markdown notes and the website, the Python tooling lint and self-checks (`scripts/check-python-tools.sh`) with CrossHair searches and the review ledgers (MLX sites, environment variables, Windows ports) on Linux, and the full pytest suite on macOS.
- `rust.yml`: Rust tests and lint on Linux and macOS: every non-ignored `mlx,chat` lib and binary test (`scripts/check_test_counts.py` fails the job if a suite is missing or the count falls), the direct-Metal tests and quantize CLI, Metal shader compilation, sanitizers, and the shipped MLX package.
- `kani.yml`: every Kani proof in 6 parts balanced by recorded durations (`scripts/kani_durations.json`), each running 3 proofs at a time in separate copies of the build, longest first; a proof recorded at 200 s or more runs alone.
- `desktop.yml`: the macOS Desktop app on the Xcode 27 SDK, its preferences and image checks, and the other Desktop, studio and protocol checks (`scripts/check-desktop.sh`).
- `rune-desktop.yml`: the Rune port of the Desktop app (`apps/MLXL3Rune`, see `docs/rune-desktop-port.md`) on the Xcode 27 runner: its build and its unit and integration tests, and a syntax check of `scripts/build-rune-app.sh` and `scripts/build-rune-dmg.sh`. Its Swift oracles and GPU runs stay local.
- `windows-desktop.yml`: Windows core/UI checks and the NSIS installer, attached to Desktop releases.
- `quantization.yml`: conversion and quantization contracts.
- `website.yml`: checks of the project website (`website/`).
- `commit-attribution.yml`: fails a pull request (and flags a push to `main`) whose commit messages carry a coding-agent `Co-authored-by` trailer or "Generated with" line, after linting and self-testing `scripts/git/`.
- `discord-release.yml`: release-related notifications.
- `telegram-release.yml`: posts each published release to the [t.me/mlxl3](https://t.me/mlxl3) channel (needs the `TELEGRAM_BOT_TOKEN` secret).
- `homebrew-tap.yml`: on each stable release, starts the version bump of the [Homebrew tap](https://github.com/0xZKnw/homebrew-mlxl3) (needs the `HOMEBREW_TAP_TOKEN` secret; otherwise the tap's three-hourly check picks the release up).

Check each file for its exact triggers, environments, versions, and jobs. Hosted checks do not replace numerical validation on a physical GPU.
