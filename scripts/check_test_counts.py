"""Check the summary lines of a `cargo test` log before CI reports success.

A filter or feature change can make a suite run nothing while cargo still exits
0. This requires the expected number of test binaries, every one `ok` with no
failure, and at least the given number of passed tests in total.

The suites must run unfiltered: some tests re-run their own binary for one test
in a child process whose summary reaches the same output, and those summaries
always report filtered-out tests, so only summaries with none are counted.
"""

import argparse
import re
import sys
from pathlib import Path

SUMMARY = re.compile(
    r"^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; "
    r"(\d+) measured; (\d+) filtered out;",
    re.MULTILINE,
)


def summaries(text: str) -> list[tuple[str, int, int, int]]:
    """Each unfiltered suite's (status, passed, failed, ignored), in log order."""
    return [(m[1], int(m[2]), int(m[3]), int(m[4])) for m in SUMMARY.finditer(text) if m[6] == "0"]


def problems(text: str, suites: int, min_passed: int) -> list[str]:
    """Reasons the log does not show a complete passing run (empty when it does)."""
    found = summaries(text)
    errors = []
    if len(found) != suites:
        errors.append(f"expected {suites} test suites, found {len(found)}")
    for index, (status, passed, failed, _) in enumerate(found, 1):
        if status != "ok" or failed:
            errors.append(f"suite {index}: {status} with {failed} failed")
        if passed == 0:
            errors.append(f"suite {index} ran no test")
    total = sum(passed for _, passed, _, _ in found)
    if total < min_passed:
        errors.append(f"{total} tests passed, expected at least {min_passed}")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--suites", type=int, required=True)
    parser.add_argument("--min-passed", type=int, required=True)
    args = parser.parse_args(argv)
    if args.suites < 1 or args.min_passed < 0:
        parser.error("--suites must be at least 1 and --min-passed non-negative")
    text = args.log.read_text(errors="replace")
    errors = problems(text, args.suites, args.min_passed)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if not errors:
        found = summaries(text)
        print(
            f"{len(found)} suites, {sum(s[1] for s in found)} passed, "
            f"{sum(s[3] for s in found)} ignored"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
