"""The cargo test summary guard used by the Native Rust checks workflow."""

import itertools
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_test_counts as counts

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_test_counts.py"


def line(status="ok", passed=3, failed=0, ignored=1, filtered=0):
    return (
        f"test result: {status}. {passed} passed; {failed} failed; {ignored} ignored; "
        f"0 measured; {filtered} filtered out; finished in 0.01s\n"
    )


def log(*suites):
    return "".join(f"     Running unittests suite{i}\n{s}" for i, s in enumerate(suites))


def test_real_cargo_layout_with_two_suites_passes():
    text = log(line(passed=855, ignored=478), line(passed=113, ignored=19))
    assert counts.summaries(text) == [("ok", 855, 0, 478), ("ok", 113, 0, 19)]
    assert counts.problems(text, 2, 900) == []


def test_child_process_summaries_of_filtered_reruns_are_not_suites():
    # A test that re-runs its own binary prints the child's filtered summary.
    child = line(passed=1, ignored=0, filtered=1332)
    text = log(child + child + line(passed=855), line(passed=113))
    assert counts.summaries(text) == [("ok", 855, 0, 1), ("ok", 113, 0, 1)]
    assert counts.problems(text, 2, 900) == []
    # A filtered top-level run cannot pass as the unfiltered suites.
    assert counts.problems(log(child, child), 2, 0) == ["expected 2 test suites, found 0"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "expected 2 test suites, found 0"),
        (log(line()), "expected 2 test suites, found 1"),
        (log(line(), line(), line()), "expected 2 test suites, found 3"),
        (log(line(), line(passed=0, ignored=9)), "suite 2 ran no test"),
        (log(line(status="FAILED", failed=1), line()), "suite 1: FAILED with 1 failed"),
        (log(line(), line(passed=2)), "5 tests passed, expected at least 6"),
        # A truncated or reformatted summary is not counted as a suite.
        (log(line(), "test result: ok. 3 passed; 0 failed\n"), "found 1"),
    ],
)
def test_incomplete_failed_or_empty_runs_are_rejected(text, message):
    assert any(message in error for error in counts.problems(text, 2, 6))


def test_exhaustive_small_domain_matches_independent_oracle():
    # Independent oracle over every combination of two suites' outcomes.
    for (s1, p1, f1), (s2, p2, f2), floor in itertools.product(
        itertools.product(["ok", "FAILED"], [0, 1, 4], [0, 1]),
        itertools.product(["ok", "FAILED"], [0, 1, 4], [0, 1]),
        [0, 1, 5, 9],
    ):
        text = log(line(s1, p1, f1), line(s2, p2, f2))
        expected_ok = s1 == s2 == "ok" and f1 == f2 == 0 and p1 > 0 and p2 > 0 and p1 + p2 >= floor
        assert (counts.problems(text, 2, floor) == []) == expected_ok


def run(path, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def test_cli_exit_status_and_messages(tmp_path):
    good = tmp_path / "good.log"
    good.write_text(log(line(passed=5), line(passed=4)))
    result = run(good, "--suites", "2", "--min-passed", "9")
    assert result.returncode == 0 and "2 suites, 9 passed, 2 ignored" in result.stdout
    result = run(good, "--suites", "2", "--min-passed", "10")
    assert result.returncode == 1 and "9 tests passed, expected at least 10" in result.stderr
    assert run(good, "--suites", "0", "--min-passed", "1").returncode == 2
    assert run(good, "--suites", "1", "--min-passed", "-1").returncode == 2
    assert run(tmp_path / "missing.log", "--suites", "1", "--min-passed", "0").returncode != 0
