"""Consistency of the GitHub workflows: triggers, path filters and coverage.

Path filters skip whole workflows, so a renamed file or a new fixture missing
from a filter would silently stop a check from running on the changes it covers.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))
# Oldest major of each official action that runs on Node 24.
NODE24 = {
    "actions/checkout": 5,
    "actions/setup-python": 6,
    "actions/setup-node": 5,
    "actions/upload-artifact": 6,
    "actions/download-artifact": 7,
    "actions/cache": 5,
}
# Check workflows: path filtered, so a daily full run catches what the filters miss.
CHECKS = {
    "check.yml",
    "rust.yml",
    "kani.yml",
    "desktop.yml",
    "quantization.yml",
    "rune-desktop.yml",
}
# Swift files under tests/ that are not checks of their own, or are run by hand
# on a physical Mac (named in their first line).
NOT_HOSTED_SWIFT = {
    "image-model-fixtures.swift",  # shared fixtures, compiled into other checks
    "table-rendering-check.swift",  # combined with response-ui-check.swift
    "model-storage-ui-check.swift",  # combined with desktop-experience-check.swift
    "image-saving-settings-check.swift",  # combined with image-history-ui-check.swift
    "local-model-startup-check.swift",  # physical local model
    "streaming-performance.swift",  # benchmark with a real engine
}


def load(path):
    # PyYAML reads the bare `on:` key as the boolean True.
    data = yaml.safe_load(path.read_text())
    data["on"] = data.pop(True, data.get("on"))
    return data


def glob_regex(pattern):
    """GitHub filter glob: `**` crosses directories, `*` and `?` do not."""
    out = ""
    index = 0
    while index < len(pattern):
        if pattern.startswith("**", index):
            out += ".*"
            index += 2
        elif pattern[index] == "*":
            out += "[^/]*"
            index += 1
        elif pattern[index] == "?":
            out += "[^/]"
            index += 1
        else:
            out += re.escape(pattern[index])
            index += 1
    return re.compile(out + r"\Z")


def selected(patterns, path):
    """Whether a GitHub `paths` list selects path: the last matching pattern wins."""
    verdict = False
    for pattern in patterns:
        negated = pattern.startswith("!")
        if glob_regex(pattern.lstrip("!")).match(path):
            verdict = not negated
    return verdict


def test_glob_semantics_match_github_filters():
    assert selected(["native/**"], "native/src/lib.rs")
    assert not selected(["tests/*.rs"], "tests/fixtures/a.rs")
    assert selected(["tests/fixtures/**"], "tests/fixtures/a/b.json")
    assert selected(["**", "!*.md"], "docs/a.md") and not selected(["**", "!*.md"], "README.md")
    assert selected(["**", "!docs/*.md", "docs/env-variables.md"], "docs/env-variables.md")
    assert not selected(["**", "!docs/*.md", "docs/env-variables.md"], "docs/guide.md")
    assert selected(["tests/fake-*.py"], "tests/fake-mode-engine.py")
    assert not selected([], "anything")


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflow_parses_and_pins_node24_actions(path):
    data = load(path)
    assert data["on"] and data["jobs"]
    for job in data["jobs"].values():
        assert "timeout-minutes" in job, f"{path.name}: a job without timeout"
        for step in job.get("steps", []):
            action = step.get("uses", "")
            name, _, version = action.partition("@")
            if name in NODE24:
                assert int(version.lstrip("v").split(".")[0]) >= NODE24[name], action


def test_every_check_workflow_is_path_filtered():
    names = {path.name for path in WORKFLOWS}
    assert CHECKS <= names
    for name in CHECKS:
        assert load(ROOT / ".github/workflows" / name)["on"]["pull_request"]["paths"], name


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_path_filtered_workflows_share_filters_and_run_daily(path):
    triggers = load(path)["on"]
    push = (triggers.get("push") or {}).get("paths")
    pull = (triggers.get("pull_request") or {}).get("paths")
    if push is None and pull is None:
        return
    # Release-driven workflows may filter only their development triggers.
    if "release" not in triggers:
        assert push == pull, f"{path.name}: push and pull_request filters differ"
    if path.name in CHECKS:
        assert "workflow_dispatch" in triggers, path.name
        crons = [entry.get("cron") for entry in triggers.get("schedule") or []]
        assert crons and all(crons), f"{path.name}: no daily backstop run"
    for pattern in push or pull:
        bare = pattern.lstrip("!")
        if pattern.startswith("!") or bare == "**":
            continue
        assert any(glob_regex(bare).match(str(f.relative_to(ROOT))) for f in tracked(bare)), (
            f"{path.name}: filter {pattern!r} selects no repository file"
        )


def tracked(pattern):
    """Repository files under the pattern's fixed prefix (cheap enough for these filters)."""
    prefix = re.split(r"[*?]", pattern, maxsplit=1)[0]
    base = ROOT / prefix
    if base.is_file():
        return [base]
    folder = base if base.is_dir() else base.parent
    return [f for f in folder.rglob("*") if f.is_file() and ".git" not in f.parts]


def desktop_paths():
    return load(ROOT / ".github/workflows/desktop.yml")["on"]["pull_request"]["paths"]


def test_every_hosted_swift_check_is_run_by_a_script_or_workflow():
    runners = "".join(
        (ROOT / name).read_text()
        for name in [
            "scripts/check-desktop.sh",
            "scripts/check-studios.sh",
            "scripts/check-studio-workspace.sh",
            ".github/workflows/desktop.yml",
            ".github/workflows/rust.yml",
        ]
    )
    unused = [
        swift.name
        for swift in sorted((ROOT / "tests").glob("*.swift"))
        if swift.name not in runners and swift.name not in NOT_HOSTED_SWIFT
    ]
    assert unused == [], f"Swift checks no workflow runs: {unused}"
    for name in NOT_HOSTED_SWIFT:
        assert (ROOT / "tests" / name).exists(), name


def test_desktop_filter_covers_every_file_the_desktop_checks_read():
    patterns = desktop_paths()
    scripts = ["check-desktop.sh", "check-studios.sh", "check-studio-workspace.sh"]
    read = set()
    for name in scripts:
        lines = (ROOT / "scripts" / name).read_text().splitlines()
        text = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
        read |= set(re.findall(r"\b(tests/[\w./-]+\.\w+|docs/images/[\w./-]+)", text))
        read |= set(re.findall(r"\b(scripts/[\w.-]+\.sh)", text))
    assert len(read) > 20
    missing = sorted(path for path in read if not selected(patterns, path))
    assert missing == [], f"desktop.yml does not run when these change: {missing}"
    # The app itself and the Swift checks are always covered.
    assert selected(patterns, "apps/MLXL3Studio/Sources/MLXL3Studio/StudioModel.swift")
    assert selected(patterns, "tests/studio-modes-check.swift")
    assert not selected(patterns, "native/src/lib.rs")


def test_rust_filter_covers_the_engine_and_the_files_its_tests_read():
    patterns = load(ROOT / ".github/workflows/rust.yml")["on"]["pull_request"]["paths"]
    for path in ["native/src/main.rs", "Cargo.lock", "build.rs", "tests/quantize_cli.rs"]:
        assert selected(patterns, path), path
    sources = [*(ROOT / "native").rglob("*.rs"), *(ROOT / "tests").glob("*.rs")]
    literal = re.compile(r'"((?:docs|tests)/[\w./-]+)"')
    read = {match for source in sources for match in literal.findall(source.read_text())}
    existing = sorted(path.rstrip("/") for path in read if (ROOT / path.rstrip("/")).exists())
    assert existing
    missing = [path for path in existing if not selected(patterns, path)]
    assert missing == [], f"rust.yml does not run when these change: {missing}"
