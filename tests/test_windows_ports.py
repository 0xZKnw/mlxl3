"""Windows ports of Mac engine files must be re-reviewed when the Mac file changes.

`apps/MLXL3Windows/core/ports.json` records, for each ported file, the git blob of the native
source it was last reviewed against. A native change (a security or parsing fix, say) then fails
this test instead of silently missing Windows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "apps/MLXL3Windows/core/ports.json"


def git_blob(data: bytes) -> str:
    """`git hash-object` of these bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def load_ports() -> list[dict]:
    ports = json.loads(LEDGER.read_text(encoding="utf-8"))["ports"]
    assert ports, "the ledger lists no port"
    return ports


def test_git_blob_matches_git_hash_object():
    # Known values from `git hash-object --stdin` (hello + newline, then empty input).
    assert git_blob(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert git_blob(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_ledger_entries_are_complete_and_unique():
    ports = load_ports()
    seen = set()
    for port in ports:
        assert set(port) == {"windows", "native", "reviewed_blob", "not_ported"}, port
        assert (ROOT / port["windows"]).is_file(), port["windows"]
        assert (ROOT / port["native"]).is_file(), port["native"]
        assert len(port["reviewed_blob"]) == 40 and int(port["reviewed_blob"], 16) >= 0
        assert port["windows"] not in seen
        seen.add(port["windows"])


@pytest.mark.parametrize("port", load_ports(), ids=lambda port: port["native"])
def test_native_source_was_reviewed_for_windows(port):
    current = git_blob((ROOT / port["native"]).read_bytes())
    assert current == port["reviewed_blob"], (
        f"{port['native']} changed since its Windows port ({port['windows']}) was reviewed. "
        f"Read `git diff {port['reviewed_blob']} {current}`, port what applies to Windows, then "
        f"set reviewed_blob to {current} in apps/MLXL3Windows/core/ports.json and update not_ported."
    )


def test_a_changed_native_file_is_reported():
    # The check must fail on a one-byte change, not only on a missing file.
    port = dict(load_ports()[0])
    data = (ROOT / port["native"]).read_bytes() + b"\n"
    assert git_blob(data) != port["reviewed_blob"]


def test_shared_structured_module_is_not_copied_back():
    # The Windows core compiles the native file through #[path]; a copy would drift again.
    assert not (ROOT / "apps/MLXL3Windows/core/src/structured.rs").exists()
    lib = (ROOT / "apps/MLXL3Windows/core/src/lib.rs").read_text(encoding="utf-8")
    assert '#[path = "../../../../native/src/structured.rs"]\npub mod structured;' in lib
