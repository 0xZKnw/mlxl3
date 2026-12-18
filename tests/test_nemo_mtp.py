import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts import nemo_mtp as mtp


def test_header_and_only_mtp_ranges(monkeypatch):
    entries = {f"mtp_{i}": {"data_offsets": [i, i + 1]} for i in range(4141)}
    entries["output"] = {"data_offsets": [4141, 4151]}
    entries["mtp_last"] = {"data_offsets": [4151, 1388354598]}
    data = b"\0" * 8 + json.dumps(entries).encode()
    monkeypatch.setattr(mtp, "fetch", lambda *_: data)
    with pytest.raises(ValueError, match="header"):
        mtp.plan()
    monkeypatch.setattr(mtp, "HEADER", hashlib.sha256(data).hexdigest())
    header, ranges = mtp.plan()
    base = len(data)
    assert ranges == [(base, base + 4141), (base + 4151, base + 1388354598)]
    assert len(header) % 8 == 0 and int.from_bytes(header[:8], "little") == len(header) - 8
    result = json.loads(header[8:])
    assert "output" not in result and result["mtp_last"]["data_offsets"] == [4141, 1388354588]


@pytest.mark.parametrize(
    "response", [b"", b"200 ", b"206 bytes 1-3/2301104020", b"206 bytes 0-2/2301104020"]
)
def test_wrong_or_truncated_range(monkeypatch, response):
    def run(args, **kwargs):
        assert 0 < kwargs["timeout"] <= 300 and kwargs["check"]
        Path(args[args.index("-o") + 1]).write_bytes(b"xx")
        return subprocess.CompletedProcess(args, 0, stdout=response)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError):
        mtp.fetch(0, 3)


def test_publish_only_verified_file(tmp_path, monkeypatch):
    dest = tmp_path / "draft"
    monkeypatch.setattr(mtp, "plan", lambda: (b"meta", [(1, 3), (6, 8)]))

    def interrupted(start, end):
        if start == 6:
            raise subprocess.TimeoutExpired("curl", 90)
        return b"ab"

    monkeypatch.setattr(mtp, "fetch", interrupted)
    with pytest.raises(subprocess.TimeoutExpired):
        mtp.extract(dest)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(mtp, "fetch", lambda start, end: bytes([start, end]))
    with pytest.raises(ValueError, match="checksum"):
        mtp.extract(dest)
    assert not list(tmp_path.iterdir())
    expected = b"meta\x01\x03\x06\x08"
    monkeypatch.setattr(mtp, "SHA256", hashlib.sha256(expected).hexdigest())
    mtp.extract(dest)
    with pytest.raises(FileExistsError):
        mtp.extract(dest)
    assert dest.read_bytes() == expected
