"""Extract Mistral 5 Nano's draft layer from the pinned Shelf EXL3-INT8 export."""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "kusuriya-labs/NemoChonk-Nano-95B-A7B-Preview-EXL3-INT8"
REV = "791d8242d4a87ee782be21033d3b712e08f8886c"
HEADER = "42833269ef1f3c85f6684d9812d1fc41b5c92b59d9e07dda7c11f4e791776d39"
SHA256 = "f75abb1f08ef56cbbb055342f12b5ad84b916f847090bed1174443c88c4760ce"
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/model-00006-of-00006.int8_w32.safetensors"


def fetch(start, end):
    size = end - start
    if start < 0 or not 0 < size <= 64 << 20:
        raise ValueError("invalid range")
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "chunk"
        result = subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "2",
                "--max-time",
                "90",
                "--max-filesize",
                str(size),
                "-r",
                f"{start}-{end - 1}",
                "-o",
                str(output),
                "-w",
                "%{http_code} %header{content-range}",
                URL,
            ],
            timeout=285,
            check=True,
            capture_output=True,
        )
        if (
            result.stdout != f"206 bytes {start}-{end - 1}/2301104020".encode()
            or output.stat().st_size != size
        ):
            raise ValueError(f"bad range response: {result.stdout!r}")
        return output.read_bytes()


def plan():
    entries = {}
    ranges = []
    offset = 0
    data = fetch(0, 414552)
    if hashlib.sha256(data).hexdigest() != HEADER:
        raise ValueError("unexpected safetensors header")
    for key, tensor in json.loads(data[8:]).items():
        if not key.startswith("mtp_"):
            continue
        start, end = tensor["data_offsets"]
        if ranges and ranges[-1][1] == len(data) + start:
            ranges[-1] = ranges[-1][0], len(data) + end
        else:
            ranges.append((len(data) + start, len(data) + end))
        tensor["data_offsets"] = [offset, offset + end - start]
        entries[key] = tensor
        offset += end - start
    if len(entries) != 4142 or offset != 1388354588:
        raise ValueError("incomplete draft layer")
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    return len(header).to_bytes(8, "little") + header, ranges


def extract(dest):
    if dest.exists():
        raise FileExistsError(dest)
    header, ranges = plan()
    digest = hashlib.sha256(header)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "draft"
        with staged.open("xb") as out:
            out.write(header)
            for start, end in ranges:
                for pos in range(start, end, 64 << 20):
                    data = fetch(pos, min(pos + (64 << 20), end))
                    digest.update(data)
                    out.write(data)
                print(start, end - start, flush=True)
        if digest.hexdigest() != SHA256:
            raise ValueError("unexpected Shelf MTP checksum")
        dest.hardlink_to(staged)
    print(digest.hexdigest(), dest)


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
