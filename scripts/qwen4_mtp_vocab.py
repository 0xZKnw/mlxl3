"""Reproduce the compact Qwen4 draft delta with tokenizers==0.23.1.

Use a clean local tree at 839a523805b84d194331d0d4a7f5d4e8c824717b and
Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB at 9dbd905998147feb5f9ffb3bb1f794cbd6d842a1.
Run python scripts/qwen4_mtp_vocab.py TREE MODEL/tokenizer.json OUTPUT
and cmp OUTPUT native/data/qwen4_mtp_balanced.txt. No generation or network.
Counts are coverage on calibration data, never a held-out evaluation.
"""

import argparse
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
LEGACY = "88d5b483a849ae9245b78b69f41f11cdfc8b5c024f0786c1c8196263857cc93e"
CORPUS = "c375766cd8030d0677f6d800737a6db5dd8353cc4a33af7fdc2260a0efafe730"
BALANCED = "478140ef33568b8443112c52333e7086234e112a0f2c59ffeb88d412d53970f5"
ADDED = 248_044
ROWS = 79_616
LIMIT = 4096


def corpus(root: Path) -> dict[str, list[str]]:
    """Only production sources, localized UI labels and pre-Qwen4 release notes."""
    notes = root / "docs/releases/desktop"
    groups = {}
    for language, versions in (
        ("fr", "0.3.1 0.4.0 0.4.1 0.4.2 1.2.1 1.2.2 1.4.4 1.4.5 1.4.6 1.4.8 1.5.0"),
        (
            "en",
            "0.4.5 0.4.6 1.0.0 1.0.1 1.0.2 1.0.3 1.1.0 1.1.1 1.1.2 1.1.3 1.2.0 1.3.0 1.4.0 1.4.2 1.4.3",
        ),
    ):
        groups[language] = [
            (notes / f"release-v{v}.md").read_text(encoding="utf-8") for v in versions.split()
        ]
    studio = root / "apps/MLXL3Studio/Sources/MLXL3Studio"
    for path in sorted(studio.glob("*.swift")):
        if not re.search("Check|Test|Bench|Demo|Fixture|Preview", path.stem):
            for fr, en in re.findall(
                r'\bL\("([^"\n]+)",\s*"([^"\n]+)"\)', path.read_text(encoding="utf-8")
            ):
                groups["fr"].append(fr)
                groups["en"].append(en)
    groups["code"] = [
        path.read_text(encoding="utf-8")
        for path in [
            *sorted((root / "src/mlxl3_quantizer").glob("*.py")),
            *(
                root / f"scripts/{name}.py"
                for name in ("build_manifest", "mlxl3_publish", "package_engine")
            ),
        ]
    ]
    groups["tools"] = [
        (root / directory / name).read_text(encoding="utf-8").partition("#[cfg(test)]")[0]
        for directory in ("native/src", "apps/MLXL3Rune/src")
        for name in ("mcp.rs", "tool_call.rs")
    ]
    return groups


def replacements(
    legacy: set[int], groups: list[dict[int, int]], limit: int
) -> list[tuple[int, int]]:
    """Round-robin, skipping duplicates within each group's frequency ranking.

    pre: limit >= 0 and bool(groups) and all(groups)
    post: len(__return__) <= limit
    post: all(256 <= a < ADDED and 256 <= b < ADDED for a, b in __return__)
    post: all(a in legacy and b not in legacy for a, b in __return__)
    """
    if not groups or not all(groups) or limit < 0:
        raise ValueError("empty calibration group or invalid budget")
    seen = set().union(*groups)
    removable = sorted(i for i in legacy - seen if 256 <= i < ADDED)
    budget = min(limit, len(removable))
    rankings = [
        iter(
            sorted(
                (i for i in group.keys() - legacy if 256 <= i < ADDED),
                key=lambda i: (-group[i], i),
            )
        )
        for group in groups
    ]
    keep = set()
    while len(keep) < budget:
        before = len(keep)
        for ranking in rankings:
            token = next((i for i in ranking if i not in keep), None)
            if token is not None:
                keep.add(token)
                if len(keep) == budget:
                    break
        if before == len(keep):
            break
    return list(zip(removable[len(removable) - len(keep) :], sorted(keep), strict=True))


def digest(ids: set[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *sorted(ids))).hexdigest()


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {path.name}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path, help="new delta file, must not already exist")
    args = parser.parse_args()
    import tokenizers

    if tokenizers.__version__ != "0.23.1":
        raise ValueError("reproduction requires tokenizers==0.23.1")
    tok = tokenizers.Tokenizer.from_buffer(checked_bytes(args.tokenizer, TOKENIZER))
    data = checked_bytes(args.source / "native/data/qwen36_mtp_vocab.txt", LEGACY)
    base = set(map(int, data.splitlines()))
    base.update(sorted(set(range(ROWS)) - base)[: ROWS - len(base)])
    texts = corpus(args.source)
    corpus_sha = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    if corpus_sha != CORPUS:
        raise ValueError("unexpected corpus, use a clean 839a5238 tree")
    counts = {
        label: Counter(
            token for text in group for token in tok.encode(text, add_special_tokens=False).ids
        )
        for label, group in texts.items()
    }
    swaps = replacements(base, list(counts.values()), LIMIT)
    result = (base - {old for old, _ in swaps}) | {new for _, new in swaps}
    if digest(result) != BALANCED or len(result) != ROWS:
        raise ValueError("invalid calibration")
    with args.output.open("xb") as file:
        file.write("".join(f"{old} {new}\n" for old, new in swaps).encode())
    print(
        "corpus",
        corpus_sha,
        "legacy",
        digest(base),
        "balanced",
        digest(result),
        "pairs",
        len(swaps),
    )
    for label, group in counts.items():
        print(
            label,
            group.total(),
            sum(group[i] for i in base),
            sum(group[i] for i in result),
        )


if __name__ == "__main__":
    main()
