"""CPU checks for the Qwen4 draft vocabulary. No checkpoint or tokenizer needed."""

import hashlib
import itertools
from pathlib import Path

import pytest

from scripts import qwen4_mtp_vocab as vocab


def test_replacements_balance_groups_and_keep_seen_rows():
    old = {0, 255, 256, 257, 258, 259, 260, 248_044, 248_076}
    counts = [{258: 9, 306: 2, 302: 2, 301: 1}, {302: 8, 303: 5}, {304: 2}, {305: 1}]
    assert vocab.replacements(old, counts, 2) == [(259, 302), (260, 303)]
    assert vocab.replacements(old, counts, 4) == [
        (256, 302),
        (257, 303),
        (259, 304),
        (260, 305),
    ]
    assert vocab.replacements(old, [{256: 2, 257: 1}], 4096) == []
    assert vocab.replacements(old, [{301: 1}], 0) == []


def test_independent_exhaustive_single_group_has_maximum_coverage():
    # Exhaust all 162 small instances and all feasible competing subsets.
    old = {256, 258}
    universe = {256, 257, 258, 259}
    for values in itertools.product(range(1, 4), repeat=3):
        for observed in [(256, 257, 259), (257, 258, 259)]:
            counts = dict(zip(observed, values, strict=True))
            for limit in range(3):
                pairs = vocab.replacements(old, [counts], limit)
                result = (old - {a for a, _ in pairs}) | {b for _, b in pairs}
                assert len(result) == len(old)
                assert len(pairs) <= limit
                scores = [
                    sum(counts.get(i, 0) for i in candidate)
                    for candidate in itertools.combinations(universe, 2)
                    if len(old.difference(candidate)) <= limit
                    and old.intersection(counts).issubset(candidate)
                ]
                assert sum(counts.get(i, 0) for i in result) == max(scores)


def test_control_ids_and_bad_inputs(tmp_path):
    old = {255, 256, 248_044}
    protected = {0: 1, 248_076: 2, 248_320: 3, -1: 4}
    assert vocab.replacements(old, [protected], 4) == []
    assert vocab.replacements(old, [{257: 1, 258: 9}], 4) == [(256, 258)]
    for groups, limit in [([], 2), ([{}], 1), ([{257: 1}], -1)]:
        with pytest.raises(ValueError):
            vocab.replacements(old, groups, limit)
    wrong = tmp_path / "input.txt"
    wrong.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        vocab.checked_bytes(wrong, vocab.TOKENIZER)


def test_shipped_delta_reconstructs_balanced_identity():
    data = Path(__file__).resolve().parents[1] / "native/data"
    base = set(
        map(
            int,
            vocab.checked_bytes(data / "qwen36_mtp_vocab.txt", vocab.LEGACY).splitlines(),
        )
    )
    for i in range(79_616):
        if len(base) == 79_616:
            break
        base.add(i)
    delta = (data / "qwen4_mtp_balanced.txt").read_bytes()
    assert (
        hashlib.sha256(delta).hexdigest()
        == "cb7b8003851a07fb0f3dc186ca30fb068105dcd0f1ee67fea3795186bea5db76"
    )
    for line in delta.splitlines():
        old, new = map(int, line.split())
        assert old in base and new not in base
        base.remove(old)
        base.add(new)
    assert len(base) == 79_616
    assert set(range(248_044, 248_077)) <= base
    assert vocab.digest(base) == vocab.BALANCED
