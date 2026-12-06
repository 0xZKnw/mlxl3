"""SPEED-2026-12-06-QWEN4-PREFIX-STORE: the bridge scenario's verdict rejects every failure."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from qwen4_prefix_store import check

NAMES = ["A1", "B1", "A2", "C1", "A3"]


def rows(cached):
    return [{"request": name, "text_sha256": f"sha-{name}", "prompt_tokens": 3000 + i,
             "cached_prompt_tokens": count}
            for i, (name, count) in enumerate(zip(NAMES, cached))]


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.reference = rows([0, 0, 0, 0, 0])
        self.stored = rows([0, 0, 2560, 2048, 3072])

    def test_a_complete_matching_run_passes(self):
        self.assertEqual(check(self.reference, self.stored, 512), [])

    def test_a_missing_request_fails(self):
        self.assertTrue(check(self.reference, self.stored[:4], 512))
        self.assertTrue(check(self.reference[:4], self.stored, 512))
        self.assertTrue(check([], [], 512))

    def test_a_different_text_fails(self):
        self.stored[2]["text_sha256"] = "other"
        self.assertIn("A2: text differs from the reference", check(self.reference, self.stored, 512))

    def test_different_prompt_tokens_fail(self):
        self.stored[4]["prompt_tokens"] += 1
        self.assertTrue(check(self.reference, self.stored, 512))

    def test_a_missed_cache_hit_fails(self):
        for index in (2, 3, 4):
            for bad in (0, None, 511, 600):
                stored = rows([0, 0, 2560, 2048, 3072])
                stored[index]["cached_prompt_tokens"] = bad
                self.assertTrue(check(self.reference, stored, 512), (index, bad))

    def test_a_hit_on_an_empty_store_fails(self):
        self.stored[0]["cached_prompt_tokens"] = 512
        self.assertTrue(check(self.reference, self.stored, 512))

    def test_a_reference_that_resumed_is_not_a_store_test(self):
        self.reference[2]["cached_prompt_tokens"] = 2560
        self.assertTrue(check(self.reference, self.stored, 512))


if __name__ == "__main__":
    unittest.main()
