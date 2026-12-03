"""The runtime files the app installs are complete locks of the edited requirements.

``runtime/*.in`` hold the direct requirements; ``runtime/lock.sh`` resolves them into the
``*.txt`` files the app installs. Every installed package must be pinned (no version range left
for the day of installation to decide) and, for CUDA, SHA-256 checked.
"""

import re
import unittest
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?\s*(.*)$")


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements(text):
    """(name, spec, hashes) per requirement, joining ``\\`` continuations; options skipped."""
    joined = re.sub(r"\\\n", " ", text)
    result = []
    for line in joined.splitlines():
        line = line.split(" #", 1)[0].strip() if not line.lstrip().startswith("#") else ""
        if not line or line.startswith("-"):
            continue
        hashes = re.findall(r"--hash=sha256:([0-9a-f]{64})", line)
        line = re.sub(r"\s*--hash=\S+", "", line).strip()
        match = NAME.match(line)
        assert match, line
        result.append((canonical(match.group(1)), match.group(3).strip(), hashes))
    return result


def version_tuple(version):
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+")[0]))


def satisfies(version, spec):
    """The subset of PEP 440 the .in files use: comma-separated >=, <, ==."""
    for clause in filter(None, (c.strip() for c in spec.split(","))):
        op, wanted = re.match(r"(>=|<|==)\s*(\S+)", clause).groups()
        have, want = version_tuple(version), version_tuple(wanted)
        if op == ">=" and not have >= want:
            return False
        if op == "<" and not have < want:
            return False
        if op == "==" and version != wanted:
            return False
    return True


class RuntimeLockTests(unittest.TestCase):
    def check(self, stem, hashed):
        direct = requirements((RUNTIME / f"{stem}.in").read_text(encoding="utf-8"))
        text = (RUNTIME / f"{stem}.txt").read_text(encoding="utf-8")
        self.assertIn("engines/exl3/runtime/lock.sh", text)
        locked = requirements(text)
        self.assertGreater(len(locked), len(direct))
        pins = {}
        for name, spec, hashes in locked:
            with self.subTest(stem=stem, package=name):
                self.assertNotIn(name, pins, "listed twice")
                exact = spec.startswith("==") or re.match(
                    r"^@ https://\S+#sha256=[0-9a-f]{64}$", spec
                )
                self.assertTrue(exact, f"{name} is not pinned: {spec!r}")
                if hashed:
                    self.assertTrue(hashes, f"{name} has no --hash")
                pins[name] = spec
        for name, spec, _ in direct:
            with self.subTest(stem=stem, direct=name):
                self.assertIn(name, pins, "direct requirement missing from the lock")
                if spec.startswith("@"):
                    self.assertEqual(pins[name], spec)
                else:
                    self.assertTrue(satisfies(pins[name][2:], spec), f"{pins[name]} vs {spec}")
        return pins

    def test_cuda_lock_is_complete_and_hashed(self):
        pins = self.check("cuda-windows", hashed=True)
        self.assertIn("torch", pins)
        self.assertIn("markupsafe", pins)  # a transitive dependency is locked too

    def test_rocm_lock_is_complete_and_keeps_the_amd_indexes(self):
        pins = self.check("rocm-wsl", hashed=False)
        self.assertEqual(pins["torch"], "==2.13.0+rocm10.0.0")
        text = (RUNTIME / "rocm-wsl.txt").read_text(encoding="utf-8")
        self.assertIn("--extra-index-url https://stable.repo.amd.com/rocm/pytorch/whl-next/", text)
        self.assertIn("--extra-index-url https://stable.repo.amd.com/rocm/core/whl-next/", text)

    def test_parser_rejects_ranges_and_reads_continuations(self):
        self.assertEqual(
            requirements("a==1 \\\n    --hash=sha256:" + "0" * 64 + "\n"),
            [("a", "==1", ["0" * 64])],
        )
        self.assertTrue(satisfies("3.1.6", ">=3.1,<4"))
        self.assertFalse(satisfies("4.0.0", ">=3.1,<4"))
        self.assertFalse(satisfies("3.0", ">=3.1,<4"))


if __name__ == "__main__":
    unittest.main()
