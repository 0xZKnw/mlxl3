import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import record


class ArchiveChecks(unittest.TestCase):
    def test_crossover_requires_matching_outputs_and_an_authenticated_qualification(self):
        published = json.loads((record.DIRECTORY / "campaign.json").read_text())
        stage = published["comparisons"]["MUL1"]
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            quality_files = []
            refs = {}
            def fixture(block, mode, i):
                return {**block,"label":mode+str(i),"checkpoint":published["workload"]["checkpoint_revision"],
                        "prompt_sha256":published["workload"]["prompt_sha256"],"mode":mode,"status":"complete",
                        "conditions_after":{},"conditions_before":{},"settings":{"engine_options":block["engine_options"]}}
            for i, block in enumerate(published["qualifications"].values()):
                f = dest / (str(i)+"-q.json")
                f.write_text(json.dumps(fixture(block,"quality",i)))
                quality_files.append(str(f))
                refs[block["source_sha256"]] = hashlib.sha256(f.read_bytes()).hexdigest()
            files = []
            for i, block in enumerate(stage["blocks"]):
                f = dest / f"{i}-t.json"
                result = fixture(block,"timed",i)
                result["reference_sha256"] = refs[block["reference_sha256"]]
                f.write_text(json.dumps(result))
                files.append(str(f))
            output = dest / "archive.json"
            published["qualifications"] = {}
            published["comparisons"] = {}
            output.write_text(json.dumps(published))
            cmd = ["record","--report",str(output),"--quality",*quality_files,"--stage","TEST",*files]
            with patch("sys.argv",cmd):
                record.main()
            expected = output.read_bytes()
            result = json.loads(expected)["comparisons"]["TEST"]
            self.assertAlmostEqual(result["baseline"]["weighted_tok_s"],stage["baseline"]["weighted_tok_s"])
            self.assertAlmostEqual(result["median_change_pct"],3.30151403,places=3)
            f = Path(files[1])
            original = json.loads(f.read_bytes())
            for field, value in (("token_hash","1111111111111111"),("history_sha256","private-text"),
                                 ("cached_prompt_tokens",0),("decode_tps","private-text")):
                mutated = json.loads(json.dumps(original))
                mutated["rows"][1][field] = value
                f.write_text(json.dumps(mutated))
                with self.subTest(field=field), patch("sys.argv",cmd), self.assertRaises(ValueError):
                    record.main()
                self.assertEqual(output.read_bytes(),expected)
            original["reference_sha256"] = "a"*64
            f.write_text(json.dumps(original))
            with patch("sys.argv",cmd), self.assertRaises(KeyError):
                record.main()
            self.assertEqual(output.read_bytes(),expected)


if __name__ == "__main__":
    unittest.main()
