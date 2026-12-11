import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import measure as m


def sample(depth=1):
    st = dict(prompt_tokens=3243, generated_tokens=48, cached_prompt_tokens=3072,
              evaluated_prompt_tokens=171, decode_tps=30., decode_seconds=1.5,
              elapsed_seconds=2., ttft_seconds=.5, prefill_tps=340.,
              mtp_proposed_tokens=28, mtp_accepted_tokens=19, mtp_depth_blocks=[0,28,0,0])
    return dict(stats=st, cache_context="CACHED_PRIVATE_SENTINEL", token_hash=m.ORIGINAL[42])


class Checks(unittest.TestCase):
    def test_input_layouts(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "request"
            order = ("preamble", "tools", "rules", "docs", "addendum", "skills", "cwd")
            sections = {s: s for s in reversed(order)}
            functions = [dict(name=str(i),description="description",parameters={}) for i in range(8)]
            p.write_text(json.dumps(dict(sections=sections,user="test",toolsAdded=functions)))
            messages, tools = m.private_prompt(p)
            self.assertEqual(messages[0]["content"], "\n\n".join(order))
            p.write_text(json.dumps(dict(messages=messages,tools=tools)))
            self.assertEqual(m.private_prompt(p), (messages, tools))

    def test_valid(self):
        row = m.collect(sample(), "sampled", 1, 42)
        self.assertEqual(row["history_sha256"], m.digest(b"CACHED_PRIVATE_SENTINEL"))
        self.assertNotIn("SENTINEL", repr(row))

    def test_final_ar_step_at_output_budget(self):
        result = sample()
        result["stats"].update(mtp_proposed_tokens=29, mtp_accepted_tokens=17, mtp_depth_blocks=[0, 30, 0, 0])
        self.assertEqual(m.collect(result, "sampled", 1, 45)["mtp_proposed_tokens"], 29)
        for steps in (28, 31):
            result["stats"]["mtp_depth_blocks"][1] = steps
            with self.assertRaises(m.Invalid):
                m.collect(result, "sampled", 1, 45)

    def test_invalid_measurements(self):
        for field, value in (("decode_tps",float("nan")), ("generated_tokens",0), ("prompt_tokens",3244),
                             ("mtp_accepted_tokens",29), ("mtp_depth_blocks",[0,27,1,0]), ("cached_prompt_tokens",0),
                             ("mtp_proposed_tokens",True), ("ttft_seconds",None)):
            with self.subTest(field=field), self.assertRaises(m.Invalid):
                x = sample()
                x["stats"][field] = value
                m.collect(x, "sampled", 1, 42)

    def test_missing_digest_and_history(self):
        for field, value in (("cache_context",""),("cache_context",None),("token_hash",m.EMPTY),("token_hash","")):
            x = sample()
            x[field] = value
            with self.assertRaises(m.Invalid):
                m.collect(x, "sampled", 1, 42)

    def test_process_and_gates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "engine"
            binary.write_text("""#!/usr/bin/env python3
import json,os,sys
def emit(x): print(json.dumps(x),flush=True)
emit({"type":"ready","mtp_builtin":True})
for line in sys.stdin:
 q=json.loads(line); behavior=os.environ.get('TEST_BRIDGE_FAILURE','')
 if behavior=='silent': continue
 if behavior=='error':
  emit({"type":"error","request_id":q["request_id"],"message":"PRIVATE_ENGINE_ERROR"});continue
 d=int(q["mtp"]); budget=q["max_tokens"]; seed=q["seed"]
 h="e3416d61f866e4c8" if budget==32 else {7:"157bc223ba422899",42:"212c0b876140566a",43:"74e5cb81dd7b16d7",44:"80d323f55deef351",45:"8f1a37d12a86d68a"}[seed]
 c="CACHED_PRIVATE_SENTINEL"
 if behavior=='mutant' and budget==48 and seed==43: c+="!"
 s=dict(prompt_tokens=3243,generated_tokens=budget,cached_prompt_tokens=3072 if budget==48 else 0,
 evaluated_prompt_tokens=171 if budget==48 else 3243,decode_tps=30.,decode_seconds=1.5,elapsed_seconds=2.,ttft_seconds=.5,prefill_tps=340.,
 mtp_proposed_tokens=28 if d else None,mtp_accepted_tokens=19 if d else None,mtp_depth_blocks=[0,28,0,0] if d else None)
 emit({"type":"complete","request_id":q["request_id"],"stats":s,"token_hash":h,"cache_context":c})
""")
            binary.chmod(0o700)
            def attempt(label, mode, ref=None):
                args = argparse.Namespace(model=root, input=root/"input", binary=binary, mode=mode, reference=ref, out=root/label, label=label, timeout=0.6, baseline=ref is None)
                with patch.object(m, "check_model"), patch.object(m,"digest",side_effect=lambda data: "08db36ca87492c8db306de752b4351cedade17f269b326d191f5d2d096242d31" if b"PRIVATE_USER_SENTINEL" in data else __import__("hashlib").sha256(data).hexdigest()), patch.object(m,"conditions",return_value={}), patch.object(m,"private_prompt",return_value=([{"role":"user","content":"PRIVATE_USER_SENTINEL"}],[])), contextlib.redirect_stdout(io.StringIO()):
                    rc = m.run(args)
                text = args.out.read_text()
                self.assertNotIn("PRIVATE",text)
                return rc, json.loads(text)
            rc, d = attempt("A","quality")
            self.assertEqual(rc,0)
            self.assertEqual(len(d["rows"]),6)
            rc,d = attempt("B","quality",root/"A")
            self.assertEqual(rc,0)
            rc,d = attempt("B1","timed",root/"B")
            self.assertEqual(rc,0)
            self.assertEqual(len(d["rows"]),4)
            for behavior in ("mutant","error","silent"):
                with self.subTest(behavior=behavior), patch.dict(m.os.environ,{"TEST_BRIDGE_FAILURE":behavior}):
                    rc,d = attempt(behavior,"quality",root/"A")
                    self.assertEqual((rc,d["status"]),(1,"failed"))
                    if behavior=="mutant":
                        self.assertEqual(d["rows"][-1]["seed"],43)
                rc,d=attempt(behavior+"-timed","timed",root/behavior)
                self.assertEqual((rc,d["status"]),(1,"failed"))
            with self.assertRaises(SystemExit):
                attempt("A","quality")


if __name__ == "__main__":
    unittest.main()
