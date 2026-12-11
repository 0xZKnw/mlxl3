"""Exact-prompt Mia v2 bridge campaign. Outputs contain only counters and digests."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
from qwen4_mtp_bridge import Bridge, GREEDY, SAMPLED

REV = "9dbd905998147feb5f9ffb3bb1f794cbd6d842a1"
SEEDS = (42, 43, 44, 45)
IDENTITY = ["group", "depth", "seed", "prompt_tokens", "generated_tokens", "token_hash", "history_sha256",
            "cached_prompt_tokens", "evaluated_prompt_tokens", "mtp_proposed_tokens", "mtp_accepted_tokens",
            "mtp_depth_blocks"]
ORIGINAL = {42: "212c0b876140566a", 43: "74e5cb81dd7b16d7", 44: "80d323f55deef351", 45: "8f1a37d12a86d68a"}
EMPTY = "cbf29ce484222325"


class Invalid(ValueError):
    pass


def require(ok, diagnostic):
    if not ok:
        raise Invalid(diagnostic)


def valid_acceptance(proposed: int, accepted: int, generated: int) -> bool:
    """post: not __return__ or (0 <= accepted <= generated and accepted <= proposed and proposed > 0)"""
    return 0 < proposed and 0 <= accepted <= min(proposed, generated)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_model(path):
    expected = {
        "config.json": "4c127fc1e1ec710bbd8841a65d8cb5cdc464e307a2cca043fab7b1a85df00867",
        "model.safetensors.index.json": "6fec6becc439611f7d595296243c1391e456eb3ec2698e84b09e1a53bf219643",
        "tokenizer.json": "2bb70b6cb55c0f09310ef5374ec6228b21a4c3ab5577dd9b50b22da36da73cf2",
        "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    }
    for name, sha in expected.items():
        require(file_digest(path / name) == sha, "model companion differs: " + name)


def private_prompt(path):
    request = json.loads(path.read_text())
    require(isinstance(request, dict), "invalid request")
    if "messages" in request:
        messages, tools = request["messages"], request["tools"]
    else:
        # Input in the same shape as the recorded pi system and user events.
        sections = request["sections"]
        order = ("preamble", "tools", "rules", "docs", "addendum", "skills", "cwd")
        require(set(sections) == set(order), "system sections changed")
        messages = [{"role": "system", "content": "\n\n".join(sections[k] for k in order)},
                    {"role": "user", "content": request["user"]}]
        tools = [{"type": "function", "function": {k: row[k] for k in ("name", "description", "parameters")}}
                 for row in request["toolsAdded"]]
    require(isinstance(messages, list) and [m.get("role") for m in messages] == ["system", "user"], "unexpected request roles")
    require(all(isinstance(m.get("content"), str) and m["content"] for m in messages), "empty message")
    require(isinstance(tools, list) and len(tools) == 8, "unexpected number of tools")
    return messages, tools


def atomic(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def conditions():
    result = {}
    for k, cmd in {"power": ["pmset", "-g", "batt"], "thermal": ["pmset", "-g", "therm"],
                   "memory": ["memory_pressure", "-Q"], "swap": ["sysctl", "vm.swapusage"]}.items():
        try:
            probe = subprocess.run(cmd, capture_output=True, text=True, timeout=4)
            result[k] = probe.stdout.strip() if probe.returncode == 0 else "unavailable"
        except (OSError, subprocess.TimeoutExpired):
            result[k] = "unavailable"
    return result


def collect(result, group, depth, seed):
    st = result["stats"]
    expected = 32 if group == "greedy" else 48
    out = {k: st.get(k) for k in ("prompt_tokens", "generated_tokens", "cached_prompt_tokens",
            "evaluated_prompt_tokens", "mtp_proposed_tokens", "mtp_accepted_tokens", "mtp_depth_blocks",
            "prefill_tps", "ttft_seconds", "elapsed_seconds", "decode_tps", "decode_seconds")}
    for k in ("prompt_tokens", "generated_tokens", "cached_prompt_tokens", "evaluated_prompt_tokens"):
        require(type(out[k]) is int and out[k] >= 0, "invalid count " + k)
    require(out["prompt_tokens"] == 3243 and 1 < out["generated_tokens"] <= expected, "wrong token count")
    if group == "greedy":
        require(out["generated_tokens"] == expected, "incomplete greedy generation")
    require(out["cached_prompt_tokens"] + out["evaluated_prompt_tokens"] == 3243, "inconsistent cached prefix")
    if group == "sampled":
        require(out["cached_prompt_tokens"] == 3072, "sampled prefix not warm")
    for key in ("decode_tps", "decode_seconds", "elapsed_seconds", "ttft_seconds", "prefill_tps"):
        v = out[key]
        require(type(v) in (float, int) and math.isfinite(v) and v > 0, "invalid " + key)
    token_hash = result["token_hash"]
    require(isinstance(token_hash, str) and re.fullmatch("[a-f0-9]{16}", token_hash) and token_hash != EMPTY, "invalid token digest")
    history = result["cache_context"]
    require(isinstance(history, str) and bool(history), "invalid cache context")
    if depth:
        proposed, accepted, hist = (out[k] for k in ("mtp_proposed_tokens", "mtp_accepted_tokens", "mtp_depth_blocks"))
        require(type(proposed) is int and type(accepted) is int and valid_acceptance(proposed, accepted, out["generated_tokens"]), "invalid MTP acceptance")
        require(isinstance(hist, list) and len(hist) == 4 and all(type(i) is int and i >= 0 for i in hist), "invalid depth histogram")
        # A zero-width final target step increments the active depth without proposing a token.
        require(hist[0] == hist[2] == hist[3] == 0 and proposed <= hist[1] <= proposed + 1, "invalid depth histogram")
    else:
        require(out["mtp_proposed_tokens"] in (None, 0) and out["mtp_accepted_tokens"] in (None, 0), "unexpected AR proposals")
    return {**out, "depth": depth, "group": group, "seed": seed, "token_hash": token_hash, "history_sha256": digest(history.encode())}


def evidence(row):
    return {k: row[k] for k in IDENTITY}


def qualify(rows):
    keys = [(r["group"], r["depth"], r["seed"]) for r in rows]
    required = [("greedy", 0, 42), ("greedy", 1, 42)] + [("sampled", 1, s) for s in SEEDS]
    require(keys == required, "incomplete qualification")
    require(rows[0]["token_hash"] == rows[1]["token_hash"] and rows[0]["history_sha256"] == rows[1]["history_sha256"], "AR/MTP greedy divergence")



def read_reference(path):
    d = json.loads(path.read_text())
    require(d["status"] == "complete" and d["mode"] == "quality" and d["checkpoint"] == REV, "unqualified reference")
    qualify(d["rows"])
    return d


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def run(args):
    if args.out.exists():
        raise SystemExit("output already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write('{"status":"running"}\n')
    out = {"status": "running", "mode": args.mode, "label": args.label, "checkpoint": REV, "rows": [], "warmup": [],
           "started_at": time.time(), "driver_sha256": file_digest(Path(__file__)), "model": "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB"}
    bridge = None
    try:
        os.environ.update(MLXL3_NATIVE_QWEN_PROFILE="reference", MLXL3_QWEN4_PREFIX_STORE="0")
        out["binary_sha256"] = file_digest(args.binary)
        out["settings"] = {"effort": "high", "sampling": SAMPLED, "prefix_store": 0, "profile": "reference",
                           "engine_options": {k: v for k,v in os.environ.items() if k.startswith("MLXL3_") and re.fullmatch(r"-?\d+|reference|optimized",v)}}
        check_model(args.model)
        messages, tools = private_prompt(args.input)
        out["prompt_sha256"] = digest(json.dumps([messages, tools], ensure_ascii=False, sort_keys=True).encode())
        require(out["prompt_sha256"] == "08db36ca87492c8db306de752b4351cedade17f269b326d191f5d2d096242d31", "input differs from recorded workload")
        ref = read_reference(args.reference) if args.reference else None
        if ref:
            require(ref["prompt_sha256"] == out["prompt_sha256"] and ref["driver_sha256"] == out["driver_sha256"], "reference inputs differ")
            out["reference_sha256"] = file_digest(args.reference)
            if args.mode == "timed":
                require(ref["binary_sha256"] == out["binary_sha256"] and ref["settings"] == out["settings"], "timing without matching binary qualification")
        out["conditions_before"] = conditions()
        atomic(args.out, out)
        bridge = Bridge(args.binary.resolve(), args.model.resolve(), [])
        require(bridge.ready(args.timeout).get("mtp_builtin") is True, "builtin MTP unavailable")
        def request(group, depth, seed):
            result = bridge.generate(args.timeout, depth, 32 if group == "greedy" else 48, GREEDY if group == "greedy" else SAMPLED,
                                     messages=messages, conversation="mia-v2-opt-" + str(depth), reuse=True, client_tools=tools,
                                     reasoning_effort="high", seed=seed, presence_penalty=0.0)
            row = collect(result, group, depth, seed)
            bridge.log.clear()
            if group == "warmup":
                out["warmup"].append(row)
            else:
                out["rows"].append(row)
                if ref:
                    match = next((r for r in ref["rows"] if (r["group"],r["depth"],r["seed"]) == (group,depth,seed)), None)
                    require(match and evidence(row) == evidence(match), "candidate/reference divergence")
            atomic(args.out, out)
        if args.mode == "quality":
            request("greedy", 0, 42)
            request("greedy", 1, 42)
        request("warmup", 1, 7)
        for seed in SEEDS:
            request("sampled", 1, seed)
        if args.mode == "quality":
            qualify(out["rows"])
            out["matches_historical"] = {f'{r["group"]}-{r["depth"]}-{r["seed"]}': r["token_hash"] == (
                "e3416d61f866e4c8" if r["group"] == "greedy" else ORIGINAL[r["seed"]]) for r in out["rows"]}
        out["status"] = "complete"
    except BaseException as e:
        out["status"] = "failed"
        out["error"] = str(e) if isinstance(e, Invalid) else type(e).__name__
    finally:
        if bridge:
            try:
                bridge.close()
            except BaseException as e:
                out["status"], out["close_error"] = "failed", type(e).__name__
                if bridge.process.poll() is None:
                    bridge.process.kill()
                    bridge.process.wait(timeout=10)
            finally:
                bridge.process.stdout.close()
                bridge.process.stderr.close()
        out["conditions_after"] = conditions()
        out["finished_at"] = time.time()
        atomic(args.out, out)
    print(args.label, out["status"], out.get("error",""), flush=True)
    return int(out["status"] != "complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--mode", required=True, choices=("quality", "timed"))
    p.add_argument("--binary", required=True, type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--timeout", type=float, default=150)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--reference", type=Path)
    group.add_argument("--baseline", action="store_true")
    a = p.parse_args()
    if a.mode == "timed" and a.baseline or not (0 < a.timeout <= 600):
        p.error("timed requires --reference; timeout must be in (0,600]")
    signal.signal(signal.SIGTERM, interrupted)
    sys.exit(run(a))
