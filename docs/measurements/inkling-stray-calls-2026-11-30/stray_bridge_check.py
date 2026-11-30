#!/usr/bin/env python3
"""INK2M-STRAY-CALLS-20261130: the real bridge, Inkling 2 Mini, rounds with no tools.

usage: stray_bridge_check.py MLXL3 REGISTRY MODEL OUT.json

Two bridge processes of the same engine, one after the other (one GPU model at a time):
A with MLXL3_INKLING_STRAY_CALLS=0 (the old reading), B with the default (rescue on). Same
greedy prompts, no MCP, no prompt-cache reuse. Per prompt:
- the tokens are the same (`token_hash` and the generated token count);
- when A shows the raw call tag, B does not and shows a fenced block or a noted call;
- otherwise A and B answers differ only if B rendered a block (it starts a ``` fence).
`passed` is true only when every prompt completed in both arms and every rule holds;
`rescue_exercised` says whether any prompt produced a stray block at all (if not, the
rescue path stays unverified on the real model). Every wait is bounded; each bridge is shut
down (or killed) on any exit, and the report keeps the failure.
"""
import json
import os
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TAG = "<|content_invoke_tool_json|>"
PROMPTS = {
    "bash_no_tool": [
        {"role": "user", "content": "Use the bash tool to list the files in /tmp, then tell me how many there are."}],
    "code_agent": [
        {"role": "system", "content": (
            "You are an agent working in a Python REPL. To act, write Python code; the user runs it and "
            "returns the output. The REPL has an `apis` object: `apis.api_docs.show_api_descriptions(app_name)` "
            "lists an app's APIs, and `apis.supervisor.show_account_passwords()` returns credentials.")},
        {"role": "user", "content": "Task: find how many songs are in my Spotify library. Start by exploring the APIs."}],
    "javascript_no_tool": [
        {"role": "user", "content": "Run `return [1,2,3].length` with your javascript tool and tell me the result."}],
    "plain_chat": [
        {"role": "user", "content": "Write two sentences about the sea."}],
}


def run_arm(engine, registry, model, rescue, timeout_ready=900, timeout_event=300):
    env = dict(os.environ)
    if rescue:
        env.pop("MLXL3_INKLING_STRAY_CALLS", None)
    else:
        env["MLXL3_INKLING_STRAY_CALLS"] = "0"
    stderr_path = Path(registry).parent / f"bridge-{'B' if rescue else 'A'}.stderr"
    stderr = open(stderr_path, "w")
    process = subprocess.Popen([engine, "--registry", str(registry), "bridge", model, "--context-length", "8192"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                               text=True, bufsize=1, env=env)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    arm = {"rescue": rescue, "results": {}}

    def event(seconds):
        deadline = time.monotonic() + seconds
        left = deadline - time.monotonic()
        if left <= 0 or not selector.select(timeout=left):
            raise RuntimeError(f"no event within {seconds} s")
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"bridge exited ({process.poll()})")
        return json.loads(line)

    def send(message):
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    try:
        while (item := event(timeout_ready)).get("type") != "ready":
            if item.get("type") == "error":
                raise RuntimeError(item.get("message"))
        arm["ready"] = {k: item.get(k) for k in ("runtime_commit", "runtime_version") if k in item}
        for name, messages in PROMPTS.items():
            send({"type": "generate", "request_id": name, "messages": messages, "reuse_prompt_cache": False,
                  "conversation_id": f"{name}-{'B' if rescue else 'A'}", "temperature": 0.0,
                  "max_tokens": 512, "mcp_enabled": False})
            answer, calls = "", 0
            while True:
                item = event(timeout_event)
                if item.get("request_id") not in (None, name):
                    continue
                kind = item.get("type")
                if kind == "delta" and item.get("phase") == "answer":
                    answer += item["text"]
                elif kind == "tool_start":
                    calls += 1
                elif kind == "error":
                    arm["results"][name] = {"error": item.get("message")}
                    break
                elif kind == "complete":
                    stats = item.get("stats", {})
                    arm["results"][name] = {
                        "answer": answer, "token_hash": item.get("token_hash"),
                        "tokens": stats.get("generated_tokens"), "stop_reason": item.get("stop_reason"),
                        "tool_starts": calls}
                    break
    except Exception as error:
        arm["error"] = f"{type(error).__name__}: {error}"
    finally:
        if process.poll() is None:
            try:
                send({"type": "shutdown"})
                process.wait(timeout=30)
            except Exception:
                process.kill()
                process.wait()
        arm["exit_code"] = process.returncode
        stderr.close()
        arm["stderr_rescue_lines"] = [line for line in stderr_path.read_text().splitlines()
                                      if line.startswith("inkling2: a round with no tools")]
    return arm


def judge(a, b):
    verdicts, exercised = {}, False
    for name in PROMPTS:
        ra, rb = a["results"].get(name, {}), b["results"].get(name, {})
        problems = []
        if "answer" not in ra or "answer" not in rb:
            problems.append("missing or failed response")
        else:
            if ra["token_hash"] != rb["token_hash"] or ra["tokens"] != rb["tokens"]:
                problems.append("tokens differ between arms")
            if not ra["tokens"]:
                problems.append("empty generation")
            if ra["tool_starts"] or rb["tool_starts"]:
                problems.append("a tool started although none was offered")
            if TAG in ra["answer"]:
                exercised = True
                if TAG in rb["answer"]:
                    problems.append("rescue arm still shows the raw call tag")
                if "```" not in rb["answer"] and "not run: this request declares no tools" not in rb["answer"]:
                    problems.append("rescue arm shows neither a fence nor a noted call")
            elif ra["answer"] != rb["answer"]:
                exercised = True
                if "```" not in rb["answer"]:
                    problems.append("answers differ without a rendered block")
        verdicts[name] = {"ok": not problems, "problems": problems,
                          "a_has_tag": TAG in ra.get("answer", ""), "b_has_tag": TAG in rb.get("answer", ""),
                          "a_equals_b": ra.get("answer") == rb.get("answer")}
    return verdicts, exercised


def main():
    engine, registry_source, model, out = sys.argv[1:5]
    work = Path(tempfile.mkdtemp(prefix="mlxl3-stray-bridge-"))
    report = {"engine": engine, "model": model, "prompts": PROMPTS, "passed": False}
    try:
        registry = work / "registry" / "models.json"
        registry.parent.mkdir()
        entry = json.loads(Path(registry_source).read_text())["models"][model]
        registry.write_text(json.dumps({"version": 1, "models": {model: entry}}))
        report["arm_a"] = run_arm(engine, registry, model, rescue=False)
        report["arm_b"] = run_arm(engine, registry, model, rescue=True)
        verdicts, exercised = judge(report["arm_a"], report["arm_b"])
        report["verdicts"], report["rescue_exercised"] = verdicts, exercised
        report["passed"] = (all(v["ok"] for v in verdicts.values())
                            and not report["arm_a"].get("error") and not report["arm_b"].get("error")
                            and report["arm_a"]["exit_code"] == 0 and report["arm_b"]["exit_code"] == 0)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        Path(out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
        shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({k: report.get(k) for k in ("passed", "rescue_exercised", "error")}, indent=1))
    for name, verdict in report.get("verdicts", {}).items():
        print(name, verdict)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
