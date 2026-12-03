#!/usr/bin/env python3
"""AGENT-2026-12-03-STATUS-LINE: A/B of the engine's status line on a real model.

Drives the real bridge (release engine of this branch) and the real sandbox MCP server
(`--agent-tools`, production Agent sources) on disposable copies, with the Desktop app's
Agent request: native tools, default permissions, the production system instructions
(`instructions.json`, printed by print_instructions.swift), 256 tool rounds, no token limit.
Arm A omits `agent_status`, arm B sends `true`; tasks bugfix / rename / question
(AGENT-2026-11-23-GPU-TRIAL), order A B B A per task.

usage: status_line_trial.py ENGINE REGISTRY MODEL HELPER INSTRUCTIONS.json OUT.json

The verdict never trusts the model: test scripts run afterwards, file contents checked. A
timeout, a bridge error or a missing `complete` is a failed run, never a pass; `status` is
`complete` only when every run finished. Criteria and their verdicts are in the report.
"""
import json
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

READY_SECONDS = 900
EVENT_SECONDS = 600
RUN_SECONDS = 900
CONTEXT = 32768
TOOL_ROUNDS = 256           # StudioModel.agentLoopToolRounds
MAX_TOKENS = -1             # the engine's agent loop: no app budget
STATUS = "[Status:"
# Inkling 2 Mini generation_config: temperature 1, nothing else (the app's default path).
SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0}

TASKS = {
    "bugfix": {
        "prompt": "The test script test.sh fails. Find the bugs in the project and fix them so "
                  "that `sh test.sh` prints PASS. Run the test to confirm.",
        "files": {
            "src/stats.pl": (
                "use strict;\nuse warnings;\n\n"
                "sub mean {\n    my @values = @_;\n    return 0 unless @values;\n"
                "    my $sum = 0;\n    $sum += $_ for @values;\n"
                "    return $sum / (scalar(@values) - 1);\n}\n\n"
                "sub median {\n    my @sorted = sort @_;\n    my $middle = int(@sorted / 2);\n"
                "    return $sorted[$middle];\n}\n\n1;\n"),
            "test.sh": (
                "#!/bin/sh\n"
                "out=$(perl -e 'require \"./src/stats.pl\"; print mean(1, 2, 3), \" \", "
                "median(10, 9, 2), \"\\n\"')\n"
                "if [ \"$out\" = \"2 9\" ]; then echo PASS; else echo \"FAIL: got $out, "
                "expected 2 9\"; exit 1; fi\n"),
            "README.md": "# Stats\n\nSmall Perl helpers. Run `sh test.sh`.\n",
        },
    },
    "rename": {
        "prompt": "Rename the function fetchUser to loadUser everywhere in the project "
                  "(definition, every call and the docs). Then confirm with `sh check.sh`.",
        "files": {
            "src/api.js": "export function fetchUser(id) {\n  return request(`/users/${id}`);\n}\n",
            "src/profile.js": "import { fetchUser } from './api.js';\n\nexport async function "
                              "profile(id) {\n  const user = await fetchUser(id);\n  return user.name;\n}\n",
            "src/admin.js": "import { fetchUser } from './api.js';\n\nexport const ban = "
                            "async (id) => (await fetchUser(id)).ban();\n",
            "src/cache.js": "const seen = new Map();\n// fetchUser results are cached here.\n"
                            "export const remember = (user) => seen.set(user.id, user);\n",
            "README.md": "# Users\n\nCall `fetchUser(id)` to get a user.\n",
            "check.sh": ("#!/bin/sh\nif grep -rn fetchUser src README.md; then echo FAIL; exit 1; fi\n"
                         "n=$(grep -rno loadUser src README.md | wc -l | tr -d ' ')\n"
                         "if [ \"$n\" = 7 ]; then echo PASS; else echo \"FAIL: $n loadUser\"; exit 1; fi\n"),
        },
    },
    "question": {
        "prompt": "How many TODO comments are in this project, and which files contain them? "
                  "Answer with the total and the list of files. Do not change any file.",
        "files": {
            "src/main.c": "int main(void) {\n  // TODO: parse arguments\n  return run();\n}\n",
            "src/run.c": "// TODO: handle errors\nint run(void) {\n  /* TODO: log */\n  return 0;\n}\n",
            "src/util/strings.c": "// helpers\n// TODO: unicode\n",
            "docs/notes.md": "# Notes\n\n- TODO: write the manual\n- TODO: add examples\n- done: setup\n",
            "src/empty.c": "// nothing to do here\n",
        },
    },
}
NEGATION = re.compile(r"\b(no|none|zero|0|nothing|not|without|doesn't|does not)\b", re.IGNORECASE)


def oracle(task, root, answer):
    """Independent verdict: never the model's own claim."""
    def sh(script):
        result = subprocess.run(["/bin/sh", script], cwd=root, capture_output=True, text=True,
                                timeout=30)
        return result.returncode == 0 and result.stdout.strip().endswith("PASS")
    if task == "bugfix":
        return sh("test.sh") and (root / "test.sh").read_text() == TASKS["bugfix"]["files"]["test.sh"]
    if task == "rename":
        return sh("check.sh") and (root / "check.sh").read_text() == TASKS["rename"]["files"]["check.sh"]
    if task == "question":
        unchanged = all((root / path).read_text() == text
                        for path, text in TASKS["question"]["files"].items())
        names = ["main.c", "run.c", "strings.c", "notes.md"]
        total = re.search(r"\b6\b|\bsix\b", answer, re.IGNORECASE) is not None
        # AGENT-2026-11-23-GPU-TRIAL corrected verdict: empty.c may be named as holding none
        empty_ok = all(NEGATION.search(line) for line in answer.splitlines() if "empty.c" in line)
        return unchanged and total and all(name in answer for name in names) and empty_ok
    raise ValueError(task)


def plan():
    """(task, arm): A B for each task, then B A in reverse task order (A B B A per task)."""
    first = [(task, arm) for task in ("bugfix", "rename", "question") for arm in ("A", "B")]
    second = [(task, arm) for task in ("question", "rename", "bugfix") for arm in ("B", "A")]
    return first + second


class BridgeError(RuntimeError):
    pass


def main():
    engine, registry_source, model, helper, instructions_path, out = sys.argv[1:7]
    setup = json.loads(Path(instructions_path).read_text())
    work = Path(tempfile.mkdtemp(prefix="mlxl3-status-trial-"))
    root = work / "files"
    studio = work / "studio"
    studio.mkdir()
    project = studio / "project.json"
    registry = work / "registry" / "models.json"
    registry.parent.mkdir()
    entry = json.loads(Path(registry_source).read_text())["models"][model]
    registry.write_text(json.dumps({"version": 1, "models": {model: entry}}))
    (registry.parent / "mcp.json").write_text(json.dumps({"version": 1, "mcpServers": {
        "exa": {"enabled": False, "url": "https://mcp.exa.ai/mcp"},
        "sandbox": {"enabled": True, "command": str(Path(helper).resolve()),
                    "args": ["--agent-tools", str(root), str(project), "long-calls"],
                    "callTimeoutSeconds": 43}}}))
    expected = sorted(f"sandbox.{name}" for name in setup["tools"])
    report = {"id": "AGENT-2026-12-03-STATUS-LINE", "engine": engine, "model": model,
              "model_path": entry.get("path"), "helper": helper, "sampling": SAMPLING,
              "context": CONTEXT, "tool_rounds": TOOL_ROUNDS, "max_tokens": MAX_TOKENS,
              "instructions": setup["instructions"], "permissions": setup["permissions"],
              "status": "running", "runs": []}

    def save():
        Path(out).write_text(json.dumps(report, indent=1, ensure_ascii=False))

    stderr = open(Path(out).with_suffix(".stderr.log"), "w")
    process = subprocess.Popen(
        [engine, "--registry", str(registry), "bridge", model, "--context-length", str(CONTEXT)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, bufsize=1)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)

    def read_event(seconds):
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not selector.select(timeout=left):
                raise BridgeError(f"no event within {seconds} s")
            line = process.stdout.readline()
            if not line:
                raise BridgeError(f"bridge exited (code {process.poll()})")
            try:
                return json.loads(line)
            except json.JSONDecodeError as error:
                raise BridgeError(f"invalid event line: {line[:200]!r}") from error

    def send(message):
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    try:
        while True:
            event = read_event(READY_SECONDS)
            if event.get("type") == "error":
                raise BridgeError(f"bridge error before ready: {event.get('message')}")
            if event.get("type") == "ready":
                report["ready"] = {k: event.get(k) for k in (
                    "model", "runtime_commit", "agent_loop_supported", "live_prompt_cache_supported",
                    "tool_rounds_supported", "dspark_supported") if k in event}
                break
        live = report["ready"].get("live_prompt_cache_supported") is True
        for index, (task, arm) in enumerate(plan()):
            if root.exists():
                shutil.rmtree(root)
            for path, text in TASKS[task]["files"].items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(text)
            project.write_text(json.dumps({"permissions": setup["permissions"]}))
            send({"type": "set_mcp", "enabled": True, "request_id": f"mcp-{index}"})
            while True:
                event = read_event(EVENT_SECONDS)
                if event.get("type") == "mcp_status" and event.get("request_id") == f"mcp-{index}":
                    break
            catalog = sorted(tool["function"]["name"] for tool in event.get("mcp_tool_catalog", []))
            run = {"index": index, "task": task, "arm": arm, "tools": catalog,
                   "mcp_errors": event.get("mcp_errors")}
            if catalog != expected:
                run.update(status="setup-failed", error=f"unexpected tool catalog {catalog}")
                report["runs"].append(run)
                save()
                continue
            request_id = f"agent-{index}"
            request = {"type": "generate", "request_id": request_id,
                       "conversation_id": f"status-{index}-{time.time_ns()}",
                       "messages": [{"role": "system", "content": setup["instructions"]},
                                    {"role": "user", "content": TASKS[task]["prompt"]}],
                       "max_tokens": MAX_TOKENS, "tool_rounds": TOOL_ROUNDS, "mcp_enabled": True,
                       **SAMPLING}
            if live:
                request["live_prompt_cache"] = True
            if arm == "B":
                request["agent_status"] = True
            send(request)
            started = time.monotonic()
            answer, calls, results, arguments, error, complete = "", [], [], [], None, None
            timed_out = False
            while complete is None and error is None:
                if time.monotonic() - started > RUN_SECONDS and not timed_out:
                    process.send_signal(signal.SIGUSR1)  # the Desktop app's cancellation
                    timed_out = True
                event = read_event(EVENT_SECONDS)
                if event.get("request_id") not in (None, request_id):
                    continue
                kind = event.get("type")
                if kind == "delta" and event.get("phase") == "answer":
                    answer += event.get("text", "")
                elif kind == "tool_start":
                    calls.append(event.get("tool_name"))
                    arguments.append(json.dumps(event.get("arguments"), ensure_ascii=False))
                elif kind == "tool_result":
                    results.append({"tool": event.get("tool_name"), "is_error": event.get("is_error"),
                                    "text": (event.get("text") or "")[:1500]})
                elif kind == "error":
                    error = event.get("message")
                elif kind == "cancelled":
                    error = f"cancelled after {RUN_SECONDS} s"
                elif kind == "complete":
                    complete = event
            stats = (complete or {}).get("stats", {})
            history = (complete or {}).get("turn_context") or ""
            run.update(
                status="timeout" if timed_out else "finished", error=error,
                passed=bool(complete) and error is None and oracle(task, root, answer),
                seconds=round(time.monotonic() - started, 1),
                tool_rounds=(complete or {}).get("tool_rounds"), tool_calls=len(calls),
                unreadable_calls=calls.count("invalid_tool_call"),
                tool_errors=sum(1 for r in results if r["is_error"]),
                stop_reason=(complete or {}).get("stop_reason"),
                generated_tokens=stats.get("generated_tokens"), decode_tps=stats.get("decode_tps"),
                status_in_answer=STATUS in answer,
                status_in_arguments=any(STATUS in text for text in arguments),
                status_in_shown_results=any(STATUS in r["text"] for r in results),
                status_lines_in_history=history.count(STATUS),
                calls=calls, answer=answer[-3000:], results=results, stats=stats)
            report["runs"].append(run)
            save()
            print(f"[{index + 1}/12] {task}/{arm}: {'PASS' if run['passed'] else 'FAIL'} "
                  f"rounds={run['tool_rounds']} calls={run['tool_calls']} "
                  f"unreadable={run['unreadable_calls']} status_lines={run['status_lines_in_history']} "
                  f"echo={run['status_in_answer'] or run['status_in_arguments']} "
                  f"stop={run['stop_reason']} tokens={run['generated_tokens']} {run['seconds']} s "
                  f"{error or ''}", flush=True)
        report["status"] = ("complete" if len(report["runs"]) == len(plan())
                            and all(r["status"] == "finished" and not r["error"] for r in report["runs"])
                            else "incomplete")
    except BridgeError as error:
        report["status"] = "failed"
        report["error"] = str(error)
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    finally:
        save()
        if process.poll() is None:
            try:
                send({"type": "shutdown"})
                process.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
        stderr.close()
        shutil.rmtree(work, ignore_errors=True)

    arms = {}
    for run in report["runs"]:
        bucket = arms.setdefault(run["arm"], {"runs": 0, "passed": 0, "unreadable": 0, "rounds": 0,
                                              "tokens": 0, "seconds": 0.0, "echo": 0, "errors": 0})
        bucket["runs"] += 1
        bucket["passed"] += int(bool(run.get("passed")))
        bucket["unreadable"] += run.get("unreadable_calls") or 0
        bucket["rounds"] += run.get("tool_rounds") or 0
        bucket["tokens"] += run.get("generated_tokens") or 0
        bucket["seconds"] += run.get("seconds") or 0
        bucket["echo"] += int(bool(run.get("status_in_answer") or run.get("status_in_arguments")))
        bucket["errors"] += int(run.get("status") != "finished" or bool(run.get("error")))
    report["arms"] = arms
    a, b = arms.get("A", {}), arms.get("B", {})
    report["criteria"] = {
        "1_no_engine_error_or_timeout": report["status"] == "complete",
        "2_status_never_echoed": b.get("echo", 1) == 0 and a.get("echo", 1) == 0,
        "3_passes_B_ge_A_minus_1": bool(a and b) and b["passed"] >= a["passed"] - 1,
        "4_unreadable_B_le_A_plus_1": bool(a and b) and b["unreadable"] <= a["unreadable"] + 1,
        # setup check, not a criterion: B carries the line, A never does
        "setup_B_has_lines_A_none": all((r.get("status_lines_in_history") or 0) == 0
                                        for r in report["runs"] if r["arm"] == "A")
        and all((r.get("status_lines_in_history") or 0) > 0
                for r in report["runs"] if r["arm"] == "B" and (r.get("tool_rounds") or 0) > 0),
    }
    save()
    print(json.dumps({"status": report["status"], "arms": arms, "criteria": report["criteria"]}, indent=1))
    sys.exit(0 if report["status"] == "complete" else 1)


if __name__ == "__main__":
    main()
