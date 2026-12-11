#!/usr/bin/env python3
"""Summarise a `campaign.sh` directory: median [min–max] per app and scenario, warmup excluded.

usage: summarize.py CAMPAIGN_DIR [OUT.json]
Every run is listed with its state; a failed run is reported, never averaged in.
"""
import json, pathlib, statistics, sys

def load(root):
    runs = []
    for f in sorted(pathlib.Path(root).glob("*/result.json")):
        tag = f.parent.name.split("-")[0]
        try:
            d = json.loads(f.read_text())
        except ValueError:
            d = {"ok": False, "error": "unreadable result.json"}
        d["tag"] = tag
        d["dir"] = f.parent.name
        runs.append(d)
    return runs

def phase(run, name):
    return next((p for p in run.get("phases", []) if p["name"] == name), None)

METRICS = [
    ("launch → window (s)", lambda r: r.get("launch_to_window_s")),
    ("footprint at window (MiB)", lambda r: r.get("footprint_mib_at_window")),
    ("idle: app CPU (%)", lambda r: (phase(r, "idle") or {}).get("cpu_pct")),
    ("idle: app power (mW)", lambda r: (phase(r, "idle") or {}).get("power_mw")),
    ("idle: app GPU (%)", lambda r: (phase(r, "idle") or {}).get("gpu_pct")),
    ("idle: footprint (MiB)", lambda r: (phase(r, "idle") or {}).get("footprint_mib_end")),
    ("idle: WindowServer CPU − baseline (pts)", lambda r: delta(r, "idle", "windowserver_cpu_pct")),
    ("idle: WindowServer GPU − baseline (pts)", lambda r: delta(r, "idle", "windowserver_gpu_pct")),
    ("stream: app CPU (%)", lambda r: (phase(r, "stream") or {}).get("cpu_pct")),
    ("stream: app CPU time (s)", lambda r: (phase(r, "stream") or {}).get("cpu_s")),
    ("stream: app instructions (G)", lambda r: (phase(r, "stream") or {}).get("instructions_g")),
    ("stream: app power (mW)", lambda r: (phase(r, "stream") or {}).get("power_mw")),
    ("stream: app GPU (%)", lambda r: (phase(r, "stream") or {}).get("gpu_pct")),
    ("stream: footprint max (MiB)", lambda r: (phase(r, "stream") or {}).get("footprint_mib_max")),
    ("stream: helpers CPU (%)", lambda r: (phase(r, "stream") or {}).get("helpers_cpu_pct")),
    ("stream: helpers footprint (MiB)", lambda r: (phase(r, "stream") or {}).get("helpers_footprint_mib_end")),
    ("stream: WindowServer CPU − baseline (pts)", lambda r: delta(r, "stream", "windowserver_cpu_pct")),
    ("stream: WindowServer GPU − baseline (pts)", lambda r: delta(r, "stream", "windowserver_gpu_pct")),
    ("Return → complete (s)", lambda r: r.get("return_to_complete_s")),
    ("after reply: app CPU (%)", lambda r: (phase(r, "after") or {}).get("cpu_pct")),
    ("after reply: footprint (MiB)", lambda r: (phase(r, "after") or {}).get("footprint_mib_end")),
]

def delta(run, name, key):
    p, b = phase(run, name), run.get("baseline") or {}
    if not p or key not in p or key not in b:
        return None
    return p[key] - b[key]

def fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    m = statistics.median(values)
    digits = 2 if max(abs(v) for v in values) < 10 else 1 if max(abs(v) for v in values) < 1000 else 0
    return f"{m:.{digits}f} [{min(values):.{digits}f}–{max(values):.{digits}f}] n={len(values)}"

def main():
    root = sys.argv[1]
    runs = load(root)
    print("## Runs")
    for r in runs:
        print(f"- {r['dir']}: {'ok' if r.get('ok') else 'FAILED: ' + str(r.get('error'))}")
    measured = [r for r in runs if r["tag"] != "warmup" and r.get("ok")]
    summary = {}
    for scenario in ("home", "empty", "chat", "long"):
        print(f"\n## {scenario}\n\n| metric | SwiftUI 2.5.20 (A) | Rune prototype (B) |\n|---|---|---|")
        for name, get in METRICS:
            cells = []
            for label in ("swift", "rune"):
                vals = [get(r) for r in measured if r.get("label") == label and r.get("scenario") == scenario]
                cells.append(fmt(vals))
                summary.setdefault(scenario, {}).setdefault(name, {})[label] = [v for v in vals if v is not None]
            if cells != ["—", "—"]:
                print(f"| {name} | {cells[0]} | {cells[1]} |")
    if len(sys.argv) > 2:
        pathlib.Path(sys.argv[2]).write_text(json.dumps({"runs": [{k: r.get(k) for k in ("dir", "ok", "error")} for r in runs],
                                                         "summary": summary}, indent=1))

if __name__ == "__main__":
    main()
