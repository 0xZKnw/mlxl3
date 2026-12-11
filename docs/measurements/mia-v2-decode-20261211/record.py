"""Archive four already-qualified blocks in acquisition order (control, candidate, candidate, control)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
from measure import IDENTITY, SEEDS, atomic, evidence, qualify, require

DIRECTORY = Path(__file__).resolve().parent
ROW_KEYS = IDENTITY + ["decode_tps", "decode_seconds", "prefill_tps", "ttft_seconds", "elapsed_seconds"]


def conditions(data):
    power = data.get("power", "")
    battery = re.search(r"(\d+)%;", power)
    free = re.search(r"memory free percentage:\s*(\d+)%", data.get("memory", ""))
    swap = re.search(r"used = ([0-9.]+)M", data.get("swap", ""))
    return {"power": "battery" if "Battery Power" in power else "AC" if "AC Power" in power else None,
            "charge_pct": int(battery.group(1)) if battery else None,
            "free_memory_pct": int(free.group(1)) if free else None,
            "swap_used_mib": float(swap.group(1)) if swap else None,
            "no_thermal_warning_reported": "No thermal warning level" in data.get("thermal", "")}


def pack(path, report, mode):
    raw = path.read_bytes()
    result = json.loads(raw)
    require(result["mode"] == mode and result["status"] == "complete", "incomplete source")
    require(result["prompt_sha256"] == report["workload"]["prompt_sha256"] and result["checkpoint"] == report["workload"]["checkpoint_revision"], "input identity mismatch")
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,24}", result["label"]), "invalid label")
    packed = {k: result[k] for k in ["label","binary_sha256","driver_sha256","started_at","finished_at","reference_sha256"] if k in result}
    packed["source_sha256"] = hashlib.sha256(raw).hexdigest()
    packed["engine_options"] = {k:v for k,v in result["settings"]["engine_options"].items() if k.startswith("MLXL3_") and re.fullmatch(r"-?\d+|reference|optimized",v)}
    for key in ("binary_sha256","driver_sha256","reference_sha256"):
        require(key not in packed or re.fullmatch("[0-9a-f]{64}", packed[key]), "invalid source digest")
    for k in ("conditions_before","conditions_after"):
        packed[k] = conditions(result[k])
    for k in ("rows","warmup"):
        rows = []
        for row in result[k]:
            require(re.fullmatch("[0-9a-f]{64}", row["history_sha256"]) and re.fullmatch("[0-9a-f]{16}", row["token_hash"]), "invalid output digest")
            require(row["group"] in ("warmup","greedy","sampled"), "unexpected group")
            for name in ROW_KEYS:
                if name in ("token_hash","history_sha256","group","mtp_depth_blocks"):
                    continue
                require(row[name] is None or type(row[name]) in (int,float), "unexpected nonnumeric statistic")
            hist = row["mtp_depth_blocks"]
            require(hist is None or isinstance(hist,list) and len(hist)==4 and all(type(i) is int and i>=0 for i in hist), "invalid depth histogram")
            rows.append({name: row[name] for name in ROW_KEYS})
        packed[k] = rows
    if mode == "quality":
        qualify(packed["rows"])
    else:
        require([r["seed"] for r in packed["rows"]] == list(SEEDS) and all(r["group"] == "sampled" and r["depth"] == 1 and r["cached_prompt_tokens"] == 3072 for r in packed["rows"]), "inconsistent timed block")
    return packed


def variant(block):
    return block["binary_sha256"], block["engine_options"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, default=DIRECTORY / "campaign.json")
    p.add_argument("--quality", type=Path, nargs="+", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("blocks", nargs=4, type=Path)
    a = p.parse_args()
    require(re.fullmatch(r"[A-Z][A-Z0-9_-]{0,31}",a.stage), "invalid stage name")
    report = json.loads(a.report.read_bytes())
    for f in a.quality:
        data = pack(f, report, "quality")
        report["qualifications"][data["source_sha256"]] = data
    blocks = [pack(f,report,"timed") for f in a.blocks]
    require(variant(blocks[0]) == variant(blocks[3]) and variant(blocks[1]) == variant(blocks[2]) and variant(blocks[0]) != variant(blocks[1]), "blocks do not form a two-variant crossover")
    for block in blocks:
        q = report["qualifications"][block["reference_sha256"]]
        require(variant(q) == variant(block) and q["driver_sha256"] == block["driver_sha256"], "missing matching qualification")
        require([evidence(x) for x in block["rows"]] == [evidence(x) for x in q["rows"] if x["group"] == "sampled"], "timed results diverge")
    require(all([evidence(x) for x in b["rows"]] == [evidence(x) for x in blocks[0]["rows"]] for b in blocks[1:]), "variant outputs differ")
    require(all(a["finished_at"] <= b["started_at"] for a,b in zip(blocks,blocks[1:])), "block order or overlap")
    def stats(positions):
        rows = [r for i in positions for r in blocks[i]["rows"]]
        return {"samples":len(rows),"median_tok_s":median(r["decode_tps"] for r in rows),
                "weighted_tok_s":sum(r["generated_tokens"]-1 for r in rows) / sum(r["decode_seconds"] for r in rows),
                "block_medians_tok_s":[median(r["decode_tps"] for r in blocks[i]["rows"]) for i in positions]}
    baseline,candidate = stats([0,3]),stats([1,2])
    pairs = [[100*(c["decode_tps"]/b["decode_tps"]-1) for b,c in zip(blocks[i]["rows"],blocks[j]["rows"])] for i,j in [(0,1),(3,2)]]
    result = {"baseline":baseline,"candidate":candidate,"median_change_pct":100*(candidate["median_tok_s"]/baseline["median_tok_s"]-1),
              "paired_changes_pct_in_seed_order":pairs,"blocks":blocks}
    old = report["comparisons"].get(a.stage)
    require(old is None or old == result, "stage already has a different result; use a new stage name")
    report["comparisons"][a.stage] = result
    atomic(a.report,report)


if __name__ == "__main__":
    main()
