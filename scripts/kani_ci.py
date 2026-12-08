"""Run every compiled CPU Kani harness once, with finite budgets and durable verdicts."""

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

SHARDS = ("core", "flash", "routes", "speculative", "allocator")
VERSION = "0.68.0"
API_HARNESS = "openai::proofs::validated_usage_respects_budget_without_total_overflow"
PARSER_HARNESS = (
    "flash_support::verification::layer_slot_parser_checks_last_two_utf8_bytes_and_full_shape"
)
INVALID_BUDGET_HARNESS = (
    "flash_cache_profile::verification::cache_allocation_rejects_every_invalid_two_layer_budget"
)
FAILED_FILL_HARNESS = "flash_support::verification::failed_fill_invalidates_ready_keys_without_releasing_pending_slots"
# Harnesses in `#[cfg(test)]` modules are absent from the `--lib` inventory, and a
# `--lib --tests` listing hits the Kani 0.68.0 catch_unwind ICE, so they are named
# here (checked against the source by tests) and each one gets its own verdict.
TEST_ONLY_HARNESSES = (
    "flash_cache_profile::shared::global_frequency_aging_matches_wide_arithmetic_for_all_counters",
    "flash_profile::readback_profile_accepts_exactly_valid_bounded_durations",
    "flash_profile::stage_retention_restores_symbolic_nested_scopes",
    "flash_profile::cross_layer_ancestry_checks_actual_two_event_parent_guards",
    "flash_profile::native_allocation_attributes_two_symbolic_requests_exclusively",
)
LIBRARY = ["cargo", "kani", "--lib", "--no-default-features"]
# The API proof is `#[cfg(kani)]` in the `mlxl3-rs` binary. A bare `--tests` also
# selects `mlxl3-hybrid`, whose required `hybrid-dispatch` feature is off here, so
# the test build of `mlxl3-rs` is selected explicitly: one compiled instance.
TARGETS = {
    API_HARNESS: ["cargo", "kani", "--no-default-features", "--bin", "mlxl3-rs", "--tests"],
    **{
        name: ["cargo", "kani", "--lib", "--tests", "--no-default-features"]
        for name in TEST_ONLY_HARNESSES
    },
}
MAX_PARTS = 64
# Concurrent proofs per job. Every `cargo kani --harness` recompiles the crate for
# its harness, so each worker owns a copy of the listed build (its own
# CARGO_TARGET_DIR); sharing one would let a neighbour overwrite the artifacts a
# running proof is reading.
MAX_WORKERS = 8
# A proof recorded at this length or more runs alone. Next to two others on a
# 4-vCPU hosted runner a proof took up to 2.48 times its recorded duration
# (Actions run 48048335440, 541 proofs, 3 workers), so a longer one could reach
# the 600 s harness budget only because of its neighbours.
EXCLUSIVE_SECONDS = 200.0
# kani-compiler codegen for this crate exceeds 6 GiB of address space on the
# hosted runners; 12 GiB still bounds CBMC while leaving headroom to compile.
MEMORY_BYTES = 12 * 1024**3
OBLIGATIONS = Path(__file__).with_name("kani_obligations.json")
# Per-harness wall seconds from a recorded CI run; only used to balance parts.
DURATIONS = Path(__file__).with_name("kani_durations.json")


def required_names():
    names = json.loads(OBLIGATIONS.read_text())["required_harnesses"]
    if not names or len(names) != len(set(names)):
        raise ValueError("empty or duplicate obligation manifest")
    return names


def check_obligations(names):
    missing = set(required_names()) - set(names)
    if missing:
        raise ValueError("missing proof obligations: " + ", ".join(sorted(missing)))


def worker_count(value):
    """Parse a worker count in [1, MAX_WORKERS]."""
    if not re.fullmatch(r"[1-9]\d*", value) or int(value) > MAX_WORKERS:
        raise argparse.ArgumentTypeError(f"workers must be an integer in [1, {MAX_WORKERS}]")
    return int(value)


def positive_seconds(value):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 5400:
        raise argparse.ArgumentTypeError("duration must be finite and in (0, 5400]")
    return value


def inventory_names(payload):
    if payload.get("kani-version") != VERSION or payload.get("file-version") != "0.1":
        raise ValueError("unexpected Kani inventory version")
    if payload.get("contract-harnesses") != {} or payload.get("contracts") != []:
        raise ValueError("contract harnesses require an explicit orchestration update")
    groups = payload.get("standard-harnesses")
    if not isinstance(groups, dict) or not all(isinstance(v, list) for v in groups.values()):
        raise ValueError("invalid harness inventory")
    names = [name for group in groups.values() for name in group]
    if not names or not all(isinstance(n, str) and re.fullmatch(r"[\w:]+", n) for n in names):
        raise ValueError("empty or invalid harness inventory")
    if len(names) != len(set(names)):
        raise ValueError("duplicate library harness")
    if payload.get("totals") != {
        "standard-harnesses": len(names),
        "contract-harnesses": 0,
        "functions-under-contract": 0,
    }:
        raise ValueError("incomplete harness inventory")
    return sorted(names)


def shard_for(name: str) -> str:
    """post: __return__ in SHARDS"""
    module = name.split("::", 1)[0]
    if name.startswith("flash_support::grouped_route_verification::"):
        return "routes"
    if module == "flash_cache_profile":
        return "allocator"
    if module in ("flash_support", "flash_draft_budget"):
        return "flash"
    if module == "speculative":
        return "speculative"
    return "core"


def select_names(names, shard):
    selected = [n for n in names if shard == "all" or shard_for(n) == shard]
    if not selected:
        raise ValueError(f"shard {shard} selected zero harnesses")
    return selected


def parse_part(value):
    """Parse K/N with 1 <= K <= N <= MAX_PARTS."""
    match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", value)
    if not match or not int(match[1]) <= int(match[2]) <= MAX_PARTS:
        raise argparse.ArgumentTypeError(f"part must be K/N with 1 <= K <= N <= {MAX_PARTS}")
    return int(match[1]), int(match[2])


def select_part(names, part):
    """Deterministic round-robin over sorted names: the N parts are disjoint and cover all."""
    index, count = part
    selected = [n for i, n in enumerate(sorted(names)) if i % count == index - 1]
    if not selected:
        raise ValueError(f"part {index}/{count} selected zero harnesses")
    return selected


def measured_seconds():
    seconds = json.loads(DURATIONS.read_text()).get("seconds")
    if (
        not isinstance(seconds, dict)
        or not seconds
        or not all(
            isinstance(name, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
            for name, value in seconds.items()
        )
    ):
        raise ValueError("invalid Kani duration record")
    return seconds


def select_balanced_part(names, part, seconds):
    """Longest-first assignment to the least loaded part, from measured durations.

    Deterministic (ties broken by name, then by part index); the N parts are
    disjoint and cover all names. A harness without a recorded duration counts as
    the median recorded one, so new proofs are still assigned.
    """
    index, count = part
    known = sorted(seconds[name] for name in names if name in seconds)
    default = known[len(known) // 2] if known else 1.0
    weight = {name: seconds.get(name, default) for name in names}
    loads = [0.0] * count
    members = [[] for _ in range(count)]
    for name in sorted(set(names), key=lambda name: (-weight[name], name)):
        slot = min(range(count), key=lambda k: (loads[k], k))
        loads[slot] += weight[name]
        members[slot].append(name)
    selected = sorted(members[index - 1])
    if not selected:
        raise ValueError(f"part {index}/{count} selected zero harnesses")
    return selected


def proof_record(name):
    return {
        "name": name,
        "status": "pending",
        "expected_instances": 1,
        "command": TARGETS.get(name, LIBRARY)
        + ["-Z", "stubbing", "--exact", "--harness", name, "--jobs", "1"]
        + ["--output-format", "regular"],
    }


def check_verdict(output, name, expected):
    if "not enough arguments, inserting non-deterministic value" in output:
        return False
    checked = re.findall(r"Checking harness ([\w:]+)\.\.\.", output)
    summaries = re.findall(
        r"Complete - (\d+) successfully verified harnesses, (\d+) failures, (\d+) total\.",
        output,
    )
    covers = re.findall(r"\*\* (\d+) of (\d+) cover properties satisfied", output)
    stubs = re.findall(r"^\s+- Stub: (.+)$", output, re.MULTILINE)
    allowed_stubs = {
        INVALID_BUDGET_HARNESS: ["allocate_valid_levels -> reject_unreachable_dp"],
        PARSER_HARNESS: ["super :: parse_slot_capacity -> proof_two_byte_capacity"],
        FAILED_FILL_HARNESS: ["super :: slru :: Slru :: clear -> reject_unreachable_slru_clear"],
    }.get(name, [])
    return (
        checked == [name] * expected
        and summaries == [(str(expected), "0", str(expected))]
        and output.count("VERIFICATION:- SUCCESSFUL") == expected
        and "VERIFICATION:- FAILED" not in output
        and all(found == total for found, total in covers)
        and stubs == allowed_stubs
    )


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def stop_group(child):
    # Also kill descendants if the direct child already exited.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def run_process(command, log, timeout, env=None, on_start=None):
    started = time.monotonic()
    result = {"command": command, "status": "process_error", "returncode": None}
    with log.open("w") as output:
        child = subprocess.Popen(
            ["prlimit", f"--as={MEMORY_BYTES}", "--", *command],
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        if on_start is not None:
            on_start(child)
        try:
            child.wait(timeout=timeout)
            result["status"] = "completed" if child.returncode == 0 else "process_error"
            if child.returncode < 0:
                result["status"] = "signal"
        except subprocess.TimeoutExpired:
            result["status"] = "timeout"
        except (KeyboardInterrupt, InterruptedError):
            result["status"] = "interrupted"
        finally:
            stop_group(child)
        result["returncode"] = child.returncode
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def parser_loop_bounds(output):
    """Resolve the pinned compiler's loop IDs; reject missing or ambiguous mappings."""
    if re.findall(r"Checking harness ([\w:]+)\.\.\.", output) != [PARSER_HARNESS]:
        raise ValueError("foreign or missing parser loop inventory")
    loops = re.findall(
        r"^Loop ([\w$]+\.\d+):\n\s+file [^\n]+ function ([^\n]+)$", output, re.MULTILINE
    )
    result = []
    for function, number, bound in [
        ("core::str::validations::run_utf8_validation", 0, 10),
        ("core::str::validations::run_utf8_validation", 1, 17),
        ("core::str::validations::run_utf8_validation", 2, 4),
        ("flash_support::parse_layer_slots", 0, 4),
    ]:
        matches = [
            name for name, pretty in loops if pretty == function and name.endswith(f".{number}")
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one loop for {function}.{number}, got {len(matches)}")
        result.append(f"{matches[0]}:{bound}")
    return ",".join(result)


def execute_proof(record, log, timeout, deadline, env=None, on_start=None):
    # Discovery and verification share one harness budget, including compilation.
    proof_deadline = min(deadline, time.monotonic() + timeout)
    if record["name"] == PARSER_HARNESS:
        discovery = list(record["command"])
        discovery[discovery.index("--output-format") + 1] = "old"
        discovery += ["-Z", "unstable-options", "--cbmc-args", "--show-loops"]
        inventory_log = log.with_suffix(".loops.log")
        preparation = run_process(
            discovery,
            inventory_log,
            max(0, proof_deadline - time.monotonic()),
            env=env,
            on_start=on_start,
        )
        record["loop_inventory"] = dict(preparation, log=inventory_log.name)
        inventory = inventory_log.read_text(errors="replace")
        if preparation["status"] != "completed":
            log.write_text("Parser loop discovery failed:\n" + inventory)
            return dict(preparation, stage="loop_inventory")
        try:
            bounds = parser_loop_bounds(inventory)
        except ValueError as error:
            log.write_text(f"Parser loop discovery failed: {error}\n" + inventory)
            return dict(
                preparation, status="invalid_output", error=str(error), stage="loop_inventory"
            )
        record["command"] += ["-Z", "unstable-options", "--cbmc-args", "--unwindset", bounds]
    remaining = proof_deadline - time.monotonic()
    if remaining <= 0:
        log.write_text("Harness budget exhausted during preparation\n")
        return {"status": "budget_exhausted", "seconds": 0, "returncode": None}
    return run_process(record["command"], log, remaining, env=env, on_start=on_start)


def failure_diagnostic(status, output):
    """Classify evidence without promoting tool failures to counterexamples."""
    if status == "success":
        return "verified"
    if status in {"timeout", "budget_exhausted", "interrupted"}:
        return status
    lowered = output.lower()
    if any(
        word in lowered for word in ("internal compiler error", "compiler unexpectedly panicked")
    ):
        return "compiler_internal_error"
    if any(
        word in lowered
        for word in ("out of memory", "std::bad_alloc", "memory exhausted", "failed to allocate")
    ):
        return "out_of_memory"
    failed_lines = [
        line for line in lowered.splitlines() if re.search(r"\b(?:failure|failed)\b", line)
    ]
    if any("unwind" in line for line in failed_lines):
        return "unwinding_incomplete"
    # Require a failed property line, not merely VERIFICATION FAILED or a
    # successful dead-object check elsewhere in a failing backend transcript.
    if any(
        re.search(r"status\s*:\s*failure|\[[^]]+\].*:\s*failure\s*$", line) for line in failed_lines
    ):
        return "property_failure_reported"
    return "unclassified_tool_or_verdict_failure"


def finish_record(record, result, log):
    record.update(result)
    output = log.read_text(errors="replace")
    if record["status"] == "completed":
        record["status"] = (
            "success"
            if check_verdict(output, record["name"], record["expected_instances"])
            else "invalid_output"
        )
    record["diagnostic"] = failure_diagnostic(record["status"], output)
    # Backend failures are not automatically counterexamples (e.g. allocation failure).
    print(f"{record['status']}: {record['name']} ({record['seconds']}s)", flush=True)
    if record["status"] != "success":
        # Keep the full log artifact, and expose a bounded diagnostic in the
        # job log even if artifact download is unavailable.
        print("\n".join(output.splitlines()[-35:]), flush=True)


def proof_log(directory, index, record):
    return directory / f"{index:03d}-{record['name'].replace('::', '-')}.log"


def run_proofs(records, directory, report, report_path, timeout, deadline, environments=None):
    if environments is not None and len(environments) > 1:
        return run_parallel_proofs(
            records, directory, report, report_path, timeout, deadline, environments
        )
    for index, record in enumerate(records):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            for pending in records[index:]:
                pending["status"] = "budget_exhausted"
            break
        log = proof_log(directory, index, record)
        record["log"] = log.name
        record["status"] = "running"
        save_report(report_path, report)
        result = execute_proof(record, log, min(timeout, remaining), deadline)
        finish_record(record, result, log)
        save_report(report_path, report)
        if record["status"] == "interrupted":
            break
    return conclude(records, report, report_path)


def conclude(records, report, report_path):
    report["status"] = (
        "success" if records and all(r["status"] == "success" for r in records) else "failure"
    )
    save_report(report_path, report)
    return report["status"] == "success"


def longest_first(records, seconds):
    """Start order for the workers: longest recorded proof first, then by name.

    An unrecorded proof counts as the median recorded one, as in the part balance.
    """
    known = sorted(seconds[r["name"]] for r in records if r["name"] in seconds)
    default = known[len(known) // 2] if known else 1.0
    return sorted(
        range(len(records)),
        key=lambda i: (-seconds.get(records[i]["name"], default), records[i]["name"]),
    )


def run_parallel_proofs(records, directory, report, report_path, timeout, deadline, environments):
    """Run the records on len(environments) workers, each in its own build directory.

    Each proof keeps its own log, harness timeout and verdict; the shared deadline
    still bounds the whole job. A proof recorded at EXCLUSIVE_SECONDS or more
    starts only once the others have finished, and none starts beside it. On
    interruption no new proof starts, running proofs are stopped and recorded
    as interrupted, and the rest stay pending.
    """
    lock = threading.Condition()  # re-entrant: started() runs under it
    stop = threading.Event()
    active = set()
    try:
        seconds = measured_seconds()
    except (OSError, ValueError):
        seconds = {}
    queue = longest_first(records, seconds)
    alone = {i for i in queue if seconds.get(records[i]["name"], 0.0) >= EXCLUSIVE_SECONDS}
    state = {"running": 0, "alone": False}

    def started(child):
        with lock:
            active.add(child)
            if stop.is_set():
                stop_group(child)

    def work(worker, env, done):
        try:
            serve(worker, env)
        finally:
            done.set()

    def serve(worker, env):
        while True:
            with lock:
                # The queue head waits: no proof overtakes an exclusive one.
                while (
                    queue
                    and not stop.is_set()
                    and (state["alone"] or (queue[0] in alone and state["running"]))
                ):
                    lock.wait()
                if stop.is_set() or not queue:
                    return
                index = queue.pop(0)
                record = records[index]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    record["status"] = "budget_exhausted"
                    save_report(report_path, report)
                    continue
                log = proof_log(directory, index, record)
                record.update(log=log.name, status="running", worker=worker)
                state["running"] += 1
                state["alone"] = index in alone
                save_report(report_path, report)
            children = []
            try:
                result = execute_proof(
                    record,
                    log,
                    min(timeout, remaining),
                    deadline,
                    env=env,
                    on_start=lambda child, children=children: (
                        children.append(child),
                        started(child),
                    ),
                )
                with lock:
                    active.difference_update(children)
                    if stop.is_set() and result["status"] in {"signal", "process_error"}:
                        result["status"] = "interrupted"
                    finish_record(record, result, log)
                    if record["status"] == "interrupted":
                        stop.set()
                    save_report(report_path, report)
            finally:
                # Even if this worker fails, the others must not wait on it; its
                # record then stays "running", which fails the aggregate.
                with lock:
                    active.difference_update(children)
                    state["running"] -= 1
                    state["alone"] = False
                    lock.notify_all()

    # Each worker reports its own end: a signal that interrupts Thread.join can
    # leave the joined thread marked as stopped while it still records its proof.
    done = [threading.Event() for _ in environments]
    threads = [
        threading.Thread(target=work, args=(worker, env, done[worker]), daemon=True)
        for worker, env in enumerate(environments)
    ]
    for thread in threads:
        thread.start()
    try:
        while not all(event.is_set() for event in done):
            time.sleep(0.2)
    except (KeyboardInterrupt, InterruptedError):
        with lock:
            stop.set()
            lock.notify_all()
            running = list(active)
        for child in running:
            stop_group(child)
        while not all(event.is_set() for event in done):
            time.sleep(0.05)
    return conclude(records, report, report_path)


def worker_environments(workers):
    """One environment per worker; worker 0 reuses the listed build in place.

    The others get a copy of the listed Kani build so that only the harness
    recompilation remains, never the dependencies.
    """
    if workers == 1:
        return None
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve()
    environments = [None]
    for worker in range(1, workers):
        own = target / "kani-workers" / str(worker)
        if own.exists():
            shutil.rmtree(own)
        own.mkdir(parents=True)
        if (target / "kani").is_dir():
            shutil.copytree(target / "kani", own / "kani", symlinks=True)
        environments.append(dict(os.environ, CARGO_TARGET_DIR=str(own)))
    return environments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", choices=(*SHARDS, "all"), required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=positive_seconds, default=600)
    parser.add_argument("--budget", type=positive_seconds, default=2700)
    parser.add_argument("--part", type=parse_part, default=(1, 1), help="K/N subset of the shard")
    parser.add_argument(
        "--balance",
        choices=("names", "measured"),
        default="names",
        help="split parts round-robin by name, or by recorded proof durations",
    )
    parser.add_argument(
        "--workers",
        type=worker_count,
        default=1,
        help="proofs verified at the same time, each worker in its own copy of the build",
    )
    args = parser.parse_args(argv)
    directory = args.report_dir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report.json"
    if path.exists():
        parser.error("report already exists; use a fresh report directory")
    report = {
        "status": "incomplete",
        "shard": args.shard,
        "part": "{}/{}".format(*args.part),
        "balance": args.balance,
        "address_space_limit_bytes": MEMORY_BYTES,
        "per_harness_seconds": args.timeout,
        "total_budget_seconds": args.budget,
        "workers": args.workers,
        "proofs": [],
    }
    save_report(path, report)
    deadline = time.monotonic() + args.budget
    try:
        # Remove stale output: a successful listing must create its own complete inventory.
        inventory = Path("kani-list.json")
        inventory.unlink(missing_ok=True)
        listing = run_process(
            LIBRARY + ["list", "--format", "json", "-Z", "stubbing"],
            directory / "inventory.log",
            min(600, args.budget),
        )
        report["listing"] = listing
        if listing["status"] != "completed":
            raise ValueError(f"inventory failed: {listing['status']}")
        payload = json.loads(inventory.read_text())
        names = inventory_names(payload)
        check_obligations(names)
        inventory.replace(directory / "inventory.json")
        report["discovered"] = len(names)
        if set(names) & set(TARGETS):
            raise ValueError("a separately targeted harness appeared in the library inventory")
        names = sorted(names + list(TARGETS))
        report["assignment"] = {shard: select_names(names, shard) for shard in SHARDS}
        shard_names = select_names(names, args.shard)
        if args.balance == "measured":
            selected = select_balanced_part(shard_names, args.part, measured_seconds())
        else:
            selected = select_part(shard_names, args.part)
        report["proofs"] = [proof_record(name) for name in selected]
        save_report(path, report)
        copying = time.monotonic()
        environments = worker_environments(args.workers)
        report["worker_setup_seconds"] = round(time.monotonic() - copying, 3)
        save_report(path, report)
        return (
            0
            if run_proofs(
                report["proofs"], directory, report, path, args.timeout, deadline, environments
            )
            else 1
        )
    except (OSError, ValueError, KeyboardInterrupt, InterruptedError) as error:
        report["status"] = "failure"
        report["error"] = str(error)
        save_report(path, report)
        print(f"Kani orchestration failed: {error}", flush=True)
        return 1


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise InterruptedError(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
