#!/usr/bin/env python3
"""UI-RUNE-FIX F3: phys_footprint of a freshly launched app every 50 ms.

usage: footprint_trace.py SECONDS OUT.json -- EXE [ARGS...]   (environment passed through)
Prints the peak and when it happened; the process is terminated and reaped on every path.
"""
import ctypes, json, subprocess, sys, time

lib = ctypes.CDLL("/usr/lib/libproc.dylib")
lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

def footprint(pid):
    buf = (ctypes.c_uint8 * 512)()
    if lib.proc_pid_rusage(pid, 0, buf) != 0:  # RUSAGE_INFO_V0
        return None
    return int.from_bytes(bytes(buf[72:80]), "little")  # ri_phys_footprint after uuid + 7 u64

def main():
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        sys.exit(__doc__)
    seconds, out, cmd = float(sys.argv[1]), sys.argv[2], sys.argv[4:]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0, rows = time.monotonic(), []
    try:
        while time.monotonic() - t0 < seconds:
            if p.poll() is not None:
                break
            f = footprint(p.pid)
            if f is not None:
                rows.append((round(time.monotonic() - t0, 3), round(f / 2**20, 1)))
            time.sleep(0.05)
    finally:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
    if not rows:
        json.dump({"ok": False, "error": "no samples", "exit": p.returncode}, open(out, "w"))
        sys.exit("no samples")
    peak = max(rows, key=lambda r: r[1])
    json.dump({"ok": True, "cmd": cmd, "samples": rows, "peak": peak, "end": rows[-1]}, open(out, "w"), indent=0)
    print(f"peak {peak[1]} MiB at {peak[0]} s, end {rows[-1][1]} MiB at {rows[-1][0]} s, {len(rows)} samples")

main()
