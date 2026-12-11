"""AGENT-2026-12-04-LOGS-FIXES F6: the Agent's `preview` and `view_image` through the real app.

The app binary serves the native tools (`--agent-tools`, long calls) and its own
`--agent-preview` helper loads a small canvas game in WebKit: the steps wait past its
loading screen, press and hold keys, click and type, and the report must show what the
page did (moves, colours, errors with their lines, refused storage). No GPU model runs.
"""
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

app = str(Path(sys.argv[1]).resolve())
checks = 0


def check(value, message):
    global checks
    assert value, message
    checks += 1


GAME = """<!doctype html><html><head><title>Mini game</title>
<style>body{margin:0;background:#000;color:#fff;font:16px sans-serif}</style></head>
<body><canvas id="c" width="960" height="560"></canvas><input id="name"><span id="out"></span>
<script>
const c = document.getElementById("c"), g = c.getContext("2d");
let state = "loading", x = 200, y = 200, color = "#2c4", keys = {};
setTimeout(() => state = "title", 800);
addEventListener("keydown", (e) => {
  keys[e.code] = true;
  if (state === "title" && e.key === "Enter") state = "play";
  if (e.code === "Space") color = "#e22";
  if (e.keyCode === 66) boom();
});
addEventListener("keyup", (e) => { keys[e.code] = false; });
document.getElementById("name").addEventListener("input", (e) => document.getElementById("out").textContent = "hi " + e.target.value);
let best = 0; try { best = Number(localStorage.getItem("best")) || 0; } catch (_) {}
function frame() {
  g.fillStyle = "#000"; g.fillRect(0, 0, 960, 560);
  if (state === "play") {
    if (keys.ArrowRight) x += 8;
    g.fillStyle = color; g.fillRect(x - 60, y - 60, 120, 120);
  } else { g.fillStyle = "#fff"; g.font = "64px sans-serif"; g.fillText(state === "title" ? "Press Enter" : "Loading", 300, 300); }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script></body></html>
"""

with tempfile.TemporaryDirectory(prefix="mlxl3-agent-preview-") as directory:
    root = Path(directory) / "files"
    root.mkdir()
    (root / "game.html").write_text(GAME)
    # 8×4 BMP, rows from the bottom, BGR: the top half yellow, the bottom half blue.
    rows_bgr = [bytes([230, 40, 20]) * 8] * 2 + [bytes([20, 220, 240]) * 8] * 2
    bitmap = b"".join(rows_bgr)
    (root / "shot.bmp").write_bytes(b"BM" + struct.pack("<IHHI", 54 + len(bitmap), 0, 0, 54)
                                    + struct.pack("<IiiHHIIiiII", 40, 8, 4, 1, 24, 0, len(bitmap), 2835, 2835, 0, 0) + bitmap)
    metadata = Path(directory) / "project.json"
    metadata.write_text(json.dumps({"permissions": {
        "read": True, "write": True, "run": True, "commandSeconds": 5, "toolHarness": "native", "internet": False}}))

    def call(name, arguments, identifier):
        return json.dumps({"jsonrpc": "2.0", "id": identifier, "method": "tools/call",
                           "params": {"name": name, "arguments": arguments}}) + "\n"

    steps = [
        {"wait": 0.3}, {"snapshot": "loading"},
        {"wait": 0.9}, {"press": "Enter"}, {"wait": 0.2}, {"snapshot": "playing"},
        {"hold": "ArrowRight", "seconds": 0.6}, {"press": ["Space", "b"]}, {"wait": 0.2},
        {"click": "#name"}, {"type": "Ana"}, {"snapshot": "moved"},
    ]
    payload = call("preview", {"file_path": "game.html", "steps": steps}, 1)
    payload += call("preview", {"file_path": "game.html"}, 2)
    payload += call("view_image", {"file_path": "shot.bmp"}, 3)
    try:
        result = subprocess.run([app, "--agent-tools", str(root), str(metadata), "long-calls"], input=payload,
                                text=True, capture_output=True, timeout=90, check=False)
    except subprocess.TimeoutExpired:
        sys.exit("Agent preview check failed: the app's tool server did not answer within 90 s")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    check(result.returncode == 0 and [row["id"] for row in rows] == [1, 2, 3], f"both previews answered: {result.stderr[-400:]!r}")
    played, plain, picture = (row["result"]["content"][0]["text"] for row in rows)
    check(rows[0]["result"]["isError"] is False, f"the played preview succeeded: {played[:400]!r}")
    print(played)

    sections = played.split("\nSnapshot ")
    check(len(sections) == 4, f"three snapshots: {len(sections) - 1}")
    loading, playing, moved = sections[1:]
    check(played.startswith('Preview of game.html in a 960×640 window: title "Mini game"') and "canvas 960×560" in played, "page summary")
    check("pressed Enter on the page" in played and "held ArrowRight for 0.6 s on the page" in played
          and "clicked #name → input#name" in played and 'typed "Ana" into input#name' in played, "every step ran")
    # Keys reached the page: the title screen gave way to the green square, Space made it red.
    check(" g" not in loading.split("Colours (")[1].split(")")[0] and "g green" in playing and "r red" in moved,
          f"keys changed the picture:\n{playing}\n{moved}")
    check("% of the picture changed since the previous snapshot" in playing and "% of the picture changed" in moved, "changes measured")
    check("ReferenceError: Can't find variable: boom at game.html:" in played and "Script error." not in played,
          "an error in a key handler, with its line")
    check("Storage is unavailable in the Trellis preview" in played and "every access was caught" in played,
          "storage refused as in the app's preview, caught by the page")
    check("Visible text at the end: hi Ana" in played, "typed text reached the field")
    check(rows[1]["result"]["isError"] is False and "Steps (" not in plain and re.search(r"\nRendered page at 2(\.\d)? s, \d+ frames so far:", plain)
          and "animation frames ran" in plain and "Snapshot " not in plain, f"a preview without steps runs 2 s: {plain[:900]!r}")

    check(rows[2]["result"]["isError"] is False and picture.startswith("Image 8×4, shown as 8×2 cells. Main colours: blue 50%, yellow 50%.")
          and "\nyyyyyyyy\nbbbbbbbb\n" in picture, f"view_image decodes in the app's sandboxed helper: {picture!r}")

print(f"Agent preview checks passed: {checks}, real app helper, steps, keys, clicks, typing, snapshots and errors")
