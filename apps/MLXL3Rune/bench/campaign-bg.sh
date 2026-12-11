#!/bin/bash
# UI-RUNE-CMP-2: SwiftUI (A) against Rune (B) on an invisible virtual display, without taking the
# front: both apps launched inactive, their aurora kept moving by MLXL3_BENCH_ANIMATE_INACTIVE (a
# bench build of the SwiftUI app honours it), idle phases only. The user can keep working.
# usage: campaign-bg.sh OUT_DIR SWIFTUI_EXE RUNE_EXE VD_BINARY [REPS]
set -u
OUT=$1; A=$2; B=$3; VD=$4; REPS=${5:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$HERE/../target/bench/uibench
mkdir -p "$OUT"
FIFO="$OUT/vd.hold"; rm -f "$FIFO"; mkfifo "$FIFO"
"$VD" < "$FIFO" > "$OUT/vd.txt" 2>&1 &
VDPID=$!
exec 7> "$FIFO"   # the display lives while this descriptor is open
cleanup() { exec 7>&-; wait $VDPID 2>/dev/null; rm -f "$FIFO"; pkill -f "fake-engine.py (serve|bridge)" 2>/dev/null; }
trap cleanup EXIT
for _ in $(seq 50); do grep -q '^id ' "$OUT/vd.txt" && break; sleep 0.1; done
read -r _ _ X Y W H _ < "$OUT/vd.txt" || { echo "no virtual display: $(cat "$OUT/vd.txt")"; exit 1; }
BG="$X,$Y,$W,$H"; echo "display $BG"
run() {  # label exe scenario tag
  local label=$1 exe=$2 scenario=$3 tag=$4
  local dir="$OUT/$tag-$label-$scenario"
  rm -rf "$dir"; mkdir -p "$dir/home"
  python3 "$HERE/seed.py" "$dir/conversations.json" "$scenario"
  timeout 120 "$BENCH" --label "$label" --exe "$exe" --scenario "$scenario" --log "$dir/engine.log" --out "$dir/result.json" --idle 20 --background "$BG" \
    --env MLXL3_EXECUTABLE="$HERE/fake-engine.py" --env MLXL3_CONVERSATIONS_PATH="$dir/conversations.json" \
    --env HOME="$dir/home" --env CFFIXED_USER_HOME="$dir/home" --env MLXL3_HOME="$dir/home/.config/mlxl3" \
    --env MLXL3_RUNE_NO_IMPORT=1 --env RUNE_OPEN_INACTIVE=1 --env MLXL3_BENCH_ANIMATE_INACTIVE=1 > "$dir/stdout.json" 2> "$dir/stderr.txt"
  local code=$?
  echo "$(date +%H:%M:%S) $tag $label $scenario exit=$code $(python3 -c "import json;d=json.load(open('$dir/result.json'));print(d.get('ok'),d.get('error',''))" 2>/dev/null || echo 'no result')"
  pkill -f "fake-engine.py (serve|bridge)" 2>/dev/null
  pkill -x MLXL3Studio 2>/dev/null; pkill -x "$(basename "$B")" 2>/dev/null
  sleep 2
}
pair() {  # tag first
  for scenario in empty chat long; do
    if [ "$2" = A ]; then run swift "$A" $scenario "$1"; run rune "$B" $scenario "$1"
    else run rune "$B" $scenario "$1"; run swift "$A" $scenario "$1"; fi
  done
}
pair warmup A
for i in $(seq 1 "$REPS"); do
  if [ $((i % 2)) -eq 1 ]; then pair "r$i" B; else pair "r$i" A; fi
done
echo done
