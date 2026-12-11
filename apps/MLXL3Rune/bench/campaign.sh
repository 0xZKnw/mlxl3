#!/bin/bash
# UI-RUNE-20261209: the installed SwiftUI app (A) against the Rune prototype (B), same fake engine.
# usage: campaign.sh OUT_DIR APP_EXE RUNE_EXE [REPS]
set -u
OUT=$1; A=$2; B=$3; REPS=${4:-5}
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$HERE/../target/bench/uibench
mkdir -p "$OUT"
run() {  # label exe scenario tag
  local label=$1 exe=$2 scenario=$3 tag=$4
  local dir="$OUT/$tag-$label-$scenario"
  rm -rf "$dir"; mkdir -p "$dir/home"
  python3 "$HERE/seed.py" "$dir/conversations.json" "$scenario"
  "$BENCH" --label "$label" --exe "$exe" --scenario "$scenario" --log "$dir/engine.log" --out "$dir/result.json" --idle 20 \
    --env MLXL3_EXECUTABLE="$HERE/fake-engine.py" --env MLXL3_CONVERSATIONS_PATH="$dir/conversations.json" \
    --env FAKE_TPS=60 --env FAKE_REPEAT=3 --env HOME="$dir/home" --env CFFIXED_USER_HOME="$dir/home" \
    --env MLXL3_HOME="$dir/home/.config/mlxl3" --env MLXL3_RUNE_NO_IMPORT=1 > "$dir/stdout.json" 2> "$dir/stderr.txt"
  echo "$(date +%H:%M:%S) $tag $label $scenario exit=$? $(python3 -c "import json,sys;d=json.load(open('$dir/result.json'));print(d.get('ok'),d.get('error',''))" 2>/dev/null)"
  pkill -f "fake-engine.py (serve|bridge)" 2>/dev/null
  sleep 2
}
pair() {  # tag first second
  for scenario in home chat long; do
    if [ "$2" = A ]; then run swift "$A" $scenario "$1"; run rune "$B" $scenario "$1"
    else run rune "$B" $scenario "$1"; run swift "$A" $scenario "$1"; fi
  done
}
pair warmup A B
for i in $(seq 1 "$REPS"); do
  if [ $((i % 2)) -eq 1 ]; then pair "r$i" A B; else pair "r$i" B A; fi
done
echo done
