#!/bin/bash
# UI-RUNE-FIX-20261209 F1: Rune base against the candidate at two ambient caps, same fake engine.
# usage: ab.sh OUT_DIR BASE_EXE CANDIDATE_EXE [REPS]
set -u
OUT=$1; BASE=$2; CAND=$3; REPS=${4:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$HERE/../target/bench/uibench
mkdir -p "$OUT"
run() {  # label exe scenario tag [extra env]
  local label=$1 exe=$2 scenario=$3 tag=$4 extra=${5:-}
  local dir="$OUT/$tag-$label-$scenario"
  rm -rf "$dir"; mkdir -p "$dir/home"
  python3 "$HERE/seed.py" "$dir/conversations.json" "$scenario"
  "$BENCH" --label "$label" --exe "$exe" --scenario "$scenario" --log "$dir/engine.log" --out "$dir/result.json" --idle 20 \
    --env MLXL3_EXECUTABLE="$HERE/fake-engine.py" --env MLXL3_CONVERSATIONS_PATH="$dir/conversations.json" \
    --env FAKE_TPS=60 --env FAKE_REPEAT=3 --env HOME="$dir/home" --env CFFIXED_USER_HOME="$dir/home" \
    --env MLXL3_HOME="$dir/home/.config/mlxl3" --env MLXL3_RUNE_NO_IMPORT=1 $extra > "$dir/stdout.json" 2> "$dir/stderr.txt"
  local code=$?
  echo "$(date +%H:%M:%S) $tag $label $scenario exit=$code $(python3 -c "import json;d=json.load(open('$dir/result.json'));print(d.get('ok'),d.get('error',''))" 2>/dev/null)"
  pkill -f "fake-engine.py (serve|bridge)" 2>/dev/null
  sleep 2
}
variant() {  # name tag scenario
  case $1 in
    base) run base "$BASE" "$3" "$2" ;;
    c60) run c60 "$CAND" "$3" "$2" "--env MLXL3_RUNE_AMBIENT_FPS=60" ;;
    c30) run c30 "$CAND" "$3" "$2" "--env MLXL3_RUNE_AMBIENT_FPS=30" ;;
  esac
}
orders=("base c60 c30" "c30 base c60" "c60 c30 base")
for i in $(seq 0 "$REPS"); do
  tag=r$i; [ "$i" -eq 0 ] && tag=warmup
  for scenario in home chat; do
    for v in ${orders[$((i % 3))]}; do variant "$v" "$tag" "$scenario"; done
  done
done
echo done
