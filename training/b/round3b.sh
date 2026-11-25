#!/usr/bin/env bash
# Hinted round 3b (2026-11-26): judge v2 + Flash hints for the x tasks still unsolved after round 2 (Colab run
# data/b/r2-x; context overflows included), the round-2 hint shown to the writer. y+z is added when its run is in.
# Run from the repo root:   set -a; . ./.env; set +a; bash training/b/round3b.sh
set -u -o pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I"
run() {  # name run_dir ids prev_hints
    local name=$1 run=$2 ids=$3 prev=$4
    echo "=== $name: judge ($run)"
    $PY training/b/judge.py --run "$run" --ids "$ids" --out "data/b/judge/$name" --teacher flash 2>&1 | tail -1 \
        || { echo "!!! $name: judge failed; hints not run"; return; }
    local n
    n=$(ls "data/b/judge/$name" 2>/dev/null | grep -v -e provenance -e summary | grep -c '\.json$')
    [ "$n" -gt 0 ] || { echo "!!! $name: judge wrote no verdicts; hints not run"; return; }
    echo "    judge verdicts: $n"
    echo "=== $name: hints"
    $PY training/b/hints.py --run "$run" --ids "$ids" --prev-hints "$prev" --judge "data/b/judge/$name" \
        --out "data/b/hints/$name" --teacher flash 2>&1 | grep -E "judge diagnosis|stats" || echo "!!! $name: hints failed"
}
run r3-x data/b/r2-x/student/hinted data/b/r3-x-ids.txt data/b/upload/b-hints-round2/hints.json
echo "=== done"
