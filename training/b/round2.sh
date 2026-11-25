#!/usr/bin/env bash
# Hinted round 2 (2026-11-25): judge v2 + hints (Flash, with the "findable" rule) for every training-pool task still
# unsolved. Run from the repo root by the user, with the DeepSeek key in the environment:
#     set -a; . ./.env; set +a; bash training/b/round2.sh
# Groups: x and y+z (round-1 hinted failures, data/b/hx, data/b/hyz); the older pool's tasks still unsolved after the
# pilot rounds, judged on their latest failed run: a = pilot round 2 (b-hints-r2), b = pilot round 1 without a
# round-2 hint (b-hints-s1), c = S1 failures never hinted. Held-out tasks are excluded by judge.py and hints.py.
set -u -o pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I"
run() {  # name run_dir prev_hints(or -) ids(or -)
    local name=$1 run=$2 prev=$3 ids=$4 extra_j=() extra_h=()
    [ "$ids" != "-" ] && extra_j=(--ids "$ids") && extra_h=(--ids "$ids")
    [ "$prev" != "-" ] && extra_h+=(--prev-hints "$prev")
    echo "=== $name: judge ($run)"
    $PY training/b/judge.py --run "$run" ${extra_j[@]+"${extra_j[@]}"} --out "data/b/judge/$name" --teacher flash 2>&1 \
        | tail -1 || { echo "!!! $name: judge failed; hints not run"; return; }
    local n
    n=$(ls "data/b/judge/$name" 2>/dev/null | grep -v -e provenance -e summary | grep -c '\.json$')
    [ "$n" -gt 0 ] || { echo "!!! $name: judge wrote no verdicts; hints not run"; return; }
    echo "    judge verdicts: $n"
    echo "=== $name: hints"
    $PY training/b/hints.py --run "$run" ${extra_h[@]+"${extra_h[@]}"} --judge "data/b/judge/$name" --out "data/b/hints/$name" \
        --teacher flash 2>&1 | grep -E "judge diagnosis|stats" || echo "!!! $name: hints failed"
}
run hx data/b/hx/student/hinted data/b/upload/b-hints-r1/hints.json -
run hyz data/b/hyz/student/hinted data/b/upload/b-hints-r1/hints.json -
run old-r3-a data/b/hinted2/student/hinted data/b/upload/b-hints-r2/hints.json data/b/old-r3-a-ids.txt
run old-r3-b data/b/hinted1/student/hinted data/b/upload/b-hints-s1/hints.json data/b/old-r3-b-ids.txt
run old-r3-c data/b/s1/student - data/b/old-r3-c-ids.txt
echo "=== done"
