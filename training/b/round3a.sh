#!/usr/bin/env bash
# Hinted round 3a (2026-11-26): judge v2 + Flash hints, the previous hint shown to the writer, for
#   - the 24 older-pool tasks still unsolved after round 2 (Colab: data/b/r2-smoke, data/b/r2-old; prev b-hints-round2)
#   - the 12 x / y+z tasks whose round-1 run was a context overflow (sandbox_error), skipped by round 2 (prev b-hints-r1)
# Context overflows (prompt > 16k after a few calls) are the agent's failure, so they are judged like the others.
# Run from the repo root:   set -a; . ./.env; set +a; bash training/b/round3a.sh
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
R2=data/b/upload/b-hints-round2/hints.json
R1=data/b/upload/b-hints-r1/hints.json
run r3-old-smoke data/b/r2-smoke/student/hinted data/b/r3-old-smoke-ids.txt $R2
run r3-old-run data/b/r2-old/student/hinted data/b/r3-old-old-ids.txt $R2
run r3-x-ovf data/b/hx/student/hinted data/b/r3-x-ovf-ids.txt $R1
run r3-yz-ovf data/b/hyz/student/hinted data/b/r3-yz-ovf-ids.txt $R1
echo "=== done"
