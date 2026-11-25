#!/usr/bin/env bash
# Hinted round 2, retry (2026-11-25): regenerate the hints still rejected after the automatic checks or the reviewer
# (data/b/hints/r2-*-manual.json; excluded tasks are never retried). The teacher sees the previous hint and why it
# was rejected. Same arguments as round2.sh; groups with nothing to retry are left out. Run from the repo root:
#     set -a; . ./.env; set +a; bash training/b/round2_retry.sh
set -u -o pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I"
retry() {  # name run_dir prev_hints(or -) ids(or -)
    local name=$1 run=$2 prev=$3 ids=$4 extra=()
    [ "$ids" != "-" ] && extra+=(--ids "$ids")
    [ "$prev" != "-" ] && extra+=(--prev-hints "$prev")
    echo "=== $name: retry"
    $PY training/b/hints.py --run "$run" ${extra[@]+"${extra[@]}"} --judge "data/b/judge/$name" --out "data/b/hints/$name" \
        --teacher flash --retry-rejected 2>&1 | grep -E "stats" || echo "!!! $name: retry failed"
}
retry hx data/b/hx/student/hinted data/b/upload/b-hints-r1/hints.json -
retry hyz data/b/hyz/student/hinted data/b/upload/b-hints-r1/hints.json -
retry old-r3-c data/b/s1/student - data/b/old-r3-c-ids.txt
echo "=== done"
