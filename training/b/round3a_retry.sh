#!/usr/bin/env bash
# Round 3a retry: regenerate the 4 hints still rejected by the automatic checks (r3-old-run 2, r3-x-ovf 1,
# r3-yz-ovf 1); the writer sees its previous hint and the reason. Run from the repo root:
#     set -a; . ./.env; set +a; bash training/b/round3a_retry.sh
set -u -o pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python -I"
retry() {  # name run_dir ids prev_hints
    echo "=== $1: retry"
    $PY training/b/hints.py --run "$2" --ids "$3" --prev-hints "$4" --judge "data/b/judge/$1" --out "data/b/hints/$1" \
        --teacher flash --retry-rejected 2>&1 | grep -E "stats" || echo "!!! $1: retry failed"
}
retry r3-old-run data/b/r2-old/student/hinted data/b/r3-old-old-ids.txt data/b/upload/b-hints-round2/hints.json
retry r3-x-ovf data/b/hx/student/hinted data/b/r3-x-ovf-ids.txt data/b/upload/b-hints-r1/hints.json
retry r3-yz-ovf data/b/hyz/student/hinted data/b/r3-yz-ovf-ids.txt data/b/upload/b-hints-r1/hints.json
echo "=== done"
