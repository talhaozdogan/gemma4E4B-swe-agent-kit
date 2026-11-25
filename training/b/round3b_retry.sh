#!/usr/bin/env bash
# Round 3b retry (x): regenerate the 6 hints still rejected (2 test leaks, 3 audit rejects, 1 reviewer reject);
# the writer sees its previous hint and the reason. Run from the repo root:
#     set -a; . ./.env; set +a; bash training/b/round3b_retry.sh
set -u -o pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python -I training/b/hints.py --run data/b/r2-x/student/hinted --ids data/b/r3-x-ids.txt \
    --prev-hints data/b/upload/b-hints-round2/hints.json --judge data/b/judge/r3-x --out data/b/hints/r3-x \
    --teacher flash --retry-rejected 2>&1 | grep -E "stats" || echo "!!! retry failed"
