#!/usr/bin/env bash
# Round 3c retry (y+z): regenerate the 6 hints a reviewer rejected (2 checks copying the grading test, 1 check that
# passes without the fix, 1 test-edit invitation, 1 wrong inference, 1 too long); the writer sees its previous hint
# and the reason. Run from the repo root:
#     set -a; . ./.env; set +a; bash training/b/round3c_retry.sh
set -u -o pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python -I training/b/hints.py --run data/b/r2-yz/student/hinted --ids data/b/r3-yz-ids.txt \
    --prev-hints data/b/upload/b-hints-round2/hints.json --judge data/b/judge/r3-yz --out data/b/hints/r3-yz \
    --teacher flash --retry-rejected 2>&1 | grep -E "stats" || echo "!!! retry failed"
