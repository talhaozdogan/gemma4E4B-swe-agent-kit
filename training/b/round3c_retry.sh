#!/usr/bin/env bash
# Round 3c retry (y+z): regenerate the hints a reviewer rejected (first pass: 6; second pass: faker-1660, whose
# retry named freezegun from the grading test); the writer sees its previous hint
# and the reason. Run from the repo root:
#     set -a; . ./.env; set +a; bash training/b/round3c_retry.sh
set -u -o pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python -I training/b/hints.py --run data/b/r2-yz/student/hinted --ids data/b/r3-yz-ids.txt \
    --prev-hints data/b/upload/b-hints-round2/hints.json --judge data/b/judge/r3-yz --out data/b/hints/r3-yz \
    --teacher flash --retry-rejected 2>&1 | grep -E "stats" || echo "!!! retry failed"
