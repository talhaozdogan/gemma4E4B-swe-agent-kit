#!/bin/bash
# fetch1.sh IID REPO PR OUTDIR — one PR's title/body as one JSON line in OUTDIR/IID.json (skip if present)
f="$4/$1.json"; [ -s "$f" ] && exit 0
gh api "repos/$2/pulls/$3" --jq "{iid: \"$1\", number, title, body, state, merged_at, base: .base.sha}" > "$f.tmp" 2>/dev/null \
  && mv "$f.tmp" "$f" || { printf '{"iid": "%s", "error": true}\n' "$1" > "$f"; rm -f "$f.tmp"; }
