#!/usr/bin/env python3
"""select_best (E023 'alternative', patch-harness): pick and apply the winning candidate, write FINAL. Zero args.

Valid candidates (syntax ok, no test/config files) ranked by (existing_pytest_passed, guard_tests_ok,
bug_tests_passed, -degenerate_penalty); the top tier grouped by (test vector, AST fingerprint); a single cluster or a
strictly largest one wins (its smallest diff). A tie prints shuffled Option A, B, ... with their diffs: the default
(first-ranked) is applied and FINAL written at once, and choose_<x>.py can switch to another option. Applying the diff
plus FINAL is the real end state (the harness grades the workspace diff even without submit_patch).
"""
import hashlib
import os
import random
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alt_state as S  # noqa: E402


def key(c):
    return (c["existing_pytest_passed"], 1 if c.get("guard_tests_ok", True) else 0, c.get("bug_tests_passed") or 0,
            -c["degenerate_penalty"])


def main() -> int:
    st = S.load()
    S.count_call(st, "select_best")
    if S.final() is not None:
        S.save(st)
        print(S.locked_msg(st))
        return 0
    cands = [c for c in S.pool() if c["syntax_ok"] and c["clean_files_ok"]]
    allc = S.pool()
    if not cands:
        S.safe_reset()
        S.write_final({"winner": None, "how": "no valid candidate", "pool": len(allc)})
        S.event(st, "final", winner=None, pool=len(allc))
        S.save(st)
        print(f"NO_VALID_CANDIDATE ({len(allc)} recorded, none valid) — nothing applied; call submit_patch.")
        return 0
    best = max(key(c) for c in cands)
    top = [c for c in cands if key(c) == best]
    groups = {}
    for c in top:
        groups.setdefault((c["existing_pytest_passed"], c["existing_pytest_total"], c["ast_fingerprint"]), []).append(c)
    clusters = sorted(groups.values(), key=lambda g: (-len(g), min(c["diff_lines"] for c in g)))
    ranking = "Ranking (tests passed/total, penalty, cluster size): " + "; ".join(
        f"cand_{c['k']} {c['existing_pytest_passed']}/{c['existing_pytest_total']} p{c['degenerate_penalty']}"
        for c in sorted(cands, key=key, reverse=True))
    if len(clusters) == 1 or len(clusters[0]) > len(clusters[1]):
        win = min(clusters[0], key=lambda c: c["diff_lines"])
        ok = S.apply_candidate(win["k"])
        S.write_final({"winner": win["k"], "how": "clear", "applied": ok, "cluster_size": len(clusters[0])})
        S.event(st, "final", winner=win["k"], how="clear", applied=ok)
        S.save(st)
        print(S.clip(f"APPLIED cand_{win['k']} — call submit_patch\n{ranking}"
                     + ("" if ok else "\nWARNING: git apply failed; the workspace has no patch.")))
        return 0
    tied = [min(g, key=lambda c: c["diff_lines"]) for g in clusters if len(g) == len(clusters[0])]
    labels = "ABCDEF"[:len(tied)]
    order = tied[:]
    random.Random(hashlib.sha1("".join(c["ast_fingerprint"] for c in tied).encode()).hexdigest()).shuffle(order)
    options = {labels[i]: c["k"] for i, c in enumerate(order)}
    default = tied[0]["k"]
    ok = S.apply_candidate(default)
    dl = next(l for l, kk in options.items() if kk == default)
    S.write_final({"winner": default, "how": "tie-default", "applied": ok, "choosable": options})
    st["options"] = options
    S.event(st, "final", winner=default, how="tie-default", options=options, applied=ok)
    S.save(st)
    per = max(400, (4200 - 600) // len(order))
    body = "\n".join(f"--- Option {l} (tests {c['existing_pytest_passed']}/{c['existing_pytest_total']}, "
                     f"penalty {c['degenerate_penalty']}) ---\n{c['diff'][:per]}" for l, c in zip(labels, order))
    print(S.clip(f"TIE: {len(order)} options score the same. Option {dl} is applied by default. Pick the option that "
                 f"fixes the issue correctly and completely: call choose_<letter>.py (for example choose_a.py), then "
                 f"submit_patch.\n{body}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
