#!/usr/bin/env python3
"""select_best (E025, patch-harness): pick and apply the winning candidate, write FINAL. Zero args.

Valid candidates (syntax ok, no test/config files) ranked consensus-first by (1) the size of their normalized-diff
group, (2) existing tests: all passed, then the highest share passed, (3) the smallest diff, then the earliest
candidate (alt_state.ranking). The first is applied and
FINAL written; there are no tie options for the model to choose from. Applying the diff plus FINAL is the real end
state (the harness grades the workspace diff even without submit_patch).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alt_state as S  # noqa: E402


def main() -> int:
    st = S.load()
    S.count_call(st, "select_best")
    if S.final() is not None:
        S.save(st)
        print(S.locked_msg(st))
        return 0
    allc = S.pool()
    ranked = S.ranking(allc)
    if not ranked:
        S.safe_reset()
        S.write_final({"winner": None, "how": "no valid candidate", "pool": len(allc)})
        S.event(st, "final", winner=None, pool=len(allc))
        S.save(st)
        print(f"NO_VALID_CANDIDATE ({len(allc)} recorded, none valid) — nothing applied; call submit_patch.")
        return 0
    win, n = ranked[0]
    ok = S.apply_candidate(win["k"])
    S.write_final({"winner": win["k"], "how": "ranked", "applied": ok, "group_size": n})
    S.event(st, "final", winner=win["k"], how="ranked", applied=ok, group_size=n)
    S.save(st)
    order = "; ".join(f"cand_{c['k']} same change x{size}, tests {c['existing_pytest_passed']}/"
                      f"{c['existing_pytest_total']}{' all passed' if S.all_passed(c) else ''}, {c['diff_lines']} lines"
                      for c, size in ranked)
    print(S.clip(f"APPLIED cand_{win['k']} — call submit_patch\nRanking (same-change group, tests passed, smallest "
                 f"diff, earliest): {order}" + ("" if ok else "\nWARNING: git apply failed; the workspace has no patch.")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
