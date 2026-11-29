#!/usr/bin/env python3
"""edit (E023 'alternative', patch-harness): one code edit for the active patcher. It replaces the built-in edit_file
for the patchers (Step 1 run 4: 7 of the 10 runaway stages resent a refused edit_file call unchanged, 3-4 times).

Args filepath (the path from the repository root), old_string, new_string. In order:
  old_string occurs once                                   -> EDIT MADE
  it occurs 2+ times                                       -> EDIT NOT MADE with each place and its line numbers
  no exact match, but exactly one place matches with the L123: prefixes removed, or ignoring spacing
                                                           -> EDIT MADE there (new_string shifted to the file's indent)
  still no match                                           -> EDIT NOT MADE with the closest lines in the file
An edit identical to one already made since the last workspace reset, or to one that failed on the same file
content, is not run again (EDIT NOT MADE and why). alt_state.safe_reset clears that memory. Edits do not count toward
skill_calls (the RESERVE_CALLS gate), as edit_file calls did not.
"""
import difflib
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alt_state as S  # noqa: E402

KEYS = {"filepath": "filepath", "file": "filepath", "path": "filepath", "old_string": "old_string",
        "new_string": "new_string"}
LPFX = re.compile(r"^L\d+: ?")
MEM = "edit_memory.json"


def parse_args(argv):
    """ADK passes a dict of args as --key value pairs, values as written (one may start with '-')."""
    out, i = {}, 0
    while i < len(argv):
        k = argv[i][2:] if argv[i].startswith("--") else None
        if k in KEYS and i + 1 < len(argv):
            out[KEYS[k]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return out


def strip_prefixes(text):
    """Remove read_symbol's L123: prefixes when every non-blank line has one."""
    lines = text.split("\n")
    body = [l for l in lines if l.strip()]
    if body and all(LPFX.match(l) for l in body):
        return "\n".join(LPFX.sub("", l) for l in lines), True
    return text, False


def flat(line):
    return " ".join(line.split())


def indent_of(line):
    return len(line) - len(line.lstrip(" \t"))


def numbered(lines, a, b):
    return "\n".join(f"L{i}: {lines[i - 1]}" for i in range(max(1, a), min(len(lines), b) + 1))


def line_of(src, pos):
    return src.count("\n", 0, pos) + 1


def places_msg(rel, lines, starts, k, n):
    out = [f"EDIT NOT MADE: old_string occurs {n} times in {rel} (at lines {', '.join(map(str, starts[:8]))}). Add one "
           "more line before or after it so that it occurs once:"]
    for a in starts[:3]:
        out += [f"--- {rel} lines {max(1, a - 2)}-{a + k + 1} ---", numbered(lines, a - 2, a + k + 1)]
    return "\n".join(out)


def closest_msg(rel, lines, old_lines):
    k = max(1, len(old_lines))
    target = "\n".join(flat(l) for l in old_lines)
    fl = [flat(l) for l in lines]
    best_r, best_i = 0.0, 0
    for i in range(max(1, len(fl) - k + 1)):
        sm = difflib.SequenceMatcher(None, target, "\n".join(fl[i:i + k]), autojunk=False)
        if sm.real_quick_ratio() <= best_r or sm.quick_ratio() <= best_r:
            continue
        r = sm.ratio()
        if r > best_r:
            best_r, best_i = r, i
    if best_r < 0.3:
        return (f"EDIT NOT MADE: old_string is not in {rel}, and no lines there are close to it. Read the code you want "
                "to change first (code-nav read_symbol), then copy old_string from it.")
    a, b = best_i + 1, min(best_i + k, best_i + 36)
    return (f"EDIT NOT MADE: old_string is not in {rel}, not even ignoring spacing. The closest lines "
            f"({round(best_r * 100)}% similar) are {a}-{b}:\n" + numbered(lines, a - 2, b + 2) +
            "\nCopy old_string from these lines exactly, without the L123: prefixes (or read the code again with "
            "code-nav read_symbol).")


def attempt(rel, src, old, new):
    """-> (how, new_src or None, message). src, old and new use \\n line ends."""
    if not old.strip():
        return "empty", None, "EDIT NOT MADE: old_string is empty: copy 1 to 5 lines of the code you want to change."
    lines = src.split("\n")
    n = src.count(old)
    if n == 1:
        a = line_of(src, src.index(old))
        return "exact", src.replace(old, new, 1), made_msg(rel, a, new, "")
    if n > 1:
        starts, pos = [], src.find(old)
        while pos >= 0:
            starts.append(line_of(src, pos))
            pos = src.find(old, pos + 1)
        return "ambiguous", None, places_msg(rel, lines, starts, old.count("\n") + 1, n)
    old2, had = strip_prefixes(old)
    new2, _ = strip_prefixes(new)
    if not old2.strip():
        return "empty", None, "EDIT NOT MADE: old_string has only line prefixes: copy the code lines themselves."
    if had:
        n2 = src.count(old2)
        if n2 == 1:
            a = line_of(src, src.index(old2))
            return "prefixes", src.replace(old2, new2, 1), made_msg(rel, a, new2, " (matched without the L123: prefixes)")
        if n2 > 1:
            starts, pos = [], src.find(old2)
            while pos >= 0:
                starts.append(line_of(src, pos))
                pos = src.find(old2, pos + 1)
            return "ambiguous", None, places_msg(rel, lines, starts, old2.count("\n") + 1, n2)
    ol = old2.split("\n")
    lead = 0
    while ol and not ol[0].strip():
        ol, lead = ol[1:], lead + 1
    while ol and not ol[-1].strip():
        ol = ol[:-1]
    k, target = len(ol), [flat(l) for l in ol]
    fl = [flat(l) for l in lines]
    hits = [i for i in range(len(fl) - k + 1) if fl[i:i + k] == target]
    if len(hits) == 1:
        i = hits[0]
        fi = next(j for j in range(i, i + k) if lines[j].strip())
        oi = next(j for j in range(k) if ol[j].strip())
        delta = indent_of(lines[fi]) - indent_of(ol[oi])
        nl = new2.split("\n") if new2 else []
        if lead:  # old_string began with blank lines that were not matched: drop as many from new_string
            while lead and nl and not nl[0].strip():
                nl, lead = nl[1:], lead - 1
        while nl and not nl[-1].strip():
            nl = nl[:-1]
        shifted = [l if not l.strip() else (" " * delta + l if delta > 0 else l[min(-delta, indent_of(l)):])
                   for l in nl]
        out = lines[:i] + shifted + lines[i + k:]
        how = " (matched ignoring spacing" + (" and without the L123: prefixes" if had else "") + \
              ("; new_string was shifted to the file's indentation)" if delta else ")")
        return "spacing", "\n".join(out), made_msg(rel, i + 1, "\n".join(shifted), how)
    if len(hits) > 1:
        return "ambiguous", None, places_msg(rel, lines, [h + 1 for h in hits], k, len(hits))
    return "not_found", None, closest_msg(rel, lines, ol)


def made_msg(rel, a, new, how):
    if not new.strip():
        return f"EDIT MADE: {rel}: old_string removed at line {a}{how}."
    b = a + new.rstrip("\n").count("\n")
    return f"EDIT MADE: {rel} lines {a}-{b} now hold new_string{how}."


def main() -> int:
    args = parse_args(sys.argv[1:])
    st = S.load()
    msg = S.guard(st, "edit")
    stage = st.get("active_stage") or ""
    S.event(st, "call", script="edit", stage=stage or "none")
    if msg:
        S.save(st)
        print(msg)
        return 0
    if not stage.startswith("patcher") or st.get("armed_stage") != stage:
        S.event(st, "edit", stage=stage, how="unarmed")
        S.save(st)
        print(f"ERROR: Call enter_{stage}.py first: only an armed patcher stage can edit." if stage.startswith("patcher")
              else "ERROR: edit.py is for the patcher stages only.")
        return 0
    missing = [k for k in ("filepath", "old_string", "new_string") if k not in args]
    if missing:
        S.event(st, "edit", stage=stage, how="bad_args", missing=missing)
        S.save(st)
        print("EDIT NOT MADE: edit.py needs the args filepath, old_string and new_string (missing: " + ", ".join(missing)
              + "). filepath is the path from the repository root, as the packet shows it.")
        return 0
    repo = S.repo()
    rel = args["filepath"].strip().strip("`'\"").strip()
    for p in (repo.rstrip("/") + "/", "/workspace/"):
        if rel.startswith(p):
            rel = rel[len(p):]
    while rel.startswith("./"):
        rel = rel[2:]
    rel = rel.lstrip("/")
    path = os.path.join(repo, rel)
    old = args["old_string"].replace("\r\n", "\n")
    new = args["new_string"].replace("\r\n", "\n")
    key = hashlib.sha1(json.dumps([rel, old, new]).encode("utf-8", "surrogateescape")).hexdigest()[:16]
    mem = S._read(MEM, {}) or {}
    if ".." in rel.split("/") or not rel or not os.path.isfile(path):
        src, crlf, sha = None, False, "missing"
    else:
        with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
            raw = f.read()
        crlf = "\r\n" in raw
        src = raw.replace("\r\n", "\n")
        sha = hashlib.sha1(raw.encode("utf-8", "surrogateescape")).hexdigest()[:16]
    prev = mem.get(key)
    if prev and prev.get("result") == "made":
        S.event(st, "edit", stage=stage, how="repeat_made", file=rel)
        S.save(st)
        print(f"EDIT NOT MADE: this exact edit was already made ({rel} line {prev.get('line')}); it is in the file now. "
              "Do not send it again: make the other edits the fix needs, or call eval_candidate.py.")
        return 0
    if src is None:
        how, out, text = "no_file", None, (f"EDIT NOT MADE: there is no file {rel or '(empty filepath)'} in the "
                                           "repository. Give filepath from the repository root, exactly as the packet "
                                           "or a read_symbol result shows it.")
    else:
        how, out, text = attempt(rel, src, old, new)
    if out is None:
        repeat = bool(prev and prev.get("result") == "failed" and prev.get("sha") == sha)
        mem[key] = {"result": "failed", "sha": sha}
        S._write(MEM, mem)
        S.event(st, "edit", stage=stage, how="repeat_failed" if repeat else how, file=rel)
        S.save(st)
        print(S.clip(("EDIT NOT MADE: this exact edit already failed and the file has not changed since, so it fails "
                      "again. " + text[len("EDIT NOT MADE: "):]) if repeat else text))
        return 0
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write(out.replace("\n", "\r\n") if crlf else out)
    m = re.search(r"lines? (\d+)", text)
    mem[key] = {"result": "made", "line": int(m.group(1)) if m else None}
    S._write(MEM, mem)
    S.event(st, "edit", stage=stage, how=how, file=rel)
    S.save(st)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
