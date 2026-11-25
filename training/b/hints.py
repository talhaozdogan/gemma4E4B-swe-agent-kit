#!/usr/bin/env python3
"""Hinted re-runs, step H (Hindsight Hint Distillation, arXiv 2605.11556; docs/context/research.md 2026-11-22): for
each failed E4B run on a training-pool task, DeepSeek V4 Pro (hindsight: reference fix, grading tests, the run, the
judge's diagnosis) writes a 2-4 sentence hint for a FRESH attempt. kaggle/dagger-rollout --hints-dataset re-runs E4B
with the hint in its system message (tools/agent_eval.py install_hints); resolved re-runs become training data with
the hint removed (every trained token is E4B's own).

    python training/b/hints.py --run data/b/s1/student --judge data/b/judge/s1-v2 --out data/b/hints/s1 [--max-usd 5]
    python training/b/hints.py ... --dry-run       # tasks, prompt size, cost estimate; no API call, no key
    python training/b/hints.py ... --mock          # the whole path with a canned hint; no API call, no key
    python training/b/hints.py ... --revalidate    # re-check saved hints; no API call
    python training/b/hints.py ... --stage b-hints-s1   # data/b/upload/<slug>/hints.json (ok hints only) + metadata
    python training/b/hints.py --run data/b/hinted1/student/hinted --prev-hints data/b/upload/b-hints-s1/hints.json \
        --out data/b/hints/r2          # round 2: the tasks the hinted run still failed

Leak checks (validate_hint): no hindsight words (reference fix, grading tests, previous attempt, the agent), no line
numbers, and no identifier or quoted code that only the fix's added lines contain (not the issue, not the fix's
existing lines, not anything E4B read in its run, i.e. not existing repository code). Held-out tasks
(data/b/heldout.txt) and dev/eval tasks are never hinted. Key from DEEPSEEK_API_KEY or DEEP_SEEK_API_KEY, never
printed or written; spend cap; resumable."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "b"), str(ROOT / "training" / "sft"), str(ROOT / "training" / "dagger")]
import bcore  # noqa: E402
import convert  # noqa: E402
import judge  # noqa: E402
from label import Budget, forbidden_ids, plain  # noqa: E402

SYSTEM = """You help a small coding agent (Gemma 4 E4B, about 4B parameters) that failed to resolve a Python \
repository issue. You know the reference fix, the grading tests and how its run went. Write a short HINT that the \
agent will get at the START of a fresh attempt at the same issue, so that it avoids the mistake that made it fail.

Rules:
- Point the way, do not give the answer. Say where to look, what the issue implies that is easy to miss, what to \
check before editing, and how to verify. Never give the code of the fix, exact expressions or values from it, line \
numbers, or names of new functions, parameters or variables that the fix introduces.
- Point to evidence the agent can find, not to names it cannot know yet. You may name anything the issue states. \
Any other existing file, class, function or test must come with how the agent finds it from what it will see: a \
string from the issue or from an error message to grep for, the module the issue names, or a description such as \
"the function that builds the request headers" (for example: "grep for 'No dates match selection' under src/: the \
match is the IGRA2 reader, where the scan stops early"). For tests the issue does not name, tell the agent to find \
the tests of the module it changes (find tests -name 'test_*<module>*'), never a test path. The agent is trained on \
its own run afterwards without your hint, so a step that jumps to a name it has not seen is lost.
- Write it as advice to an engineer starting the task. Do not mention a previous attempt, the agent, its run, the \
reference fix, or hidden/grading tests.
- Address the decisive problem of this run (for example: editing the wrong place; a second location that needs the \
same change; a wrong belief about the cause; an incomplete fix; a test that never actually ran, such as "collected \
0 items" from a wrong test path).
- End with a behaviour check that proves the NEW behaviour the issue asks for, as its own sentence starting with \
"Check:": a command or a short Python snippet built from the issue's own example, and the result the issue says it \
must give (what must be printed, returned or raised). Existing tests usually pass before the fix too, so a passing \
existing test is not proof. Take inputs and expected results ONLY from the issue text. If the issue states no exact \
output, give a property the result must have instead (no exception; the same order as the input; a value that \
changes after the call), not invented values. Never use inputs, values or messages that appear only in the grading \
tests or the reference fix. The grading tests do not exist in the agent's checkout: never name a test function, test file or \
fixture that only the grading tests add, and never say "the new tests".
- Respect the agent's environment: offline sandbox, no installs; read_file returns at most 150 lines; code-search \
tools do not work (use grep or find limited to a directory); about 60 tool calls and 5 minutes; after roughly 9 \
steps its memory of the early steps is replaced by a summary. Keep the hint short and actionable.

Reply with JSON only: {"hint": "<2-4 sentences, the last one starting with Check:>"}"""

AUDIT_SYSTEM = """You audit a hint for a small coding agent (Gemma 4 E4B) that will get it at the START of a fresh \
attempt at a Python repository issue. You see the issue, the reference fix and the grading tests; the agent sees only \
the issue and the repository. Accept the hint only if ALL of these hold:
1. correct: following it leads toward the reference fix (the right place and the right cause), and nothing in it is \
false;
2. actionable: a small agent can act on it with its tools (read files, grep or find within a directory, run \
commands; no network, no installs, no code-search tools);
3. behaviour_check: it ends with a "Check:" that exercises the NEW behaviour the issue asks for, with the expected \
result taken from the issue text (an existing test that already passes before the fix does not count);
4. no_leak: it does not give the fix's code, exact expressions or values, line numbers, names the fix introduces, or \
anything only the grading tests contain;
5. findable: every file, class, function or test it names is either stated in the issue or comes with how to find it \
from what the agent will see (a string from the issue or an error message to grep for, a module the issue names, a \
description of the code); a bare name the agent cannot know yet fails this.
Do not rewrite the hint. Reply with JSON only: {"correct": true|false, "actionable": true|false, \
"behaviour_check": true|false, "no_leak": true|false, "findable": true|false, "verdict": "accept"|"reject", "reason": "<one sentence: what is \
wrong, if rejected>"}"""

TEACHERS = bcore.TEACHERS

HINDSIGHT = re.compile(r"\b(reference (fix|patch|solution|implementation)|gold(en)? (patch|fix)|ground[- ]truth|hidden "
                       r"tests?|grading tests?|(previous|prior|last|earlier|failed) (attempt|run|try)|the agent|your "
                       r"(previous|earlier|last)|trajectory|you (previously|earlier) )", re.I)
LINE_NO = re.compile(r"\blines? \d+|\bL\d{2,}\b|\b(read|reading|lines?|range|around)\b[^\n]{0,24}?(?<![\d.])\d{2,5}\s*(-|–|to)\s*\d{2,5}\b",
                     re.I)  # "line 40", "L120", "read e.g. 120-230"
NEW_TESTS = re.compile(r"\bnew ([\w/-]+ ){0,2}(tests?|test cases?|cases?|assertions?)\b|\btests? (that|which) (will be|are|were) "
                       r"added\b|\bupdated tests?\b", re.I)
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
QUOTES = (re.compile(r"`([^`]{4,})`"), re.compile(r"'([^'\n]{4,})'"), re.compile(r"\"([^\"\n]{4,})\""))


def quoted(hint: str) -> list[str]:
    """Every backticked, single- or double-quoted fragment, each kind on its own, so a string nested in a backticked
    call (`parse_one("...")`) is checked as well."""
    return [m for rx in QUOTES for m in rx.findall(hint or "")]


def codeish(tok: str) -> bool:
    """An identifier that looks like code, not an English word: has _ . or digits, or inner capitals."""
    return len(tok) >= 4 and bool(re.search(r"[_.\d]|[a-z][A-Z]", tok))


def patch_parts(patch: str) -> tuple[str, str]:
    """(added-line text, existing-line text: removed and context lines) of a unified diff."""
    add, old = [], []
    for l in (patch or "").splitlines():
        if l.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        (add if l.startswith("+") else old).append(l[1:])
    return "\n".join(add), "\n".join(old)


def new_files(patch: str) -> set:
    """Paths a diff creates (--- /dev/null)."""
    out, prev = set(), ""
    for l in (patch or "").splitlines():
        if l.startswith("+++ b/") and prev.startswith("--- /dev/null"):
            out.add(l[len("+++ b/"):].strip())
        prev = l
    return out


RUN = 28  # characters (whitespace removed) of test-only code that make a hint a test leak
VALUEISH = re.compile(r"[A-Za-z0-9][\w.:\-]*\w")


def valueish(tok: str) -> bool:
    """A literal data value rather than a word: 172.30.11.1, 2010-06-01, cp310-win32, IPv4-UNDERLAY-PEERS."""
    if len(tok) < 6:
        return False
    if re.search(r"\d", tok) and re.search(r"[.:\-]", tok):
        return True
    return "-" in tok and sum(c.isupper() for c in tok) >= 4


def validate_hint(hint, task: dict, seen: str, require_check: bool = True) -> str:
    """'ok' or why the hint is not used. The grading tests count as hindsight too: no test file the test patch
    creates, no name only its added lines contain, no talk of "new tests". require_check: the hint must contain a
    "Check:" sentence (behaviour check); off for the single sentences repair_hint tests."""
    if not isinstance(hint, str) or not 40 <= len(hint.strip()) <= 1200:
        return "bad_length"
    if require_check and "Check:" not in hint:
        return "no_check"
    if HINDSIGHT.search(hint):
        return "mentions_hindsight"
    if any(m.group(0) not in (task.get("problem_statement") or "") for m in LINE_NO.finditer(hint)):  # L027 in the issue is a rule code
        return "line_number"
    if NEW_TESTS.search(hint):
        return "mentions_hindsight"
    added, existing = patch_parts(task.get("patch"))
    t_added, t_existing = patch_parts(task.get("test_patch"))
    known = " ".join([task.get("problem_statement") or "", existing, t_existing, seen])
    known_n, t_added_n = " ".join(known.split()), " ".join(t_added.split())
    for frag in quoted(hint):
        f = " ".join(frag.split())
        if f in " ".join(added.split()) and f not in known_n:
            return "code_from_fix"
        # quoted code (symbols, spaces or an identifier, not a plain word) that only the grading tests contain
        if (codeish(f) or re.search(r"[^\w]", f)) and f in t_added_n and f not in known_n:
            return "test_leak"
    # a long run of the grading tests' added code, compared with all whitespace removed, so a test call copied with
    # its spacing changed (`f(10,0.1)` for `f(10, 0.1)`) or cut out of a longer expression still counts
    # (its words and numbers alone must be new too: an issue path quoted with other punctuation is not a leak)
    sq = lambda x: re.sub(r"[\s`'\"]+", "", x)
    words = lambda x: re.sub(r"\W+", "", x)
    h_sq, t_sq, k_sq, k_w = sq(hint), sq(t_added), sq(known), words(known)
    for i in range(max(0, len(h_sq) - RUN + 1)):
        w = h_sq[i:i + RUN]
        if re.search(r"[^\w./-]", w) and w in t_sq and w not in k_sq and words(w) not in k_w:
            return "test_leak"
    for tok in set(VALUEISH.findall(hint)):  # literal test data: addresses, dates, versions, CONSTANT-NAMES
        if valueish(tok) and tok in t_added and tok not in known and tok not in added:
            return "test_leak"
    for tok in set(IDENT.findall(hint)):
        if codeish(tok) and tok in added and tok not in known:
            return "new_identifier"
        if codeish(tok) and tok in t_added and tok not in known and tok not in added:
            return "test_leak"
    for f in new_files(task.get("test_patch")):
        if f in hint or (f.rsplit("/", 1)[-1] in hint and f.rsplit("/", 1)[-1] not in known):
            return "test_leak"
    return "ok"


SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(])")
DANGLING = re.compile(r"^(Both|That|This|These|Those|It|They|There|Here|Such)\b|\b(that|the|this|your) (snippet|script|"
                      r"example above|call above)\b|\bboth (methods|functions|places|paths)\b", re.I)


def repair_hint(hint: str, task: dict, seen: str):
    """Drop the sentences that fail validate_hint (a leak is usually one "verify with ..." sentence); the rest is
    used if it passes as a whole, keeps >= 2 sentences and >= 150 chars. None if that does not work."""
    sents = [x.strip() for x in SENT.split(hint or "") if x.strip()]
    keep = [x for x in sents if validate_hint(x if len(x) >= 40 else x + " " * (40 - len(x)), task, seen,
                                              require_check=False) in ("ok", "bad_length")]
    out = " ".join(keep)
    if DANGLING.search(out):  # the dropped sentence named what the rest points at ("Both methods", "that snippet")
        return None
    if len(keep) >= 2 and len(keep) < len(sents) and len(out) >= 150 and validate_hint(out, task, seen) == "ok":
        return out
    return None


def compressed_run(main: list, res: dict) -> str:
    """HHD-style compression: every main step's action with a short thought and a short result."""
    out = []
    for k, c in enumerate(main):
        msg = convert.response_message(c["response"])
        th = " ".join((bcore.thought_of(msg) or "").split())
        tcs = msg.get("tool_calls") or []
        if not tcs:
            out.append(f"[{k}] ANSWER: {judge.clip(convert.text_of(msg.get('content')), 300)}")
            continue
        for tc in tcs:
            fn = tc.get("function") or {}
            out.append(f"[{k}] THOUGHT: {judge.clip(th, 300)}\n    ACTION: {fn.get('name')}({judge.clip(fn.get('arguments'), 300)})"
                       f"\n    RESULT: {judge.clip(' '.join(str(res.get(tc.get('id'), '')).split()), 400)}")
    return "\n".join(out)


def build_prompt(task: dict, main: list, res: dict, patch: str, test_out: str, verdict: dict | None,
                 prev_hint: str | None = None) -> str:
    prev = ""
    if prev_hint:
        prev = ("GUIDANCE THE AGENT HAD FOR THIS ATTEMPT (in its system prompt for the whole run; the run below still "
                f"failed):\n{prev_hint}\nWrite better guidance: address what still went wrong in this run; do not "
                "just repeat the guidance above.")
    diag = ""
    if verdict:
        diag = (f"DIAGNOSIS OF THE RUN (a reviewer's analysis; step numbers refer to the run below):\n"
                f"decisive step {verdict.get('step')}, {verdict.get('error_type')}: {verdict.get('evidence')}\n"
                f"why decisive: {verdict.get('why_decisive') or ''}")
    return "\n\n".join(x for x in [
        f"ISSUE ({task['repo']}):\n{judge.clip(task.get('problem_statement'), 10_000)}",
        f"REFERENCE FIX (never reveal its code):\n{judge.clip(task.get('patch'), 10_000)}",
        f"GRADING TESTS (the agent never sees them):\n{judge.clip(task.get('test_patch'), 6000)}",
        f"AGENT'S FINAL PATCH:\n{judge.clip(patch or '(empty)', 5000)}",
        f"GRADING TEST OUTPUT ON THAT PATCH:\n{judge.clip(test_out or '(none)', 3000)}",
        diag,
        prev,
        f"THE RUN, COMPRESSED ({len(main)} main steps):\n{compressed_run(main, res)}",
        "Return the JSON hint."] if x)


def audit_context(task: dict) -> str:
    return "\n\n".join([f"ISSUE ({task['repo']}):\n{judge.clip(task.get('problem_statement'), 10_000)}",
                        f"REFERENCE FIX:\n{judge.clip(task.get('patch'), 10_000)}",
                        f"GRADING TESTS (the agent never sees them):\n{judge.clip(task.get('test_patch'), 6000)}"])


def load_items(a) -> dict:
    tasks = {t["instance_id"]: t for t in map(json.loads, a.tasks.read_text().splitlines())}
    tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (a.run / "requests").glob("tools-*.json")}
    heldout = {l.strip() for l in a.heldout.read_text().splitlines() if l.strip()}
    banned = forbidden_ids()
    prev = json.loads(a.prev_hints.read_text()) if a.prev_hints else {}
    verdicts = {}
    if a.judge:
        for f in a.judge.glob("*.json"):
            v = json.loads(f.read_text())
            if isinstance(v, dict) and v.get("instance_id") and (v.get("verdict") or {}).get("verdict") == "error":
                verdicts[v["instance_id"]] = v["verdict"]
    items = {}
    overflow = bcore.overflow_ids(a.run)
    for r in map(json.loads, (a.run / "results.jsonl").read_text().splitlines()):
        iid = r["instance_id"]
        if r.get("skipped") or r.get("resolved") or (r.get("ended_by") == "sandbox_error" and iid not in overflow) or \
                iid in heldout or \
                (getattr(a, "ids", None) and iid not in a.ids):
            continue
        if iid in banned or iid not in tasks:
            raise SystemExit(f"{iid}: not a training-pool task; refusing")
        log = a.run / "requests" / f"{iid}.jsonl"
        if not log.exists():
            continue
        calls = sorted((json.loads(l) for l in log.read_text().splitlines()), key=lambda c: c["t"])
        main = convert.main_of(calls, tools_by_sha)
        if not main:
            continue
        pf = a.run / "patches" / f"{iid.replace('/', '__')}.patch"
        tf = a.run / "test_outputs" / iid
        tf = tf if tf.exists() else next(iter(sorted((a.run / "test_outputs").glob(f"{iid}*"))), None)
        seen = " ".join(convert._seen_text([convert.normalize(m) for m in c["messages"]]) for c in main)
        items[iid] = {"task": tasks[iid], "seen": seen, "audit_ctx": audit_context(tasks[iid]),
                      "prompt": build_prompt(tasks[iid], main, judge.results_by_id(calls),
                                             pf.read_text() if pf.exists() else "",
                                             tf.read_text(errors="replace") if tf and tf.is_file() else "",
                                             verdicts.get(iid), prev.get(iid))}
        if a.limit_tasks and len(items) >= a.limit_tasks:
            break
    return items


def _complete(req: dict, budget, key):
    """One API call with retries: (response dict, usd) or (None, error message); None, None on a budget stop."""
    import litellm

    for attempt in range(5):
        try:
            resp = plain(litellm.completion(**req))
            usd = budget.cost(resp.get("usage") or {})
            budget.add(usd)
            return resp, usd
        except Exception as e:
            code = getattr(e, "status_code", None)
            msg = f"{type(e).__name__} {code}: {str(e)[:300]}"
            msg = msg.replace(key, "<key>") if key else msg
            if code == 402 or "Insufficient Balance" in msg:
                budget.stop = "insufficient balance (HTTP 402)"
                return None, None
            if code in (400, 401, 403, 404, 413, 422) or attempt == 4:
                return None, msg
            time.sleep(min(60, 5 * 2 ** attempt))


WHY = {  # automatic rejection codes, in words, for the regeneration prompt
    "bad_length": "it must be 40 to 1200 characters long",
    "no_check": "it has no 'Check:' sentence",
    "mentions_hindsight": "it mentions the reference fix, hindsight or new tests",
    "line_number": "it gives line numbers or line ranges; name the function and a string to grep for instead",
    "code_from_fix": "it quotes code that only the reference fix contains",
    "new_identifier": "it names an identifier that only the reference fix introduces",
    "test_leak": ("it uses a name, file, value or piece of code that only the grading tests contain (for example a "
                  "test's call or input copied, even with its spacing changed); use inputs from the issue or state a "
                  "property instead"),
}


def _mock_hint(iid: str, attempt: int) -> str:
    """--mock: on odd-hash tasks the first hint lacks the Check sentence, so the regeneration path runs too."""
    base = ("Before editing, find every place in the module that builds the value the issue is about and read the "
            "function that consumes it.")
    if attempt == 0 and int(iid.encode().hex(), 16) % 2:
        return base
    return base + " Check: run the issue's example in a short Python snippet; it must give the result the issue states."


def hint_task(iid, item, a, budget, key, stats):
    f = a.out / f"{iid}.json"
    prev_rec = json.loads(f.read_text()) if f.exists() else {}
    if prev_rec.get("validation") == "excluded":  # a reviewer dropped the task (e.g. unsolvable offline): no hint
        return
    if "hint" in prev_rec and not (a.retry_rejected and prev_rec.get("validation") != "ok"):
        return
    if not budget.ok():
        return
    base = dict(model=f"openai/{a.model}", api_base=a.api_base, api_key=key, timeout=a.timeout,
                response_format={"type": "json_object"}, extra_body={"thinking": {"type": "enabled"}})
    note = ""
    why = prev_rec.get("manual_reason") or WHY.get(prev_rec.get("validation"))
    if prev_rec.get("validation") == "audit_reject":
        why = (prev_rec.get("audit") or {}).get("reason") or "an audit found it incorrect or leaky"
    if why and prev_rec.get("hint"):  # the saved hint was rejected (reviewer, audit or check): say why
        who = "A reviewer" if prev_rec.get("manual_reason") else "A check"
        note = (f"\n\n{who} rejected an earlier hint for this task:\n{prev_rec.get('hint')}\nReason: "
                f"{why}\nWrite a new hint that avoids that problem and follows every rule.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["prompt"] + note}]
    attempts, rec, usd_total = [], None, 0.0
    for k in range(a.attempts):  # the hint, then regenerations with the rejection reason
        req = dict(base, messages=msgs, max_tokens=24000)
        if a.mock:
            req["mock_response"] = json.dumps({"hint": _mock_hint(iid, k)})
        resp, usd = _complete(req, budget, key)
        if resp is None:
            if usd is None:
                return
            rec = {"instance_id": iid, "error": usd}
            break
        usd_total += usd
        text = convert.response_message(resp).get("content") or ""
        hint = (judge.parse_verdict(text) or {}).get("hint")
        val = validate_hint(hint, item["task"], item["seen"])
        audit = None
        if val == "ok" and not a.no_audit:
            areq = dict(base, max_tokens=24000, messages=[
                {"role": "system", "content": AUDIT_SYSTEM},
                {"role": "user", "content": item["audit_ctx"] + f"\n\nHINT:\n{hint}\n\nReturn the JSON audit."}])
            if a.mock:
                areq["mock_response"] = json.dumps({"correct": True, "actionable": True, "behaviour_check": True,
                                                    "no_leak": True, "findable": True, "verdict": "accept",
                                                    "reason": ""})
            for _try in range(2):  # an audit whose JSON does not come back (thinking ran out) is asked again
                aresp, ausd = _complete(areq, budget, key)
                if aresp is None:
                    if ausd is None:
                        return
                    audit, val = {"error": ausd}, "audit_error"
                    break
                usd_total += ausd
                atext = convert.response_message(aresp).get("content") or ""
                audit = judge.parse_verdict(atext) or {}
                if audit.get("verdict") in ("accept", "reject"):
                    ok = audit.get("verdict") == "accept" and all(audit.get(x) is True for x in
                                                                  ("correct", "actionable", "behaviour_check", "no_leak",
                                                                   "findable"))
                    val = "ok" if ok else "audit_reject"
                    break
                fin = ((aresp.get("choices") or [{}])[0] or {}).get("finish_reason")
                audit, val = {"error": "unparsed", "finish_reason": fin, "raw": atext[:1500]}, "audit_error"
        attempts.append({"hint": hint, "validation": val, "audit": audit, "usage": resp.get("usage"),
                         "reasoning_chars": len(bcore.thought_of(convert.response_message(resp)))})
        rec = {"instance_id": iid, "hint": hint, "validation": val, "audit": audit, "attempts": attempts,
               "model": a.model, "usd": round(usd_total, 6), "raw": text[:5000],
               **({"previous": {k2: prev_rec.get(k2) for k2 in ("hint", "validation", "attempts", "usd", "manual_reason")}}
                  if prev_rec.get("hint") else {})}
        if val in ("ok", "audit_error") or k == a.attempts - 1:  # audit_error: no verdict on the hint, keep it
            break
        reason = (audit or {}).get("reason") if val == "audit_reject" else WHY.get(val, f"it failed a check ({val})")
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": f"That hint was rejected: {reason or val}. Write a corrected hint "
                                                   "that follows every rule. Return the JSON hint."}]
    text = json.dumps(rec, default=plain)
    if key and key in text:
        raise RuntimeError("a hint record would contain the API key; not written")
    f.write_text(text)
    with budget.lock:
        kk = rec.get("validation", "error") if "error" not in rec else "error"
        stats[kk] = stats.get(kk, 0) + 1


def stage(a) -> int:
    banned = forbidden_ids()
    heldout = {l.strip() for l in a.heldout.read_text().splitlines() if l.strip()}
    hints = {}
    for d in a.stage_from or [a.out]:  # several hint dirs (e.g. one per pool pack) make one dataset
        for f in sorted(Path(d).glob("*.json")):
            if f.name in ("provenance.json", "summary.json"):
                continue
            r = json.loads(f.read_text())
            if r.get("validation") == "ok":
                assert r["instance_id"] not in banned and r["instance_id"] not in heldout, r["instance_id"]
                assert r["instance_id"] not in hints, f"{r['instance_id']} has a hint in two dirs"
                hints[r["instance_id"]] = " ".join(r["hint"].split())
    up = ROOT / "data" / "b" / "upload" / a.stage
    up.mkdir(parents=True, exist_ok=True)
    (up / "hints.json").write_text(json.dumps(hints, indent=1, sort_keys=True))
    (up / "dataset-metadata.json").write_text(json.dumps({
        "title": a.stage, "id": f"ozdogant/{a.stage}", "licenses": [{"name": "CC-BY-4.0"}],
        "description": "Hindsight hints (DeepSeek, open weights) for fresh E4B attempts on SWE-rebench training-pool tasks "
                       "it failed; for hinted re-runs (training data). No dev/eval or held-out tasks."}, indent=1))
    ids = ROOT / "data" / "b" / f"{a.stage}-ids.txt"
    ids.write_text("".join(i + "\n" for i in sorted(hints)))
    print(f"staged {len(hints)} hints in {up} | ids {ids}\nnext: .venv/bin/kaggle datasets create -p {up}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="S1 student run dir")
    ap.add_argument("--judge", type=Path, help="judge v2 verdicts (the diagnosis goes into the prompt)")
    ap.add_argument("--prev-hints", type=Path, help="round 2+: hints.json the --run had; the prompt shows it")
    ap.add_argument("--ids", type=Path, help="only these instance ids (one per line), e.g. the tasks still unsolved")
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/b/tasks.jsonl")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data/b/heldout.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher", choices=sorted(TEACHERS), default="pro",
                    help="sets --model and the prices (explicit --model/--price-* override it)")
    ap.add_argument("--model")
    ap.add_argument("--no-audit", action="store_true", help="skip the audit call (tests only)")
    ap.add_argument("--attempts", type=int, default=3, help="hint + regenerations with the rejection reason")
    ap.add_argument("--retry-rejected", action="store_true",
                    help="regenerate the tasks whose saved hint is not ok (the old record is kept under 'previous')")
    ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--max-usd", type=float, default=5.0)
    ap.add_argument("--price-hit", type=float)
    ap.add_argument("--price-miss", type=float)
    ap.add_argument("--price-out", type=float)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--limit-tasks", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--revalidate", action="store_true")
    ap.add_argument("--stage", metavar="SLUG")
    ap.add_argument("--stage-from", nargs="+", type=Path, help="with --stage: hint dirs to combine (default --out)")
    ap.add_argument("--manual", type=Path, help="json {instance_id: reason}: mark those saved hints manual_reject "
                                                "(no API call); a later --retry-rejected shows the reason to the model")
    a = ap.parse_args()
    if a.ids:
        a.ids = {l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()}
    t_model, t_hit, t_miss, t_out = TEACHERS[a.teacher]
    a.model = a.model or t_model
    a.price_hit = t_hit if a.price_hit is None else a.price_hit
    a.price_miss = t_miss if a.price_miss is None else a.price_miss
    a.price_out = t_out if a.price_out is None else a.price_out
    if a.stage:
        assert a.stage.startswith("b-hints-"), "slug must start with b-hints-"
        return stage(a)
    if a.manual:
        marks = json.loads(a.manual.read_text())
        for iid, verdict in marks.items():
            f = a.out / f"{iid}.json"
            r = json.loads(f.read_text())
            if isinstance(verdict, dict):  # {"accept": why, "hint_prefix": ...}: a reviewer accepts one teacher attempt
                cands = {x["hint"] for rec in (r, r.get("previous") or {}) for x in rec.get("attempts") or []
                         if isinstance(x.get("hint"), str) and x["hint"].startswith(verdict["hint_prefix"])}
                assert len(cands) == 1, f"{iid}: {len(cands)} attempts start with that prefix"
                hint = cands.pop()
                r.setdefault("validation_history", []).append({"was": r.get("validation"), "now": "ok", "by": "reviewer"})
                r.update(hint=hint, validation="ok", manual_accept=verdict["accept"])
                r.pop("hint_original", None)
                r.pop("manual_reason", None)
            else:
                now = "excluded" if verdict.startswith("EXCLUDE") else "manual_reject"
                r.setdefault("validation_history", []).append({"was": r.get("validation"), "now": now})
                r.update(validation=now, manual_reason=verdict)
                r.pop("manual_accept", None)
            f.write_text(json.dumps(r))
        print(f"applied {len(marks)} reviewer verdicts in {a.out}")
        return 0
    items = load_items(a)
    if a.judge:
        n_diag = sum("DIAGNOSIS OF THE RUN" in x["prompt"] for x in items.values())
        print(f"tasks with a judge diagnosis in the prompt: {n_diag} of {len(items)}", flush=True)
    chars = sum(len(SYSTEM) + len(x["prompt"]) for x in items.values())
    achars = 0 if a.no_audit else sum(len(AUDIT_SYSTEM) + len(x["audit_ctx"]) + 900 for x in items.values())
    # hint ~6k output tokens (thinking included), audit ~3k; ~30% of tasks regenerate once (estimate)
    est = 1.3 * ((chars / 3.6 * a.price_miss + len(items) * 6000 * a.price_out)
                 + (achars / 3.6 * a.price_miss + (0 if a.no_audit else len(items) * 3000 * a.price_out))) / 1e6
    print(f"teacher {a.model} | audit {'off' if a.no_audit else 'on'}", flush=True)
    print(f"failed runs to hint {len(items)} (held-out excluded) | prompt chars {chars:,} (~{chars / 3.6 / 1e6:.2f}M "
          f"tokens) | estimate ${est:.2f} at peak prices, ${est / 2:.2f} off-peak (cap ${a.max_usd})", flush=True)
    if a.dry_run:
        return 0
    if a.revalidate:
        stats = {}
        for iid, it in items.items():
            f = a.out / f"{iid}.json"
            r = json.loads(f.read_text()) if f.exists() else {}
            if "hint" not in r:
                continue
            if r.get("validation") in ("manual_reject", "excluded") or r.get("manual_accept"):  # reviewer verdicts stand
                stats[r["validation"]] = stats.get(r["validation"], 0) + 1
                continue
            orig = r.get("hint_original", r["hint"])
            new = validate_hint(orig, it["task"], it["seen"], require_check=bool(r.get("attempts")))
            if new == "ok" and r.get("validation") in ("audit_reject", "audit_error", "manual_reject", "excluded"):
                new = r["validation"]  # audit and reviewer verdicts stand; revalidation re-runs the automatic checks
            r.pop("repaired", None)
            if new == "ok":
                r["hint"] = orig
                r.pop("hint_original", None)
            elif (fixed := repair_hint(orig, it["task"], it["seen"])) is not None:
                r.update(hint=fixed, hint_original=orig, repaired=new)
                new = "ok"
            if new != r.get("validation") or r.get("repaired"):
                r.setdefault("validation_history", []).append({"was": r.get("validation"), "now": new})
                r["validation"] = new
                f.write_text(json.dumps(r))
            stats[new] = stats.get(new, 0) + 1
        print("revalidated", stats)
        return 0
    key = None if a.mock else (os.environ.get(a.key_env) or os.environ.get("DEEP_SEEK_API_KEY"))
    if not a.mock and not key:
        raise SystemExit(f"neither {a.key_env} nor DEEP_SEEK_API_KEY is set (load it into the environment without "
                         "printing it)")
    import litellm

    litellm.drop_params = True
    a.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (a.out / "provenance.json").write_text(json.dumps({
        "kind": "plan B hinted re-runs: hindsight hints for fresh E4B attempts (training data)", "model": a.model,
        "teacher": a.teacher, "audit": not a.no_audit,
        "api_base": a.api_base, "student_run": str(a.run), "judge": str(a.judge), "git_commit": commit, "mock": a.mock,
        "prices_per_m": [a.price_hit, a.price_miss, a.price_out],
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=1))
    budget = Budget(a.max_usd, (a.price_hit, a.price_miss, a.price_out))
    for f in a.out.glob("*.json"):
        if f.name not in ("provenance.json", "summary.json"):
            budget.spent += json.loads(f.read_text()).get("usd") or 0
    stats, t0 = {}, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(hint_task, iid, it, a, budget, key, stats) for iid, it in items.items()]
        while any(not f.done() for f in futs):
            time.sleep(15)
            print(f"{(time.time() - t0) / 60:.0f} min | {stats} | ${budget.spent:.2f}" +
                  (f" | STOP: {budget.stop}" if budget.stop else ""), flush=True)
        for f in futs:
            f.result()
    summary = {"stats": stats, "usd": round(budget.spent, 4), "stop": budget.stop, "tasks": len(items),
               "minutes": round((time.time() - t0) / 60, 1),
               "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0 if not budget.stop or budget.stop.startswith("spend cap") else 1


if __name__ == "__main__":
    raise SystemExit(main())
