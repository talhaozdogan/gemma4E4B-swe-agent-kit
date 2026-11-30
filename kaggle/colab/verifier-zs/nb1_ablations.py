#!/usr/bin/env python3
"""Notebook 1 of the verifier suite (user 2026-11-30): zero-shot ablations on V2 with the exact submission weights
(gemma-4-e4b-it-qat-w4a16-ct) in vLLM 0.19.1 on one Colab L4, one variable at a time, on the same benchmark as the
first zero-shot run (bench.jsonl: E030 and 3x E019 on the 75 pool tasks, Stage 1 frozen).

  baseline  the saved first run, V2 pairwise, thinking budget 1,024 (no GPU: its pairs file is an input)
  1A        V2 pairwise, thinking budget 2,560 (only the budget changes)
  1B        V2 listwise, thinking budget 2,560: one prompt shows all candidates of the task, forward [A, B, C] and
            reversed [C, B, A] (2 calls per 3-way tie instead of 6). For 2 candidates the listwise prompt IS the
            pairwise prompt (same text), so those calls are taken from 1A, not run again.
  1C        the stronger of 1A / 1B plus a three-point checklist in the system prompt (RUBRIC below, written from
            the Stage 0 error taxonomy H0c). Stronger, fixed before the run: the higher net (+W -L, strict agreement,
            ties+2v1 mode, E030 + E019x3); if equal, the higher decisive-pair accuracy; if equal, listwise (fewer calls).

Every experiment reports the four numbers of vmetrics.py and writes calls-<exp>.jsonl (every call: candidate order,
letter log-probabilities, prompt and thought tokens, whether the thought finished, the thought text) and
report-<exp>.json, then prints "CHECKPOINT <exp>" (the notebook cell uploads the outputs at each checkpoint).
--resume: an experiment whose calls file is already in --out is read back instead of run again.

    python nb1_ablations.py --bench bench.jsonl --baseline baseline-v2-think1024.jsonl --model <dir> --out <dir>
"""
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import verifier_zs as V
import vmetrics as M

SYSTEM3 = ("You review code changes. You are shown one GitHub issue from a Python repository and three candidate "
           "patches written for it. Any number of them may be correct, including none. Hidden tests written for this "
           "issue will be run on the patch you choose. Judge which candidate is most likely to make those tests pass "
           "without breaking existing behaviour.")
QUESTION3 = ("Which candidate correctly resolves the issue? Answer with the letter of the candidate, in the form: "
             "Answer: Candidate A, or Answer: Candidate B, or Answer: Candidate C.")
RUBRIC = ("Before you answer, check each candidate on three points:\n"
          "1. Root cause: does it change the code that actually causes the wrong behaviour? A change only at the line "
          "where the error shows up, or one that only catches and re-raises, wraps, or special-cases the exact example "
          "from the issue, often leaves the cause in place.\n"
          "2. Regressions: follow the changed code for the other inputs and options it handles, including values it "
          "used to convert or return. If the candidate's own test run shows failures or errors, treat that as strong "
          "evidence against it.\n"
          "3. Scope: the change should fix the cause and little else. Unrelated edits (renamed imports, a different "
          "class or decorator) add risk.")
H0C = {("E030", "lidatong__dataclasses-json-426"), ("E019x3", "redis__redis-py-3264"),
       ("E019x3", "softlayer__softlayer-python-2188")}


# ---------------------------------------------------------------------------------------------- prompts and jobs
def prompt_text(task, cands, rubric, think):
    n = len(cands)
    system = (V.SYSTEM if n == 2 else SYSTEM3) + ("\n\n" + RUBRIC if rubric else "")
    parts = ["# Issue", task["issue"].strip()]
    if task.get("hints"):
        parts += ["", "# Hints", task["hints"].strip()]
    for c, letter in zip(cands, "ABC"):
        parts += ["", V.candidate_block(c, letter, "v2")]
    parts += ["", V.QUESTION if n == 2 else QUESTION3]
    return V.chat_text(system, "\n".join(parts), think > 0)


def jobs_for(bench, fmt):
    """(task index, rep indices in letter order) for every call of this format, over the three splits."""
    out = []
    for ti, t in enumerate(bench):
        if t["stage1"]["split"] not in M.SPLITS:
            continue
        n = len(t["reps"])
        if fmt == "pair":
            for i, j in itertools.combinations(range(n), 2):
                out += [(ti, [i, j]), (ti, [j, i])]
        else:
            out += [(ti, list(range(n))), (ti, list(range(n))[::-1])]
    return out


# ---------------------------------------------------------------------------------------------- the model
class Judge2(V.Judge):
    """verifier_zs.Judge (same vLLM settings and template check) scoring the letters A, B, C, keeping the thought."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        c = self.enc(V.ANSWER + " C")
        assert c[:-1] == self.answer, c
        self.id_c = c[-1]
        assert len({self.id_a, self.id_b, self.id_c}) == 3

    def score(self, texts, think, chunk=96, log=print):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        ids = [self.enc(t) for t in texts]
        info = [{"prompt_tokens": len(x), "thought_tokens": 0, "thought_closed": None, "thought": ""} for x in ids]
        if think:
            sp = SamplingParams(max_tokens=think, temperature=0.0, stop_token_ids=[self.ch_close, self.turn_end],
                                skip_special_tokens=False)
            for s in range(0, len(ids), chunk):
                ok = [i for i in range(s, min(len(ids), s + chunk)) if len(ids[i]) + think + len(self.answer) + 2 < self.max_len]
                outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids[i]) for i in ok], sp, use_tqdm=False)
                for i, o in zip(ok, outs):
                    g = list(o.outputs[0].token_ids)
                    while g and g[-1] in (self.ch_close, self.turn_end):
                        g.pop()
                    opened = bool(g) and g[0] == self.ch_open
                    info[i].update(thought_tokens=len(g), thought_opened=opened,
                                   thought_closed=o.outputs[0].finish_reason == "stop",
                                   thought=self.tok.decode(g, skip_special_tokens=False))
                    ids[i] = ids[i] + (g + [self.ch_close] if opened else []) + self.answer
                log(f"   thinking: {min(len(ids), s + chunk)}/{len(ids)} prompts", flush=True)
        else:
            ids = [x + self.answer for x in ids]
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        fit = [i for i, x in enumerate(ids) if len(x) + 1 < self.max_len]
        for i in set(range(len(ids))) - set(fit):
            info[i].update(lp=None, skipped="too long")
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids[i]) for i in fit], sp, use_tqdm=False)
        for i, o in zip(fit, outs):
            lp = o.outputs[0].logprobs[0]
            floor = min(x.logprob for x in lp.values()) - 1.0  # a letter outside the top 20: below all of them
            info[i].update(lp={L: (lp[t].logprob if t in lp else floor) for L, t in zip("ABC", (self.id_a, self.id_b, self.id_c))},
                           in_top20="".join(L for L, t in zip("ABC", (self.id_a, self.id_b, self.id_c)) if t in lp),
                           top=o.outputs[0].text)
        return info


# ---------------------------------------------------------------------------------------------- experiments
def key_of(text):
    return hashlib.sha1(text.encode()).hexdigest()


def run_exp(name, bench, judge, fmt, rubric, think, out, cache, resume, log=print):
    f = out / f"calls-{name}.jsonl"
    jobs = jobs_for(bench, fmt)
    texts = [prompt_text(bench[ti], [bench[ti]["reps"][k] for k in order], rubric, think) for ti, order in jobs]
    keys = [key_of(t) for t in texts]
    if resume and f.exists():
        calls = [json.loads(l) for l in f.open()]
        assert [c["key"] for c in calls] == keys, f"{f}: saved calls do not match this run's prompts"
        for c in calls:
            cache.setdefault(c["key"], {k: c[k] for k in ("lp", "prompt_tokens", "thought_tokens", "thought_closed", "thought")})
        log(f"\n## {name}: read back from {f.name} ({len(calls)} calls)", flush=True)
        secs, new = None, []
    else:
        new = sorted({k: t for k, t in zip(keys, texts) if k not in cache}.items())
        log(f"\n## {name}: {fmt}, rubric {'on' if rubric else 'off'}, thinking budget {think}: {len(jobs)} calls, "
            f"{len(new)} to run ({len(jobs) - len(new)} identical prompts already scored)", flush=True)
        t0 = time.time()
        res = judge.score([t for _, t in new], think, log=log) if new else []
        secs = round(time.time() - t0, 1)
        cache.update({k: r for (k, _), r in zip(new, res)})
        calls = []
        fresh = {k for k, _ in new}
        for (ti, order), k in zip(jobs, keys):
            t, r = bench[ti], cache[k]
            calls.append({"exp": name, "pool": t["pool"], "iid": t["iid"], "order": [t["reps"][j]["id"] for j in order],
                          "key": k, "reused": k not in fresh, **{x: r.get(x) for x in
                          ("lp", "prompt_tokens", "thought_tokens", "thought_closed", "thought", "in_top20", "skipped")}})
        with open(f, "w") as fh:
            for c in calls:
                fh.write(json.dumps(c) + "\n")
    rep = M.report(bench, calls, fmt, name)
    rep.update(seconds=secs, model_calls=len(new), rubric=rubric, think=think)
    rep["without the 3 H0c tasks"] = without_h0c(bench, calls, fmt)
    (out / f"report-{name}.json").write_text(json.dumps(rep, indent=1))
    for line in M.summary_lines(rep):
        log(line, flush=True)
    log(f"    GPU seconds {secs}, thinking {rep.get('thinking', {}).get('thoughts finished', '-')} finished on their own; "
        f"without the 3 H0c tasks: {rep['without the 3 H0c tasks']}", flush=True)
    return calls, rep


def without_h0c(bench, calls, fmt):
    b = [t for t in bench if (t["pool"], t["iid"]) not in H0C]
    ts = M.task_scores(b, calls, fmt)
    return {k: f"+{v['W']} -{v['L']}" for k, v in ts.items()}


def net(rep):
    return sum(v["net"] for k, v in rep["tasks"].items() if k.startswith("ties+2v1 "))


def stronger(r1a, r1b):
    """Fixed before the run: higher net (ties+2v1, both pools); then higher decisive accuracy; then listwise."""
    if net(r1a) != net(r1b):
        return ("pair" if net(r1a) > net(r1b) else "list"), f"net {net(r1a):+d} vs {net(r1b):+d}"
    acc = lambda r: int(r["pairs"]["decisive pairs right"].split("/")[0])
    if acc(r1a) != acc(r1b):
        return ("pair" if acc(r1a) > acc(r1b) else "list"), f"net equal, decisive {acc(r1a)} vs {acc(r1b)}"
    return "list", "net and decisive accuracy equal: listwise (fewer calls)"


def run_all(bench, judge, out, think, baseline, only=("1a", "1b", "1c"), format_1c="auto", resume=False, log=print):
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    if baseline:
        calls = M.calls_from_zs([json.loads(l) for l in open(baseline)])
        rep = M.report(bench, calls, "pair", "baseline-pair-1024")
        rep["without the 3 H0c tasks"] = without_h0c(bench, calls, "pair")
        reports["baseline"] = rep
        (out / "report-baseline.json").write_text(json.dumps(rep, indent=1))
        log("## baseline (saved first run, V2 pairwise, thinking budget 1,024)")
        for line in M.summary_lines(rep):
            log(line)
    cache = {}
    if "1a" in only:
        _, reports["1a"] = run_exp("1a-pair-2560", bench, judge, "pair", False, think, out, cache, resume, log)
        log("CHECKPOINT 1a", flush=True)
    if "1b" in only:
        if "1a" not in only:  # 1B's 2-candidate calls come from 1A: score them here if 1A was not run
            log("1B without 1A: its 2-candidate calls are run here")
        _, reports["1b"] = run_exp("1b-list-2560", bench, judge, "list", False, think, out, cache, resume, log)
        log("CHECKPOINT 1b", flush=True)
    if "1c" in only:
        if format_1c == "auto":
            assert "1a" in reports and "1b" in reports, "1C on auto needs 1A and 1B in this run (or --format-1c pair|list)"
            fmt, why = stronger(reports["1a"], reports["1b"])
        else:
            fmt, why = format_1c, "set by --format-1c"
        log(f"\n1C format: {fmt} ({why})", flush=True)
        (out / "choice-1c.json").write_text(json.dumps({"format": fmt, "why": why}))
        _, reports["1c"] = run_exp(f"1c-{fmt}-2560-rubric", bench, judge, fmt, True, think, out, cache, resume, log)
        log("CHECKPOINT 1c", flush=True)
    lines = ["# Notebook 1 summary (four numbers per experiment; (3) strict agreement, (4) estimate from E030 timings)"]
    for k, r in reports.items():
        lines += M.summary_lines(r) + [f"    without the 3 H0c tasks: {r['without the 3 H0c tasks']}"]
        if "thinking" in r:
            lines.append(f"    thinking: {json.dumps(r['thinking'])}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    log("\n" + "\n".join(lines), flush=True)
    return reports


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--baseline", help="the first run's pairs-v2-think1024.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--think", type=int, default=2560)
    ap.add_argument("--only", nargs="+", default=["1a", "1b", "1c"], choices=["1a", "1b", "1c"])
    ap.add_argument("--format-1c", default="auto", choices=["auto", "pair", "list"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    a = ap.parse_args()
    bench = [json.loads(l) for l in open(a.bench)]
    print(f"bench: {len(bench)} task rows; calls: pairwise {len(jobs_for(bench, 'pair'))}, listwise "
          f"{len(jobs_for(bench, 'list'))} (of which 3-candidate {sum(1 for ti, o in jobs_for(bench, 'list') if len(o) == 3)})", flush=True)
    judge = Judge2(a.model, a.max_len, True, a.gpu_util)
    run_all(bench, judge, Path(a.out), a.think, a.baseline, a.only, a.format_1c, a.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
