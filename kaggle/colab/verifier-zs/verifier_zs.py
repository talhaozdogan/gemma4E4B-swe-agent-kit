#!/usr/bin/env python3
"""Zero-shot pairwise verifier baseline on the Step 4 three-run pools (user 2026-11-30): base Gemma 4 E4B judges the
Stage 2 splits of E030 and 3x E019 (the same 75 held-out pool tasks) packaged by build_bench.py (bench.jsonl).

What the model sees (prompts built here, the same code build_bench.py uses for the token counts):
  V1  the issue text; for each candidate the files it changes, its diff with 8 context lines, and the functions or
      classes around each change as they read after the change (from the task's repo snapshot, capped per snippet);
  V2  V1 plus, for each candidate, the test commands its own run executed (pytest / unittest only): the command, the
      exit code and the last 15 output lines. Nothing else from the runs: no thinking, no summaries, no file reads,
      no run names (candidates are "Candidate A" and "Candidate B").
How a pair is scored: the prompt ends with the model turn opened and the text "Answer: Candidate"; the next-token
log-probabilities of "A" and "B" give P(A). Every pair runs in both orders, (x, y) and (y, x); P(x beats y) is the
mean of P(A) in the first order and P(B) in the second, so a position preference cancels. Three-way ties: all three
pairs, each candidate's summed win probability, the highest wins. Exact ties fall back to the Stage 1 order.
Thinking: --think 0 is no thinking; --think N lets the model think first (Gemma's <|think|> switch, greedy, at most N
tokens, closed by us if it runs out), then the same forced answer is scored.
Modes reported: ties-only (2-way and 3-way ties go to the verifier; 2-vs-1 keeps the majority, as Stage 1) and
ties+2v1 (the 2-vs-1 splits also go to the verifier, majority change vs the single one).

Colab, one L4 (the exact submission weights; vLLM 0.19.1 from the competition wheelhouse):
    python verifier_zs.py --bench bench.jsonl --model <gemma-4-e4b-it-qat-w4a16-ct dir> --prompts v1 v2 --think 0 512
Prompt lengths only, no GPU:
    python verifier_zs.py --bench bench.jsonl --lengths <tokenizer.json>
"""
import argparse
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path

ANSWER = "Answer: Candidate"
SYSTEM = ("You review code changes. You are shown one GitHub issue from a Python repository and two candidate patches "
          "written for it. Exactly one of them may be correct, or both, or neither. Hidden tests written for this "
          "issue will be run on the patch you choose. Judge which candidate is more likely to make those tests pass "
          "without breaking existing behaviour.")
QUESTION = ("Which candidate correctly resolves the issue? Answer with the letter of the candidate, "
            "in the form: Answer: Candidate A, or Answer: Candidate B.")


# ---------------------------------------------------------------------------------------------- prompt assembly
def candidate_block(c: dict, letter: str, version: str) -> str:
    """One candidate, as the model sees it. c: a bench candidate (files, diff_u8, snippets, tests)."""
    out = [f"## Candidate {letter}", "Files changed: " + (", ".join(c["files"]) or "none"), "",
           f"### Diff of Candidate {letter}", "```diff", c["diff_u8"].rstrip("\n"), "```"]
    if c.get("diff_note"):
        out.append(c["diff_note"])
    if c.get("snippets"):
        out += ["", f"### Code around the changes of Candidate {letter}, as it reads after the change"]
        for s in c["snippets"]:
            out += [f"{s['path']}, lines {s['start']}-{s['end']} ({s['what']})", "```python", s["code"].rstrip("\n"), "```"]
    elif c.get("snippet_note"):
        out += ["", c["snippet_note"]]
    if version == "v2":
        out += ["", f"### Tests run while Candidate {letter} was written (command, exit code, last output lines)"]
        if not c.get("tests"):
            out.append("No test command was run.")
        for t in c.get("tests") or []:
            out += [f"$ {t['cmd']}", f"exit code: {t['exit']}", "```", t["tail"].rstrip("\n") or "(no output)", "```"]
    return "\n".join(out)


def user_text(task: dict, ca: dict, cb: dict, version: str) -> str:
    issue = task["issue"].strip()
    parts = ["# Issue", issue]
    if task.get("hints"):
        parts += ["", "# Hints", task["hints"].strip()]
    parts += ["", candidate_block(ca, "A", version), "", candidate_block(cb, "B", version), "", QUESTION]
    return "\n".join(parts)


def chat_text(system: str, user: str, think: bool) -> str:
    """Gemma 4's chat template (gemma-4-e4b-it-qat-w4a16-ct chat_template.jinja) with add_generation_prompt, one system
    and one user message; enable_thinking adds the <|think|> switch. Checked against the tokenizer's own template on
    Colab (check_template)."""
    return ("<bos><|turn>system\n" + ("<|think|>\n" if think else "") + system + "<turn|>\n<|turn>user\n" + user
            + "<turn|>\n<|turn>model\n")


def pairs_of(task: dict, mode: str):
    """The unordered candidate pairs the verifier judges for this task in this mode (empty: Stage 1 decides)."""
    kind = task["stage1"]["split"]
    if kind in ("tie2", "tie3") or (kind == "2v1" and mode == "ties+2v1"):
        return list(itertools.combinations(range(len(task["reps"])), 2))
    return []


# ---------------------------------------------------------------------------------------------- prompt lengths (CPU)
def lengths(bench: list, tokenizer_json: str) -> dict:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokenizer_json)
    out = {}
    for version in ("v1", "v2"):
        for pool in sorted({t["pool"] for t in bench}) + ["all"]:
            n = []
            for t in bench:
                if pool != "all" and t["pool"] != pool:
                    continue
                for i, j in pairs_of(t, "ties+2v1"):
                    txt = chat_text(SYSTEM, user_text(t, t["reps"][i], t["reps"][j], version), False) + ANSWER
                    n.append(len(tk.encode(txt, add_special_tokens=False).ids))
            out[(version, pool)] = n
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))] if xs else 0


# ---------------------------------------------------------------------------------------------- scoring (GPU)
class Judge:
    def __init__(self, model: str, max_len: int, text_only: bool, gpu_util: float):
        from vllm import LLM
        kw = dict(model=model, max_model_len=max_len, dtype="bfloat16", gpu_memory_utilization=gpu_util,
                  enable_prefix_caching=True, max_logprobs=20, seed=0)
        if text_only:  # no image/audio inputs: vLLM skips the encoder memory profiling and cache
            kw["limit_mm_per_prompt"] = {"image": 0, "audio": 0}
        t = time.time()
        try:
            self.llm = LLM(**kw)
        except (TypeError, ValueError) as e:  # a config this vLLM rejects (checked before any GPU memory is taken)
            if "limit_mm_per_prompt" not in kw:
                raise
            print(f"text-only setting rejected ({type(e).__name__}: {str(e)[:300]}); starting without it", flush=True)
            kw.pop("limit_mm_per_prompt")
            self.llm = LLM(**kw)
        print(f"vLLM up in {time.time() - t:.0f} s ({kw})", flush=True)
        self.tok = self.llm.get_tokenizer()
        self.max_len = max_len
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.answer = enc(ANSWER)
        a, b = enc(ANSWER + " A"), enc(ANSWER + " B")
        assert a[:-1] == self.answer and b[:-1] == self.answer and a[-1] != b[-1], (a, b, self.answer)
        self.id_a, self.id_b = a[-1], b[-1]
        self.ch_open, self.ch_close, self.turn_end = (self.tok.convert_tokens_to_ids(x) for x in ("<|channel>", "<channel|>", "<turn|>"))
        self.enc = enc
        self.check_template()

    def check_template(self):
        for think in (False, True):
            ref = self.tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=think)
            assert ref == chat_text("S", "U", think), f"chat template differs (thinking {think}): {ref!r}"
        print("chat template check OK (thinking off and on)", flush=True)

    def p_a(self, prompts: list, think: int) -> list:
        """For each prompt text: (P(A) over {A, B}, info). think > 0: greedy thinking first, at most `think` tokens."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        ids = [self.enc(p) for p in prompts]
        info = [{"prompt_tokens": len(x)} for x in ids]
        if think:
            sp = SamplingParams(max_tokens=think, temperature=0.0, stop_token_ids=[self.ch_close, self.turn_end],
                                skip_special_tokens=False)
            ok = [i for i, x in enumerate(ids) if len(x) + think + len(self.answer) + 2 < self.max_len]
            outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids[i]) for i in ok], sp, use_tqdm=False)
            for i, o in zip(ok, outs):
                g = list(o.outputs[0].token_ids)
                while g and g[-1] in (self.ch_close, self.turn_end):
                    g.pop()
                opened = bool(g) and g[0] == self.ch_open
                info[i].update(thought_tokens=len(g), thought_opened=opened,
                               thought_closed_by_model=o.outputs[0].finish_reason == "stop")
                ids[i] = ids[i] + (g + [self.ch_close] if opened else []) + self.answer
        else:
            ids = [x + self.answer for x in ids]
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        fit = [i for i, x in enumerate(ids) if len(x) + 1 < self.max_len]
        res = [(0.5, dict(info[i], skipped="too long")) for i in range(len(ids))]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids[i]) for i in fit], sp, use_tqdm=False)
        for i, o in zip(fit, outs):
            lp = o.outputs[0].logprobs[0]
            floor = min(x.logprob for x in lp.values()) - 1.0  # a letter outside the top 20: below all of them
            la = lp[self.id_a].logprob if self.id_a in lp else floor
            lb = lp[self.id_b].logprob if self.id_b in lp else floor
            m = max(la, lb)
            pa = math.exp(la - m) / (math.exp(la - m) + math.exp(lb - m))
            info[i].update(lp_a=la, lp_b=lb, top=o.outputs[0].text, a_in_top=self.id_a in lp, b_in_top=self.id_b in lp,
                           mass_ab=math.exp(la) + math.exp(lb))
            res[i] = (pa, info[i])
        return res


def decide(task: dict, pw: dict):
    """pw[(i, j)] = P(rep i beats rep j). Returns the index of the chosen rep (Stage 1 order on exact ties)."""
    n = len(task["reps"])
    score = [sum(pw[(i, j)] if (i, j) in pw else 1 - pw[(j, i)] for j in range(n) if j != i) for i in range(n)]
    best = max(score)
    return min((i for i in range(n) if abs(score[i] - best) < 1e-12), key=lambda i: task["reps"][i]["stage1_rank"]), score


def evaluate(bench: list, judge: Judge, version: str, think: int, out_dir: Path) -> dict:
    """Score every pair of every split (both orders) once; both modes are read from the same pair scores."""
    jobs = []  # (task index, i, j, order) ; order 0: i is A, 1: j is A
    for ti, t in enumerate(bench):
        for i, j in pairs_of(t, "ties+2v1"):
            jobs += [(ti, i, j, 0), (ti, i, j, 1)]
    prompts = []
    for ti, i, j, o in jobs:
        t = bench[ti]
        a, b = (t["reps"][i], t["reps"][j]) if o == 0 else (t["reps"][j], t["reps"][i])
        prompts.append(chat_text(SYSTEM, user_text(t, a, b, version), think > 0))
    t0 = time.time()
    res = judge.p_a(prompts, think)
    secs = time.time() - t0
    pw, rows = {}, []
    for (ti, i, j, o), (pa, info) in zip(jobs, res):
        t = bench[ti]
        rows.append({"pool": t["pool"], "iid": t["iid"], "x": t["reps"][i]["id"], "y": t["reps"][j]["id"],
                     "order": "x=A" if o == 0 else "y=A", "p_A": pa, **info})
        pw.setdefault((ti, i, j), []).append(pa if o == 0 else 1 - pa)
    pwm = {k: sum(v) / len(v) for k, v in pw.items()}
    tag = f"{version}-think{think}"
    with open(out_dir / f"pairs-{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = {"tag": tag, "prompts": len(prompts), "seconds": round(secs, 1)}
    # pair-level: decisive pairs (exactly one solves), order agreement, position preference
    dec = [(k, p) for k, p in pwm.items() if bench[k[0]]["reps"][k[1]]["solved"] != bench[k[0]]["reps"][k[2]]["solved"]]
    right = sum((p > 0.5 and bench[k[0]]["reps"][k[1]]["solved"]) or (p < 0.5 and bench[k[0]]["reps"][k[2]]["solved"])
                for k, p in dec)  # an exact 0.5 counts as not right
    agree = sum((v[0] > 0.5) == (v[1] > 0.5) for v in pw.values() if len(v) == 2)
    report["pairs"] = {"pairs": len(pwm), "decisive (one solves)": len(dec), "decisive right": right,
                       "orders agree": f"{agree}/{len(pw)}", "mean P(A)": round(statistics.mean(r["p_A"] for r in rows), 3) if rows else None,
                       "skipped (too long)": sum(1 for r in rows if r.get("skipped"))}
    if think:
        th = [r for r in rows if "thought_tokens" in r]
        report["thinking"] = {"median tokens": statistics.median(r["thought_tokens"] for r in th) if th else 0,
                              "closed by the model": sum(r["thought_closed_by_model"] for r in th),
                              "no thought opened": sum(not r["thought_opened"] for r in th), "prompts": len(th)}
    for mode in ("ties-only", "ties+2v1"):
        for pool in sorted({t["pool"] for t in bench}):
            s1 = ver = orc = 0
            wins, losses = [], []
            for ti, t in enumerate(bench):
                if t["pool"] != pool:
                    continue
                st = t["stage1"]
                s1 += st["pick_solved"]
                prs = pairs_of(t, mode)
                orc += st["pick_solved"] or (bool(prs) and any(r["solved"] for r in t["reps"]))
                if not prs:
                    ver += st["pick_solved"]
                    continue
                k, sc = decide(t, {(i, j): pwm[(ti, i, j)] for i, j in prs})
                got = t["reps"][k]["solved"]
                ver += got
                if got and not st["pick_solved"]:
                    wins.append(t["iid"])
                elif st["pick_solved"] and not got:
                    losses.append(t["iid"])
            report[f"{mode} {pool}"] = {"stage1": s1, "verifier": ver, "oracle": orc, "wins": wins, "losses": losses}
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--lengths", help="tokenizer.json: print prompt-length percentiles and stop (no GPU)")
    ap.add_argument("--model", help="model dir (gemma-4-e4b-it-qat-w4a16-ct, or google/gemma-4-E4B-it)")
    ap.add_argument("--prompts", nargs="+", default=["v1", "v2"], choices=["v1", "v2"])
    ap.add_argument("--think", nargs="+", type=int, default=[0], help="0 = no thinking; N = think budget in tokens")
    ap.add_argument("--max-len", type=int, default=32768, help="the scorer's context")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--no-text-only", action="store_true", help="keep vLLM's image/audio profiling (default: off)")
    ap.add_argument("--out", default="verifier-zs-out")
    a = ap.parse_args()
    bench = [json.loads(l) for l in open(a.bench)]
    print(f"bench: {len(bench)} task rows; splits: " + json.dumps({p: {k: sum(1 for t in bench if t['pool'] == p and t['stage1']['split'] == k)
          for k in ('tie2', 'tie3', '2v1')} for p in sorted({t['pool'] for t in bench})}), flush=True)
    if a.lengths:
        L = lengths(bench, a.lengths)
        print(f"{'prompt':6s} {'pool':8s} {'pairs':>5s} {'p50':>6s} {'p90':>6s} {'p99':>6s} {'max':>6s}  (tokens, one order, thinking off)")
        for (v, pool), n in L.items():
            print(f"{v:6s} {pool:8s} {len(n):5d} {pct(n, 50):6d} {pct(n, 90):6d} {pct(n, 99):6d} {max(n) if n else 0:6d}")
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    judge = Judge(a.model, a.max_len, not a.no_text_only, a.gpu_util)
    reports = []
    for v in a.prompts:
        for th in a.think:
            r = evaluate(bench, judge, v, th, out)
            reports.append(r)
            print(json.dumps(r, indent=1), flush=True)
            (out / "report.json").write_text(json.dumps(reports, indent=1))
    print("\n### 75-task scores (Stage 1 = deterministic select_best; oracle = best candidate inside the splits)")
    for r in reports:
        for mode in ("ties-only", "ties+2v1"):
            cells = [f"{pool}: {r[f'{mode} {pool}']['verifier']}/75 (stage1 {r[f'{mode} {pool}']['stage1']}, oracle "
                     f"{r[f'{mode} {pool}']['oracle']}, +{len(r[f'{mode} {pool}']['wins'])} -{len(r[f'{mode} {pool}']['losses'])})"
                     for pool in sorted({t['pool'] for t in bench})]
            print(f"{r['tag']:12s} {mode:9s} | " + " | ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
