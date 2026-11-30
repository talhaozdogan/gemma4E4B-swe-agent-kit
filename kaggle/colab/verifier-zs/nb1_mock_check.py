#!/usr/bin/env python3
"""CPU checks of Notebook 1 before it goes to Colab (no GPU, no model):

  1. prompts: the 2-candidate listwise prompt is byte-identical to the first run's V2 pairwise prompt; 3-candidate
     prompts show A, B, C and ask for one of the three; the checklist appears only in 1C; the longest prompt plus
     the 2,560-token budget fits the 32,768 context (Gemma tokenizer).
  2. judges with known behaviour on the full benchmark (stand-ins for Judge2.score):
       perfect (always names a solving candidate, the same one in every order) -> strict agreement reaches the
         oracle in both formats, modes and pools;
       always-A -> every task flips -> Stage 1 exactly;
       1B runs only the 3-candidate calls (its 2-candidate calls are 1A's), 1C follows the fixed rule, --resume reads
       every experiment back without a model call and gives the same reports.
  3. the full command line path (nb1_ablations.py main) against a vLLM stand-in on 10 split tasks: template check,
     thinking pass, A/B/C log-probabilities, output files, CHECKPOINT lines.

    .venv/bin/python -I kaggle/colab/verifier-zs/nb1_mock_check.py <empty scratch dir>
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import nb1_ablations as N  # noqa: E402
import verifier_zs as V  # noqa: E402
import vmetrics as M  # noqa: E402

TOK_DIR = ROOT / "harness/tokenizers/.kh/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2"
BENCH = ROOT / "data/verifier/zs-bench/bench.jsonl"
BASELINE = ROOT / "data/verifier/zs-out-1/pairs-v2-think1024.jsonl"
FAILS = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


class FakeJudge:
    """Reads which candidates a prompt shows (by their diff text, in order) and answers by a fixed policy."""

    def __init__(self, bench, policy):
        self.policy, self.calls = policy, 0
        self.index = {}  # every prompt the notebook can send -> the candidates it shows, in letter order
        for fmt in ("pair", "list"):
            for ti, order in N.jobs_for(bench, fmt):
                reps = [bench[ti]["reps"][k] for k in order]
                for rubric in (False, True):
                    self.index[N.prompt_text(bench[ti], reps, rubric, 2560)] = reps

    def shown(self, text):
        return self.index[text]

    def score(self, texts, think, log=print):
        out = []
        for text in texts:
            self.calls += 1
            reps = self.shown(text)
            n = 3 if "Answer: Candidate C" in text else 2
            assert len(reps) == n, (len(reps), n)
            if self.policy == "perfect":
                best = min(reps, key=lambda r: (not r["solved"], r["id"]))
            else:
                best = reps[0]
            lp = {L: (-0.05 if r is best else -4.0) for L, r in zip("ABC", reps)}
            lp.setdefault("C", -9.0)
            out.append({"lp": lp, "prompt_tokens": len(text) // 4, "thought_tokens": 1500 if think else 0,
                        "thought_closed": True if think else None, "thought": "x"})
        return out


def part1(bench):
    print("\n# 1. prompts")
    two = [t for t in bench if t["stage1"]["split"] in M.SPLITS and len(t["reps"]) == 2]
    same = all(N.prompt_text(t, t["reps"], False, 2560) == V.chat_text(V.SYSTEM, V.user_text(t, t["reps"][0], t["reps"][1], "v2"), True)
               and N.prompt_text(t, t["reps"][::-1], False, 2560) == V.chat_text(V.SYSTEM, V.user_text(t, t["reps"][1], t["reps"][0], "v2"), True)
               for t in two)
    check(same, f"2-candidate listwise prompt = first run's V2 pairwise prompt, both orders ({len(two)} tasks)")
    three = [t for t in bench if len(t["reps"]) == 3 and t["stage1"]["split"] in M.SPLITS]
    p3 = [N.prompt_text(t, t["reps"], False, 2560) for t in three]
    check(all("## Candidate C" in p and N.QUESTION3 in p and N.SYSTEM3 in p for p in p3), f"3-candidate prompts show A, B, C ({len(three)} tasks)")
    texts = {f: [N.prompt_text(bench[ti], [bench[ti]["reps"][k] for k in o], r, 2560) for ti, o in N.jobs_for(bench, f)]
             for f, r in (("pair", False), ("list", False))}
    check(not any(N.RUBRIC in p for v in texts.values() for p in v), "no checklist in 1A / 1B prompts")
    check(all(N.RUBRIC in N.prompt_text(t, t["reps"], True, 2560) for t in three + two), "checklist in every 1C prompt")
    check(all(p.startswith("<bos><|turn>system\n<|think|>\n") for v in texts.values() for p in v), "thinking switch on")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(TOK_DIR / "tokenizer.json"))
    longest = max(len(tk.encode(N.prompt_text(t, t["reps"], True, 2560), add_special_tokens=False).ids) for t in three)
    longest2 = max(len(tk.encode(p, add_special_tokens=False).ids) for p in texts["pair"])
    check(longest + 2560 + 10 < 32768, f"longest 3-candidate prompt with checklist {longest} tokens + 2,560 fits 32,768 "
                                       f"(longest pairwise {longest2})")
    print(f"      calls: pairwise {len(texts['pair'])}, listwise {len(texts['list'])} "
          f"(3-candidate {sum(1 for ti, o in N.jobs_for(bench, 'list') if len(o) == 3)})")


def part2(bench, scratch):
    print("\n# 2. judges with known behaviour")
    quiet = lambda *a, **k: None
    for policy in ("perfect", "always-A"):
        j = FakeJudge(bench, policy)
        out = scratch / f"p2-{policy}"
        reps = N.run_all(bench, j, out, 2560, str(BASELINE), log=quiet)
        for k in ("1a", "1b", "1c"):
            r = reps[k]
            for mode in M.MODES:
                for pool in ("E019x3", "E030"):
                    x = r["tasks"][f"{mode} {pool}"]
                    want = x["oracle"] if policy == "perfect" else x["stage1"]
                    check(x["verifier"] == want, f"{policy:8s} {r['tag']:22s} {mode:9s} {pool:6s}: {x['verifier']} = "
                                                 f"{'oracle' if policy == 'perfect' else 'Stage 1'} {want}")
        n3 = sum(1 for ti, o in N.jobs_for(bench, "list") if len(o) == 3)
        check(reps["1b"]["model_calls"] == n3, f"{policy}: 1B ran only its {n3} 3-candidate calls ({reps['1b']['model_calls']})")
        fmt, why = N.stronger(reps["1a"], reps["1b"])
        check(json.loads((out / "choice-1c.json").read_text())["format"] == fmt and reps["1c"]["tag"].startswith(f"1c-{fmt}"),
              f"{policy}: 1C format {fmt} ({why})")
        j2 = FakeJudge(bench, policy)
        again = N.run_all(bench, j2, out, 2560, str(BASELINE), resume=True, log=quiet)
        check(j2.calls == 0 and all(again[k]["tasks"] == reps[k]["tasks"] and again[k]["pairs"] == reps[k]["pairs"] for k in ("1a", "1b", "1c")),
              f"{policy}: --resume reads all three back, no model call, same reports")
        files = sorted(p.name for p in out.iterdir())
        check({"calls-1a-pair-2560.jsonl", "calls-1b-list-2560.jsonl", "report-baseline.json", "summary.txt", "choice-1c.json"} <= set(files),
              f"{policy}: output files {files}")
    r = json.loads((scratch / "p2-perfect" / "report-baseline.json").read_text())
    check(r["pairs"]["decisive pairs right"] == "32/42" and r["pairs"]["order-swap consistent"] == "121/160",
          "baseline report = the first run's V2 thinking 1,024 numbers (32/42, 121/160)")


FAKE_VLLM = r'''
import json, random
from types import SimpleNamespace as NS
from tokenizers import Tokenizer
import jinja2
T = __TOK__
class Tok:
    def __init__(self):
        self.t = Tokenizer.from_file(f"{T}/tokenizer.json")
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **k: json.dumps(x)
        self.tpl = env.from_string(open(f"{T}/chat_template.jinja").read())
    def encode(self, s, add_special_tokens=False): return self.t.encode(s, add_special_tokens=add_special_tokens).ids
    def decode(self, ids, skip_special_tokens=False): return self.t.decode(ids, skip_special_tokens=skip_special_tokens)
    def convert_tokens_to_ids(self, x): return self.t.token_to_id(x)
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return self.tpl.render(messages=msgs, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking, bos_token="<bos>")
class SamplingParams:
    def __init__(self, **kw): self.__dict__.update(kw)
class LLM:
    def __init__(self, **kw):
        self.kw = kw; self.tok = Tok(); print("FAKE LLM", sorted(kw))
        self.ans = self.tok.encode("Answer: Candidate")
        self.abc = [self.tok.encode("Answer: Candidate " + L)[-1] for L in "ABC"]
    def get_tokenizer(self): return self.tok
    def generate(self, prompts, sp, use_tqdm=False):
        r = random.Random(len(prompts)); outs = []
        for p in prompts:
            ids = p["prompt_token_ids"]
            if sp.max_tokens == 1:
                assert ids[-len(self.ans):] == self.ans, ids[-5:]
                lp = {t: NS(logprob=r.uniform(-3, -0.1)) for t in self.abc}
                lp[5] = NS(logprob=-9.0)
                outs.append(NS(outputs=[NS(token_ids=[self.abc[0]], logprobs=[lp], text=" A", finish_reason="length")]))
            else:
                assert sp.max_tokens == 2560 and 98 in ids[:12], "thinking switch or budget wrong"
                g = [100] + self.tok.encode("thought\nchecking the candidates") + ([101] if r.random() < 0.7 else [])
                outs.append(NS(outputs=[NS(token_ids=g, logprobs=None, text="", finish_reason="stop" if g[-1] == 101 else "length")]))
        return outs
'''


def part3(bench, scratch):
    print("\n# 3. full path against a vLLM stand-in (10 split tasks)")
    fake = scratch / "fakevllm" / "vllm"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text(FAKE_VLLM.replace("__TOK__", repr(str(TOK_DIR))))
    (fake / "inputs.py").write_text("def TokensPrompt(prompt_token_ids): return {'prompt_token_ids': list(prompt_token_ids)}\n")
    pick = [t for t in bench if t["stage1"]["split"] == "tie3"][:4] + [t for t in bench if t["stage1"]["split"] == "tie2"][:3] + \
           [t for t in bench if t["stage1"]["split"] == "2v1"][:3]
    keep = {(t["pool"], t["iid"]) for t in pick}
    sub = scratch / "bench-sub.jsonl"
    sub.write_text("".join(json.dumps(t) + "\n" for t in bench if (t["pool"], t["iid"]) in keep or t["stage1"]["split"] not in M.SPLITS))
    out = scratch / "p3-out"
    env = dict(os.environ, PYTHONPATH=str(scratch / "fakevllm"))
    r = subprocess.run([sys.executable, "-I" if False else "-B", str(HERE / "nb1_ablations.py"), "--bench", str(sub), "--baseline", str(BASELINE),
                        "--model", "fake", "--out", str(out)], capture_output=True, text=True, env=env, cwd=str(HERE))
    log = r.stdout + r.stderr
    (scratch / "p3.log").write_text(log)
    check(r.returncode == 0, f"nb1_ablations.py exit {r.returncode} (log {scratch / 'p3.log'})")
    check("chat template check OK" in log, "template check passed against the real chat template")
    check(re.findall(r"^CHECKPOINT (\S+)", log, re.M) == ["1a", "1b", "1c"], "CHECKPOINT 1a, 1b, 1c in order")
    c1 = [json.loads(l) for l in open(out / "calls-1a-pair-2560.jsonl")] if (out / "calls-1a-pair-2560.jsonl").exists() else []
    check(c1 and all(set(c["lp"]) == {"A", "B", "C"} and c["thought"].startswith("<|channel>thought") for c in c1),
          f"1A calls carry A/B/C log-probabilities and the thought text ({len(c1)} calls)")
    check(c1 and any(c["thought_closed"] for c in c1) and any(not c["thought_closed"] for c in c1), "finished and cut thoughts both recorded")
    c3 = [c for c in (json.loads(l) for l in open(out / "calls-1b-list-2560.jsonl"))] if (out / "calls-1b-list-2560.jsonl").exists() else []
    check(c3 and all(c["reused"] == (len(c["order"]) == 2) for c in c3), "1B: 2-candidate calls reused from 1A, 3-candidate calls run")
    check((out / "summary.txt").exists() and "1c-" in (out / "summary.txt").read_text(), "summary.txt written with 1C")


def main() -> int:
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    scratch.mkdir(parents=True, exist_ok=True)
    assert not any(scratch.iterdir()), f"{scratch} must be empty"
    bench = [json.loads(l) for l in open(BENCH)]
    part1(bench)
    part2(bench, scratch)
    part3(bench, scratch)
    print(f"\n{'ALL OK' if not FAILS else f'{len(FAILS)} FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
