#!/usr/bin/env python3
"""Notebooks 2 and 3 of the verifier suite: score every LoRA checkpoint of a run directly in vLLM 0.19.1 on the exact
QAT weights (gemma-4-e4b-it-qat-w4a16-ct), on the 75-task benchmark, with the four suite numbers (vmetrics.py) and a
temperature-0 repeat check (GPU).

    python nb23_eval.py --bench bench.jsonl --model <QAT dir> --adapters <train out dir> --out <dir>
                        [--baseline0 baseline-v2-think0.jsonl] [--think 0] [--resume]

What is scored: the V2 pairwise prompt in both orders for every pair of every split task (320 calls), thinking off by
default (the format the adapters were trained on: chat template, the prompt, then "Answer: Candidate", and the next
token's log-probabilities for A and B). The scoring code is verifier_zs.Judge.p_a itself; the only change is that each
generate call carries the checkpoint's LoRARequest.
Tags, in order: base (no adapter, same engine: shows the LoRA-enabled engine reproduces the saved zero-shot run), then
adapter-e0.5, e1, e1.5, ... (every adapter-e* folder; the trainer's final adapter/ copy of the last epoch is skipped).
Per tag: calls-<tag>.jsonl, report-<tag>.json, a CHECKPOINT line (the Colab cell uploads on it), summary.txt.
Checks per tag:
  determinism   the first 32 prompts scored again in a second, separate call: same pick, largest |logprob change|;
                and 4 prompts generated greedily twice (temperature 0, thinking on, 256 tokens): identical tokens
  adapter used  mean |logprob(A) - base| over all calls (0 would mean vLLM did not apply the adapter)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verifier_zs as V  # noqa: E402
import vmetrics as M  # noqa: E402

REPEAT_PROMPTS = 32
GEN_PROMPTS, GEN_TOKENS = 4, 256


def jobs_for(bench):
    """(task, candidate A, candidate B) for every pair of every split task, both orders (verifier_zs.evaluate's order)."""
    out = []
    for t in bench:
        for i, j in V.pairs_of(t, "ties+2v1"):
            out += [(t, t["reps"][i], t["reps"][j]), (t, t["reps"][j], t["reps"][i])]
    return out


class _LoraLLM:
    """vLLM's LLM with the current checkpoint's LoRARequest added to every generate call."""

    def __init__(self, llm):
        self.llm, self.lora = llm, None

    def generate(self, *a, **k):
        return self.llm.generate(*a, lora_request=self.lora, **k)

    def get_tokenizer(self):
        return self.llm.get_tokenizer()


class LoraJudge(V.Judge):
    def __init__(self, model: str, max_len: int, max_rank: int, gpu_util: float = 0.9):
        from vllm import LLM
        kw = dict(model=model, max_model_len=max_len, dtype="bfloat16", gpu_memory_utilization=gpu_util,
                  enable_prefix_caching=True, max_logprobs=20, seed=0, enable_lora=True, max_lora_rank=max_rank,
                  max_loras=1, limit_mm_per_prompt={"image": 0, "audio": 0})
        t = time.time()
        try:
            llm = LLM(**kw)
        except (TypeError, ValueError) as e:
            print(f"text-only setting rejected ({type(e).__name__}: {str(e)[:300]}); starting without it", flush=True)
            kw.pop("limit_mm_per_prompt")
            llm = LLM(**kw)
        print(f"vLLM up in {time.time() - t:.0f} s ({kw})", flush=True)
        self.llm = _LoraLLM(llm)
        self.tok = llm.get_tokenizer()
        self.max_len = max_len
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.answer = enc(V.ANSWER)
        a, b = enc(V.ANSWER + " A"), enc(V.ANSWER + " B")
        assert a[:-1] == self.answer and b[:-1] == self.answer and a[-1] != b[-1], (a, b, self.answer)
        self.id_a, self.id_b = a[-1], b[-1]
        self.ch_open, self.ch_close, self.turn_end = (self.tok.convert_tokens_to_ids(x) for x in ("<|channel>", "<channel|>", "<turn|>"))
        self.enc = enc
        self.check_template()

    def use(self, name, lora_id, path):
        from vllm.lora.request import LoRARequest
        self.llm.lora = LoRARequest(name, lora_id, str(path)) if path else None

    def greedy(self, prompts, n_tokens):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = SamplingParams(max_tokens=n_tokens, temperature=0.0, skip_special_tokens=False)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=self.enc(p)) for p in prompts], sp, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outs]


def call_rows(jobs, res, think):
    rows = []
    for (t, a, b), (pa, info) in zip(jobs, res):
        rows.append({"pool": t["pool"], "iid": t["iid"], "order": [a["id"], b["id"]],
                     "lp": {"A": info["lp_a"], "B": info["lp_b"]} if "lp_a" in info else None,
                     "prompt_tokens": info.get("prompt_tokens", 0), "thought_tokens": info.get("thought_tokens", 0),
                     "thought_closed": info.get("thought_closed_by_model") if think else None,
                     "p_A": pa, **{k: info[k] for k in ("a_in_top", "b_in_top", "mass_ab", "skipped") if k in info}})
    return rows


def adapters_in(d: Path):
    out = []
    for p in d.glob("adapter-e*"):
        if (p / "adapter_model.safetensors").exists() and (p / "adapter_config.json").exists():
            out.append((float(p.name[len("adapter-e"):]), p))
    return [p for _, p in sorted(out)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", type=Path, action="append", required=True,
                    help="the trainer's --out folder (adapter-e* inside); repeatable: tags from the 2nd folder on are "
                         "<folder name>-adapter-e*")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline0", type=Path, help="the saved zero-shot pairs-v2-think0.jsonl, to compare the base tag")
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bench = [json.loads(l) for l in a.bench.open()]
    jobs = jobs_for(bench)
    texts = [V.chat_text(V.SYSTEM, V.user_text(t, x, y, "v2"), a.think > 0) for t, x, y in jobs]
    gen_texts = [V.chat_text(V.SYSTEM, V.user_text(t, x, y, "v2"), True) for t, x, y in jobs[:GEN_PROMPTS]]
    ads = [(p.name if n == 0 else f"{d.name}-{p.name}", p) for n, d in enumerate(a.adapters) for p in adapters_in(d)]
    ranks = {t: json.loads((p / "adapter_config.json").read_text())["r"] for t, p in ads}
    assert ads, f"no adapter-e* folders in {a.adapters}"
    assert max(ranks.values()) <= 16, f"LoRA rank above 16: {ranks}"
    print(f"{len(jobs)} calls per tag; adapters {[t for t, _ in ads]} (ranks {sorted(set(ranks.values()))}); "
          f"thinking {a.think}", flush=True)
    judge = LoraJudge(a.model, a.max_len, max(ranks.values()))
    base_calls = None
    if a.resume and (a.out / "calls-base.jsonl").exists():
        base_calls = [json.loads(l) for l in (a.out / "calls-base.jsonl").open()]
    summary = []
    for k, (tag, path) in enumerate([("base", None)] + ads):
        if a.resume and (a.out / f"report-{tag}.json").exists():
            r = json.loads((a.out / f"report-{tag}.json").read_text())
            summary += M.summary_lines(r) + [f"    checks: {json.dumps(r['checks'])}"]
            print(f"## {tag}: already scored (resume)", flush=True)
            continue
        judge.use(tag, k + 1, path)
        print(f"\n## {tag}: {len(jobs)} calls", flush=True)
        t0 = time.time()
        res = judge.p_a(texts, a.think)
        secs = time.time() - t0
        calls = call_rows(jobs, res, a.think)
        rep1 = judge.p_a(texts[:REPEAT_PROMPTS], a.think)
        g1, g2 = judge.greedy(gen_texts, GEN_TOKENS), judge.greedy(gen_texts, GEN_TOKENS)
        d_lp = [max(abs(x[1]["lp_a"] - y[1]["lp_a"]), abs(x[1]["lp_b"] - y[1]["lp_b"]))
                for x, y in zip(res[:REPEAT_PROMPTS], rep1) if "lp_a" in x[1] and "lp_a" in y[1]]
        same_pick = sum((x[1]["lp_a"] > x[1]["lp_b"]) == (y[1]["lp_a"] > y[1]["lp_b"])
                        for x, y in zip(res[:REPEAT_PROMPTS], rep1) if "lp_a" in x[1] and "lp_a" in y[1])
        checks = {"GPU seconds": round(secs, 1),
                  "repeat: same pick": f"{same_pick}/{len(d_lp)}", "repeat: max |logprob change|": round(max(d_lp), 6),
                  "greedy 256 tokens twice, identical": f"{sum(x == y for x, y in zip(g1, g2))}/{len(g1)}",
                  "mean P(A)": round(statistics.mean(c["p_A"] for c in calls), 3),
                  "A or B outside the top 20": sum(1 for c in calls if c.get("lp") and not (c.get("a_in_top") and c.get("b_in_top")))}
        if tag == "base":
            base_calls = calls
            if a.baseline0 and a.baseline0.exists():
                zs = M.calls_from_zs([json.loads(l) for l in a.baseline0.open()])
                key = lambda c: (c["pool"], c["iid"], tuple(c["order"]))
                saved = {key(c): M.pick(c) for c in zs}
                same = sum(saved.get(key(c)) == M.pick(c) for c in calls)
                checks["base vs the saved zero-shot run (thinking off): same pick"] = f"{same}/{len(calls)}"
        elif base_calls:
            diffs = [abs(c["lp"]["A"] - b["lp"]["A"]) for c, b in zip(calls, base_calls) if c.get("lp") and b.get("lp")]
            checks["adapter used: mean |logprob(A) - base|"] = round(statistics.mean(diffs), 4) if diffs else None
            checks["picks changed vs base"] = f"{sum(M.pick(c) != M.pick(b) for c, b in zip(calls, base_calls))}/{len(calls)}"
        r = M.report(bench, calls, "pair", tag)
        r["checks"] = checks
        r["adapter"] = str(path.name) if path else None
        if path:
            r["adapter_meta"] = json.loads((path / "training_meta.json").read_text()) if (path / "training_meta.json").exists() else None
        with open(a.out / f"calls-{tag}.jsonl", "w") as f:
            for c in calls:
                f.write(json.dumps(c) + "\n")
        (a.out / f"report-{tag}.json").write_text(json.dumps(r, indent=1))
        lines = M.summary_lines(r) + [f"    checks: {json.dumps(checks)}"]
        summary += lines
        print("\n".join(lines), flush=True)
        print(f"CHECKPOINT {tag}", flush=True)
    head = [f"# Verifier LoRA checkpoints, V2 pairwise, thinking {a.think} (four numbers; (3) strict agreement; "
            "(4) estimate from E030 timings, LoRA overhead not included)"]
    (a.out / "summary.txt").write_text("\n".join(head + summary) + "\n")
    print("\n".join(head + summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
