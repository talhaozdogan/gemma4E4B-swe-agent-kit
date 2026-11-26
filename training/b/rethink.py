#!/usr/bin/env python3
"""Re-think leaky hinted turns with E4B's own hint-free samples (lab notebook 2026-11-26, "Option 1").

A hinted turn whose thought restates the hint before the environment showed the evidence (convert.py
HintGuard.leak_pairs) is trained from E4B's own sample instead: at the same hint-free context, E4B samples n
continuations; one whose action is the same as the hinted run's (same tool calls, same arguments) replaces the turn's
thought. Nothing here is written by a teacher or by Claude: the replacement is E4B's own text, sampled without the hint.

    # 1. local: the requests (one per leaky turn that would be trained), from the hinted runs
    .venv/bin/python -I training/sft/convert.py --run <hinted run> [...] --out <tmp rows> --rethink-out <requests.jsonl>
    # 2. Colab (kaggle/colab/b-rethink): an E4B vLLM server answers them
    python rethink.py sample --requests requests.jsonl --url http://127.0.0.1:8000 --out samples.jsonl --stop-ids 1,2
    # 3. local: keep a sample with the same action per request
    .venv/bin/python -I training/b/rethink.py pick --requests requests.jsonl --samples samples.jsonl --out picked.json
    # 4. local: the rows, with the picks applied (convert.py --rethink-in picked.json)

Stdlib only (runs in the Colab cell without extra installs). A request: {key, k, prompt_ids (the exact training
context, generation prompt included), calls ([name, args] of the hinted turn; [] for a text answer), leak, orig}.
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

Q = '<|"|>'
THINK_OPEN, THINK_CLOSE = "<|channel>thought", "<channel|>"
CALL_OPEN, CALL_CLOSE = "<|tool_call>call:", "<tool_call|>"
_SCALAR = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|None|null")


def _value(s: str, i: int):
    if s.startswith(Q, i):
        j = s.find(Q, i + len(Q))
        if j < 0:
            raise ValueError("unclosed string")
        return s[i + len(Q):j], j + len(Q)
    if s.startswith("{", i):
        return _mapping(s, i)
    if s.startswith("[", i):
        out, i = [], i + 1
        if s.startswith("]", i):
            return out, i + 1
        while True:
            v, i = _value(s, i)
            out.append(v)
            if s.startswith(",", i):
                i += 1
            elif s.startswith("]", i):
                return out, i + 1
            else:
                raise ValueError(f"bad list at {i}")
    m = _SCALAR.match(s, i)
    if not m:
        raise ValueError(f"bad value at {i}: {s[i:i + 30]!r}")
    t = m.group(0)
    v = {"true": True, "false": False, "None": None, "null": None}.get(t, None)
    if t not in ("true", "false", "None", "null"):
        v = float(t) if any(c in t for c in ".eE") else int(t)
    return v, m.end()


def _mapping(s: str, i: int):
    out, i = {}, i + 1
    if s.startswith("}", i):
        return out, i + 1
    while True:
        if s.startswith(Q, i):
            key, i = _value(s, i)
        else:
            j = s.index(":", i)
            key, i = s[i:j], j
        if not s.startswith(":", i):
            raise ValueError(f"no ':' after key at {i}")
        v, i = _value(s, i + 1)
        out[key] = v
        if s.startswith(",", i):
            i += 1
        elif s.startswith("}", i):
            return out, i + 1
        else:
            raise ValueError(f"bad mapping at {i}: {s[i:i + 30]!r}")


def parse_output(text: str) -> dict:
    """One E4B output in the chat template's rendering: {thought, content, calls [[name, args]], ok, error}."""
    out = {"thought": "", "content": "", "calls": [], "ok": True, "error": None}
    rest = text
    if rest.startswith(THINK_OPEN):
        j = rest.find(THINK_CLOSE)
        if j < 0:
            return dict(out, ok=False, error="unclosed thought")
        out["thought"] = rest[len(THINK_OPEN):j].strip()
        rest = rest[j + len(THINK_CLOSE):]
    content, i = [], 0
    while True:
        j = rest.find(CALL_OPEN, i)
        content.append(rest[i:] if j < 0 else rest[i:j])
        if j < 0:
            break
        try:
            b = rest.index("{", j + len(CALL_OPEN))
            name = rest[j + len(CALL_OPEN):b]
            args, e = _mapping(rest, b)
        except ValueError as exc:
            return dict(out, ok=False, error=f"tool call: {exc}")
        if not rest.startswith(CALL_CLOSE, e):
            return dict(out, ok=False, error="tool call not closed")
        out["calls"].append([name, args])
        i = e + len(CALL_CLOSE)
    text_part = "".join(content)
    for tok in ("<|tool_response>", "<turn|>", "<eos>"):
        text_part = text_part.replace(tok, "")
    out["content"] = text_part.strip()
    return out


def _norm_args(name: str, args):
    if not isinstance(args, dict):
        return args
    a = dict(args)
    if name == "run_command" and isinstance(a.get("command"), str):
        a["command"] = " ".join(a["command"].split())
    return a


def same_action(sample_calls: list, orig_calls: list) -> bool:
    """Same tool calls in the same order with the same arguments (a command compared with its whitespace collapsed:
    the shell runs it the same, and the next tool output stays valid)."""
    if len(sample_calls) != len(orig_calls):
        return False
    return all(sn == on and _norm_args(sn, sa) == _norm_args(on, oa)
               for (sn, sa), (on, oa) in zip(sample_calls, orig_calls))


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def sample(requests: Path, url: str, out: Path, stop_ids: list, n: int = 8, temperature: float = 1.0,
           top_p: float = 0.95, max_tokens: int = 6144, max_len: int = 32768, workers: int = 8,
           timeout: float = 900.0) -> None:
    """n samples per request from the server's base model; resumable (keys already in out are skipped)."""
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=60) as r:
        model = json.loads(r.read())["data"][0]["id"]
    reqs = [json.loads(l) for l in open(requests) if l.strip()]
    done = {json.loads(l)["key"] for l in open(out)} if out.exists() else set()
    todo = [r for r in reqs if r["key"] not in done]
    print(f"model {model} | requests {len(reqs)}, done {len(done)}, to sample {len(todo)} | n={n} T={temperature}",
          flush=True)
    t0 = time.time()

    def one(r):
        room = max_len - len(r["prompt_ids"]) - 16
        body = {"model": model, "prompt": r["prompt_ids"], "n": n, "temperature": temperature, "top_p": top_p,
                "max_tokens": max(256, min(max_tokens, room)), "skip_special_tokens": False,
                "stop_token_ids": stop_ids, "include_stop_str_in_output": True}
        for attempt in range(3):
            try:
                res = _post(url.rstrip("/") + "/v1/completions", body, timeout)
                return {"key": r["key"], "texts": [c["text"] for c in res["choices"]],
                        "finish": [c.get("finish_reason") for c in res["choices"]],
                        "prompt_tokens": len(r["prompt_ids"]),
                        "completion_tokens": (res.get("usage") or {}).get("completion_tokens")}
            except Exception as e:  # a timeout or a server hiccup: retry, then record the failure
                err = f"{type(e).__name__}: {e}"[:300]
                time.sleep(5 * (attempt + 1))
        return {"key": r["key"], "texts": [], "error": err}

    with open(out, "a") as f, ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)


def pick(requests: Path, samples: Path, out: Path, report: Path | None = None) -> dict:
    """{key: {reasoning, content, ctx_pairs}}: the first sample per request that makes the same move (a text answer:
    the first sample that answers in text, without a tool call). ctx_pairs: the sample's word pairs (convert.py
    word_pairs) that its sampling prompt contained; convert.py flags only those the final context no longer has (a
    sample drawn while an earlier leaky thought was still in context, which the final row replaced). Local only:
    needs the tokenizer and convert.py. Stats by the hinted turn's tool."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))
    import convert
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(convert.MODEL_DIR / "tokenizer.json"))
    reqs = {r["key"]: r for r in map(json.loads, open(requests)) if r}
    smp = {s["key"]: s for s in map(json.loads, open(samples))}
    picked, stats, rows = {}, {}, []
    for key, r in reqs.items():
        tool = r["calls"][0][0] if r["calls"] else "(answer)"
        st = stats.setdefault(tool, {"requests": 0, "picked": 0, "parsed": 0, "samples": 0})
        st["requests"] += 1
        s = smp.get(key)
        choice, parsed = None, 0
        for t in (s or {}).get("texts") or []:
            p = parse_output(t)
            st["samples"] += 1
            if not p["ok"]:
                continue
            parsed += 1
            if r["calls"] and p["calls"] and same_action(p["calls"], r["calls"]):
                choice = p
            elif not r["calls"] and not p["calls"] and p["content"] and t.rstrip().endswith("<turn|>"):
                choice = p
            if choice:
                break
        st["parsed"] += parsed
        if choice:
            st["picked"] += 1
            text = choice["thought"] + "\n" + ("" if r["calls"] else choice["content"])
            prompt_pairs = convert.word_pairs(tok.decode(r["prompt_ids"], skip_special_tokens=False))
            picked[key] = {"reasoning": choice["thought"], "content": "" if r["calls"] else choice["content"],
                           "ctx_pairs": sorted(" ".join(p) for p in convert.word_pairs(text) & prompt_pairs)}
        rows.append({"key": key, "tool": tool, "picked": bool(choice), "parsed": parsed,
                     "error": (s or {}).get("error")})
    out.write_text(json.dumps(picked, indent=0))
    if report:
        report.write_text("".join(json.dumps(x) + "\n" for x in rows))
    total = sum(v["requests"] for v in stats.values())
    print(f"picked {len(picked)} of {total} requests")
    for tool, v in sorted(stats.items(), key=lambda x: -x[1]["requests"]):
        print(f"  {tool:22} {v['picked']:4}/{v['requests']:<4} picked | samples parsed {v['parsed']}/{v['samples']}")
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--requests", type=Path, required=True)
    s.add_argument("--url", default="http://127.0.0.1:8000")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--stop-ids", required=True, help="comma-separated token ids (<|tool_response>, <turn|>)")
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("pick")
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.requests, a.url, a.out, [int(x) for x in a.stop_ids.split(",")], a.n, a.temperature,
               workers=a.workers)
    else:
        pick(a.requests, a.samples, a.out, a.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
