"""Plan B step S2a: E4B writes the corrected step itself (runs in the S2 notebook against the local vLLM server).

At the judged state (the exact request E4B sent at main call k in S1), E4B samples n turns without help. If one makes
the judge's decision (bcore.same_decision), it becomes the step: thought and action are E4B's own ("own"). If none
does, E4B samples n_hint turns with a one-line hint appended to the last tool output; a hinted turn is kept only if it
makes the decision, does not mention the hint (bcore.leaks), and is about as likely without the hint as E4B's own
samples: mean token logprob under the unhinted context >= the lowest of the unhinted samples' ("hinted"). Else the
task is dropped ("none"). The chosen turn is returned as a one-choice response dict, the format ADK receives, for
agent_eval's replay plan.
"""
import json
import time

import bcore


def _complete(rec: dict, messages: list, tools: list, api_base: str, n: int, temperature: float) -> dict:
    import litellm

    params = {k: v for k, v in (rec.get("params") or {}).items() if k not in ("temperature", "top_p", "n", "stream")}
    resp = litellm.completion(model=rec["model"], messages=messages, tools=tools or None, api_base=api_base,
                              api_key="EMPTY", n=n, temperature=temperature, top_p=0.95, timeout=900, **params)
    return resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)


def _one(resp: dict, choice: dict) -> dict:
    out = json.loads(json.dumps(resp, default=str))
    c = json.loads(json.dumps(choice, default=str))
    c["index"] = 0
    out["choices"] = [c]
    return out


def make_scorer(convert, render, tok, prompt_nll, base_url: str, model_name: str, thinking: bool = True):
    """score(messages, message): mean token logprob of an assistant message (thought + action, in the template's
    own rendering, as convert.py builds training rows) under messages, from vLLM prompt logprobs (serving_check
    .prompt_nll; the server must leave room for them: gpu_memory_utilization 0.70)."""
    def score(messages, message, tools):
        try:
            msgs = [convert.normalize(m) for m in messages]
            resp = convert.normalize(message)
            ctx, out = convert.output_text(render, msgs, resp, tools, thinking)
            ids_ctx = tok.encode(ctx, add_special_tokens=False).ids
            ids = tok.encode(ctx + out, add_special_tokens=False).ids
            if ids[: len(ids_ctx)] != ids_ctx or len(ids) <= len(ids_ctx) or len(ids) > 32000:
                return None
            labels = [-100] * len(ids_ctx) + ids[len(ids_ctx):]
            nll, n, miss = prompt_nll(base_url, model_name, ids, labels)
            return None if n == 0 or miss > n * 0.05 else -nll
        except Exception:
            return None

    return score


def sample_step(rec: dict, tools: list, correction, justification: str, api_base: str, n: int = 4,
                n_hint: int = 2, temperature: float = 0.7, score=None) -> dict:
    """rec: the recorded main call (model, messages, params). correction: (name, args). score(messages, message) ->
    mean token logprob of that assistant message under messages
    (None if it cannot be scored); make_scorer builds it."""
    t0 = time.time()
    resp = _complete(rec, rec["messages"], tools, api_base, n, temperature)
    own = [c for c in resp.get("choices") or []]
    acts = [bcore.first_action(c.get("message")) for c in own]
    info = {"own_actions": [bcore.describe(a) if a else "answer" for a in acts],
            "own_match": [bool(a) and bcore.same_decision(a, correction) for a in acts]}
    hit = next((c for c, m in zip(own, info["own_match"]) if m), None)
    if hit is not None:
        return {"status": "own", "response": _one(resp, hit), "info": info, "seconds": round(time.time() - t0, 1)}
    hinted_msgs = bcore.add_hint(rec["messages"], bcore.hint_text(correction, justification))
    hresp = _complete(rec, hinted_msgs, tools, api_base, n_hint, temperature)
    hacts = [bcore.first_action(c.get("message")) for c in hresp.get("choices") or []]
    info["hinted_actions"] = [bcore.describe(x) if x else "answer" for x in hacts]
    info["hinted_match"] = [bool(x) and bcore.same_decision(x, correction) for x in hacts]
    info["hinted_leak"] = [bcore.leaks(c.get("message")) for c in hresp.get("choices") or []]
    cands = [c for c in hresp.get("choices") or []
             if bcore.same_decision(bcore.first_action(c.get("message")), correction) and not bcore.leaks(c.get("message"))]
    info["hinted_candidates"] = len(cands)
    if not cands or score is None:
        return {"status": "none", "response": None, "info": info, "seconds": round(time.time() - t0, 1)}
    own_scores = [s for s in (score(rec["messages"], c.get("message"), tools) for c in own) if s is not None]
    info["own_scores"] = [round(s, 4) for s in own_scores]
    if not own_scores:
        return {"status": "none", "response": None, "info": info, "seconds": round(time.time() - t0, 1)}
    floor = min(own_scores)
    best, best_s = None, None
    for c in cands:
        s = score(rec["messages"], c.get("message"), tools)
        info.setdefault("hinted_scores", []).append(None if s is None else round(s, 4))
        if s is not None and s >= floor and (best_s is None or s > best_s):
            best, best_s = c, s
    if best is None:
        return {"status": "none", "response": None, "info": info, "seconds": round(time.time() - t0, 1)}
    return {"status": "hinted", "response": _one(hresp, best), "info": info, "seconds": round(time.time() - t0, 1)}
