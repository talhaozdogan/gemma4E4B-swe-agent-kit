#!/usr/bin/env python3
"""CPU checks of Notebooks 2 and 3 before they go to Colab (no GPU, no model):

  1. rows: one labelled token per row, the letter A or B, right after "Answer: Candidate"; the prompt is the scorer's
     thinking-off V2 text (chat template, no thinking switch) and re-tokenizes to the same ids; every pair has its
     A and B row; no pool / eval / dev task or repository; labels balanced.
  2. trainer (train_lora.train with a stand-in model): --half-epochs saves adapter-e0.5, e1, e1.5, e2 at the right
     windows; a run killed mid-epoch and resumed with --resume ends with the same LoRA weights as an uninterrupted one.
  3. the Colab run cell end to end, paths moved to a scratch folder, with stand-ins for the kaggle CLI, the trainer
     (fails once on --device single to exercise the fallback) and vLLM (LoRA-aware): uploads after each adapter and
     each scored checkpoint, the upload leaves out ckpt.pt and train/adapter/, reports for base + 4 adapters with the
     four numbers and the checks; then NB_RESUME = True scores nothing again and keeps the reports.

    .venv/bin/python -I kaggle/colab/verifier-zs/nb23_mock_check.py <empty scratch dir>
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training/sft"))
import verifier_zs as V  # noqa: E402
import nb23_rows as R  # noqa: E402
import nb1_mock_check as N1  # noqa: E402  (the vLLM stand-in's tokenizer and template)

UP = ROOT / "data/verifier/nb23-in-upload"
FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------------------------------------- 1. rows
def part1():
    print("# 1. training rows")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(R.BB.TOKENIZER))
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    answer = enc(V.ANSWER)
    la, lb = enc(V.ANSWER + " A")[-1], enc(V.ANSWER + " B")[-1]
    TB, name, bad_ids, bad_names = R.holdout()
    for run in ("nb2", "nb3"):
        rows = [json.loads(l) for l in open(UP / f"rows-{run}.jsonl")]
        one = all(sum(x != -100 for x in r["labels"]) == 1 and r["labels"][-1] == r["input_ids"][-1] for r in rows)
        check(one, f"{run}: exactly one labelled token per row, the last one ({len(rows)} rows)")
        check(all(r["input_ids"][-1] == (la if r["answer"] == "A" else lb) for r in rows), f"{run}: the label is the answer letter's token")
        check(all(r["input_ids"][-1 - len(answer):-1] == answer for r in rows), f"{run}: the letter follows the tokens of 'Answer: Candidate'")
        check(all(len(r["input_ids"]) == len(r["labels"]) == r["n_tokens"] for r in rows), f"{run}: lengths agree")
        bad = 0
        for r in rows[:: max(1, len(rows) // 40)]:
            txt = tk.decode(r["input_ids"][:-1 - len(answer)], skip_special_tokens=False)
            ok = txt.startswith("<bos><|turn>system\n" + V.SYSTEM + "<turn|>\n<|turn>user\n# Issue\n") and \
                txt.endswith(V.QUESTION + "<turn|>\n<|turn>model\n") and "<|think|>" not in txt and \
                enc(txt) == r["input_ids"][:-1 - len(answer)]
            bad += not ok
        check(bad == 0, f"{run}: sampled prompts are the scorer's thinking-off V2 text and re-tokenize to the same ids")
        pairs = {}
        for r in rows:
            pairs.setdefault(r["id"].rsplit("-", 1)[0], set()).add(r["answer"])
        check(all(v == {"A", "B"} for v in pairs.values()), f"{run}: every pair has its A row and its B row ({len(pairs)} pairs)")
        check(not any(r["instance_id"] in bad_ids or name(r["instance_id"]) in bad_names for r in rows),
              f"{run}: no pool / eval / dev id or repository")
        check(all(r["provenance"]["winner"]["source"] in (("teacher",) if run == "nb3" else R.E4B)
                  and r["provenance"]["loser"]["source"] in R.E4B for r in rows), f"{run}: winner and loser sources as specified")
        check(max(r["n_tokens"] for r in rows) < 16_000, f"{run}: longest row {max(r['n_tokens'] for r in rows)} tokens")


# ---------------------------------------------------------------------------------------------- 2. trainer
def part2(scratch):
    print("\n# 2. trainer: half-epoch adapters and resume (stand-in model)")
    import torch
    import train_lora as T

    def make(seed):
        torch.manual_seed(seed)
        ws = {}
        for n in ("m0", "m1"):
            m = torch.nn.Module()
            m.lora_A = torch.nn.Parameter(torch.randn(2, 3))
            m.lora_B = torch.nn.Parameter(torch.zeros(3, 2))
            ws[n] = m
        return ws

    rows = [{"input_ids": [1] * 10, "labels": [-100] * 9 + [5], "n_tokens": 10, "instance_id": f"t{i}"} for i in range(262)]
    saves, calls = [], {"n": 0, "kill": None}

    def fake_loss(wrapped):
        def f(model, ids, labels):
            calls["n"] += 1
            if calls["kill"] and calls["n"] == calls["kill"]:
                raise KeyboardInterrupt("simulated lost session")
            s = sum(((w.lora_B @ w.lora_A).sum() - 1.0) ** 2 for w in wrapped.values())
            return s, 1
        return f

    def args(resume):
        return argparse.Namespace(order="shuffle", epochs=2, seed=0, grad_accum=8, max_steps=0, half_epochs=True,
                                  resume=resume, weights=False, clip=1.0, save_every=0, ckpt_every=5, deadline=0,
                                  rank=16, alpha=16)

    T.save_adapter = lambda wrapped, out, r, alpha, meta: saves.append((out.name, meta.get("rows_into_epoch"), meta["step"]))
    # uninterrupted
    w1 = make(0)
    T.example_loss = fake_loss(w1)
    opt = torch.optim.AdamW([p for w in w1.values() for p in (w.lora_A, w.lora_B)], lr=1e-2)
    out1 = scratch / "t-full"
    out1.mkdir()
    rep = T.train(None, w1, rows, args(False), opt, out1)
    names = [s[0] for s in saves]
    check(names == ["adapter-e0.5", "adapter-e1", "adapter-e1.5", "adapter-e2"], f"adapters saved: {names}")
    check(rep["steps"] == 66 and [s[2] for s in saves] == [17, 33, 50, 66], f"steps {rep['steps']}; saved after steps {[s[2] for s in saves]}")
    check([s[1] for s in saves if s[1] is not None] == [136, 136], f"half-epoch adapters after {[s[1] for s in saves if s[1]]} of 262 rows")
    final1 = {n: (w.lora_A.detach().clone(), w.lora_B.detach().clone()) for n, w in w1.items()}
    # killed in epoch 2 (example 300 = step 37), then resumed
    saves.clear()
    w2 = make(0)
    T.example_loss = fake_loss(w2)
    calls.update(n=0, kill=300)
    out2 = scratch / "t-killed"
    out2.mkdir()
    opt = torch.optim.AdamW([p for w in w2.values() for p in (w.lora_A, w.lora_B)], lr=1e-2)
    try:
        T.train(None, w2, rows, args(False), opt, out2)
        killed = False
    except KeyboardInterrupt:
        killed = True
    first = [s[0] for s in saves]
    saves.clear()
    w3 = make(1)  # different init: everything must come from the checkpoint
    T.example_loss = fake_loss(w3)
    calls.update(n=0, kill=None)
    opt = torch.optim.AdamW([p for w in w3.values() for p in (w.lora_A, w.lora_B)], lr=1e-2)
    rep3 = T.train(None, w3, rows, args(True), opt, out2)
    same = all(torch.allclose(final1[n][0], w.lora_A, atol=1e-6) and torch.allclose(final1[n][1], w.lora_B, atol=1e-6) for n, w in w3.items())
    check(killed and first == ["adapter-e0.5", "adapter-e1"] and [s[0] for s in saves] == ["adapter-e1.5", "adapter-e2"],
          f"killed run saved {first}, resumed run (from step {rep3['resumed_from']}) saved {[s[0] for s in saves]}")
    check(same, "killed + resumed run ends with the same LoRA weights as the uninterrupted run")


# ---------------------------------------------------------------------------------------------- 3. the Colab cell
FAKE_KAGGLE = r'''#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path
S = Path(__STORE__); S.mkdir(exist_ok=True)
a = sys.argv[1:]
log = open(S / "calls.log", "a"); log.write(json.dumps(a) + "\n")
if a[:2] == ["datasets", "download"]:
    slug = a[2].split("/")[1]; dst = Path(a[a.index("-p") + 1]); src = S / slug
    if not src.exists(): print("404 not found"); sys.exit(1)
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "dataset-metadata.json": shutil.copy(p, dst / p.name)
elif a[:2] == ["datasets", "status"]:
    sys.exit(0 if (S / a[2].split("/")[1]).exists() else 1)
elif a[:2] in (["datasets", "version"], ["datasets", "create"]):
    up = Path(a[a.index("-p") + 1]); slug = json.loads((up / "dataset-metadata.json").read_text())["id"].split("/")[1]
    d = S / slug; shutil.rmtree(d, ignore_errors=True); shutil.copytree(up, d)
    open(S / "uploads.log", "a").write(slug + "\t" + (a[a.index("-m") + 1] if "-m" in a else "create") + "\n")
'''

FAKE_TRAINER = r'''#!/usr/bin/env python3
import json, sys, time
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1]); dev = a[a.index("--device") + 1]; out.mkdir(parents=True, exist_ok=True)
assert "--half-epochs" in a and a[a.index("--rank") + 1] == "16" and "--resume" in a, a
def save(name, step):
    d = out / name; d.mkdir(exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"x" * 100)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 16}))
    (d / "training_meta.json").write_text(json.dumps({"epoch": float(name[9:]), "step": step}))
    with open(out / "train_log.jsonl", "a") as f:
        f.write(json.dumps({"epoch": float(name[9:]), "step": step}) + "\n")
done = json.loads((out / "ckpt.json").read_text())["step"] if (out / "ckpt.json").exists() else 0
plan = [("adapter-e0.5", 17), ("adapter-e1", 33), ("adapter-e1.5", 50), ("adapter-e2", 66)]
for name, step in plan:
    if step <= done: continue
    with open(out / "train_log.jsonl", "a") as f:
        for s in range(done, step):
            f.write(json.dumps({"step": s, "loss": 0.7 - s / 200, "grad_norm": 0.5, "s": 4.0}) + "\n")
    done = step
    save(name, step); (out / "ckpt.pt").write_bytes(b"c" * 50); (out / "ckpt.json").write_text(json.dumps({"step": step}))
    print(f"saved {name}", flush=True); time.sleep(1.2)
    if dev == "single" and name == "adapter-e0.5":
        print("CUDA out of memory (simulated)", flush=True); sys.exit(1)
(out / "adapter").mkdir(exist_ok=True); (out / "adapter" / "adapter_model.safetensors").write_bytes(b"y")
(out / "report.json").write_text(json.dumps({"train": {"steps": 66}}))
'''

FAKE_VLLM_LORA = N1.FAKE_VLLM.replace("def generate(self, prompts, sp, use_tqdm=False):", "def _unused(self, prompts, sp, use_tqdm=False):") + r'''
import hashlib
def _h(*x): return int(hashlib.sha1(repr(x).encode()).hexdigest()[:8], 16)
class LLM(LLM):
    def __init__(self, **kw):
        assert kw.get("enable_lora") is True and kw.get("max_lora_rank") == 16 and kw.get("max_loras") == 1, kw
        super().__init__(**kw)
    def generate(self, prompts, sp, use_tqdm=False, lora_request=None):
        name = lora_request.lora_name if lora_request else "base"
        outs = []
        for p in prompts:
            ids = p["prompt_token_ids"]
            r = random.Random(_h(tuple(ids[-64:]), len(ids), name))
            if sp.max_tokens == 1:
                assert ids[-len(self.ans):] == self.ans, ids[-5:]
                assert 98 not in ids[:12], "thinking switch in a thinking-off prompt"
                lp = {t: NS(logprob=r.uniform(-3, -0.1)) for t in self.abc[:2]}
                lp[5] = NS(logprob=-9.0)
                outs.append(NS(outputs=[NS(token_ids=[self.abc[0]], logprobs=[lp], text=" A", finish_reason="length")]))
            else:
                assert sp.temperature == 0.0 and sp.max_tokens == 256
                outs.append(NS(outputs=[NS(token_ids=[r.randrange(1000, 2000) for _ in range(256)], logprobs=None, text="", finish_reason="length")]))
        return outs
'''


def part3(scratch):
    print("\n# 3. the Colab run cell end to end (stand-ins for kaggle, the trainer and vLLM)")
    import nb23_build as B
    store, work, inp = scratch / "store", scratch / "working", scratch / "input"
    store.mkdir()
    kg = scratch / "kaggle"
    kg.write_text(FAKE_KAGGLE.replace("__STORE__", repr(str(store))))
    kg.chmod(0o755)
    src = store / "verifier-nb23-in"  # the input dataset as published, with the stand-in trainer
    shutil.copytree(UP, src)
    shutil.copy(HERE / "nb23_eval.py", src / "nb23_eval.py")
    (src / "train_lora.py").write_text(FAKE_TRAINER)
    sub = [json.loads(l) for l in open(src / "bench.jsonl")]  # 12 split tasks keep the stand-in fast
    keep = [t for t in sub if t["stage1"]["split"] in ("tie2", "tie3", "2v1")][:12]
    (src / "bench.jsonl").write_text("".join(json.dumps(t) + "\n" for t in keep + [t for t in sub if t["stage1"]["split"] == "none"]))
    fake = scratch / "fakevllm" / "vllm"
    (fake / "lora").mkdir(parents=True)
    (fake / "__init__.py").write_text(FAKE_VLLM_LORA.replace("__TOK__", repr(str(N1.TOK_DIR))))
    (fake / "inputs.py").write_text("def TokensPrompt(prompt_token_ids): return {'prompt_token_ids': list(prompt_token_ids)}\n")
    (fake / "lora" / "__init__.py").write_text("")
    (fake / "lora" / "request.py").write_text(
        "class LoRARequest:\n    def __init__(self, lora_name, lora_int_id, lora_path):\n"
        "        self.lora_name, self.lora_int_id, self.lora_path = lora_name, lora_int_id, lora_path\n")
    cell = B.RUN_CELL.replace("/content/kaggle/working", str(work)).replace("/content/kaggle/input", str(inp)) \
        .replace("subprocess.run(['nvidia-smi',", "subprocess.run(['echo',").replace("stop.wait(30)", "stop.wait(0.3)")
    assert "/content" not in cell
    os.environ["PYTHONPATH"] = str(scratch / "fakevllm")
    import io
    import contextlib
    for resume in (False, True):
        buf = io.StringIO()
        ns = {"KG": str(kg), "MODEL_PATH": scratch / "model", "NB_RUN": "nb2", "NB_RESUME": resume, "__name__": "__cell__"}
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(cell, "<run cell>", "exec"), ns)
            err = None
        except BaseException as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        log = buf.getvalue()
        (scratch / f"p3-resume{int(resume)}.log").write_text(log + (f"\nERROR {err}" if err else ""))
        check(err is None, f"cell ran (resume {resume}){'' if err is None else ': ' + err} (log {scratch / f'p3-resume{int(resume)}.log'})")
        out = work / "verifier-nb2-out"
        ups = (store / "uploads.log").read_text().splitlines() if (store / "uploads.log").exists() else []
        if not resume:
            check("TRAINING with --device single stopped" in log and "--device auto" in log, "fallback from --device single to auto")
            notes = [u.split("\t")[1] for u in ups]
            pre = notes[:notes.index("training finished")] if "training finished" in notes else notes
            check(len(pre) == 4 and pre[0] == "create" and pre[1:] == ["adapter-e1 saved", "adapter-e1.5 saved", "adapter-e2 saved"],
                  f"an upload after every adapter (the first one creates the dataset, so it has no note): {pre}")
            check(all(f"scored {t}" in notes for t in ("base", "adapter-e0.5", "adapter-e1", "adapter-e1.5", "adapter-e2"))
                  and notes[-1] == "final", "an upload after every scored checkpoint, then final")
            reps = sorted(p.name for p in (out / "eval").glob("report-*.json"))
            check(reps == ["report-adapter-e0.5.json", "report-adapter-e1.5.json", "report-adapter-e1.json",
                           "report-adapter-e2.json", "report-base.json"], f"reports {reps}")
            r = json.loads((out / "eval" / "report-adapter-e1.json").read_text())
            ck = r["checks"]
            check(set(r) >= {"pairs", "tasks", "latency", "checks"} and "decisive pairs right" in r["pairs"],
                  "report carries the four numbers")
            check(ck["repeat: same pick"].split("/")[0] == ck["repeat: same pick"].split("/")[1] and
                  ck["greedy 256 tokens twice, identical"] == "4/4" and ck["adapter used: mean |logprob(A) - base|"] > 0,
                  f"checks: {ck}")
            b = json.loads((out / "eval" / "report-base.json").read_text())["checks"]
            check("base vs the saved zero-shot run (thinking off): same pick" in b, "base compared with the saved zero-shot run")
            with tarfile.open(store / "verifier-nb2-out" / "verifier-nb2-out.tgz") as tf:
                names = tf.getnames()
            check(not any(n.endswith("ckpt.pt") or re.search(r"/train/adapter(/|$)", n) for n in names)
                  and any(n.endswith("adapter-e2/adapter_model.safetensors") for n in names),
                  "upload has the adapters, not ckpt.pt or train/adapter/")
            check((out / "eval" / "summary.txt").exists() and "adapter-e2" in (out / "eval" / "summary.txt").read_text(), "summary.txt")
            check("TRAINING done" in log and "mean loss" in log, "training log summary printed")
            n_up = len(ups)
        else:
            check("already scored (resume)" in log and log.count("already scored (resume)") == 5 and "TRAINING with" not in log,
                  "resume: training skipped, all 5 checkpoints read back without scoring")
            check(len(ups) == n_up + 1, f"resume: one final upload ({len(ups) - n_up})")


def main() -> int:
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    scratch.mkdir(parents=True, exist_ok=True)
    assert not any(scratch.iterdir()), f"{scratch} must be empty"
    part1()
    part2(scratch)
    part3(scratch)
    print(f"\n{'ALL OK' if not FAILS else f'{len(FAILS)} FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
