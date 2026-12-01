#!/usr/bin/env python3
"""CPU checks of Notebook 4 before it goes to Colab (no GPU, no model):

  1. rows (data/verifier/nb4-in-upload/rows-nb4.jsonl.gz): one labelled token per row (the letter, after "Answer:
     Candidate"); the prompt is the scorer's thinking-off V2 text and re-tokenizes to the same ids; A and B row per pair,
     in pair-rank order; no pool / eval / dev id or repository; ranking tiers never increase along the file.
  2. trainer: --save-fractions 0.25,0.5 saves adapter-e0.25, e0.5, e1 at the right windows; phase 2's --max-steps
     half epoch saves adapter-e0.5 at its last step; --half-epochs keeps Notebook 2's windows.
  3. the run cell end to end with stand-ins (kaggle CLI, trainer, LoRA-aware vLLM), phase 2 off and on: the first
     N pairs only, uploads after adapters and scored checkpoints, phase-2 adapter scored as phase2-adapter-e0.5.

    .venv/bin/python -I kaggle/colab/verifier-zs/nb4_mock_check.py <empty scratch dir>
"""
import argparse
import contextlib
import gzip
import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training/sft"))
import verifier_zs as V  # noqa: E402
import nb23_rows as R  # noqa: E402
import nb23_mock_check as N23  # noqa: E402  (stand-in kaggle CLI and LoRA-aware vLLM)

UP = ROOT / "data/verifier/nb4-in-upload"
FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def part1():
    print("# 1. Notebook 4 rows")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(R.BB.TOKENIZER))
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    answer = enc(V.ANSWER)
    la, lb = enc(V.ANSWER + " A")[-1], enc(V.ANSWER + " B")[-1]
    TB, name, bad_ids, bad_names = R.holdout()
    rows = [json.loads(l) for l in gzip.open(UP / "rows-nb4.jsonl.gz", "rt")]
    pairs = [json.loads(l) for l in open(UP / "pairs-nb4.jsonl")]
    check(all(sum(x != -100 for x in r["labels"]) == 1 and r["labels"][-1] == r["input_ids"][-1] for r in rows),
          f"one labelled token per row, the last ({len(rows)} rows)")
    check(all(r["input_ids"][-1] == (la if r["answer"] == "A" else lb) and r["input_ids"][-1 - len(answer):-1] == answer for r in rows),
          "label = the answer letter, right after 'Answer: Candidate'")
    check([r["pair_rank"] for r in rows] == [k // 2 for k in range(len(rows))] and [r["answer"] for r in rows[:4]] == ["A", "B", "A", "B"],
          "rows in pair-rank order, A row then B row")
    bad = 0
    for r in rows[:: max(1, len(rows) // 60)]:
        txt = tk.decode(r["input_ids"][:-1 - len(answer)], skip_special_tokens=False)
        bad += not (txt.startswith("<bos><|turn>system\n" + V.SYSTEM + "<turn|>\n<|turn>user\n# Issue\n")
                    and txt.endswith(V.QUESTION + "<turn|>\n<|turn>model\n") and "<|think|>" not in txt
                    and enc(txt) == r["input_ids"][:-1 - len(answer)] and "### Tests run while Candidate A was written" in txt)
    check(bad == 0, "sampled prompts = the scorer's thinking-off V2 text (with the test-run section), same ids on re-tokenizing")
    check(not any(r["instance_id"] in bad_ids or r["repo"].split("/")[-1].lower() in bad_names
                  or R.AU.repo_name_of_id(r["instance_id"]) in bad_names for r in rows), "no pool / eval / dev id or repository")
    check(all(pairs[k]["tier"] >= pairs[k + 1]["tier"] for k in range(len(pairs) - 1)), "ranking tiers never increase along the file")
    check(len(pairs) * 2 == len(rows) and max(r["n_tokens"] for r in rows) <= 16_000, f"{len(pairs)} pairs; longest row (cap 16,000) {max(r['n_tokens'] for r in rows)}")
    leak = sum(1 for r in rows[::50] if "swegemma" in tk.decode(r["input_ids"], skip_special_tokens=False))
    check(leak == 0, "no harness paths in sampled prompts")


def part2(scratch):
    print("\n# 2. trainer: epoch fractions")
    import torch
    import train_lora as T
    saves = []
    T.save_adapter = lambda wrapped, out, r, alpha, meta: saves.append((out.name, meta["step"]))
    def make():
        torch.manual_seed(0)
        m = torch.nn.Module()
        m.lora_A = torch.nn.Parameter(torch.randn(2, 3)); m.lora_B = torch.nn.Parameter(torch.zeros(3, 2))
        return {"m": m}
    def go(n_rows, **kw):
        saves.clear()
        w = make()
        T.example_loss = lambda model, ids, labels: (((w["m"].lora_B @ w["m"].lora_A).sum() - 1) ** 2, 1)
        args = dict(order="shuffle", epochs=1, seed=0, grad_accum=8, max_steps=0, half_epochs=False, save_fractions="",
                    resume=False, weights=False, clip=1.0, save_every=0, ckpt_every=0, deadline=0, rank=16, alpha=16)
        args.update(kw)
        out = scratch / f"t{len(list(scratch.glob('t*')))}"
        out.mkdir()
        rows = [{"input_ids": [1] * 4, "labels": [-100] * 3 + [5], "n_tokens": 4, "instance_id": f"t{i}"} for i in range(n_rows)]
        opt = torch.optim.AdamW(list(w["m"].parameters()), lr=1e-2)
        T.train(None, w, rows, argparse.Namespace(**args), opt, out)
        return list(saves)
    s = go(2800, save_fractions="0.25,0.5")
    check(s == [("adapter-e0.25", 88), ("adapter-e0.5", 175), ("adapter-e1", 350)], f"2,800 rows, 0.25/0.5: {s}")
    s = go(262, save_fractions="0.5", max_steps=17)
    check(s == [("adapter-e0.5", 17)], f"phase 2 (262 rows, max 17 steps): {s}")
    s = go(262, half_epochs=True, epochs=2)
    check(s == [("adapter-e0.5", 17), ("adapter-e1", 33), ("adapter-e1.5", 50), ("adapter-e2", 66)], f"--half-epochs as Notebook 2: {s}")


FAKE_TRAINER = r'''#!/usr/bin/env python3
import json, math, sys, time
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
rows = sum(1 for _ in open(a[a.index("--data") + 1]))
fr = [float(x) for x in a[a.index("--save-fractions") + 1].split(",")]
assert a[a.index("--rank") + 1] == "16" and "--resume" in a
mx = int(a[a.index("--max-steps") + 1]) if "--max-steps" in a else 0
if "--init-from" in a: assert (Path(a[a.index("--init-from") + 1]) / "adapter_model.safetensors").exists()
if "--deadline" in a: assert float(a[a.index("--deadline") + 1]) > time.time()
nw = math.ceil(rows / 8)
plan = [(f"adapter-e{f:g}", math.ceil(f * nw)) for f in fr] + ([] if mx else [("adapter-e1", nw)])
for name, step in plan:
    d = out / name; d.mkdir(exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"x"); (d / "adapter_config.json").write_text(json.dumps({"r": 16}))
    (d / "training_meta.json").write_text("{}")
    with open(out / "train_log.jsonl", "a") as f:
        f.write(json.dumps({"step": step - 1, "loss": 0.5, "grad_norm": 1.0, "s": 30.0}) + "\n")
        f.write(json.dumps({"epoch": float(name[9:]), "step": step}) + "\n")
    time.sleep(0.8)
(out / "adapter").mkdir(exist_ok=True); (out / "ckpt.pt").write_bytes(b"c")
(out / "report.json").write_text(json.dumps({"rows": rows}))
print("fake trainer rows", rows, "saved", [p for p, _ in plan], flush=True)
'''


def part3(scratch):
    print("\n# 3. the Notebook 4 run cell end to end (stand-ins)")
    import nb4_build as B
    for phase2 in (False, True):
        sc = scratch / f"cell-p2{int(phase2)}"
        store, work, inp = sc / "store", sc / "working", sc / "input"
        store.mkdir(parents=True)
        kg = sc / "kaggle"
        kg.write_text(N23.FAKE_KAGGLE.replace("__STORE__", repr(str(store))))
        kg.chmod(0o755)
        src = store / "verifier-nb4-in"
        shutil.copytree(UP, src)
        (src / "train_lora.py").write_text(FAKE_TRAINER)
        if phase2:  # as published: Kaggle unpacks rows-nb4.jsonl.gz into rows-nb4.jsonl
            with gzip.open(src / "rows-nb4.jsonl.gz", "rt") as fi, open(src / "rows-nb4.jsonl", "w") as fo:
                shutil.copyfileobj(fi, fo)
            (src / "rows-nb4.jsonl.gz").unlink()
        sub = [json.loads(l) for l in open(src / "bench.jsonl")]
        keep = [t for t in sub if t["stage1"]["split"] in ("tie2", "tie3", "2v1")][:8]
        (src / "bench.jsonl").write_text("".join(json.dumps(t) + "\n" for t in keep + [t for t in sub if t["stage1"]["split"] == "none"]))
        fake = sc / "fakevllm" / "vllm"
        (fake / "lora").mkdir(parents=True)
        (fake / "__init__.py").write_text(N23.FAKE_VLLM_LORA.replace("__TOK__", repr(str(N23.N1.TOK_DIR))))
        (fake / "inputs.py").write_text("def TokensPrompt(prompt_token_ids): return {'prompt_token_ids': list(prompt_token_ids)}\n")
        (fake / "lora" / "__init__.py").write_text("")
        (fake / "lora" / "request.py").write_text(
            "class LoRARequest:\n    def __init__(self, lora_name, lora_int_id, lora_path):\n"
            "        self.lora_name, self.lora_int_id, self.lora_path = lora_name, lora_int_id, lora_path\n")
        cell = B.RUN_CELL.replace("/content/kaggle/working", str(work)).replace("/content/kaggle/input", str(inp)) \
            .replace("subprocess.run(['nvidia-smi',", "subprocess.run(['echo',").replace("stop.wait(30)", "stop.wait(0.2)")
        os.environ["PYTHONPATH"] = str(sc / "fakevllm")
        buf = io.StringIO()
        ns = {"KG": str(kg), "MODEL_PATH": sc / "model", "NB4_PAIRS": 40, "NB4_PHASE2": phase2,
              "NB4_MAX_ROW_TOKENS": 8000 if phase2 else 16000, "__name__": "__cell__"}
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(cell, "<nb4 cell>", "exec"), ns)
            err = None
        except BaseException as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        log = buf.getvalue()
        (sc / "cell.log").write_text(log + (f"\nERROR {err}" if err else ""))
        check(err is None, f"cell ran, phase 2 {phase2}{'' if err is None else ': ' + err} (log {sc / 'cell.log'})")
        out = work / "verifier-nb4-out"
        check("fake trainer rows 80 saved ['adapter-e0.25', 'adapter-e0.5', 'adapter-e1']" in log, "phase 1 trained on the first 40 pairs (80 rows)")
        sel = [json.loads(l) for l in open(next(work.glob("nb4-rows-40-*.jsonl")))]
        ranks = sorted({r["pair_rank"] for r in sel})
        lim = 8000 if phase2 else 16000
        allp = {}
        for r in (json.loads(l) for l in gzip.open(UP / "rows-nb4.jsonl.gz", "rt")):
            allp.setdefault(r["pair_rank"], []).append(r["n_tokens"])
            if len(allp) > 400:
                break
        want_ranks = [k for k in sorted(allp) if max(allp[k]) <= lim][:40]
        check(ranks == want_ranks and all(r["n_tokens"] <= lim for r in sel),
              f"selection = the first 40 ranked pairs with both rows <= {lim} tokens (ranks {ranks[:5]}...)")
        reps = sorted(p.name for p in (out / "eval").glob("report-*.json"))
        want = ["report-adapter-e0.25.json", "report-adapter-e0.5.json", "report-adapter-e1.json", "report-base.json"] + \
            (["report-phase2-adapter-e0.5.json"] if phase2 else [])
        check(sorted(reps) == sorted(want), f"scored: {reps}")
        if phase2:
            check("fake trainer rows 262 saved ['adapter-e0.5']" in log and "phase 2 from adapter-e1: 17 steps" in log,
                  "phase 2: 262 Notebook 2 rows, 17 steps from adapter-e1")
        notes = [u.split("\t")[1] for u in (store / "uploads.log").read_text().splitlines()]
        check(notes[-1] == "final" and sum(n.startswith("scored ") for n in notes) == len(want), f"uploads: {notes}")
        r = json.loads((out / "eval" / "report-adapter-e0.5.json").read_text())
        check("decisive pairs right" in r["pairs"] and "ties-only E030" in r["tasks"] and r["checks"]["repeat: same pick"].startswith("32/")
              or r["checks"]["repeat: same pick"].split("/")[0] == r["checks"]["repeat: same pick"].split("/")[1],
              "report: four numbers + checks")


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
