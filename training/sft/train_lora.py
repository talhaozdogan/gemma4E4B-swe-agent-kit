#!/usr/bin/env python3
"""LoRA SFT for gemma-4-e4b-it-qat-w4a16-ct on rows from training/sft/convert.py (input_ids, labels with -100).

    python train_lora.py --model <checkpoint dir> --out <dir> --data rows.jsonl [--rank 16 --alpha 16 --lr 1e-4 ...]
    python train_lora.py --model <dir> --out <dir> --smoke-lengths 8192,16384,32768   # memory/speed, random tokens

Base weights are the QAT checkpoint itself, decompressed to bf16 (W4A16 = int4 weights x group scales, bf16
activations), so the adapter learns on the exact weights vLLM serves. No peft: frozen nn.Linear modules matching
TARGET_REGEX (the text model's q/k/v/o and gate/up/down; the vision/audio towers are excluded) get lora_A (r x in)
and lora_B (out x r), fp32 parameters used in bf16, scale alpha / r, A Kaiming-uniform and B zero as in PEFT.
Saved as PEFT safetensors (base_model.model.<module>.lora_A/B.weight, bf16) with an adapter_config.json, the format
of tools/serving_check.py's probe adapter, which the competition vLLM loaded and applied on 2026-10-29.

Loss: next-token cross-entropy on labelled positions only, summed and divided by the trained tokens of the
accumulation window (token-level mean). Logits are computed in chunks from the final hidden states (the model's
lm_head and final logit softcapping), so a 32k-token example never materialises 32k x 262k logits.
Model parallel via device_map (one GPU active at a time); gradient checkpointing on. Writes <out>/adapter/,
<out>/train_log.jsonl, <out>/report.json. --parity-rows N: after training, the mean loss of N rows (spread over the
lengths, <= 30k tokens) with the adapter and with it switched off, in <out>/parity_hf.json, for
serving_check.parity to compare with vLLM's prompt logprobs on the served adapter (train/serve parity).

One GPU (Colab L4, 24 GB; --device single): the decompressed model loads into CPU RAM, then the per-layer embedding
table (~2.8B parameters, a lookup) and the vision/audio towers (unused for text) stay on the CPU behind a wrapper that
returns its output on the GPU; everything else moves to the GPU. --device auto: accelerate's own CPU offload (slower;
the fallback if the wrapper does not run). Multi-epoch runs (--epochs N, --order shuffle reshuffles every epoch) save
<out>/adapter-e<k>/ after epoch k and, with --val-data, log the held-out loss there; --ckpt-every and --resume keep
the LoRA weights, optimizer and scheduler state and the step, so a lost session continues where it stopped.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

TARGET_REGEX = r".*\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
LOGIT_CHUNK = 2048


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_model(path: Path, device: str, gpu_mem_gib: int):
    import torch
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(path)
    arch = (getattr(cfg, "architectures", None) or ["Gemma4ForConditionalGeneration"])[0]
    kw = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "low_cpu_mem_usage": True}
    if getattr(cfg, "quantization_config", None):
        from transformers import CompressedTensorsConfig
        kw["quantization_config"] = CompressedTensorsConfig(run_compressed=False)  # decompress to bf16
    if device == "cpu":
        kw["device_map"] = {"": "cpu"}
    elif device == "single":
        pass  # a plain load into CPU RAM: no device_map, so accelerate attaches no hooks and .to('cuda') is allowed
    elif device == "auto":  # one GPU, accelerate offloads what does not fit (--gpu-mem-gib leaves room for activations)
        kw["device_map"] = "auto"
        kw["max_memory"] = {0: f"{gpu_mem_gib}GiB", "cpu": "48GiB"}
    else:
        kw["device_map"] = "balanced"  # layers spread over the 4 GPUs, so each has room for its activations
        kw["max_memory"] = {i: f"{gpu_mem_gib}GiB" for i in range(torch.cuda.device_count())} | {"cpu": "64GiB"}
    t0 = time.time()
    model = getattr(transformers, arch).from_pretrained(path, **kw)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if device == "single":
        kept = keep_on_cpu(model)
        model.to("cuda:0")
        log("on the CPU (outside the module tree):", kept)
    return model, arch, round(time.time() - t0)


CPU_MODULES = re.compile(r"(^|\.)(embed_tokens_per_layer|vision_tower|audio_tower|embed_vision|embed_audio)$")


def keep_on_cpu(model) -> list:
    """--device single: take the per-layer embedding table and the vision/audio towers out of the registered module
    tree (so model.to('cuda') leaves them in CPU RAM) behind a wrapper that runs them on the CPU and returns tensors
    on the caller's device. Frozen and lookup-only for text, so nothing trains through them."""
    import torch

    class _OnCPU(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            object.__setattr__(self, "_inner", inner)  # unregistered: .to() and .parameters() skip it

        def forward(self, *args, **kw):
            dev = next((x.device for x in list(args) + list(kw.values()) if torch.is_tensor(x)), None)
            mv = lambda x: x.to("cpu") if torch.is_tensor(x) else x  # noqa: E731
            out = object.__getattribute__(self, "_inner")(*[mv(x) for x in args], **{k: mv(v) for k, v in kw.items()})
            return out.to(dev) if torch.is_tensor(out) and dev is not None else out

        def __getattr__(self, n):
            try:
                return super().__getattr__(n)
            except AttributeError:
                return getattr(object.__getattribute__(self, "_inner"), n)

    names = [n for n, _ in model.named_modules() if CPU_MODULES.search(n)]
    names = [n for n in names if not any(n != o and n.startswith(o + ".") for o in names)]  # outermost only
    for n in names:
        parent, child = n.rsplit(".", 1) if "." in n else ("", n)
        pm = model.get_submodule(parent) if parent else model
        setattr(pm, child, _OnCPU(pm._modules[child]))
    return names


def lora_class():  # built lazily so the module imports without torch
    import torch

    class _LoRALinear(torch.nn.Module):
        def __init__(self, base, r: int, alpha: int, init: str):
            super().__init__()
            self.base, self.scale = base, alpha / r
            dev = base.weight.device
            self.lora_A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
            self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # PEFT's default
            if init == "random":  # serving tests only: a fresh adapter that already changes outputs
                torch.nn.init.normal_(self.lora_B, std=0.02)

        def forward(self, x):
            y = self.base(x)
            return y + (x @ self.lora_A.to(x.dtype).t() @ self.lora_B.to(x.dtype).t()) * self.scale

    return _LoRALinear


def add_lora(model, r: int, alpha: int, init: str) -> dict:
    import torch

    cls = lora_class()
    mods = {n: m for n, m in model.named_modules()
            if re.fullmatch(TARGET_REGEX, n) and isinstance(m, torch.nn.Linear)}
    assert mods, "no target modules"
    wrapped = {}
    for name, m in mods.items():
        parent_name, child = name.rsplit(".", 1)
        w = cls(m, r, alpha, init)
        setattr(model.get_submodule(parent_name), child, w)
        wrapped[name] = w
    return wrapped


def load_adapter(wrapped: dict, path: Path) -> None:
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(path / "adapter_model.safetensors"))
    for name, w in wrapped.items():
        with torch.no_grad():
            w.lora_A.copy_(sd[f"base_model.model.{name}.lora_A.weight"].float())
            w.lora_B.copy_(sd[f"base_model.model.{name}.lora_B.weight"].float())


def save_adapter(wrapped: dict, out: Path, r: int, alpha: int, meta: dict) -> None:
    import torch
    from safetensors.torch import save_file

    sd = {}
    for name, w in sorted(wrapped.items()):
        sd[f"base_model.model.{name}.lora_A.weight"] = w.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        sd[f"base_model.model.{name}.lora_B.weight"] = w.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "gemma-4-e4b-it-qat-w4a16-ct",
           "r": r, "lora_alpha": alpha, "lora_dropout": 0.0, "target_modules": TARGET_REGEX, "bias": "none",
           "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True, "modules_to_save": None,
           "use_dora": False, "use_rslora": False, "layers_to_transform": None, "layers_pattern": None,
           "rank_pattern": {}, "alpha_pattern": {}, "revision": None}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (out / "training_meta.json").write_text(json.dumps(meta, indent=1, default=str))


def lm_parts(model):
    """(decoder returning last_hidden_state, lm_head, final logit softcap) of a Gemma causal/conditional LM."""
    text_cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    return model.model, model.lm_head, getattr(text_cfg, "final_logit_softcapping", None)


def example_loss(model, ids, labels):
    """Summed next-token CE over labelled positions and their count. ids, labels: 1-D LongTensors (cpu)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    decoder, head, cap = lm_parts(model)
    dev = model.get_input_embeddings().weight.device
    pos = (labels[1:] != -100).nonzero().squeeze(1)  # hidden state at t predicts token t + 1
    tgt = labels[1:][pos]
    h = decoder(input_ids=ids[None].to(dev), use_cache=False).last_hidden_state[0]

    def chunk_loss(hc, tc):
        logits = head(hc.to(head.weight.device)).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return F.cross_entropy(logits, tc, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(pos), LOGIT_CHUNK):
        p = pos[i:i + LOGIT_CHUNK].to(h.device)
        tc = tgt[i:i + LOGIT_CHUNK].to(head.weight.device)
        total = total + checkpoint(chunk_loss, h[p], tc, use_reentrant=False).to(total.device)
    return total, len(pos)


def mem_report():
    import torch

    if not torch.cuda.is_available():
        return {}
    return {f"cuda{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


def check_numerics(model, path: Path) -> dict:
    """Decompressed weight vs a manual int4 unpack of one q_proj; chunked-head logits vs the model's own logits."""
    import torch

    out = {}
    try:
        name = next(n for n, _ in model.named_modules() if re.fullmatch(TARGET_REGEX, n) and n.endswith("q_proj"))
        mod = model.get_submodule(name)
        w = (mod.base if hasattr(mod, "base") else mod).weight.float().cpu()
        from safetensors import safe_open
        for f in sorted(path.glob("*.safetensors")):
            with safe_open(str(f), "pt") as sf:
                keys = set(sf.keys())
                if f"{name}.weight_packed" in keys:
                    packed = sf.get_tensor(f"{name}.weight_packed").to(torch.int64)
                    scale = sf.get_tensor(f"{name}.weight_scale").float()
                    zp = sf.get_tensor(f"{name}.weight_zero_point") if f"{name}.weight_zero_point" in keys else None
                    q = torch.stack([(packed >> (4 * k)) & 0xF for k in range(8)], dim=-1).reshape(packed.shape[0], -1)
                    q = q[:, : w.shape[1]].float() - 8  # unsigned nibbles, symmetric offset 8
                    if zp is not None and zp.numel() and zp.abs().sum() > 0:
                        out["zero_point"] = "present (not applied in the manual check)"
                    g = q.shape[1] // scale.shape[1]
                    manual = q * scale.repeat_interleave(g, dim=1)
                    out["dequant_max_abs_diff"] = float((manual - w).abs().max())
                    out["dequant_rel"] = float((manual - w).norm() / w.norm())
                    out["group_size"] = g
                    break
        out.setdefault("dequant_max_abs_diff", "no weight_packed found for " + name)
    except Exception as e:  # noqa: BLE001
        out["dequant_error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(1000, 100000, (48,), generator=g)
        dev = model.get_input_embeddings().weight.device
        with torch.no_grad():
            ref = model(input_ids=ids[None].to(dev), use_cache=False).logits[0].float()
            decoder, head, cap = lm_parts(model)
            h = decoder(input_ids=ids[None].to(dev), use_cache=False).last_hidden_state[0]
            ours = head(h).float()
            if cap:
                ours = torch.tanh(ours / cap) * cap
        out["head_path_max_abs_diff"] = float((ours - ref.to(ours.device)).abs().max())
        out["softcap"] = cap
    except Exception as e:  # noqa: BLE001
        out["head_path_error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def smoke(model, wrapped, lengths, trained, steps, opt) -> list:
    import torch

    res = []
    for n in lengths:
        g = torch.Generator().manual_seed(n)
        ids = torch.randint(1000, 200000, (n,), generator=g)
        labels = torch.full((n,), -100)
        labels[-min(trained, n - 1):] = ids[-min(trained, n - 1):]
        r = {"tokens": n, "trained": int((labels != -100).sum())}
        try:
            for s in range(steps):
                if torch.cuda.is_available():
                    torch.cuda.synchronize(); [torch.cuda.reset_peak_memory_stats(i) for i in range(torch.cuda.device_count())]
                t0 = time.time()
                loss, k = example_loss(model, ids, labels)
                (loss / k).backward()
                opt.step(); opt.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                r[f"step{s}_s"] = round(time.time() - t0, 2)
                r["loss"] = round(float(loss.detach()) / k, 4)
            r["peak_gib"] = mem_report()
            r["ok"] = True
        except torch.cuda.OutOfMemoryError as e:
            r["ok"], r["error"] = False, f"OOM: {e}"[:300]
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            r["ok"], r["error"] = False, f"{type(e).__name__}: {e}"[:600]
            opt.zero_grad(set_to_none=True)
        log("smoke", r)
        res.append(r)
    return res


def parity_pick(rows: list, n: int, max_tokens: int = 30_000) -> list:
    """n rows spread over the length range (quantile midpoints), each short enough for vLLM's 32k context."""
    ok = sorted((r for r in rows if r["n_tokens"] <= max_tokens and any(l != -100 for l in r["labels"][1:])),
                key=lambda r: r["n_tokens"])
    return [ok[int((i + 0.5) * len(ok) / n)] for i in range(min(n, len(ok)))] if ok else []


def parity_hf(model, wrapped, rows: list) -> list:
    """Mean next-token loss on each row's labelled positions, adapter on and off (scale 0), no grad."""
    import torch

    model.eval()
    res = []
    for r in rows:
        ids, labels = torch.tensor(r["input_ids"]), torch.tensor(r["labels"])
        rec = {"id": r["id"], "n_tokens": r["n_tokens"]}
        with torch.no_grad():
            loss, k = example_loss(model, ids, labels)
            rec["trained"], rec["nll_adapter"] = k, round(float(loss) / k, 5)
            scales = {n: w.scale for n, w in wrapped.items()}
            for w in wrapped.values():
                w.scale = 0.0
            try:
                loss, _ = example_loss(model, ids, labels)
            finally:
                for n, w in wrapped.items():
                    w.scale = scales[n]
            rec["nll_base"] = round(float(loss) / k, 5)
        log("parity_hf", rec)
        res.append(rec)
    return res


def val_loss(model, rows) -> float:
    """Token-level mean next-token loss over the labelled positions of held-out rows (no grad)."""
    import torch

    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for r in rows:
            loss, k = example_loss(model, torch.tensor(r["input_ids"]), torch.tensor(r["labels"]))
            tot, n = tot + float(loss), n + k
    model.train()
    return round(tot / max(1, n), 5)


def save_ckpt(path: Path, wrapped: dict, opt, sched, step: int) -> None:
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save({"step": step, "lora": {n: (w.lora_A.detach().cpu(), w.lora_B.detach().cpu()) for n, w in wrapped.items()},
                "opt": opt.state_dict(), "sched": sched.state_dict()}, tmp)
    tmp.replace(path)  # a session killed mid-write keeps the previous checkpoint
    path.with_suffix(".json").write_text(json.dumps({"step": step}))  # cheap to read when picking where to resume


def train(model, wrapped, rows, a, opt, out: Path, val_rows=None) -> dict:
    import torch

    if a.order == "short-first":
        orders = [sorted(range(len(rows)), key=lambda i: rows[i]["n_tokens"])] * a.epochs
    else:  # a new shuffle every epoch, reproducible from the seed (a resumed run rebuilds the same windows)
        orders = [random.Random(a.seed + e).sample(range(len(rows)), len(rows)) for e in range(a.epochs)]
    windows, epoch_end, half_end = [], {}, {}
    fracs = sorted({float(x) for x in (getattr(a, "save_fractions", "") or "").split(",") if x.strip()}
                   | ({0.5} if getattr(a, "half_epochs", False) else set()))
    assert all(0 < f < 1 for f in fracs), fracs
    for e, order in enumerate(orders):  # windows never straddle an epoch: adapter-e<k> is exactly k epochs
        first = len(windows)
        windows += [order[i:i + a.grad_accum] for i in range(0, len(order), a.grad_accum)]
        epoch_end[len(windows) - 1] = e + 1
        for f in fracs:  # adapter-e<k-1+f>: after the first f of epoch k's windows (0.5: (n + 1) // 2 windows)
            k = first + math.ceil(f * (len(windows) - first)) - 1
            if first <= k < len(windows) - 1:
                half_end[k] = round(e + f, 4)
    if a.max_steps:
        windows = windows[: a.max_steps]
    warm = max(1, int(0.03 * len(windows)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, len(windows))))))
    params = [p for w in wrapped.values() for p in (w.lora_A, w.lora_B)]
    start, ckpt = 0, out / "ckpt.pt"
    if a.resume and ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, w in wrapped.items():
                w.lora_A.copy_(st["lora"][n][0]); w.lora_B.copy_(st["lora"][n][1])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["step"]
        log(f"resumed at step {start} of {len(windows)}")
    if val_rows and start == 0:
        rec = {"epoch": 0, "val_loss": val_loss(model, val_rows)}
        open(out / "train_log.jsonl", "a").write(json.dumps(rec) + "\n"); log(rec)
    t_start, logf = time.time(), open(out / "train_log.jsonl", "a")
    step = start - 1
    for step, win in enumerate(windows):
        if step < start:
            continue
        t0 = time.time()
        n_tr = sum(sum(l != -100 for l in rows[i]["labels"][1:]) for i in win)
        tot, wtot = 0.0, 0.0
        for i in win:
            ids, labels = torch.tensor(rows[i]["input_ids"]), torch.tensor(rows[i]["labels"])
            loss, _ = example_loss(model, ids, labels)
            w = float(rows[i].get("weight", 1.0)) if a.weights else 1.0  # RL rows: the rollout's advantage (may be < 0)
            (loss * (w / n_tr)).backward()
            tot += float(loss.detach())
            wtot += w * float(loss.detach())
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
        lr = opt.param_groups[0]["lr"]
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        rec = {"step": step, "examples": len(win), "tokens": sum(rows[i]["n_tokens"] for i in win), "trained": n_tr,
               "loss": round(tot / max(1, n_tr), 4), **({"wloss": round(wtot / max(1, n_tr), 4),
                                                         "weights": [round(float(rows[i].get("weight", 1.0)), 3) for i in win]}
                                                        if a.weights else {}),
               "grad_norm": round(gn, 3), "lr": lr,
               "s": round(time.time() - t0, 1), "peak_gib": mem_report()}
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        log(rec)
        if a.save_every and (step + 1) % a.save_every == 0:
            save_adapter(wrapped, out / "adapter", a.rank, a.alpha, {"step": step + 1, "args": vars(a)})
        if step in epoch_end:  # end of epoch k: its own adapter, and the held-out loss
            e = epoch_end[step]
            save_adapter(wrapped, out / f"adapter-e{e}", a.rank, a.alpha, {"epoch": e, "step": step + 1, "args": vars(a)})
            erec = {"epoch": e, "step": step + 1}
            if val_rows:
                erec["val_loss"] = val_loss(model, val_rows)
            logf.write(json.dumps(erec) + "\n"); logf.flush()
            log(erec)
        if step in half_end:
            h = half_end[step]
            seen = sum(len(windows[k]) for k in range(step + 1) if k > max([j for j in epoch_end if j < step], default=-1))
            save_adapter(wrapped, out / f"adapter-e{h:g}", a.rank, a.alpha,
                         {"epoch": h, "step": step + 1, "rows_into_epoch": seen, "args": vars(a)})
            hrec = {"epoch": h, "step": step + 1, "rows_into_epoch": seen}
            if val_rows:
                hrec["val_loss"] = val_loss(model, val_rows)
            logf.write(json.dumps(hrec) + "\n"); logf.flush()
            log(hrec)
        if a.ckpt_every and ((step + 1) % a.ckpt_every == 0 or step in epoch_end or step in half_end):
            save_ckpt(ckpt, wrapped, opt, sched, step + 1)
        if a.deadline and time.time() > a.deadline:
            log("deadline reached; stopping after step", step)
            break
    return {"steps": step + 1, "windows": len(windows), "resumed_from": start, "train_s": round(time.time() - t_start)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, action="append", help="convert.py rows (jsonl); repeatable")
    ap.add_argument("--smoke-lengths", help="comma-separated token counts: random-token steps, no data")
    ap.add_argument("--smoke-trained", type=int, default=2048, help="trained (labelled) tokens per smoke example")
    ap.add_argument("--smoke-steps", type=int, default=2)
    ap.add_argument("--device", choices=("cuda", "cpu", "single", "auto"), default="cuda",
                    help="cuda: layers over all GPUs (Kaggle 4x L4); single: one GPU, per-layer embeddings and towers on "
                         "the CPU (Colab L4); auto: one GPU with accelerate's CPU offload")
    ap.add_argument("--logit-chunk", type=int, default=LOGIT_CHUNK,
                    help="labelled positions per logits chunk (fp32 logits are chunk x 262k vocabulary: 1024 = 1 GiB)")
    ap.add_argument("--val-data", type=Path, action="append", help="held-out rows: loss before training and per epoch")
    ap.add_argument("--ckpt-every", type=int, default=0, help="steps between resumable checkpoints (<out>/ckpt.pt)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt when it exists")
    ap.add_argument("--gpu-mem-gib", type=int, default=20)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--order", choices=("short-first", "shuffle"), default="short-first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--half-epochs", action="store_true",
                    help="also save <out>/adapter-e<k-0.5>/ halfway through each epoch (by optimizer windows)")
    ap.add_argument("--save-fractions", default="",
                    help="comma-separated fractions of each epoch after which to also save adapter-e<k-1+f>, e.g. 0.25,0.5")
    ap.add_argument("--init", choices=("zero", "random"), default="zero", help="lora_B init; random = serving tests")
    ap.add_argument("--init-from", type=Path, help="adapter dir to continue from (chained sessions)")
    ap.add_argument("--check-numerics", action="store_true")
    ap.add_argument("--deadline", type=float, default=0, help="epoch seconds; stop after the current step")
    ap.add_argument("--parity-rows", type=int, default=0, help="after training: HF loss of N rows, adapter on/off")
    ap.add_argument("--weights", action="store_true",
                    help="RL (training/b/rl.py rows): each row's loss times its 'weight' (advantage; negative pushes the "
                         "rollout's tokens down); rows without a weight count 1 (SFT anchor rows)")
    a = ap.parse_args()
    assert bool(a.data) != bool(a.smoke_lengths), "give --data or --smoke-lengths"
    globals()["LOGIT_CHUNK"] = a.logit_chunk  # example_loss reads the module-level chunk size
    rows, weighted = [], []
    if a.data:  # read and checked before the model loads (minutes on GPU)
        rows = [json.loads(l) for f in a.data for l in f.read_text().splitlines() if l.strip()]
        weighted = [r for r in rows if "weight" in r]
        # an RL row trained as SFT would raise the likelihood of a rollout that lost its group: refuse
        assert a.weights or not weighted, f"{len(weighted)} rows carry an RL weight: train them with --weights"
        for r in rows if a.weights else []:
            r.setdefault("weight", 1.0)
            assert math.isfinite(float(r["weight"])), r.get("id")
    import torch
    import transformers

    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"args": vars(a), "torch": torch.__version__, "transformers": transformers.__version__,
              "cuda": torch.cuda.device_count()}
    model, arch, load_s = load_model(a.model, a.device, a.gpu_mem_gib)
    report.update(arch=arch, load_s=load_s, device_map=sorted({str(v) for v in getattr(model, "hf_device_map", {}).values()}))
    log("loaded", arch, f"{load_s} s", report["device_map"])
    quant_left = sorted({type(m).__name__ for m in model.modules() if hasattr(m, "quantization_scheme")})
    report["modules_with_quantization_scheme"] = quant_left
    if a.check_numerics:
        report["numerics"] = check_numerics(model, a.model)
        log("numerics", report["numerics"])
    wrapped = add_lora(model, a.rank, a.alpha, a.init)
    if a.init_from:
        load_adapter(wrapped, a.init_from)
    report["lora_modules"] = len(wrapped)
    report["lora_params"] = sum(w.lora_A.numel() + w.lora_B.numel() for w in wrapped.values())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW([p for w in wrapped.values() for p in (w.lora_A, w.lora_B)], lr=a.lr, weight_decay=0.0,
                            betas=(0.9, 0.999))
    if a.smoke_lengths:
        report["smoke"] = smoke(model, wrapped, [int(x) for x in a.smoke_lengths.split(",")], a.smoke_trained,
                                a.smoke_steps, opt)
    else:
        report["data"] = {"rows": len(rows), "tokens": sum(r["n_tokens"] for r in rows),
                          "files": [str(f) for f in a.data]}
        if a.weights:
            ws = [float(r["weight"]) for r in rows]
            report["data"]["weights"] = {"weighted_rows": len(weighted), "positive": sum(w > 0 for w in ws),
                                         "negative": sum(w < 0 for w in ws), "zero": sum(w == 0 for w in ws),
                                         "mean": round(sum(ws) / len(ws), 4), "max_abs": round(max(map(abs, ws)), 4)}
        val_rows = [json.loads(l) for f in a.val_data or [] for l in f.read_text().splitlines() if l.strip()]
        if val_rows:
            assert not ({r["instance_id"] for r in val_rows} & {r["instance_id"] for r in rows}), "val tasks in training"
            report["data"]["val"] = {"rows": len(val_rows), "tasks": len({r["instance_id"] for r in val_rows})}
        report["train"] = train(model, wrapped, rows, a, opt, a.out, val_rows)
    save_adapter(wrapped, a.out / "adapter", a.rank, a.alpha, {"args": vars(a), "report": report})
    if a.parity_rows and not a.smoke_lengths:
        try:  # measurement only: a failure here never loses the adapter saved above
            report["parity_hf"] = parity_hf(model, wrapped, parity_pick(rows, a.parity_rows))
            (a.out / "parity_hf.json").write_text(json.dumps(report["parity_hf"], indent=1))
        except Exception as e:  # noqa: BLE001
            report["parity_hf_error"] = f"{type(e).__name__}: {e}"[:600]
            log("parity_hf failed", report["parity_hf_error"])
    report["adapter_bytes"] = (a.out / "adapter" / "adapter_model.safetensors").stat().st_size
    (a.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    log("done", json.dumps({k: v for k, v in report.items() if k != "args"}, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
