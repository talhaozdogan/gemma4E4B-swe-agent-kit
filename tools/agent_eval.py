#!/usr/bin/env python3
"""Run an agent bundle on a frozen split the way the scorer does, in scorer-like sandboxes. Kaggle L4x4 only.

The serving config and Evaluator settings are copied from the official Getting Started notebook (cells 4 and 5),
which mirrors setup_vllm_server in the scorer's scripts/inference.py: vLLM TP 4, max_model_len 32768, gemma4 tool
and reasoning parsers, gpu_memory_utilization 0.90, LoRA flags derived from the bundle's adapters/, the bundle's own
eval_config.yaml budgets, ADK compaction/caching, one task at a time. Sandboxes come from tools/scorer_env.py
(canaries checked before the split). Every A/B run uses these settings; change them only as an experiment's one
variable.

The notebook starts the server once (serve()); each split runs in a subprocess that attaches to it (run it with
CUDA_VISIBLE_DEVICES="" so it never opens a CUDA context next to vLLM; --server-info records the real command):

    python agent_eval.py run --bundle B --data D --model-path M --ids eval/dev.txt --split dev --out OUT \
        --deadline <epoch s> [--keep-text]

Writes under OUT: the Evaluator's task_results.jsonl / summary.json, results.jsonl (instance_id, resolved,
duration_min, n_calls, ended_by, patch_bytes, ...), durations.csv (instance_id, minutes = agent loop,
setup_minutes = rest of phase 1, verify_minutes), drops.json (tool calls that look dropped: a thought containing
tool-call markup followed by a continuation nudge), env.json. --keep-text (dev only) keeps the Evaluator's
patches/, test_outputs/ and traces/ (ATIF) plus traces_legacy/ and agent_errors.jsonl; without it they are
deleted after the run, so no task text leaves an eval run (scores only).
"""
import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ALLOWED_MODEL_NAMES = frozenset({
    "gemma-4-31b-it-qat-w4a16-ct", "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct",
})
MODEL_VLLM_EXTRA_ARGS = {
    "gemma-4-12b-it-qat-w4a16-ct": ("--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}'),
}
TOOL_NAMES = ("run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch",
              "get_code_neighbors", "search_similar_code", "get_code_subgraph", "code_analyzer_agent")
CALL_MARKUP = re.compile(r"<\|tool_call>|<tool_call\|>|\bcall:\s*(?:%s)\b" % "|".join(TOOL_NAMES))


def vllm_server(bundle: Path, model_path: Path, gpu_memory_utilization: float = 0.90):
    """The Getting Started notebook's VllmServer for this bundle (not started). gpu_memory_utilization is the
    scorer's 0.90 except for the trainer's parity check (prompt logprobs need ~4 GiB free per GPU)."""
    import torch
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    declared = discover_declared_models(bundle)
    assert len(declared) == 1, f"expected exactly 1 declared model, got {sorted(declared)}"
    model = next(iter(declared))
    assert model in ALLOWED_MODEL_NAMES, model
    adapters = discover_adapters(str(bundle), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    adapter_map = getattr(adapters, "adapters", None) or {}
    ranks = [r for info in adapter_map.values() if (r := getattr(info, "rank", None)) is not None and r > 0]
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    cfg = VllmConfig(
        model=str(model_path), port=8000, host="127.0.0.1", tool_call_parser="gemma4", reasoning_parser="gemma4",
        max_model_len=32768,
        dtype="bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "auto",
        gpu_memory_utilization=gpu_memory_utilization, enable_auto_tool_choice=True, enable_lora=bool(adapter_map),
        max_loras=max(1, len(adapter_map)), max_lora_rank=max(ranks) if ranks else 128,
        scheduler_reserve_full_isl=False, tensor_parallel_size=4 if gpus >= 4 else (2 if gpus >= 2 else 1),
        startup_timeout=60 * 20, extra_args=MODEL_VLLM_EXTRA_ARGS.get(model, ()),
    )
    return VllmServer(cfg, adapter_manifest=adapters), model, adapters


def serve(bundle: Path, model_path: Path, gpu_memory_utilization: float = 0.90):
    """Start the server for this bundle; returns (server, startup seconds, command line)."""
    import litellm

    litellm.drop_params = True
    server, _, _ = vllm_server(bundle, model_path, gpu_memory_utilization)
    t0 = time.time()
    server.start()
    return server, time.time() - t0, server.build_cmd()


HANG_EXIT = 75  # `run` exit code: the model server stopped answering (see _watchdog); run_guarded restarts and reruns
TASK_DIRS = ("requests", "traces", "traces_legacy", "logs", "patches", "test_outputs")
TASK_JSONL = ("task_results.jsonl", "agent_errors.jsonl", "replay.jsonl")


def _proc_table() -> dict:
    """pid -> (ppid, cmdline, rss MiB) for every process this container can see (Linux /proc)."""
    out = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            st = (p / "status").read_text()
            ppid = int(next(l.split()[1] for l in st.splitlines() if l.startswith("PPid:")))
            rss = next((int(l.split()[1]) // 1024 for l in st.splitlines() if l.startswith("VmRSS:")), 0)
            out[int(p.name)] = (ppid, cmd or f"[{(p / 'comm').read_text().strip()}]", rss)
        except (OSError, ValueError, StopIteration):
            continue
    return out


def vllm_procs(table: dict | None = None) -> dict:
    """The vLLM processes: any whose command line names vllm (the API server; workers renamed VLLM::...) and all
    their descendants (multiprocessing children keep a python command line)."""
    table = _proc_table() if table is None else table
    me = os.getpid()
    found = {pid for pid, (_, cmd, _) in table.items() if "vllm" in cmd.lower() and pid != me}
    grew = True
    while grew:
        new = {pid for pid, (pp, _, _) in table.items() if pp in found and pid not in found and pid != me}
        found |= new
        grew = bool(new)
    return {pid: table[pid] for pid in found}


def host_health() -> dict:
    """Host memory and /dev/shm (MiB): what to look at when the model server hangs."""
    out = {}
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}
        out.update(mem_avail=mem.get("MemAvailable"), mem_total=mem.get("MemTotal"), swap_free=mem.get("SwapFree"),
                   shmem=mem.get("Shmem"))
    except (OSError, ValueError, IndexError):
        pass
    try:
        st = os.statvfs("/dev/shm")
        out["shm_free"] = st.f_bavail * st.f_frsize // 2**20
    except OSError:
        pass
    return out


def llm_probe(base: str, model: str, timeout: float) -> str | None:
    """None if the server answers a 1-token chat completion within `timeout` s, else the error."""
    import urllib.request

    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body, {
        "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("LOCAL_API_KEY", "EMPTY")})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            json.loads(r.read())
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:300]


def _snapshot(d: dict) -> dict:
    """A copy of a dict the event loop is still writing (another thread)."""
    for _ in range(50):
        try:
            return {k: dict(v) if isinstance(v, dict) else v for k, v in list(d.items())}
        except RuntimeError:
            time.sleep(0.01)
    return {}


def write_results(out: Path, ids: list, rows: dict, drops: dict, keep_text: bool, hang: set = frozenset()) -> None:
    """results.jsonl, durations.csv, drops.json. Tasks in `hang` (set aside after a server hang) are written as
    skipped with hang: true; run_guarded reruns them."""
    with open(out / "results.jsonl", "w") as f, open(out / "durations.csv", "w") as d:
        d.write("instance_id,minutes,setup_minutes,verify_minutes\n")
        for iid in ids:
            r = rows.get(iid, {})
            if iid in hang:
                f.write(json.dumps({"instance_id": iid, "resolved": False, "skipped": True, "hang": True}) + "\n")
                continue
            if r.get("skipped") or "total_s" not in r:
                f.write(json.dumps({"instance_id": iid, "resolved": False, "skipped": True}) + "\n")
                continue
            p1, ag, tot = r.get("phase1_s", 0.0), r.get("agent_s", 0.0), r["total_s"]
            f.write(json.dumps({"instance_id": iid, "resolved": r["resolved"], "duration_min": round(tot / 60, 3),
                                "agent_min": round(ag / 60, 3), "setup_min": round((p1 - ag) / 60, 3),
                                "verify_min": round((tot - p1) / 60, 3), "n_calls": r["n_calls"],
                                "llm_calls": r.get("llm_calls", 0), "ended_by": r.get("ended_by"),
                                "patch_bytes": r.get("patch_bytes", 0)}) + "\n")
            d.write(f"{iid},{ag / 60:.3f},{(p1 - ag) / 60:.3f},{(tot - p1) / 60:.3f}\n")
    drops = {k: v for k, v in drops.items() if k not in hang}
    totals = {k: sum(v[k] for v in drops.values()) for k in
              ("thinking", "thinking_with_call", "text_with_call", "tool_calls", "nudges", "dropped", "submit_errors", "edits",
               "edit_errors", "subagent_calls")}
    totals["tasks_with_drop"] = sum(1 for v in drops.values() if v["dropped"])
    (out / "drops.json").write_text(json.dumps(
        {"totals": totals, "per_task": drops} if keep_text else {"totals": totals}, indent=1))


def _task_of(name: str) -> str:
    """instance_id of a per-task file: <iid>.<ext> or trace_<iid>.json."""
    return re.sub(r"\.(jsonl|json|log|patch|diff|txt)$", "", name.removeprefix("trace_"))


def set_aside(out: Path, iids: set, dest: Path | None = None) -> int:
    """Move the per-task files of these tasks to dest (default out/_hang) and their lines out of the per-task jsonl
    files, so the run dir holds only runs the hang did not touch. Returns the number of files moved."""
    dest, n = dest or out / "_hang", 0
    for d in TASK_DIRS:
        if (out / d).is_dir():
            for p in sorted((out / d).iterdir()):
                if p.is_file() and _task_of(p.name) in iids:
                    (dest / d).mkdir(parents=True, exist_ok=True)
                    shutil.move(str(p), dest / d / p.name)
                    n += 1
    for name in TASK_JSONL:
        f = out / name
        if f.exists():
            lines = f.read_text().splitlines()
            gone = [l for l in lines if l.strip() and json.loads(l).get("instance_id") in iids]
            if gone:
                dest.mkdir(parents=True, exist_ok=True)
                with open(dest / name, "a") as g:
                    g.write("".join(l + "\n" for l in gone))
                f.write_text("".join(l + "\n" for l in lines if l.strip() and json.loads(l).get("instance_id") not in iids))
    return n


def merge_runs(base: Path, extra: Path) -> dict:
    """Fold a rerun of base's set-aside (hang) tasks, run into `extra`, back into base: one run dir for the
    training tools. Rows of extra replace base's hang rows (a second hang leaves hang rows for the next rerun)."""
    rows = [json.loads(l) for l in (base / "results.jsonl").read_text().splitlines() if l.strip()]
    new = {r["instance_id"]: r for r in map(json.loads, (extra / "results.jsonl").read_text().splitlines()) if r}
    hung = {r["instance_id"] for r in rows if r.get("hang")}
    assert set(new) <= hung, f"rerun has tasks base did not set aside: {sorted(set(new) - hung)[:5]}"
    for d in TASK_DIRS:
        if (extra / d).is_dir():
            (base / d).mkdir(parents=True, exist_ok=True)
            for p in (extra / d).iterdir():
                if p.is_file():
                    shutil.copy2(p, base / d / p.name)
    for name in TASK_JSONL:
        if (extra / name).exists():
            with open(base / name, "a") as f:
                f.write((extra / name).read_text())
    k = 1 + sum(1 for _ in base.glob("hang-r*.json"))
    for name, dst in (("hang.json", f"hang-r{k}.json"), ("health.jsonl", None)):
        if (extra / name).exists():
            if dst:
                shutil.copy2(extra / name, base / dst)
            else:
                with open(base / name, "a") as f:
                    f.write((extra / name).read_text())
    if (extra / "_hang").is_dir():
        shutil.copytree(extra / "_hang", base / "_hang" / f"r{k}", dirs_exist_ok=True)
    rows = [new.get(r["instance_id"], r) for r in rows]
    (base / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(base / "durations.csv", "w") as d:
        d.write("instance_id,minutes,setup_minutes,verify_minutes\n")
        for r in rows:
            if not r.get("skipped"):
                d.write(f"{r['instance_id']},{r['agent_min']:.3f},{r['setup_min']:.3f},{r['verify_min']:.3f}\n")
    if (base / "drops.json").exists() and (extra / "drops.json").exists():
        a, b = json.loads((base / "drops.json").read_text()), json.loads((extra / "drops.json").read_text())
        if "per_task" in a and "per_task" in b:
            per = {**a["per_task"], **b["per_task"]}
            totals = {k2: sum(v[k2] for v in per.values()) for k2 in a["totals"] if k2 != "tasks_with_drop"}
            totals["tasks_with_drop"] = sum(1 for v in per.values() if v["dropped"])
            (base / "drops.json").write_text(json.dumps({"totals": totals, "per_task": per}, indent=1))
        else:
            tot = {k2: a["totals"].get(k2, 0) + b["totals"].get(k2, 0) for k2 in a["totals"]}
            (base / "drops.json").write_text(json.dumps({"totals": tot}, indent=1))
    ran = [r for r in rows if not r.get("skipped")]
    summary = {"total_tasks": len(rows), "resolved": sum(bool(r.get("resolved")) for r in rows),
               "ran": len(ran), "hang_left": sum(bool(r.get("hang")) for r in rows),
               "merged": [str(extra)] + (json.loads((base / "summary.json").read_text()).get("merged", [])
                                         if (base / "summary.json").exists() else [])}
    summary["resolution_rate"] = round(summary["resolved"] / max(1, len(rows)), 4)
    (base / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _hang_exit(wd: dict, out: Path, ids: list, rows: dict, drops: dict, keep_text: bool) -> None:
    """Stop the run after a model-server hang: tasks not finished, or finished after the last good probe without
    submitting, are set aside (files to out/_hang, hang: true in results.jsonl), diagnostics go to out/hang.json,
    and the process exits HANG_EXIT (threads and the event loop die with it; run_guarded kills the process group)."""
    snap = _snapshot(rows)
    hung = {i for i, r in snap.items() if "total_s" in r and r.get("end_t", 0) > wd["last_ok"]
            and r.get("ended_by") != "submitted"}
    hung |= {i for i in ids if "total_s" not in snap.get(i, {}) and not snap.get(i, {}).get("skipped")}
    diag = {"detected": round(time.time()), "last_ok": round(wd["last_ok"]), "errors": wd["errs"][-5:],
            "set_aside": sorted(hung), "vllm_at_start": {str(k): v[1][:120] for k, v in wd["procs0"].items()}}
    try:  # diagnostics never block the exit
        table = _proc_table()
        diag.update(**host_health(), vllm_now={str(k): v[1][:120] for k, v in vllm_procs(table).items()},
                    top_rss=sorted(([v[2], k, v[1][:160]] for k, v in table.items()), reverse=True)[:20])
    except Exception as e:  # noqa: BLE001
        diag["diag_error"] = f"{type(e).__name__}: {e}"
    for name, cmd in (("nvidia_smi", ["nvidia-smi"]), ("dmesg", ["dmesg"])):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            diag[name] = (r.stdout + r.stderr)[-6000:]
        except Exception as e:  # noqa: BLE001
            diag[name] = f"{type(e).__name__}: {e}"
    (out / "hang.json").write_text(json.dumps(diag, indent=1, default=str))
    set_aside(out, hung)
    write_results(out, ids, snap, _snapshot(drops), keep_text, hang=hung)
    if not keep_text:
        for d in (*TASK_DIRS, "_hang"):
            shutil.rmtree(out / d, ignore_errors=True)
    print(f"MODEL SERVER HANG: {wd['bad']} probes failed ({wd['errs'][-1] if wd['errs'] else '?'}); {len(hung)} tasks "
          f"set aside for a rerun; vLLM processes {len(wd['procs0'])} at start, {len(diag.get('vllm_now', {}))} now", flush=True)
    os._exit(HANG_EXIT)


def _probe_once(wd: dict) -> str | None:
    err = None
    if wd["model"] is None:
        try:
            import urllib.request

            with urllib.request.urlopen(wd["url"] + "/v1/models", timeout=20) as r:
                wd["model"] = json.loads(r.read())["data"][0]["id"]
        except Exception as e:  # noqa: BLE001
            err = f"models: {type(e).__name__}: {e}"[:300]
    if wd["model"] is not None:
        err = llm_probe(wd["url"], wd["model"], timeout=wd["timeout"])
    if err is None:
        wd["bad"], wd["last_ok"] = 0, time.time()
    else:
        wd["bad"], wd["errs"] = wd["bad"] + 1, wd["errs"] + [err]
    return err


def _watchdog(wd: dict, out: Path, ids: list, rows: dict, drops: dict, keep_text: bool) -> None:
    """Thread in `run`: every wd['every'] s a 1-token request to the model server, plus host memory and the vLLM
    processes, to out/health.jsonl; after wd['after'] failed probes in a row, _hang_exit (S1, 2026-11-21: the server
    went silent 44 min in and the next 68 tasks each waited out the 8 min cap with 0 LLM calls)."""
    health = open(out / "health.jsonl", "a")
    while True:
        t = time.time()
        err = _probe_once(wd)
        try:  # diagnostics only: a failure here must not stop the probing
            now = vllm_procs()
            snap = _snapshot(rows)
            health.write(json.dumps({"t": round(t), "ok": err is None, "probe_s": round(time.time() - t, 1), "err": err,
                                     **host_health(), "vllm_procs": len(now),
                                     "vllm_lost": sorted(set(wd["procs0"]) - set(now)),
                                     "done": sum(1 for r in snap.values() if "total_s" in r)}) + "\n")
            health.flush()
        except Exception as e:  # noqa: BLE001
            print(f"watchdog diagnostics failed: {type(e).__name__}: {e}", flush=True)
        if wd["bad"] >= wd["after"]:
            with wd["lock"]:
                _hang_exit(wd, out, ids, rows, drops, keep_text)
        time.sleep(max(1.0, wd["every"] - (time.time() - t)))


def watchdog_state(url: str, every: float, after: int) -> dict:
    import threading

    try:
        procs0 = vllm_procs()
    except Exception:  # noqa: BLE001
        procs0 = {}
    return {"url": url, "every": every, "after": after, "timeout": max(10.0, every - 10), "model": None, "bad": 0,
            "last_ok": time.time(), "errs": [], "procs0": procs0, "lock": threading.Lock()}


def _alive(pid: int) -> bool:
    """True while the process runs or exits (a zombie or a reaped pid is not alive; no /proc: False)."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return st[st.rfind(")") + 2:][:1] not in ("Z", "X", "")


def kill_vllm(server=None, wait: float = 180.0) -> dict:
    """Kill the model server and every vLLM process left (a hung engine may ignore SIGTERM; workers can outlive
    the API server), then wait until they are gone, port 8000 is free and the GPUs are nearly empty."""
    import signal
    import socket

    pids = set(vllm_procs())
    if server is not None and getattr(server, "process", None) is not None:
        pids.add(server.process.pid)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    t0, state = time.time(), {}
    while time.time() - t0 < wait:
        with socket.socket() as s:
            port_free = s.connect_ex(("127.0.0.1", 8000)) != 0
        try:
            used = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                   capture_output=True, text=True, timeout=20).stdout.split()]
        except Exception:  # noqa: BLE001
            used = []
        state = {"killed": len(pids), "left": len(vllm_procs()), "dying": sorted(p for p in pids if _alive(p)),
                 "port_free": port_free, "gpu_used_mib": used, "seconds": round(time.time() - t0)}
        if not state["left"] and not state["dying"] and port_free and all(u < 2000 for u in used):
            break
        time.sleep(3)
    if server is not None:
        try:
            server.process.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
    return state


def run_guarded(argv: list, out: Path, ids_file: Path, log: Path, restart, deadline: float, tick=None,
                every: int = 240, max_restarts: int = 2, min_left_s: float = 1200, **popen) -> int:
    """Notebook side of the watchdog: `agent_eval run` (argv without --ids/--out) on ids_file into out. When it
    exits HANG_EXIT, its process group is killed, restart() brings up a fresh model server, and the set-aside tasks
    run again in a sibling dir that is merged into out (at most max_restarts times, and only with min_left_s before
    the deadline). tick(run_dir, p) runs every `every` s (health lines, canaries; it may raise). Returns the last
    exit code: 0, or HANG_EXIT when hang rows are left (they stay skipped; the output is still complete)."""
    import signal

    def one(ids: Path, o: Path, lg: Path) -> int:
        p = subprocess.Popen(argv + ["--ids", str(ids), "--out", str(o)], stdout=open(lg, "w"), stderr=subprocess.STDOUT,
                             start_new_session=True, **popen)
        try:
            while p.poll() is None:
                for _ in range(every):
                    if p.poll() is not None:
                        break
                    time.sleep(1)
                if tick is not None:
                    tick(o, p)
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)  # sandboxes and test runs left behind by an os._exit
            except (ProcessLookupError, PermissionError):
                pass
        p.wait()
        return p.returncode

    rc = one(ids_file, out, log)
    k = 0
    while rc == HANG_EXIT:
        left = [r["instance_id"] for r in map(json.loads, (out / "results.jsonl").read_text().splitlines()) if r.get("hang")]
        print(f"model server hang: {len(left)} tasks set aside (restart {k + 1} of at most {max_restarts})", flush=True)
        if k >= max_restarts or time.time() > deadline - min_left_s or not left:
            print("no rerun: restarts used up or too close to the deadline; hang rows stay skipped", flush=True)
            break
        k += 1
        try:
            restart()
        except Exception as e:  # noqa: BLE001  (an exception here would skip the notebook's output cell)
            print(f"restart failed ({type(e).__name__}: {e}); hang rows stay skipped", flush=True)
            break
        o = out.parent / f"{out.name}-r{k}"
        ids_k = out.parent / f"{out.name}-r{k}-ids.txt"
        ids_k.write_text("".join(i + "\n" for i in left))
        rc = one(ids_k, o, log.with_name(f"{log.stem}-r{k}{log.suffix}"))
        if rc not in (0, HANG_EXIT):
            print(f"rerun {k} exited {rc}; not merged", flush=True)
            return rc
        print("merged rerun", k, json.dumps(merge_runs(out, o)), flush=True)
        shutil.rmtree(o, ignore_errors=True)
    return rc


def scan_trace(trace) -> dict:
    """Thoughts or texts with tool-call markup, nudges, and which nudges followed a thought with markup."""
    entries = list(getattr(trace, "entries", []) or [])
    out = {"thinking": 0, "thinking_with_call": 0, "text_with_call": 0, "tool_calls": 0, "nudges": 0,
           "dropped": 0, "drop_at": [], "submit_errors": 0, "edits": 0, "edit_errors": 0, "subagent_calls": 0}
    pending = None  # (tool calls so far, elapsed s) of the last thought with markup, until a tool call clears it
    for e in entries:
        t, content = e.event_type, e.content or ""
        if t == "thinking":
            out["thinking"] += 1
            if CALL_MARKUP.search(content):
                out["thinking_with_call"] += 1
                pending = (out["tool_calls"], round(e.elapsed, 1))
        elif t in ("text", "final") and CALL_MARKUP.search(content):
            out["text_with_call"] += 1
        elif t == "tool_call":
            out["tool_calls"] += 1
            pending = None
            if e.tool_name == "edit_file":
                out["edits"] += 1
            elif "agent" in (e.tool_name or ""):
                out["subagent_calls"] += 1
        elif t == "tool_response" and e.tool_name == "submit_patch" and '"status": "error"' in (e.tool_result or ""):
            out["submit_errors"] += 1
        elif t == "tool_response" and e.tool_name == "edit_file" and '"status": "error"' in (e.tool_result or ""):
            out["edit_errors"] += 1
        elif t == "continuation_nudge":
            out["nudges"] += 1
            if pending is not None:
                out["dropped"] += 1
                out["drop_at"].append({"after_tool_calls": pending[0], "elapsed_s": pending[1]})
                pending = None
    return out


def ended_by(context, agent_error: str | None) -> str:
    if context is not None and getattr(context, "patch_submitted", False):
        return "submitted"
    err = (agent_error or "").lower()
    for key, label in (("session timeout", "time_cap"), ("tool call budget", "call_cap"), ("turns", "turn_cap"),
                       ("timed out", "time_cap"), ("sandbox execution error", "sandbox_error"),
                       ("without calling submit_patch", "no_submit")):
        if key in err:
            return label
    return "unsubmitted_diff" if not err else "other"


LOGGED_PARAMS = ("temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "reasoning_effort", "thinking",
                 "tool_choice", "parallel_tool_calls", "seed", "extra_body")  # never api_key, api_base or headers


def log_llm_requests(out: Path, task_var, secret: str | None) -> None:
    """Training data: every LLM call ADK makes (agent, sub-agents, compaction summaries) as one JSON line in
    out/<instance_id>.jsonl: the exact messages sent (after compaction), a hash of the tool schemas (saved once as
    tools-<sha12>.json), the sampling params and the full response. ATIF traces miss the compaction summaries and
    ranges (fastapi_13713 compacted 3 times, 0 compaction entries), so the context each call saw comes from here."""
    import hashlib
    from google.adk.models import lite_llm

    out.mkdir(parents=True, exist_ok=True)
    orig = lite_llm.LiteLLMClient.acompletion

    def plain(o):
        return o.model_dump() if hasattr(o, "model_dump") else dict(o) if hasattr(o, "keys") else str(o)

    async def logged(self, model, messages, tools, **kwargs):
        t0 = time.time()
        resp = await orig(self, model, messages, tools, **kwargs)
        cur = task_var.get()
        tools_json = json.dumps(tools or [], default=plain, sort_keys=True)
        sha = hashlib.sha256(tools_json.encode()).hexdigest()[:12]
        if not (out / f"tools-{sha}.json").exists():
            (out / f"tools-{sha}.json").write_text(tools_json)
        rec = {"t": t0, "latency_s": round(time.time() - t0, 2), "model": model, "tools_sha": sha,
               "params": {k: kwargs[k] for k in LOGGED_PARAMS if k in kwargs},
               "messages": messages, "response": resp}
        if cur and cur[0] in HINTED and _is_main(tools):  # the model saw the hint; these messages are without it
            rec["hinted"] = True
        line = json.dumps(rec, default=plain)
        if secret and secret in line:
            raise RuntimeError("request log would contain the API key; not written")
        with open(out / f"{cur[0] if cur else '_unknown'}.jsonl", "a") as f:
            f.write(line + "\n")
        return resp

    lite_llm.LiteLLMClient.acompletion = logged


HINT_HEADER = "\n\n## Guidance for this task\n"
HINTED: dict = {}  # instance_id -> hint text (install_hints); log_llm_requests marks those calls "hinted"


def _is_main(tools) -> bool:
    """The main agent's calls are the ones whose tools include submit_patch (sub-agents and compaction have none)."""
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else getattr(t, "function", None)
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        if name == "submit_patch":
            return True
    return False


def with_hint(messages: list, hint: str) -> list:
    """A copy of the request with the hint appended to the system message (ADK rebuilds the system message from the
    bundle's instruction on every call, so the hint stays through compactions). ADK's own list is not changed."""
    msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "system":
            c = m.get("content")
            if isinstance(c, list):
                m["content"] = [*c, {"type": "text", "text": HINT_HEADER + hint}]
            else:
                m["content"] = str(c or "") + HINT_HEADER + hint
            return msgs
    return [{"role": "system", "content": HINT_HEADER.lstrip() + hint}, *msgs]


def install_hints(hints_file: Path, task_var, out: Path) -> None:
    """Hinted re-runs (training/b/hints.py): every main-agent call of a task with a hint goes to the model with the
    hint appended to its system message; sub-agent and compaction calls are unchanged. Installed before
    log_llm_requests, so the request logs hold the hint-free messages ADK built (the training context) next to the
    response the model gave with the hint. Per task, the number of hinted calls goes to out/hints.jsonl."""
    from google.adk.models import lite_llm

    HINTED.update(json.loads(hints_file.read_text()))
    counts: dict = {}
    orig = lite_llm.LiteLLMClient.acompletion

    async def hinted(self, model, messages, tools, **kwargs):
        cur = task_var.get()
        iid = cur[0] if cur else None
        if iid in HINTED and _is_main(tools):
            messages = with_hint(messages, HINTED[iid])
            counts[iid] = counts.get(iid, 0) + 1
            if counts[iid] == 1:
                with open(out / "hints.jsonl", "a") as f:
                    f.write(json.dumps({"instance_id": iid, "first_call_t": time.time()}) + "\n")
        return await orig(self, model, messages, tools, **kwargs)

    lite_llm.LiteLLMClient.acompletion = hinted


def _replay_norm(s: str) -> str:
    """Volatile parts of tool output (timings, temp paths, ids) do not count as divergence."""
    for rx, rep in ((r"/tmp/[^\s\"'\\]+", "/tmp/X"), (r"0x[0-9a-fA-F]+", "0xH"), (r"\b[0-9a-f]{8,}\b", "H"),
                    (r"\d+(\.\d+)?", "N")):
        s = re.sub(rx, rep, s)
    return " ".join(s.split())


def _replay_view(m: dict) -> tuple:
    c = m.get("content")
    if isinstance(c, list):
        c = "".join(p.get("text") or "" for p in c if isinstance(p, dict))
    calls = [((tc.get("function") or {}).get("name"), (tc.get("function") or {}).get("arguments"))
             for tc in m.get("tool_calls") or []]
    return m.get("role"), _replay_norm(str(c or "")), json.dumps(calls, sort_keys=True, default=str)


def replay_diff(messages: list, tools_sha: str, rec: dict, min_ratio: float = 0.9) -> str | None:
    """Why a live request no longer matches the recorded one (None: same state). Roles and tool calls must match
    exactly; message text after _replay_norm must be >= min_ratio similar (non-deterministic outputs)."""
    import difflib

    if tools_sha != rec["tools_sha"]:
        return "tool schemas differ"
    a, b = [_replay_view(m) for m in messages], [_replay_view(m) for m in rec["messages"]]
    if len(a) != len(b):
        return f"{len(a)} messages vs {len(b)} recorded"
    for i, (x, y) in enumerate(zip(a, b)):
        if x[0] != y[0] or x[2] != y[2]:
            return f"message {i}: role or tool calls differ"
        if x[1] != y[1]:
            s, t = (x[1][:6000] + x[1][-3000:], y[1][:6000] + y[1][-3000:]) if max(len(x[1]), len(y[1])) > 9000 \
                else (x[1], y[1])
            r = difflib.SequenceMatcher(None, s, t, autojunk=False).ratio()
            if r < min_ratio:
                return f"message {i}: text {r:.2f} similar"
    return None


def install_replay(plan_file: Path, task_var, out: Path) -> None:
    """Plan B (training/b): for each planned task, ADK's first LLM calls get the recorded S1 responses (all calls in
    recorded order: main agent, sub-agents, compaction), each only if the live request still matches the recorded
    one (replay_diff); the call at inject_at gets the planned step-k response (E4B's own corrected turn); every
    later call goes to the live model. Tools run for real, so the sandbox reaches the recorded state. On divergence
    the task gets a closing text answer for every further call (no patch; excluded from training). Status lines go
    to out/replay.jsonl. Installed before log_llm_requests, so request logs show what ADK received.
    Phase 2 (RL rollouts): a plan without "inject" goes live at inject_at (the live model acts from the recorded
    state; status "live"); "horizon" H > 0 lets the main agent (the calls whose tools include submit_patch) make H
    live calls from the state, then every further call gets a closing text answer (status "horizon"), so the run
    ends and the harness grades the working tree as it is."""
    import hashlib
    import litellm
    from google.adk.models import lite_llm

    plan = json.loads(plan_file.read_text())
    state = {}
    orig = lite_llm.LiteLLMClient.acompletion

    def plain(o):
        return o.model_dump() if hasattr(o, "model_dump") else dict(o) if hasattr(o, "keys") else str(o)

    def note(iid, **kw):
        with open(out / "replay.jsonl", "a") as f:
            f.write(json.dumps({"instance_id": iid, "t": round(time.time(), 2), **kw}) + "\n")

    def closing(rec_resp: dict, text: str = "Replay diverged; stopping.") -> "litellm.ModelResponse":
        d = json.loads(json.dumps(rec_resp, default=str))
        d["choices"] = [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]
        return litellm.ModelResponse(**d)

    def is_main(tools) -> bool:
        return any(((plain(t) if not isinstance(t, dict) else t).get("function") or {}).get("name") == "submit_patch"
                   for t in tools or [])

    async def replay(self, model, messages, tools, **kwargs):
        cur = task_var.get()
        iid = cur[0] if cur else None
        p = plan.get(iid)
        if not p:
            return await orig(self, model, messages, tools, **kwargs)
        st = state.get(iid)
        if st is None:
            calls = sorted((json.loads(l) for l in Path(p["log"]).read_text().splitlines()), key=lambda c: c["t"])
            st = state[iid] = {"i": 0, "calls": calls, "status": "replaying"}
        i = st["i"]
        st["i"] += 1
        if st["status"] == "diverged":
            return closing(st["calls"][0]["response"])
        if st["status"] == "horizon":
            return closing(st["calls"][0]["response"], "Step budget reached; stopping.")
        if st["status"] == "live":
            if p.get("horizon") and is_main(tools):
                if st["live_main"] >= p["horizon"]:
                    st["status"] = "horizon"
                    note(iid, status="horizon", call=i, live_main=st["live_main"])
                    return closing(st["calls"][0]["response"], "Step budget reached; stopping.")
                st["live_main"] += 1
            return await orig(self, model, messages, tools, **kwargs)
        rec = st["calls"][i] if i < len(st["calls"]) else None
        msgs = json.loads(json.dumps(messages, default=plain))
        sha = hashlib.sha256(json.dumps(tools or [], default=plain, sort_keys=True).encode()).hexdigest()[:12]
        why = "past the recorded calls" if rec is None else replay_diff(msgs, sha, rec)
        if why:
            st["status"] = "diverged"
            note(iid, status="diverged", call=i, why=why)
            return closing(st["calls"][0]["response"])
        if i < p["inject_at"]:
            if p.get("sleep"):  # the recorded model time, so the continuation gets the budget the original had left
                await asyncio.sleep(min(float(rec.get("latency_s") or 0), 120.0))
            return litellm.ModelResponse(**rec["response"])
        st["status"], st["live_main"] = "live", 1  # the call at inject_at is the state's main call
        if p.get("inject") is None:  # RL: the live model acts from the recorded state
            note(iid, status="live", call=i, source=p.get("source"))
            return await orig(self, model, messages, tools, **kwargs)
        note(iid, status="injected", call=i, source=p.get("source"))
        return litellm.ModelResponse(**p["inject"])

    lite_llm.LiteLLMClient.acompletion = replay


def run_split(args) -> int:
    teacher_key = os.environ.pop("TEACHER_API_KEY", None)  # out of the environment before any sandbox starts
    sys.path.insert(0, str(Path(__file__).parent))
    import scorer_env
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    import litellm
    import yaml

    litellm.drop_params = True
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ids = [l.strip() for l in args.ids.read_text().splitlines() if l.strip() and not l.startswith("#")]

    if "skills:" in (args.bundle / "agent.yaml").read_text():
        # Skill scripts run from a temp dir inside the task's sandbox (`cd <workspace> && python3 wrapper`); without the
        # /workspace link (disabled below at every concurrency) they must find the repo through $PWD (find_repo in
        # agent/skills/*/scripts, checked on the dev tasks by tools/skill_check.py at concurrency 4).
        blind = [str(p.relative_to(args.bundle)) for p in (args.bundle / "skills").rglob("*.py")
                 if "/workspace" in p.read_text() and 'os.environ.get("PWD")' not in p.read_text()]
        if blind:
            raise SystemExit(f"skill scripts must find the repo via $PWD, not only /workspace: {blind}")
    wheels = scorer_env.apply(args.data)
    canaries = [] if args.skip_canaries else scorer_env.CANARIES  # training-pool data has no dev canaries
    scorer_env.prepare(args.data, sorted(set(ids) | set(canaries)))
    env = scorer_env.run_env()
    scorer_env.check_git(args.data, *([ids[0]] if args.skip_canaries else []))
    if canaries:
        scorer_env.check_canaries(args.data, wheels, out / "canaries", canaries)
    # No /workspace link at any concurrency. swegemma's file tools resolve Path('/workspace'). At concurrency > 1 a
    # link that follows the latest exec sends read_file and edit_file into another task's sandbox (screen-1031 lost
    # its first session to this). At concurrency 1 it breaks every read: the resolved path
    # /tmp/swegemma_sandbox_<id>/workspace/<f> starts with /tmp/, which SubprocessManager.copy_from maps into the
    # sandbox's own tmp dir ("Source path ... not found in sandbox"; e015-dev v1, 48/48 read_file calls failed).
    # Without the link, '/workspace' stays literal and each sandbox maps it to its own workspace, as before dd1d160.
    # The real scorer (Docker) has a real /workspace.
    scorer_env._point_workspace = lambda ws: None
    link = Path("/workspace")
    if link.is_symlink():
        link.unlink()
    assert Path("/workspace").resolve() == Path("/workspace") and not link.exists(), "/workspace must not exist"
    print(f"concurrency {args.concurrency}: /workspace link disabled", flush=True)

    if args.teacher_base:  # diagnostic only: the bundle's model alias served by an OpenAI-compatible teacher endpoint
        from adk_submission import ModelRegistry
        from adk_submission.discovery import discover_declared_models
        from adk_submission.resolvers.generation import install_litellm_reasoning_patch
        from google.adk.models.lite_llm import LiteLlm

        declared = discover_declared_models(args.bundle)
        assert len(declared) == 1, sorted(declared)
        model, adapters = next(iter(declared)), None
        install_litellm_reasoning_patch()
        models = ModelRegistry()
        models.register(model, LiteLlm(model=f"openai/{args.teacher_model}", api_base=args.teacher_base,
                                       api_key=teacher_key))
        server = None
        if args.log_requests:
            log_llm_requests(out / "requests", scorer_env.CURRENT_TASK, teacher_key)
    else:
        server, model, adapters = vllm_server(args.bundle, args.model_path)
        models = server.create_model_registry(aliases=[model], model_prefix="openai/",
                                              api_key=os.environ.get("LOCAL_API_KEY", "EMPTY"))
        if args.replay_plan:  # plan B: recorded S1 calls up to the judged step, then E4B's corrected turn, then live
            install_replay(args.replay_plan, scorer_env.CURRENT_TASK, out)
        if args.hints:  # hinted re-runs: the hint in the system message; the logs keep the hint-free request
            install_hints(args.hints, scorer_env.CURRENT_TASK, out)
        if args.log_requests:  # DAgger: the student's own states, for teacher labels (training/dagger/label.py)
            log_llm_requests(out / "requests", scorer_env.CURRENT_TASK, None)
    ec_file = next((c for n in ("eval_config.yaml", "eval_config.yml") if (c := args.bundle / n).is_file()), None)
    raw = (yaml.safe_load(ec_file.read_text()) or {}) if ec_file else {}
    ev = raw.get("evaluation", raw)
    turns_raw = ev.get("max_turns", ev.get("max_llm_calls"))
    budget = {"timeout_seconds": int(ev.get("timeout_seconds", 300)),
              "verification_timeout_seconds": int(ev.get("verification_timeout_seconds", 300)),
              "max_tool_calls": int(ev.get("max_tool_calls", 100)),
              "max_time_minutes": float(ev.get("max_time_minutes", 60.0)),
              "max_turns": int(turns_raw) if turns_raw is not None else None}
    if args.time_scale != 1.0:  # screening at concurrency > 1: calls are slower, so the same cap binds earlier
        assert args.concurrency > 1 or args.teacher_base, "--time-scale is for concurrency > 1 screening only"
        budget["max_time_minutes"] = round(budget["max_time_minutes"] * args.time_scale, 2)
        print(f"max_time_minutes scaled x{args.time_scale} -> {budget['max_time_minutes']}", flush=True)
    limits, gen = build_submission_limits()
    config = EvalConfig(
        tasks_path=args.data / "tasks.jsonl", snapshots_dir=args.data / "snapshots", results_dir=out,
        submission_dir=args.bundle, models=models, sandbox="subprocess", **budget,
        limits=limits, generation_constraints=gen, adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                        token_threshold=14336, event_retention_size=5),
        graph_dir=str(args.data / "graphs"), embeddings_dir=str(args.data / "embeddings"), wheels_dir=wheels,
        task_ids=ids, concurrency=args.concurrency, verbose=False, display_mode="quiet",
    )
    (out / "env.json").write_text(json.dumps({
        **env, "split": args.split, "n_tasks": len(ids), "bundle": str(args.bundle), "model": model,
        "model_path": str(args.model_path), "budget": budget,
        "server": json.loads(args.server_info.read_text()) if args.server_info else
        ({"teacher_model": args.teacher_model} if server is None else {"vllm_cmd": server.build_cmd()}),
        "concurrency": args.concurrency, "deadline_epoch": args.deadline, "argv": sys.argv,
    }, indent=1))

    evaluator = Evaluator(config)
    rows, drops = {}, {}
    run_agent, evaluate_task = evaluator._run_agent_sandbox, evaluator.evaluate_task

    async def timed_agent(task, snapshot_path, task_index, total_tasks, **kwargs):
        t0 = time.time()
        patch, err, trace = await run_agent(task, snapshot_path, task_index, total_tasks, **kwargs)
        ctx = kwargs.get("context")
        row = rows.setdefault(task.instance_id, {})
        row.update(phase1_s=time.time() - t0, agent_s=getattr(ctx, "agent_elapsed_seconds", None) or 0.0,
                   llm_calls=getattr(ctx, "llm_calls_used", 0), ended_by=ended_by(ctx, err),
                   patch_bytes=len((patch or "").encode()))
        drops[task.instance_id] = scan_trace(trace)
        if args.keep_text:  # the Evaluator itself writes patches/ and test_outputs/
            with open(out / "agent_errors.jsonl", "a") as f:
                f.write(json.dumps({"instance_id": task.instance_id, "error": err}) + "\n")
            if trace is not None:
                trace.save(out / "traces_legacy" / f"{task.instance_id}.json", format="legacy")
        return patch, err, trace

    async def guarded_task(task, task_index=1, total_tasks=1, **kwargs):
        from swegemma.models import TaskResult

        if time.time() > args.deadline:
            rows.setdefault(task.instance_id, {}).update(skipped=True)
            return TaskResult(instance_id=task.instance_id, repo=task.repo, resolved=False, agent_patch="",
                              test_output="", test_exit_code=-1, duration_seconds=0.0,
                              error="skipped: session time guard", task_index=task_index)
        t0 = time.time()
        res = await evaluate_task(task, task_index=task_index, total_tasks=total_tasks, **kwargs)
        row = rows.setdefault(task.instance_id, {})
        row.update(total_s=time.time() - t0, resolved=bool(res.resolved), n_calls=res.tool_calls or 0,
                   patch_chars=len(res.agent_patch or ""), end_t=time.time())
        print(f"[{task_index}/{total_tasks}] {task.instance_id} resolved={res.resolved} "
              f"{row['total_s'] / 60:.1f} min {row.get('ended_by')}", flush=True)
        # An environment fault (e.g. git refusing the workspace) makes every submit fail; E001 run 1 lost 6 h to it.
        if len(drops) == 3 and all(v["submit_errors"] for v in drops.values()):
            raise SystemExit(f"FATAL: submit_patch failed in each of the first 3 tasks ({list(drops)}); "
                             "check the sandbox, not the model")
        done = [r for r in rows.values() if "patch_chars" in r]
        if len(done) == 8 and not any(r["patch_chars"] for r in done):
            raise SystemExit("FATAL: none of the first 8 tasks produced a patch (E001/E002: most do); "
                             "check the sandbox, not the model")
        return res

    evaluator._run_agent_sandbox = timed_agent
    evaluator.evaluate_task = guarded_task
    wd = None
    if server is not None and args.watchdog_s > 0:
        import threading

        wd = watchdog_state(f"http://{server.config.host}:{server.config.port}", float(args.watchdog_s), args.hang_after)
        threading.Thread(target=_watchdog, daemon=True, args=(wd, out, ids, rows, drops, args.keep_text)).start()
    t0 = time.time()
    result = asyncio.run(evaluator.run())

    if wd is not None and wd["bad"]:  # the run ended inside a failing streak: hung tasks may have ended as time_cap
        with wd["lock"]:
            if _probe_once(wd) is not None:
                _hang_exit(wd, out, ids, rows, drops, args.keep_text)
    write_results(out, ids, rows, drops, args.keep_text)
    totals = json.loads((out / "drops.json").read_text())["totals"]
    if not args.keep_text:  # eval: scores only, no task text leaves the run
        for d in ("traces", "patches", "test_outputs", "logs"):
            shutil.rmtree(out / d, ignore_errors=True)
    skipped = sum(1 for r in rows.values() if r.get("skipped"))
    print(f"{args.split}: resolved {result.resolved}/{len(ids)} in {(time.time() - t0) / 60:.0f} min, "
          f"skipped by time guard {skipped}; drops {totals}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bundle", type=Path, required=True)
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--model-path", type=Path)
    r.add_argument("--ids", type=Path, required=True, help="eval/dev.txt or eval/eval.txt")
    r.add_argument("--split", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--deadline", type=float, default=float("inf"), help="epoch s; later tasks are skipped")
    r.add_argument("--keep-text", action="store_true", help="dev only: keep patches and traces")
    r.add_argument("--concurrency", type=int, default=1,
                   help="1 = scorer-like (timings valid for /budget-check); >1 = screening only (skills must find the repo via $PWD)")
    r.add_argument("--time-scale", type=float, default=1.0,
                   help="concurrency > 1 only: multiply the bundle's max_time_minutes (same for every arm)")
    r.add_argument("--server-info", type=Path, help="json from the notebook that started vLLM (cmd, startup, versions)")
    r.add_argument("--watchdog-s", type=int, default=60,
                   help="vLLM runs: probe the model server every N s (health.jsonl); 0 = off")
    r.add_argument("--hang-after", type=int, default=3,
                   help=f"failed probes in a row that stop the run with exit {HANG_EXIT} (run_guarded reruns)")
    r.add_argument("--teacher-base", help="diagnostic: OpenAI-compatible endpoint that serves the bundle's model alias "
                                          "(key in TEACHER_API_KEY); no vLLM")
    r.add_argument("--teacher-model", default="deepseek-v4-pro")
    r.add_argument("--skip-canaries", action="store_true",
                   help="data without the dev canaries (training pool, validated by gold/empty beforehand); "
                        "check_git runs on the first task instead")
    r.add_argument("--log-requests", action="store_true",
                   help="training data: every LLM request and response per task under OUT/requests/ (teacher runs, "
                        "or student runs on the training pool for DAgger labels)")
    r.add_argument("--hints", type=Path,
                   help="hinted re-runs: json {instance_id: hint}; the hint is appended to the main agent's system "
                        "message on every call (install_hints); --split pool with --log-requests only")
    r.add_argument("--replay-plan", type=Path,
                   help="plan B: json {instance_id: {log, inject_at, inject, sleep[, horizon]}} (install_replay); "
                        "without inject: live from the state (RL rollouts); --split pool only")
    args = ap.parse_args()
    assert args.model_path or args.teacher_base, "--model-path (vLLM) or --teacher-base"
    assert not args.log_requests or (args.keep_text and (args.teacher_base or args.split == "pool")), \
        "--log-requests: teacher runs, or student runs on --split pool, with --keep-text (never dev or eval)"
    assert not args.replay_plan or (args.split == "pool" and args.log_requests and not args.teacher_base), \
        "--replay-plan: student runs on --split pool with --log-requests"
    assert not args.hints or (args.split == "pool" and args.log_requests and not args.teacher_base
                              and not args.replay_plan), "--hints: student runs on --split pool with --log-requests"
    return run_split(args)


if __name__ == "__main__":
    sys.exit(main())
