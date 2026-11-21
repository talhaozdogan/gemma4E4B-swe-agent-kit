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
        line = json.dumps({"t": t0, "latency_s": round(time.time() - t0, 2), "model": model, "tools_sha": sha,
                           "params": {k: kwargs[k] for k in LOGGED_PARAMS if k in kwargs},
                           "messages": messages, "response": resp}, default=plain)
        if secret and secret in line:
            raise RuntimeError("request log would contain the API key; not written")
        with open(out / f"{cur[0] if cur else '_unknown'}.jsonl", "a") as f:
            f.write(line + "\n")
        return resp

    lite_llm.LiteLLMClient.acompletion = logged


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
                   patch_chars=len(res.agent_patch or ""))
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
    t0 = time.time()
    result = asyncio.run(evaluator.run())

    with open(out / "results.jsonl", "w") as f, open(out / "durations.csv", "w") as d:
        d.write("instance_id,minutes,setup_minutes,verify_minutes\n")
        for iid in ids:
            r = rows.get(iid, {})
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

    totals = {k: sum(v[k] for v in drops.values()) for k in
              ("thinking", "thinking_with_call", "text_with_call", "tool_calls", "nudges", "dropped", "submit_errors", "edits",
               "edit_errors", "subagent_calls")}
    totals["tasks_with_drop"] = sum(1 for v in drops.values() if v["dropped"])
    (out / "drops.json").write_text(json.dumps(
        {"totals": totals, "per_task": drops} if args.keep_text else {"totals": totals}, indent=1))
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
    r.add_argument("--teacher-base", help="diagnostic: OpenAI-compatible endpoint that serves the bundle's model alias "
                                          "(key in TEACHER_API_KEY); no vLLM")
    r.add_argument("--teacher-model", default="deepseek-v4-pro")
    r.add_argument("--skip-canaries", action="store_true",
                   help="data without the dev canaries (training pool, validated by gold/empty beforehand); "
                        "check_git runs on the first task instead")
    r.add_argument("--log-requests", action="store_true",
                   help="training data: every LLM request and response per task under OUT/requests/ (teacher runs, "
                        "or student runs on the training pool for DAgger labels)")
    r.add_argument("--replay-plan", type=Path,
                   help="plan B: json {instance_id: {log, inject_at, inject, sleep[, horizon]}} (install_replay); "
                        "without inject: live from the state (RL rollouts); --split pool only")
    args = ap.parse_args()
    assert args.model_path or args.teacher_base, "--model-path (vLLM) or --teacher-base"
    assert not args.log_requests or (args.keep_text and (args.teacher_base or args.split == "pool")), \
        "--log-requests: teacher runs, or student runs on --split pool, with --keep-text (never dev or eval)"
    assert not args.replay_plan or (args.split == "pool" and args.log_requests and not args.teacher_base), \
        "--replay-plan: student runs on --split pool with --log-requests"
    return run_split(args)


if __name__ == "__main__":
    sys.exit(main())
