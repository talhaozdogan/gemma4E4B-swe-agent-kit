#!/usr/bin/env python3
"""Deterministic check of the agent's skill scripts in scorer-like sandboxes, without a model (dev tasks only).

Phase 1 of the official Evaluator is replaced by a scripted session in the real sandbox (same setup steps as
swegemma's run_agent_sandbox); each skill runs through ADK's own skill executor and the harness's
AdkSandboxCodeExecutor with the scorer's 60 s command limit. The /workspace link is disabled, so this also shows
whether the skills work at concurrency > 1. Per task:
  A  no edit:        check-patch (expect empty-diff FIX), run-tests without targets (expect NO TARGETS),
                     localize with the statement's title (gold file in the top 5?)
  B  gold patch:     run-tests auto targets (expect PASS), check-patch (expect OK); the diff must be unchanged after
  C  gold + mutant:  a `raise RuntimeError` line inserted before the first added statement of the gold patch;
                     run-tests auto targets (FIX = mutant caught); diff unchanged after
Phase 2 then grades the gold patch as usual (sanity). Writes skill_check.jsonl and prints a summary.

    python tools/skill_check.py --data DATA --skills agent/skills --out OUT --task-ids $(cat eval/dev.txt)
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

SCRIPTS = {"run-tests": "scripts/run_tests.py", "check-patch": "scripts/check_patch.py",
           "localize": "scripts/localize.py"}


def mutate(src: str, added: list[str]) -> str | None:
    """Insert `raise RuntimeError("mutant")` before the first added line that is a plain statement."""
    lines = src.split("\n")
    for a in added:
        s = a.strip()
        if not s or s.startswith(("#", "@", "def ", "class ", "else", "elif", "except", "finally", ")", "]", "}",
                                  '"', "'", "async def")):
            continue
        for i, l in enumerate(lines):
            if l == a and i > 0:
                prev = next((p for p in reversed(lines[:i]) if p.strip()), "")
                if prev.rstrip().endswith((",", "(", "[", "{", "\\")):
                    continue
                ind = l[: len(l) - len(l.lstrip())]
                return "\n".join(lines[:i] + [f'{ind}raise RuntimeError("mutant")'] + lines[i:])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--skills", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task-ids", nargs="+", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).parent))
    import scorer_env
    from adk_eval_core.tracing import SessionTrace
    from adk_submission import ModelRegistry
    from google.adk.skills import load_skill_from_dir
    from google.adk.tools.skill_toolset import _SkillScriptCodeExecutor
    from swegemma.config import EvalConfig
    from swegemma.context import SwegemmaContext
    from swegemma.evaluate import Evaluator
    from swegemma.harness import container_setup as cs
    from swegemma.sandbox import AdkSandboxCodeExecutor, sandbox_start, sandbox_stop

    args.out.mkdir(parents=True, exist_ok=True)
    wheels = scorer_env.apply(args.data)
    scorer_env._point_workspace = lambda ws: None  # no /workspace link: skills must find the repo themselves
    assert not Path("/workspace").exists(), "/workspace must not exist for this check"
    skills = {n: load_skill_from_dir(args.skills / n) for n in SCRIPTS}
    config = EvalConfig(
        tasks_path=args.data / "tasks.jsonl", snapshots_dir=args.data / "snapshots", results_dir=args.out,
        submission_dir=args.out, models=ModelRegistry(), sandbox="subprocess", verification_timeout_seconds=300,
        task_ids=args.task_ids, concurrency=args.concurrency, graph_dir=str(args.data / "graphs"),
        embeddings_dir=str(args.data / "embeddings"), wheels_dir=wheels, display_mode="quiet")
    ev = Evaluator(config)
    out = open(args.out / "skill_check.jsonl", "w", buffering=1)

    async def session(task, snapshot_path, task_index, total_tasks, **kw):
        docker = ev.docker
        # scorer_env's own hook (on the class method) sets the task context; this override must do it itself
        token = scorer_env.CURRENT_TASK.set((task.instance_id, task.repo, task.created_at))
        sid = await sandbox_start(docker)
        rec = {"instance_id": task.instance_id}
        try:
            await asyncio.to_thread(cs.setup_container_wheels, docker, sid, config)
            await asyncio.to_thread(cs.extract_snapshot, docker, sid, snapshot_path,
                                    patch_path=kw.get("patch_path"), base_snapshot_path=kw.get("base_snapshot_path"))
            await asyncio.to_thread(cs.setup_git_exclude, docker, sid)
            await asyncio.to_thread(cs.install_editable_package, docker, sid)
            await asyncio.to_thread(cs.install_test_dependencies, docker, sid, task.repo, config=config)
            await asyncio.to_thread(cs.setup_workspace_test_config, docker, sid, repo=task.repo)
            await asyncio.to_thread(cs.setup_baseline_commit, docker, sid, "baseline")
            ctx = SwegemmaContext(docker_manager=docker, container_id=sid, problem_statement=task.problem_statement,
                                  hints_text="", task=task, repo=task.repo, graph_dir=config.graph_dir,
                                  embeddings_dir=config.embeddings_dir, budget=config.budget, harness=config.harness)
            sb = ctx.sandbox
            ex = _SkillScriptCodeExecutor(AdkSandboxCodeExecutor(sandbox=sb, timeout_seconds=60), 60)

            async def skill(name, sargs):
                t = time.time()
                r = await ex.execute_script_async(None, skills[name], SCRIPTS[name], sargs)
                return (r.get("stdout") or "") + (r.get("stderr") or "") + (r.get("error") or ""), round(time.time() - t, 1)

            def sh(cmd):
                return sb.run_command(cmd, timeout=60)

            def diff():
                return sh("git diff HEAD --binary").stdout

            def ran(text):  # run-tests' line trace: "NOT RUN", "h/n", or None when not printed
                if "NOT RUN:" in text:
                    return "NOT RUN"
                m = re.search(r"changed lines run by these tests: (\d+) of (\d+)", text)
                return f"{m[1]}/{m[2]}" if m else None

            def verdict(text):
                m = re.findall(r"VERDICT: (\w+(?: \w+)?)", text)
                return m[-1] if m else ("NO TARGETS" if "NO TARGETS" in text else "?")

            gold_files = re.findall(r"^\+\+\+ b/(\S+)", task.patch, re.M)
            # A: no edit
            t, s = await skill("check-patch", {})
            rec["A_check"] = "empty diff" in t
            t, s = await skill("run-tests", {})
            rec["A_tests"] = verdict(t)
            title = task.problem_statement.split("\n", 1)[0][:200].replace('"', " ")
            t, s = await skill("localize", {"query": title})
            top = [l.split()[-1] for l in t.splitlines() if l.strip() and l.strip()[0].isdigit()][:5] or t.splitlines()[:8]
            rec["A_localize_top5_hit"] = any(g in " ".join(top) for g in gold_files)
            rec["A_localize_s"] = s
            # B: gold patch
            sb.write_file(".gold.diff", task.patch if task.patch.endswith("\n") else task.patch + "\n")  # no final newline in tasks.jsonl
            r = sh("git apply .gold.diff; rc=$?; rm -f .gold.diff; exit $rc")
            rec["B_applied"] = r.exit_code == 0
            if not rec["B_applied"]:
                rec["B_apply_err"] = (r.stderr or r.stdout)[-400:]
            d0 = diff()
            t, s = await skill("run-tests", {})
            rec.update(B_tests=verdict(t), B_tests_s=s, B_intact=diff() == d0, B_ran=ran(t),
                       B_targets=(re.search(r"targets \(auto[^:]*: (.*)", t) or [None, ""])[1].split())
            rec["B_tests_out"] = t[-1500:] if rec["B_tests"] not in ("PASS",) else ""
            t, s = await skill("check-patch", {})
            rec["B_check"] = "OK" if t.rstrip().endswith("OK") else "FIX"
            rec["B_check_out"] = t[-800:] if rec["B_check"] != "OK" else ""
            tp_files = re.findall(r"^\+\+\+ b/(\S+)", task.test_patch or "", re.M)
            rec["B_targets_hit_test_patch_file"] = any(x in tp_files for x in rec["B_targets"])
            # C: gold + mutant
            src_files = [f for f in gold_files if f.endswith(".py")]
            mutated = False
            for f in src_files:
                added = [l[1:] for l in task.patch.split(f"+++ b/{f}", 1)[1].split("\ndiff --git", 1)[0].splitlines()
                         if l.startswith("+") and not l.startswith("+++")]
                cur = sh(f"cat {f}").stdout
                m = mutate(cur, added)
                if m:
                    sb.write_file(f, m)
                    mutated = True
                    break
            rec["C_mutated"] = mutated
            if mutated:
                d1 = diff()
                t, s = await skill("run-tests", {})
                rec.update(C_tests=verdict(t), C_tests_s=s, C_intact=diff() == d1, C_ran=ran(t),
                           C_targets=(re.search(r"targets \(auto[^:]*: (.*)", t) or [None, ""])[1].split())
                rec["C_tests_out"] = t[-1200:] if rec["C_tests"] != "FIX" else ""
                t, s = await skill("check-patch", {})  # run-tests' stamp: FIX on this exact diff must block
                rec["C_check"] = "OK" if t.rstrip().endswith("OK") else "FIX"
            rec["leftover_untracked"] = [l for l in sh("git status --porcelain --untracked-files=all").stdout.splitlines()
                                         if l.startswith("??")]
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
        finally:
            out.write(json.dumps(rec) + "\n")
            await sandbox_stop(docker, sid)
            scorer_env.CURRENT_TASK.reset(token)
        return task.patch, None, SessionTrace()

    ev._run_agent_sandbox = session
    result = asyncio.run(ev.run())
    out.close()
    rows = [json.loads(l) for l in open(args.out / "skill_check.jsonl")]
    n = len(rows)

    def cnt(key, val=True):
        return sum(1 for r in rows if r.get(key) == val)

    print(f"tasks {n} | errors {sum('error' in r for r in rows)} | gold graded {result.resolved}/{result.total}")
    print(f"A no edit: check-patch empty-diff {cnt('A_check')}/{n}, run-tests NO TARGETS {cnt('A_tests', 'NO TARGETS')}/{n}, "
          f"localize gold in top 5 {cnt('A_localize_top5_hit')}/{n}")
    from collections import Counter
    print("B gold: run-tests", dict(Counter(r.get("B_tests") for r in rows)), "| check-patch OK",
          cnt("B_check", "OK"), f"/{n} | diff intact {cnt('B_intact')}/{n} | auto targets include a test_patch file",
          cnt("B_targets_hit_test_patch_file"), f"/{n}")
    m = [r for r in rows if r.get("C_mutated")]
    print(f"C mutant ({len(m)} mutated): run-tests", dict(Counter(r.get("C_tests") for r in m)),
          f"| diff intact {sum(r.get('C_intact', False) for r in m)}/{len(m)} | check-patch FIX after run-tests FIX "
          f"{sum(1 for r in m if r.get('C_tests') == 'FIX' and r.get('C_check') == 'FIX')}/"
          f"{sum(1 for r in m if r.get('C_tests') == 'FIX')}")
    print("B gold line trace:", dict(Counter("NOT RUN" if r.get("B_ran") == "NOT RUN" else "ran" if r.get("B_ran")
                                             else "-" for r in rows)),
          "| C mutants missed (PASS) and flagged NOT RUN:",
          sum(1 for r in m if str(r.get("C_tests", "")).startswith("PASS") and r.get("C_ran") == "NOT RUN"), "/",
          sum(1 for r in m if str(r.get("C_tests", "")).startswith("PASS")))
    secs = [r[k] for r in rows for k in ("B_tests_s", "C_tests_s", "A_localize_s") if k in r]
    print("skill seconds: max", max(secs, default=0), "| over 50 s:", sum(s > 50 for s in secs))
    print("leftover untracked files:", sum(bool(r.get("leftover_untracked")) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
