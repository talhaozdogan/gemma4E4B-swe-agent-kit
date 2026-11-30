#!/usr/bin/env python3
"""E031: E030's flow mock on the E031 bundle. The gates get exactly the tools their yaml declares (no submit_patch) and
follow their own step 5 (call submit_patch only if their instructions say so). Mode `early`: run_1 finishes normally and
gate_2 sees 44 tool calls left, so it finishes early; gate_3 is locked; only the finalizer submits.
    .venv/bin/python -I experiments/E031-step4-freeze/checks/nested_flow_mock.py [early]   -> ALL OK

E030 model-free flow mock (user 2026-11-30): the whole task on a temp git repo with the real ADK 1.36.1, the
harness's real plugins (EventDisplayPlugin feeding SwegemmaContext.handle_adk_event, ModelRetryPlugin,
ToolErrorPlugin), the harness's real budget counter (SwegemmaContext.check_budget), the scorer's compaction config on
the App, and the E030 bundle's own prompts and skill scripts (run as test_skills.py runs them: copied to a temp dir,
$PWD = the repo). Only the model is scripted:
- each gate follows its prompt: get_status -> gate_k.py -> on START the run_k tool with the request text found in its
  own instructions -> on an error result crashed_k.py -> DONE; the finalizer runs select_best.py, then submit_patch;
- run_1 reads the layout, runs pytest (fails), asks the analyzer, fixes (FIX_A), runs pytest (passes), then its next
  model call overflows;
- run_2 checks the workspace, asks the analyzer (whose 2nd call overflows), fixes (FIX_B), runs pytest, runs
  check-patch, ends with a summary;
- run_3 makes run_1's change (FIX_A) and ends with a summary.
Every run response reports 20,000 prompt tokens, past the scorer's 14,336 compaction point.
    .venv/bin/python -I experiments/E030-x3-nested/checks/nested_flow_mock.py   -> ALL OK"""
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import AsyncGenerator

HERE = Path(__file__).resolve().parents[1]
BUNDLE = HERE / "bundle"
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import test_skills as T  # noqa: E402  (make_repo, run, edit, diff, cand, final, FIX_A, FIX_B)
from make_bundle import trigger  # noqa: E402

import litellm  # noqa: E402
from google.adk.agents import LlmAgent, SequentialAgent  # noqa: E402
from google.adk.apps.app import App, EventsCompactionConfig  # noqa: E402
from google.adk.flows.llm_flows import compaction as adk_compaction  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.adk.tools import FunctionTool  # noqa: E402
from google.adk.tools.agent_tool import AgentTool  # noqa: E402
from google.genai import types  # noqa: E402
from adk_eval_core.plugins.display_plugin import EventDisplayPlugin  # noqa: E402
from adk_eval_core.plugins.retry_plugin import ModelRetryPlugin  # noqa: E402
from swegemma.context import SwegemmaContext  # noqa: E402
from swegemma.harness.agent_runner import ToolErrorPlugin  # noqa: E402

REPO = T.make_repo()
CTX = SwegemmaContext(max_tool_calls=180, max_time_minutes=10)
REQS = []      # every model request: (agent, system text, user texts, all text)
TOOLLOG = []   # every tool call: (agent, tool, args, workspace diff at call time, .pytest_cache present)
COMPACTION = []  # (agent, compaction config set?) for each model call that went through the compaction step
SUBMITS = []
EARLY = "early" in sys.argv[1:]  # E031 mode: gate_2 finishes early
SUBMITTERS = []  # E031: which agent called submit_patch
GATE_OUT = []  # E031: (gate, script output)


def ws_state():
    return T.diff(REPO), any(REPO.rglob(".pytest_cache"))


# ---------------------------------------------------------------- tools (counted like budget_gated harness tools)
def counted(name, agent_of, fn):
    def wrapper(**kw):
        err = CTX.check_budget()
        if err:
            return json.loads(err)
        d, pc = ws_state()
        TOOLLOG.append((agent_of(), name, kw, d, pc))
        if name == "submit_patch":
            SUBMITTERS.append(agent_of())
        out = fn(**kw)
        if EARLY and name == "get_status" and agent_of() == "gate_2":
            out = dict(out, tool_calls_remaining=44)  # E031 early mode: too few calls left for run_2
        if name == "run_skill_script" and agent_of().startswith("gate_"):
            GATE_OUT.append((agent_of(), out.get("stdout", "")))
        return out
    return wrapper


CURRENT = {"agent": None}


def get_status() -> dict:
    """Task budget so far."""
    return {"tool_calls_remaining": 180 - CTX.tool_calls_used, "agent_elapsed_seconds": round(CTX.agent_elapsed_seconds, 1)}


def run_skill_script(skill_name: str, file_path: str, args: dict | None = None) -> dict:
    """Run a skill script of the bundle as ADK does."""
    out = T.run(REPO, skill_name, file_path.split("/")[-1], **(args or {}))
    return {"status": "ok", "stdout": out}


def run_command(command: str) -> dict:
    """Run a shell command in the repository."""
    r = subprocess.run(command.replace("/workspace", str(REPO)), shell=True, cwd=REPO, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin:" + str(Path(sys.executable).parent), "PYTHONDONTWRITEBYTECODE": "1"})
    return {"status": "ok", "stdout": (r.stdout + r.stderr)[-3000:], "exit_code": r.returncode}


def edit_file(filepath: str, old_string: str, new_string: str) -> dict:
    """Replace text in a file."""
    T.edit(REPO, filepath, old_string, new_string)
    return {"status": "ok", "filepath": filepath}


def read_file(path: str) -> dict:
    """Read a file."""
    return {"status": "ok", "content": (REPO / path).read_text()[:2000]}


def submit_patch() -> dict:
    """Submit the workspace diff."""
    SUBMITS.append(T.diff(REPO))
    return {"status": "ok", "patch_size": len(SUBMITS[-1])}


def tool(name, fn, agent):
    w = counted(name, lambda: agent, fn)
    w.__name__, w.__doc__ = fn.__name__, fn.__doc__
    w.__annotations__ = fn.__annotations__
    import inspect
    w.__signature__ = inspect.signature(fn)
    return FunctionTool(w)


# ---------------------------------------------------------------- scripted models
def fcall(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def texts(req):
    out = []
    for c in req.contents:
        for p in c.parts or []:
            if p.text:
                out.append((c.role, p.text))
            if p.function_response:
                out.append((c.role, json.dumps(p.function_response.response, default=str)))
    return out


def last_response(req):
    for c in reversed(req.contents):
        for p in c.parts or []:
            if p.function_response:
                return p.function_response.name, p.function_response.response
    return None, None


class Scripted(BaseLlm):
    agent: str = ""
    steps: list = []
    i: int = 0

    def decide(self, req):
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        return step

    async def generate_content_async(self, llm_request, stream=False) -> AsyncGenerator[LlmResponse, None]:
        si = llm_request.config.system_instruction if llm_request.config else ""
        si = si if isinstance(si, str) else str(si)
        tx = texts(llm_request)
        REQS.append((self.agent, si, [t for r, t in tx if r == "user"], si + "\n".join(t for _, t in tx)))
        step = self.decide(llm_request)
        if step == "OVERFLOW":
            raise litellm.ContextWindowExceededError(message="This model's maximum context length is 32768 tokens.",
                                                     model=self.model, llm_provider="openai")
        part = step if isinstance(step, types.Part) else types.Part(text=step)
        big = self.agent.startswith("run_")
        yield LlmResponse(content=types.Content(role="model", parts=[part]),
                          usage_metadata=types.GenerateContentResponseUsageMetadata(
                              prompt_token_count=20000 if big else 500, candidates_token_count=50, total_token_count=20050 if big else 550))


class GatePolicy(Scripted):
    k: int = 1

    def decide(self, req):
        name, resp = last_response(req)
        si = req.config.system_instruction if isinstance(req.config.system_instruction, str) else str(req.config.system_instruction)
        if name is None:
            return fcall("get_status")
        if name == "get_status":
            return fcall("run_skill_script", skill_name="x3-runner", file_path=f"scripts/gate_{self.k}.py",
                         args={"calls_remaining": resp["tool_calls_remaining"], "elapsed_s": resp["agent_elapsed_seconds"]})
        if name == "run_skill_script":
            out = resp.get("stdout", "")
            if any(l.startswith("START") for l in out.splitlines()):
                req_text = re.search(r"exactly this text and nothing else:\n(.+)", si).group(1)
                return fcall(f"run_{self.k}", request=req_text)
            if out.startswith(("SUBMIT", "FINISHED_EARLY", "FINAL_LOCKED")):
                # E031: follow the gate's own step 5 (E030's said call submit_patch; E031's says reply DONE)
                step5 = next(l for l in si.splitlines() if l.startswith("5. "))
                return fcall("submit_patch") if "call submit_patch" in step5 else "DONE"
            return "DONE"
        if name == f"run_{self.k}":
            if resp.get("status") == "error" and resp.get("error_type"):
                return fcall("run_skill_script", skill_name="x3-runner", file_path=f"scripts/crashed_{self.k}.py",
                             args={"error_type": resp["error_type"]})
            return "DONE"
        return "DONE"


class FinalizerPolicy(Scripted):
    def decide(self, req):
        name, _ = last_response(req)
        if name is None:
            return fcall("run_skill_script", skill_name="x3-runner", file_path="scripts/select_best.py")
        if name == "run_skill_script":
            return fcall("submit_patch")
        return "DONE"


PYTEST = f"{sys.executable} -m pytest -q tests/test_ops.py"
RUN_STEPS = {
    1: [fcall("run_command", command="cat /workspace/.git/x3_layout.txt"), fcall("run_command", command=PYTEST),
        fcall("code_analyzer_agent", request="Where is safe_div defined?"), fcall("edit_file", filepath="calc/ops.py",
        old_string=T.FIX_A[0], new_string=T.FIX_A[1]), fcall("run_command", command=PYTEST), "OVERFLOW"],
    2: [fcall("run_command", command="git status --porcelain"), fcall("code_analyzer_agent", request="Where is safe_div used?"),
        fcall("edit_file", filepath="calc/ops.py", old_string=T.FIX_B[0], new_string=T.FIX_B[1]),
        fcall("run_command", command=PYTEST), fcall("run_skill_script", skill_name="check-patch", file_path="scripts/check_patch.py"),
        "SUMMARY-OF-RUN-2: safe_div returns None for b == 0."],
    3: [fcall("run_command", command="git status --porcelain"), fcall("edit_file", filepath="calc/ops.py",
        old_string=T.FIX_A[0], new_string=T.FIX_A[1]), "SUMMARY-OF-RUN-3: added the zero check."],
}
if EARLY:  # E031 early mode: run_1 finishes normally with FIX_A
    RUN_STEPS[1] = [fcall("run_command", command="cat /workspace/.git/x3_layout.txt"), fcall("edit_file", filepath="calc/ops.py",
                    old_string=T.FIX_A[0], new_string=T.FIX_A[1]), fcall("run_command", command=PYTEST), "SUMMARY-OF-RUN-1: fixed."]
ANA_STEPS = {1: [fcall("read_file", path="calc/ops.py"), "ANALYSIS-1: calc/ops.py safe_div"],
             2: [fcall("read_file", path="calc/ops.py"), "OVERFLOW"]}


def build():
    text = lambda p: (BUNDLE / "prompts" / p).read_text()
    gates = []
    for k in (1, 2, 3):
        ana = LlmAgent(name="code_analyzer_agent", description="Analyzes repository source files.", instruction=text("analyzer.md"),
                       model=Scripted(model="scripted", agent=f"analyzer_in_run_{k}", steps=ANA_STEPS.get(k, ["none"])),
                       tools=[tool("read_file", read_file, f"analyzer_in_run_{k}")])
        run = LlmAgent(name=f"run_{k}", description="One independent rollout of the E019 agent.", instruction=text("run.md"),
                       include_contents="none", model=Scripted(model="scripted", agent=f"run_{k}", steps=RUN_STEPS[k]),
                       tools=[tool(n, f, f"run_{k}") for n, f in (("run_command", run_command), ("edit_file", edit_file),
                              ("get_status", get_status), ("run_skill_script", run_skill_script))] + [AgentTool(ana, skip_summarization=False)])
        # E031: the gate gets the plain tools its yaml declares (plus run_skill_script from its skill) and its run tool
        gy = (BUNDLE / "sub_agents" / f"gate_{k}.yaml").read_text()
        plain = [l.strip()[2:] for l in gy.split("tools:\n", 1)[1].split("skills:", 1)[0].splitlines()
                 if l.startswith("  - ") and ":" not in l]
        funcs = {"get_status": get_status, "submit_patch": submit_patch}
        gates.append(LlmAgent(name=f"gate_{k}", description="gate", instruction=text(f"gate_{k}.md"), include_contents="none",
                              model=GatePolicy(model="scripted", agent=f"gate_{k}", k=k),
                              tools=[tool(n, funcs[n], f"gate_{k}") for n in plain] + [tool("run_skill_script", run_skill_script, f"gate_{k}")]
                              + [AgentTool(run, skip_summarization=False)]))
    fin = LlmAgent(name="finalizer", description="finalizer", instruction=text("finalizer.md"), include_contents="none",
                   model=FinalizerPolicy(model="scripted", agent="finalizer"),
                   tools=[tool(n, f, "finalizer") for n, f in (("run_skill_script", run_skill_script), ("submit_patch", submit_patch))])
    return SequentialAgent(name="e019x3_runner", sub_agents=gates + [fin])


async def main_async():
    orig = adk_compaction.CompactionRequestProcessor.run_async

    async def spy(self, invocation_context, llm_request):
        COMPACTION.append((invocation_context.agent.name, invocation_context.events_compaction_config is not None))
        async for e in orig(self, invocation_context, llm_request):
            yield e
    adk_compaction.CompactionRequestProcessor.run_async = spy
    CTX.start_agent_session()
    app = App(name="swegemma_eval", root_agent=build(),
              plugins=[EventDisplayPlugin(trace_callback=lambda e: CTX.handle_adk_event(e)), ModelRetryPlugin(), ToolErrorPlugin()],
              events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336,
                                                              event_retention_size=5))
    rn = Runner(app=app, session_service=InMemorySessionService())
    s = await rn.session_service.create_session(app_name="swegemma_eval", user_id="eval_user",
                                                state={"problem_description": "ISSUE-42: safe_div(1, 0) must return None."})
    root_events = []
    async for e in rn.run_async(user_id="eval_user", session_id=s.id,
                                new_message=types.Content(role="user", parts=[types.Part(text="HARNESS-FIRST-MESSAGE")])):
        root_events.append(e)
    s = await rn.session_service.get_session(app_name="swegemma_eval", user_id="eval_user", session_id=s.id)
    return root_events, s


async def control_flat() -> int:
    """The E029 layout for comparison: a run as a direct sub-agent of the root App (scorer compaction config)."""
    class Summ(Scripted):
        def decide(self, req):
            if not req.config.tools:  # the compaction summarizer's request carries no tools
                return "SUMMARY"
            return super().decide(req)
    run = LlmAgent(name="run_1", description="flat", instruction="x", include_contents="none",
                   model=Summ(model="scripted", agent="run_flat", steps=[fcall("get_status")] * 5 + ["done"]),
                   tools=[FunctionTool(get_status)])
    app = App(name="swegemma_eval", root_agent=SequentialAgent(name="root", sub_agents=[run]), plugins=[ToolErrorPlugin()],
              events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336,
                                                              event_retention_size=5))
    rn = Runner(app=app, session_service=InMemorySessionService())
    s = await rn.session_service.create_session(app_name="swegemma_eval", user_id="eval_user", state={})
    async for _ in rn.run_async(user_id="eval_user", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
        pass
    s = await rn.session_service.get_session(app_name="swegemma_eval", user_id="eval_user", session_id=s.id)
    return sum(1 for e in s.events if getattr(e.actions, "compaction", None))


def main_early() -> int:
    """E031 early mode: gate_2 has 44 tool calls left -> FINISHED_EARLY; gate_3 FINAL_LOCKED; the finalizer submits."""
    root_events, sess = asyncio.run(main_async())
    check = T.check
    by = lambda a: [r for r in REQS if r[0] == a]
    outs = dict((g, o) for g, o in GATE_OUT)
    check("E031 early: gates declare no submit_patch", all("submit_patch" not in (BUNDLE / "sub_agents" / f"gate_{k}.yaml").read_text() for k in (1, 2, 3)))
    check("E031 early: gate_2 output FINISHED_EARLY (44 tool calls left), no submit_patch named",
          outs.get("gate_2", "").startswith("FINISHED_EARLY") and "44 tool calls left" in outs["gate_2"] and "submit_patch" not in outs["gate_2"], outs)
    check("E031 early: gate_3 output FINAL_LOCKED, no submit_patch named",
          outs.get("gate_3", "").startswith("FINAL_LOCKED") and "submit_patch" not in outs["gate_3"], outs)
    check("E031 early: run_2 and run_3 never started", not by("run_2") and not by("run_3"))
    check("E031 early: exactly one submit, by the finalizer, of run_1's change (FIX_A)",
          SUBMITTERS == ["finalizer"] and len(SUBMITS) == 1 and "if b == 0" in SUBMITS[0], (SUBMITTERS, SUBMITS))
    check("E031 early: every gate ended with DONE text", all(any(e.author == f"gate_{k}" and e.content and e.content.parts
          and any((p.text or "").strip() == "DONE" for p in e.content.parts) for e in sess.events) for k in (1, 2, 3)))
    check("E031 early: no tool error anywhere (no gate called a tool it lacks)",
          not any("not found" in x[3] and "Available tools" in x[3] for x in REQS))
    print(f"model requests {len(REQS)}, tool calls {len(TOOLLOG)}, submits {SUBMITTERS}")
    print("ALL OK" if not T.FAILED else f"{len(T.FAILED)} FAILED: {T.FAILED}")
    return 1 if T.FAILED else 0


def main() -> int:
    if EARLY:
        return main_early()
    root_events, sess = asyncio.run(main_async())
    check = T.check
    by = lambda a: [r for r in REQS if r[0] == a]
    for k in (1, 2, 3):
        r = by(f"run_{k}")
        check(f"run_{k}: first request's only user message is the fixed request text", r and r[0][2] == [trigger(f"run_{k}")], r[0][2] if r else None)
        check(f"run_{k}: issue text in its instructions, harness first message never shown", r and "ISSUE-42" in r[0][1]
              and not any("HARNESS-FIRST-MESSAGE" in x[3] for x in r))
    check("run_2 and run_3 never see another run's output (analysis, summaries, error)",
          not any(m in x[3] for x in by("run_2") + by("run_3") for m in ("ANALYSIS-1", "SUMMARY-OF-RUN-2"))
          and not any("SUMMARY-OF-RUN-2" in x[3] for x in by("run_3")))
    check("gates never see a run's summary in a later gate (gate_3 sees no SUMMARY-OF-RUN-2)",
          not any("SUMMARY-OF-RUN-2" in x[3] for x in by("gate_3") + by("finalizer")))
    calls = [(a, n) for a, n, *_ in TOOLLOG]
    check("two levels: run_1 asked the analyzer, the analyzer read a file, run_1 went on (edit + pytest after it)",
          ("analyzer_in_run_1", "read_file") in calls and len(by("run_1")) == 6, [c for c in calls if c[0] in ("run_1", "analyzer_in_run_1")])
    check("analyzer overflow inside run_2 comes back to run_2 as a tool error and run_2 goes on",
          any("ContextWindowExceededError" in x[3] for x in by("run_2")) and ("run_2", "edit_file") in calls)
    g1 = by("gate_1")
    check("run_1 overflow comes back to gate_1 as a tool error; gate_1 calls crashed_1.py; the task goes on",
          any('"error_type": "ContextWindowExceededError"' in x[3] for x in g1) and
          any(n == "run_skill_script" and "crashed_1.py" in json.dumps(kw) for a, n, kw, *_ in TOOLLOG if a == "gate_1")
          and by("gate_2"), [x[3][-300:] for x in g1[-2:]])
    st = json.loads((T.sdir(REPO) / "state.json").read_text())
    check("crash flagged before the next gate's record and reset", [e["kind"] for e in st["events"]].index("crashed")
          < [i for i, e in enumerate(st["events"]) if e["kind"] == "recorded" and e["run"] == "run_1"][0], st["events"])
    c1, c2, c3 = (T.cand(REPO, k) for k in (1, 2, 3))
    g2first = next(t for t in TOOLLOG if t[0] == "gate_2")
    check("when gate_2 starts, run_1's change and its .pytest_cache are still in the workspace (the reset has work to do)",
          "if b == 0" in g2first[3] and g2first[4], g2first)
    check("cand_1: crashed, not finished, not clean, its change (FIX_A) recorded",
          c1["crashed"] and not c1["finished"] and not c1["clean"] and c1["error_type"] == "ContextWindowExceededError"
          and "if b == 0" in (T.sdir(REPO) / "cand_1.diff").read_text(), c1)
    first2 = next(t for t in TOOLLOG if t[0] == "run_2")
    first3 = next(t for t in TOOLLOG if t[0] == "run_3")
    check("run_2 starts on the original code: no change, no .pytest_cache (run_1 left both)", first2[3] == "" and not first2[4], first2)
    check("run_3 starts on the original code", first3[3] == "" and not first3[4], first3)
    check("cand_2 and cand_3 finished; cand_3 has run_1's change", c2["finished"] and not c2["crashed"] and c3["finished"]
          and c3["norm"] == c1["norm"], (c2, c3))
    f = T.final(REPO)
    check("select_best: crashed cand_1 kept out of the group (with it, cand_1 + cand_3 would win as 2), cand_2 wins",
          f["winner"] == 2 and f["group_size"] == 1 and "crashed cand_1 not used" in f["note"] and f["crashed"] == [1], f)
    check("E031: no gate called submit_patch; the finalizer submitted once", SUBMITTERS == ["finalizer"], SUBMITTERS)
    check("E031: no gate script output names submit_patch", not any("submit_patch" in o for _, o in GATE_OUT), GATE_OUT)
    check("submitted patch = cand_2's change, submitted once", len(SUBMITS) == 1 and "if b else None" in SUBMITS[0]
          and "if b == 0" not in SUBMITS[0], SUBMITS)
    check("each gate ran its own run tool once (from the root session)", [
        sum(1 for e in sess.events if e.author == f"gate_{k}" and any(fc.name == f"run_{k}" for fc in e.get_function_calls()))
        for k in (1, 2, 3)] == [1, 1, 1])
    comp = {}
    for a, on in COMPACTION:
        comp.setdefault(a, set()).add(on)
    check("compaction step: on for gates and the finalizer (root session), off inside every run and analyzer",
          all(comp.get(a) == {True} for a in ("gate_1", "gate_2", "gate_3", "finalizer"))
          and all(comp.get(a) == {False} for a in ("run_1", "run_2", "run_3", "code_analyzer_agent")), comp)
    check("no compaction happened anywhere although every run response reported 20,000 prompt tokens",
          not any(getattr(e.actions, "compaction", None) for e in sess.events))
    check("root session holds only gate and finalizer events (and the user message)",
          {e.author for e in sess.events} <= {"user", "gate_1", "gate_2", "gate_3", "finalizer"}, {e.author for e in sess.events})
    check("turn counter = model responses, nested ones included (the two overflowed requests not counted)",
          CTX.llm_calls_used == len(REQS) - 2, (CTX.llm_calls_used, len(REQS)))
    check("tool counter = every harness-style tool call at all three levels", CTX.tool_calls_used == len(TOOLLOG), (CTX.tool_calls_used, len(TOOLLOG)))
    flat = asyncio.run(control_flat())
    check("control: the same 20,000-token responses in a flat chain (run as a sub-agent of the root) do trigger the "
          "scorer's compaction", flat > 0, flat)
    print(f"model requests {len(REQS)}, tool calls {len(TOOLLOG)}, harness counters: tool_calls_used {CTX.tool_calls_used}, "
          f"llm_calls_used {CTX.llm_calls_used}")
    print("ALL OK" if not T.FAILED else f"{len(T.FAILED)} FAILED: {T.FAILED}")
    return 1 if T.FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
