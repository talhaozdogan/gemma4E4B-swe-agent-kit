#!/usr/bin/env python3
"""E030: render the first model request (turn 0) of E030's nested run_1, E029's run_1 and plain E019 for one pool
task, with the real compiled bundles (official compile_submission, real harness tools and plugins), and print every
difference. E030's run_1 is taken from gate_1's tool list (the AgentTool the bundle compiles) and started exactly as
ADK's AgentTool starts it: its own Runner and session (no App, so no compaction), the parent's plugins, a copy of the
session state, and the gate's request text as the user message.

No model is called: LiteLLM's acompletion is replaced by a recorder that stops the agent at its first request.
E019 gets the harness's first message as the scorer would send it (taken from E019's saved pool request for the
task, its time line set to the scorer's 5.0 minutes). run_1 gets what it gets in the chain: its instructions and
gate_1's START reply (taken from E028's saved run_1 request; the gates are unchanged in E029).

    .venv/bin/python experiments/E030-x3-nested/check_turn0.py <E019 requests dir> <E028 requests dir> [task]
"""
import asyncio
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E019_REQ, E028_REQ = Path(sys.argv[1]), Path(sys.argv[2])
TASK = sys.argv[3] if len(sys.argv) > 3 else "redis__redis-py-3264"


class Stop(Exception):
    pass


CAPTURED = {}


def install_recorder():
    from google.adk.models import lite_llm

    async def rec(self, model, messages, tools, **kwargs):
        CAPTURED["req"] = {"model": model, "messages": json.loads(json.dumps(messages, default=str)),
                           "tools": json.loads(json.dumps(tools or [], default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o))),
                           "params": {k: v for k, v in kwargs.items() if k not in ("api_key", "api_base", "headers")}}
        raise Stop()
    lite_llm.LiteLLMClient.acompletion = rec


def compile_bundle(bundle: Path):
    from adk_submission import compile_submission, validate_directory
    from swegemma.cli import _build_cli_model_registry
    from swegemma.config import build_submission_limits
    from swegemma.context import SwegemmaContext
    limits, gen = build_submission_limits()
    validate_directory(bundle, limits=limits)
    return compile_submission(submission_dir=bundle, tool_registry=SwegemmaContext().create_tools(),
                              model_registry=_build_cli_model_registry(submission_dir=bundle, models_yaml_path=None),
                              limits=limits, generation_constraints=gen)


def runner_for(root):
    from google.adk.apps.app import App, EventsCompactionConfig
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from adk_eval_core.plugins.retry_plugin import ModelRetryPlugin
    from swegemma.harness.agent_runner import ToolErrorPlugin
    app = App(name="swegemma_eval", root_agent=root, plugins=[ModelRetryPlugin(), ToolErrorPlugin()],
              events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                              token_threshold=14336, event_retention_size=5))
    return Runner(app=app, session_service=InMemorySessionService())


def saved_first(path: Path, pred):
    for line in path.open():
        r = json.loads(line)
        if pred(r):
            return r
    raise SystemExit(f"no matching request in {path}")


def text_of(m):
    c = m.get("content")
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in (c or []) if isinstance(p, dict))


def flat(req):
    """What the model reads, in order: each message as '[role]' + its text."""
    return "\n".join(f"[{m['role']}]\n{text_of(m)}" for m in req["messages"])


async def render_e019(harness_msg, problem):
    from google.genai import types
    root = compile_bundle(ROOT / "experiments/E019-verify-tests/bundle")
    rn = runner_for(root)
    s = await rn.session_service.create_session(app_name="swegemma_eval", user_id="eval_user",
                                                state={"problem_description": problem})
    try:
        async for _ in rn.run_async(user_id="eval_user", session_id=s.id,
                                    new_message=types.Content(role="user", parts=[types.Part(text=harness_msg)])):
            pass
    except Stop:
        pass
    return CAPTURED.pop("req")


async def render_run1(harness_msg, problem, gate_text):
    """E029's run_1 in the flat chain (unchanged from E029's check_turn0.py)."""
    from google.adk.events.event import Event
    from google.adk.agents.run_config import RunConfig
    from google.genai import types
    root = compile_bundle(HERE.parent / "E029-x3-parity" / "bundle")
    run1 = next(a for a in root.sub_agents if a.name == "run_1")
    rn = runner_for(root)
    s = await rn.session_service.create_session(app_name="swegemma_eval", user_id="eval_user",
                                                state={"problem_description": problem})
    inv = "e-render"
    await rn.session_service.append_event(s, Event(author="user", invocation_id=inv, content=types.Content(
        role="user", parts=[types.Part(text=harness_msg)])))
    await rn.session_service.append_event(s, Event(author="gate_1", invocation_id=inv, content=types.Content(
        role="model", parts=[types.Part(text=gate_text)])))
    ctx = rn._new_invocation_context(s, invocation_id=inv, run_config=RunConfig())
    try:
        async for _ in run1.run_async(ctx):
            pass
    except Stop:
        pass
    return CAPTURED.pop("req")


NESTED = {}


async def render_nested_run1(problem):
    """E030's run_1 as gate_1's nested tool: what AgentTool.run_async does (google/adk/tools/agent_tool.py)."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools.agent_tool import AgentTool
    from google.genai import types
    from adk_eval_core.plugins.retry_plugin import ModelRetryPlugin
    from swegemma.harness.agent_runner import ToolErrorPlugin
    sys.path.insert(0, str(HERE))
    from make_bundle import trigger
    root = compile_bundle(HERE / "bundle")
    NESTED["root"] = [a.name for a in root.sub_agents]
    for g in root.sub_agents[:3]:
        ats = [t for t in g.tools if isinstance(t, AgentTool)]
        run = ats[0].agent if ats else None
        inner = [t for t in (run.tools if run else []) if isinstance(t, AgentTool)]
        NESTED[g.name] = {"run_tool": [(t.name, t.skip_summarization) for t in ats],
                          "run_max_output": run.generate_content_config.max_output_tokens if run else None,
                          "run_thinking": run.generate_content_config.thinking_config.thinking_budget if run else None,
                          "run_temperature": run.generate_content_config.temperature if run else None,
                          "analyzer_tool": [(t.name, t.skip_summarization) for t in inner],
                          "analyzer_max_output": inner[0].agent.generate_content_config.max_output_tokens if inner else None,
                          "gate_include_contents": g.include_contents, "run_include_contents": run.include_contents if run else None}
    run1 = next(t for t in root.sub_agents[0].tools if isinstance(t, AgentTool)).agent
    rn = Runner(app_name="swegemma_eval", agent=run1, session_service=InMemorySessionService(),
                plugins=[ModelRetryPlugin(), ToolErrorPlugin()])
    s = await rn.session_service.create_session(app_name="swegemma_eval", user_id="eval_user",
                                                state={"problem_description": problem})
    try:
        async for _ in rn.run_async(user_id="eval_user", session_id=s.id,
                                    new_message=types.Content(role="user", parts=[types.Part.from_text(text=trigger("run_1"))])):
            pass
    except Stop:
        pass
    return CAPTURED.pop("req")


def tool_names(req):
    return [(t.get("function") or {}).get("name") for t in req["tools"]]


def main() -> int:
    install_recorder()
    e019_saved = saved_first(E019_REQ / f"{TASK}.jsonl", lambda r: True)
    pool_msg = text_of(next(m for m in e019_saved["messages"] if m["role"] == "user"))
    assert pool_msg.count("- Time allowance: 8.0 minutes") == 1
    harness_msg = pool_msg.replace("- Time allowance: 8.0 minutes", "- Time allowance: 5.0 minutes")
    a, b = harness_msg.find("Problem Statement:\n") + len("Problem Statement:\n"), harness_msg.find("\n\n## Task Budget")
    problem = harness_msg[a:b]
    e028_run1 = saved_first(E028_REQ / f"{TASK}.jsonl", lambda r: r["tools_sha"] == "4e9cbd8d5033")
    gate_part = text_of(e028_run1["messages"][1])
    assert gate_part.startswith("For context:[gate_1] said: "), gate_part[:60]
    gate_text = gate_part[len("For context:[gate_1] said: "):]

    e019 = asyncio.run(render_e019(harness_msg, problem))
    e029 = asyncio.run(render_run1(harness_msg, problem, gate_text))
    run1 = asyncio.run(render_nested_run1(problem))
    print("compiled tree: root", NESTED["root"])
    for g in ("gate_1", "gate_2", "gate_3"):
        print(f"   {g}: {NESTED[g]}")
    print("\n### E029 run_1 -> E030 nested run_1 (what the model reads)")
    for line in difflib.unified_diff(flat(e029).splitlines(), flat(run1).splitlines(), "E029 run_1", "E030 run_1", n=1, lineterm=""):
        print(line[:400])
    print("tools identical to E029 run_1:", json.dumps(e029["tools"], sort_keys=True) == json.dumps(run1["tools"], sort_keys=True))
    for k in sorted(set(e029["params"]) | set(run1["params"])):
        va, vb = e029["params"].get(k), run1["params"].get(k)
        print(f"{'  same' if va == vb else 'DIFFERS'} {k}: E029 {va} | E030 {vb}")

    print("=" * 100)
    print(f"turn-0 render, task {TASK} (scorer view: E019's time line 5.0 minutes)")
    print("=" * 100)
    # renderer check: local E019 render vs E019's saved pool request (time line aside)
    saved_flat = flat(e019_saved).replace("- Time allowance: 8.0 minutes", "- Time allowance: 5.0 minutes")
    print("renderer check: local E019 render == E019's saved pool request (messages):", flat(e019) == saved_flat)
    saved_tools = json.loads((E019_REQ / f"tools-{e019_saved['tools_sha']}.json").read_text())
    print("renderer check: local E019 tools == saved pool tools:", json.dumps(e019["tools"], sort_keys=True) == json.dumps(saved_tools, sort_keys=True))
    print("\n### messages: E019 has", [m["role"] for m in e019["messages"]], "| E030 run_1 has", [m["role"] for m in run1["messages"]])
    print("\n### unified diff of what the model reads (E019 -> E030 run_1), system and user messages in order")
    for line in difflib.unified_diff(flat(e019).splitlines(), flat(run1).splitlines(), "E019", "E030 run_1", n=1, lineterm=""):
        print(line[:400])
    print("\n### tools")
    ta, tb = tool_names(e019), tool_names(run1)
    print("E019:", ta); print("E030 run_1:", tb)
    print("only E019:", [t for t in ta if t not in tb], "| only E030 run_1:", [t for t in tb if t not in ta])
    da = {(t.get("function") or {}).get("name"): t for t in e019["tools"]}
    db = {(t.get("function") or {}).get("name"): t for t in run1["tools"]}
    for n in sorted(set(da) & set(db)):
        if json.dumps(da[n], sort_keys=True) != json.dumps(db[n], sort_keys=True):
            print(f"schema differs: {n}")
            for line in difflib.unified_diff(json.dumps(da[n], indent=1, sort_keys=True).splitlines(),
                                             json.dumps(db[n], indent=1, sort_keys=True).splitlines(), lineterm="", n=0):
                print("   ", line[:300])
    print("\n### request parameters")
    for k in sorted(set(e019["params"]) | set(run1["params"])):
        va, vb = e019["params"].get(k), run1["params"].get(k)
        print(f"{'  same' if va == vb else 'DIFFERS'} {k}: E019 {va} | E030 run_1 {vb}")
    print("model:", e019["model"], "|", run1["model"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
