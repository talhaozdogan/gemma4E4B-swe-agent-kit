"""Model-free mock of two-level nesting (gate -> run tool -> code_analyzer tool) with the real ADK 1.36.1, the
harness's real plugins (EventDisplayPlugin feeding SwegemmaContext.handle_adk_event, ModelRetryPlugin,
ToolErrorPlugin) and the harness's real budget counter (SwegemmaContext.check_budget). A scripted model replaces vLLM.
Scenarios: A normal; B the analyzer overflows; C the run overflows; D a run tries more calls than a per-run limit."""
import asyncio, json, sys
from typing import Any, AsyncGenerator
import litellm
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.apps.app import App, EventsCompactionConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.adk.tools.agent_tool import AgentTool
from google.genai import types
from adk_eval_core.plugins.display_plugin import EventDisplayPlugin
from adk_eval_core.plugins.retry_plugin import ModelRetryPlugin
from swegemma.context import SwegemmaContext
from swegemma.harness.agent_runner import ToolErrorPlugin

LOG = []
class Scripted(BaseLlm):
    steps: list = []
    i: int = 0
    async def generate_content_async(self, llm_request, stream=False) -> AsyncGenerator[LlmResponse, None]:
        si = llm_request.config.system_instruction if llm_request.config else None
        si = si if isinstance(si, str) else str(si)
        users = [p.text for c in llm_request.contents if c.role == "user" for p in (c.parts or []) if p.text]
        LOG.append({"model": self.model, "n_contents": len(llm_request.contents), "first_user": users[0][:80] if users else None,
                    "has_issue": "ISSUE-TEXT-42" in si, "fn_responses": [str(p.function_response.response)[:90] for c in llm_request.contents
                                                                         for p in (c.parts or []) if p.function_response]})
        step = self.steps[min(self.i, len(self.steps) - 1)]; self.i += 1
        if step == "OVERFLOW":
            raise litellm.ContextWindowExceededError(message="This model's maximum context length is 32768 tokens.", model=self.model, llm_provider="openai")
        if isinstance(step, tuple):
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=step[0], args=step[1]))]))
        else:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=step)]))

def build(ctx, run_steps, ana_steps, gate2=True):
    def work(note: str) -> dict:
        """A stand-in for a harness tool: counts against the task budget like budget_gated tools do."""
        err = ctx.check_budget()
        return json.loads(err) if err else {"status": "ok", "note": note, "tool_calls_used": ctx.tool_calls_used}
    def run_cfg(tool_context=None) -> dict:
        return {}
    wt = FunctionTool(work)
    ana = LlmAgent(name="code_analyzer_agent", description="analyzer", instruction="You analyze code.",
                   model=Scripted(model="ana", steps=ana_steps), tools=[wt])
    run = LlmAgent(name="run_1", description="One independent rollout.", include_contents="none",
                   instruction="You fix issues.\nProblem Statement:\n{problem_description}\n",
                   model=Scripted(model="run", steps=run_steps), tools=[wt, AgentTool(ana, skip_summarization=False)])
    g1 = LlmAgent(name="gate_1", description="gate", include_contents="none", instruction="Call run_1 with the START line.",
                  model=Scripted(model="gate_1", steps=[("run_1", {"request": "START run_1: fix the issue in your instructions."}), "gate_1 DONE"]),
                  tools=[AgentTool(run, skip_summarization=False)])
    subs = [g1]
    if gate2:
        subs.append(LlmAgent(name="gate_2", description="gate", include_contents="none", instruction="Reply DONE.",
                             model=Scripted(model="gate_2", steps=[("work", {"note": "gate_2 record"}), "gate_2 DONE"]), tools=[wt]))
    return SequentialAgent(name="root", sub_agents=subs)

async def scenario(name, run_steps, ana_steps, max_calls=180):
    LOG.clear()
    ctx = SwegemmaContext(max_tool_calls=max_calls, max_time_minutes=10)
    ctx.start_agent_session()
    root = build(ctx, run_steps, ana_steps)
    app = App(name="swegemma_eval", root_agent=root,
              plugins=[EventDisplayPlugin(trace_callback=lambda e: ctx.handle_adk_event(e)), ModelRetryPlugin(), ToolErrorPlugin()],
              events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5))
    rn = Runner(app=app, session_service=InMemorySessionService())
    s = await rn.session_service.create_session(app_name="swegemma_eval", user_id="eval_user", state={"problem_description": "ISSUE-TEXT-42"})
    err = None; root_events = []
    try:
        async for e in rn.run_async(user_id="eval_user", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text="harness first message")])):
            root_events.append((e.author, "call " + e.get_function_calls()[0].name if e.get_function_calls() else
                                ("resp " + str(e.get_function_responses()[0].response)[:70] if e.get_function_responses() else (e.content.parts[0].text if e.content and e.content.parts else None))))
    except Exception as x:
        err = f"{type(x).__name__}: {x}"[:120]
    print(f"\n=== {name}")
    print("   task ended with an exception:", err)
    print("   root-session events:", root_events)
    print("   model requests in order:", [(l["model"], l["n_contents"]) for l in LOG])
    for l in LOG:
        if l["model"] in ("run", "gate_1") and l["fn_responses"]:
            print(f"   {l['model']} saw tool results: {l['fn_responses']}")
    r1 = [l for l in LOG if l["model"] == "run"]
    if r1: print(f"   run's first request: user message {r1[0]['first_user']!r}; issue in its instructions {r1[0]['has_issue']}")
    print(f"   harness counters: tool_calls_used {ctx.tool_calls_used}, llm_calls_used {ctx.llm_calls_used} (model requests made {len(LOG)})")

async def main():
    await scenario("A normal: run calls work, the analyzer (which calls work), work again, then a summary",
                   [("work", {"note": "r1"}), ("code_analyzer_agent", {"request": "where is X"}), ("work", {"note": "r2"}), "run summary"],
                   [("work", {"note": "a1"}), "analysis text"])
    await scenario("B the analyzer overflows on its 2nd request",
                   [("work", {"note": "r1"}), ("code_analyzer_agent", {"request": "where is X"}), ("work", {"note": "r2"}), "run summary"],
                   [("work", {"note": "a1"}), "OVERFLOW"])
    await scenario("C the run overflows on its 3rd request (after an edit)",
                   [("work", {"note": "r1"}), ("work", {"note": "edit"}), "OVERFLOW"], ["unused"])
    await scenario("D task budget 5 calls: the run keeps calling work",
                   [("work", {"note": f"r{i}"}) for i in range(8)] + ["run summary"], ["unused"], max_calls=5)

asyncio.run(main())
