# E012-test-verdict

**Hypothesis.** The agent submits after test runs that failed or ran nothing. Over screen-1031 (5 arms) the last
pytest before submit_patch vs resolved was: passed 10/57, failed/error 0/16, not found / no tests ran 1/10, none after
the last edit 1/23; screen-1101 (3 arms): passed 6/25, failed/error 3/22, none 4/40. Some red runs are failures from
the agent's own patch (AttributeError on an attribute it added, DID NOT RAISE), some are wrong test paths. The parent
prompt tells it to IGNORE failing tests "due to pre-existing issues" and to submit when "the test cannot run for
pre-existing reasons"; E4B applies that to every red run. This removes a bad instruction and replaces it with a
decision rule (the kind of change that worked in E002 and E004), not a new step (E009 failed).

**Diff.** Only `bundle/prompts/system.md`, section 3 and the first line of the submission list:
- removed: "Be Aware That Existing Tests May Be Broken" and "Do NOT Attempt to Fix Existing Tests ... IGNORE IT"
- added: "Read the result before you move on" with three cases (wrong command, failure through edited code, unrelated
  failure; never edit tests)
- line "(or the test cannot run for pre-existing reasons)" -> "(or its only failures are unrelated to your change,
  as above)". No braces.

**Mechanism metrics (dev).** Submits whose last pytest after the last edit failed/errored/ran nothing (scratchpad
ana/verify.py categories), tasks with no pytest after the last edit, time caps, resolved.

**Run.** Arm of the next screen (concurrency 4, --time-scale 1.6, in-session control E004).

## Results

2026-10-31, screen-1101b (kernel ozdogant/screen-1101b v2, concurrency 4, time scale 1.6, seed 0, in-session control
E004; results eval/results/E012-test-verdict/screen-1101b/). Control: dev 4/31, eval 16/87 (13/87 in screen-1101:
same bundle, 3 tasks of run-to-run spread).

dev 3/31, eval 15/87 (discordant 4 vs 5, NOISE). Last pytest after the last edit, before submit (dev, 31 tasks):

| | passed | failed/error | none after last edit | no submit |
|---|---|---|---|---|
| E004 control | 7 | 8 | 12 | 3 |
| E012 | 10 | 13 | 4 | 4 |

The rule made the agent run the test after its edit (none 12 -> 4), but it then submitted on red more often (8 -> 13);
red submits resolved 1/8 vs 2/13. "Do not submit while it fails" was not followed: E4B classifies its own failure as
unrelated, or gives up at the budget. Median agent minutes on eval 1.66 -> 2.10; timeouts and call caps unchanged
(1 and 1 each). Stop rule (red or empty submits 20 -> 17, not below 2/3 = 13) met. Decision: drop.

Lesson: asking E4B to judge whether a failure is "related" adds a judgment it makes badly. If pre-submit test
discipline is pursued again, it should be a deterministic check (a skill script that runs the targeted test and
prints PASS/FAIL), not a reading rule, and needs a concurrency-1 run (agent_eval refuses skills at concurrency > 1).
