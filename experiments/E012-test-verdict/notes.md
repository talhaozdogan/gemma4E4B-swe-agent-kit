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
