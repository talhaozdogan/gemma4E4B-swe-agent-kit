# E014-check-patch-skill

**Hypothesis.** E004's pre-submit check (py_compile + import per edited file, by hand) is the change that worked.
check-patch does the same in one call and also flags edited test files, stray files, debug prints and an empty
diff; an import failure counts only when the traceback ends in an edited file. Expected: eval +0 to +1 over the
in-session E004 control, 1-3 fewer calls per task.

**Diff (vs E004).** agent.yaml: `skills: [skills/check-patch]`; bundle/skills/check-patch (from agent/skills,
commit of 2026-10-31). prompts/system.md section 4 steps 1-4 replaced by one check-patch call and "never submit
while it ends with FIX". Section 3 unchanged.

**Pre-checks.** tools/skill_check.py (kernel ozdogant/skill-check): empty diff -> FIX, gold patch -> OK.

**Mechanism metrics (dev).** check-patch calls before submit; FIX items by kind; submits after FIX; tool calls
before submit vs control.

**Pre-check results (2026-10-31, kernel ozdogant/skill-check v6).** Empty diff -> FIX 31/31; gold patch -> OK 31/31
(v4 had 4 false FIX: `console.print` matched the debug rule, and imports of new example files that fail by design;
both fixed).

**Skill versions.** screen-skills-dev (pushed 2026-10-31 21:08 UTC) runs check-patch at commit 61baff9. The bundle
now has check-patch at commit 32114ca (prompt unchanged), used by screen-skills: adds undefined names on the changed
lines (missing import or typo) and truncation (file lost >= 40 lines and >= 40% of its length). False alarms on 897
source files from 600 human commits of the dev repos: undefined name 3 (real undefined names in rich), truncation 1
(a setup.py cleanup). skill-check v9: gold OK 31/31.

**screen-skills-dev result (2026-10-31, check-patch 61baff9, dev only).** dev 4/31 (same set as E004 in screen-1101b).
check-patch on 23/31 tasks, 27 calls; FIX 6 (empty diff 3, syntax error 2, debug print 1) -> edit 6/6, 0 submits after
FIX; submits with check-patch after the last edit 20/26. Context overflows 5 (sandbox_error; E013 1, E004 1), likely
from 29 direct pytest calls with full output. v3.1 (this bundle now): flags a submit when the code changed after the
last run-tests or run-tests said FIX for this diff (inactive without run-tests); per-repo state files.
skill-check v10: gold OK 31/31; after a run-tests FIX on an injected bug, check-patch FIX 17/17.
