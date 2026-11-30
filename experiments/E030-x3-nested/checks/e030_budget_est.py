"""E030 12-hour estimate before the run (not measured): per task, the three runs take as long as E019's three saved
pool runs on that task (scorer minutes = agent_min / 1.6) plus G seconds of gate time per run, each of the 6 orders
as a row; the start gates apply (run_2 only before 330 s, run_3 only before 390 s, as x3_state); G = E029's measured
gap between a run's recorded duration (gate script to next gate script, so it holds the gate steps) and E019's run
time on the same task, on the tasks where neither compacted; plus E029's helper time outside those spans (before
run_1, the finalizer); setup = the task's E019 setup. The factor scales the E019 run times.
Usage: python3 -I e030_budget_est.py <scratchpad> <out csv> <run time factor>"""
import json, sys, pathlib, itertools, statistics as st
SC, OUT, F = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), float(sys.argv[3])
E19 = [SC / "s4pool-x", SC / "e024-x", SC / "e025-x"]
RE = [{json.loads(l)["instance_id"]: json.loads(l) for l in (d / "student/E019-verify-tests/results.jsonl").open()} for d in E19]
# E029 helper time: task agent time minus the recorded runs' durations (start at gate_k's script, end at the next one)
A = SC / "e029-unpack"; R29 = {json.loads(l)["instance_id"]: json.loads(l) for l in (A / "student/E029-x3-parity/results.jsonl").open()}
RU = [json.loads(l) for l in (A / "x3_state/E029-x3-parity/runs.jsonl").open()]
over, pre = [], []
for i, r in R29.items():
    rs = [x for x in RU if x["instance_id"] == i and x["recorded"]]
    if len(rs) == 3 and r["ended_by"] == "submitted":
        over.append((r["agent_min"] * 60 - sum(x["dur_s"] for x in rs)) / 1.6)
        pre.append(min(x["start_s"] for x in rs) / 1.6)
H = st.median(over)          # scorer seconds of helper time outside the run spans (before run_1, the finalizer)
REQ = SC / "e029-unpack/student/E029-x3-parity/requests"
def compacted29(i, k):
    g = 0
    for l in (REQ / f"{i}.jsonl").open():
        r = json.loads(l)
        if r["tools_sha"] == "bd13ea797397" and len(r["messages"]) <= 2: g += 1
        if r["tools_sha"] == "4f53cda18c2b" and g == k: return True
    return False
def compacted19(d, i):
    return any(json.loads(l)["tools_sha"] == "4f53cda18c2b" for l in (d / "student/E019-verify-tests/requests" / f"{i}.jsonl").open())
gap = []
for (i, run), x in ((x["instance_id"], x["run"]) and ((x["instance_id"], x["run"]), x) for x in RU):
    if not x.get("recorded") or x.get("dur_s") is None or i not in RE[0] or compacted29(i, int(run[-1])): continue
    nc = [j for j in range(3) if not compacted19(E19[j], i)]
    if nc: gap.append(x["dur_s"] / 1.6 - st.mean(RE[j][i]["agent_min"] * 60 / 1.6 for j in nc))
G = st.median(gap)
P0 = st.median(pre)          # scorer seconds before run_1 starts
rows = []
for i in RE[0]:
    for order in itertools.permutations(range(3)):
        t = P0
        for pos, j in enumerate(order):
            if pos == 1 and t >= 330: break
            if pos == 2 and t >= 390: break
            t += RE[j][i]["agent_min"] * 60 / 1.6 * F + G
        t += H - P0
        rows.append((i, t / 60, st.mean(RE[j][i]["setup_min"] for j in range(3))))
OUT.write_text("instance_id,minutes,setup_minutes\n" + "".join(f"{i},{m:.3f},{s:.3f}\n" for i, m, s in rows))
print(f"gate time per run G (scorer s): median {G:.1f} over {len(gap)} uncompacted E029 runs; helper time outside the runs {H:.1f} (before run_1 {P0:.1f}); rows {len(rows)}; run factor {F}; "
      f"task minutes median {st.median(r[1] for r in rows):.2f}, mean {st.mean(r[1] for r in rows):.2f}")
