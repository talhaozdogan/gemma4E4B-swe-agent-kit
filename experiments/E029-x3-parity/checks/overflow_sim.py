"""A run that dies mid-change (an overflow after editing a.py, before finishing b.py and before check-patch): what
gate_2 records and what the workspace looks like when run_2 starts. Uses E029's x3_state unchanged."""
import json, os, sys, pathlib, subprocess
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1]); import x3_state as S
S.STATE_ROOT = sys.argv[2]
repo = pathlib.Path(os.environ["PWD"])
print(S.gate(1, 180, 1.0).splitlines()[0])
(repo / "pkg/a.py").write_text("def f():\n    return 10  # half of a two-file change\n")
(repo / "repro_tmp.py").write_text("print('scratch')\n")
(repo / ".pytest_cache/v/cache").mkdir(parents=True); (repo / ".pytest_cache/v/cache/lastfailed").write_text(json.dumps({"tests/test_a.py::t": True}))
out = S.gate(2, 150, 60.0)
c1 = json.loads((pathlib.Path(S.sdir()) / "cand_1.json").read_text())
print("gate_2 output:", out.splitlines()[0][:90])
print("cand_1 recorded:", {k: c1[k] for k in ("nonempty", "files", "finished", "checker_last", "clean", "failed_tests", "last_failed")})
print("valid (can win the pick):", S.valid(c1))
st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, capture_output=True, text=True).stdout
print("workspace when run_2 starts: git status", repr(st), "| .pytest_cache exists", (repo / ".pytest_cache").exists(),
      "| a.py back to original", (repo / "pkg/a.py").read_text() == "def f():\n    return 1\n")
