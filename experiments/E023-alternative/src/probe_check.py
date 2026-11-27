"""E023 Step 3a probe only (shipped in bundle-testprobe, never in a submission): the sanity check of locator_a's test.

save_test.py calls run() right after it saved the test. It finds which probe task this workspace is (the sha1 of the
files the official fix changes, computed by the notebook from the snapshots), runs the saved tests on the original
code, applies the official fix, runs them again, and restores the original code. The outcomes go to
<state>/test_check.json for the report; nothing is printed, so the model never sees them.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import alt_state as S

CAP = 15  # seconds per test run (the spec's validate_tests cap); two runs stay inside the 45 s tool timeout


def fingerprint(repo: str, files: list) -> str:
    h = hashlib.sha1()
    for f in sorted(files):
        p = os.path.join(repo, f)
        h.update(f.encode() + b"\0")
        h.update(hashlib.sha1(open(p, "rb").read()).hexdigest().encode() if os.path.isfile(p) else b"missing")
    return h.hexdigest()


def run_tests(repo: str, label: str) -> dict:
    xml = S.sdir() / f"junit_{label}.xml"
    if xml.exists():
        xml.unlink()
    env = dict(os.environ)
    env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", str(xml),
           str(S.sdir() / "issue_tests.py")]
    t0, rc, timed_out = time.time(), None, False
    try:
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=CAP, env=env)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        timed_out, tail = True, "timeout"
    tests = {}
    if xml.exists():
        try:
            for tc in ET.parse(xml).getroot().iter("testcase"):
                name = ((tc.get("classname") or "") + "::" + (tc.get("name") or "")).strip(":")
                kind, why = "passed", ""
                for ch in tc:
                    if ch.tag in ("failure", "error", "skipped"):
                        kind = {"failure": "failed", "error": "error", "skipped": "skipped"}[ch.tag]
                        why = ((ch.get("type") or "") + ": " + (ch.get("message") or ""))[:240]
                        break
                tests[name] = {"outcome": kind, "why": why}
        except ET.ParseError:
            pass
    return {"tests": tests, "rc": rc, "timed_out": timed_out, "seconds": round(time.time() - t0, 1), "tail": tail}


def run(gold_path: str) -> None:
    t0, repo = time.time(), S.repo()
    gold = json.load(open(gold_path))
    hits = [g for g in gold if fingerprint(repo, g["files"]) == g["fp"]]
    out = {"match": [g["id"] for g in hits]}
    if len(hits) != 1:
        out["error"] = "no unique task match"
        S._write("test_check.json", out)
        return
    g = hits[0]
    out["id"] = g["id"]
    S.safe_reset()
    out["original"] = run_tests(repo, "original")
    ap = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=g["patch"], cwd=repo, capture_output=True,
                        text=True)
    out["official_fix_applied"] = ap.returncode == 0
    if ap.returncode == 0:
        out["official_fix"] = run_tests(repo, "official_fix")
    else:
        out["apply_error"] = ap.stderr[-300:]
    S.safe_reset()
    out["seconds"] = round(time.time() - t0, 1)
    S._write("test_check.json", out)
