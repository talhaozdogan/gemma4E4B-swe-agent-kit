"""Scorer-like sandboxes for swegemma's subprocess mode (Kaggle notebooks; Linux only). Call apply().

The scorer runs every task in a Docker container built from docker/Dockerfile.sandbox (python:3.13-slim + git,
pytest, pytest-timeout==2.1.0, typer and build backends, imp.py/telnetlib.py shims, git identity) and sets it up
through swegemma's Docker code path: `pip install --no-index --find-links=/wheels --no-build-isolation --no-deps
-e /workspace`, unpacked wheels injected into /usr/local/lib/python3.13/site-packages (_ensure_container_site_packages),
`python3 /tmp/setup.py --fast-path <repo>` (workspace_paths.pth, pytest.ini, conftest.py). The stock subprocess
sandbox skips all of that and inherits the host's site-packages (_host_env.pth), so the harness's own dependencies
(fastapi, starlette, pydantic, httpx via google-adk) leak into tasks.

Here there are two Pythons:
  host          Kaggle's Python, unchanged; runs the harness (and later vLLM).
  sandbox base  BASE (default /root/scorer-py): a Python 3.13 venv with exactly the Dockerfile's packages. Kept
                outside /tmp and /workspace, which the sandbox rewrites in commands.
Per task, ScorerSandbox creates a venv from the 3.13 interpreter, links it to the base's site-packages (never the
host's), and maps /usr/local/lib/python3.13/site-packages onto the task venv, so the harness's unchanged Docker
code path installs the workspace and injects the competition wheels exactly as on the scorer. The agent's
commands (run_command, pytest) and the judge run in that same venv.

Package rule (one rule for every task). The scorer never runs the dev tasks, and the public wheels/ is
incomplete, so dev tasks do not take their packages from wheels/. Instead each task gets the repo's own declared
dependencies plus its test requirements, resolved from PyPI as of the task's date (`uv pip install
--exclude-newer`, created_at from tasks.jsonl). RECIPES says, per repo, where the test requirements
live; no per-task lists, no hand pins. Environments are built once per repo per month, as of the month's latest task
(its requirements and its created_at as cutoff, so a rebuild is deterministic), into DEPS_CACHE and linked into each task venv. The harness's wheel injection
(keep-newest from wheels/) is replaced by that link, so it cannot overwrite these versions. The repo's own
package is removed from the environment so the workspace is what gets tested.

Layering in a task venv (sys.path order): the venv's site-packages (editable install of the workspace,
setup.py's workspace_paths.pth), then the task's deps (zy_task_deps.pth), then the image layer
(zz_scorer_base.pth: the Dockerfile's packages). Test requirements therefore win over the image's unpinned pytest.
"""
from __future__ import annotations

import datetime
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import uuid
from pathlib import Path

BASE = Path(os.environ.get("SCORER_PY_BASE", "/root/scorer-py"))
PY_VERSION = "3.13"
SITE = "/usr/local/lib/python3.13/site-packages"  # hard-coded in swegemma's Docker path
# Exactly docker/Dockerfile.sandbox's pip line.
DOCKERFILE_PIP = ["pytest", "pytest-timeout==2.1.0", "typer", "pdm-backend", "setuptools", "wheel", "poetry-core",
                  "hatchling", "flit-core", "editables"]
# A package that cannot be installed on Python 3.13 as of the cutoff (no cp313 wheel and its sdist fails to build,
# or uv had to compile it from source) is exempted from the date limit (newest version), and only that package;
# recorded in meta.json.
UNBUILDABLE = re.compile(r"(?:Failed to build|Failed to download and build) `([A-Za-z0-9_.\-]+)(?:==|@)"
                         r"|`([A-Za-z0-9_.\-]+)@[^`]+` depends")
MAX_EXEMPT = 6
TODAY = datetime.date.today().isoformat()
DEPS_CACHE = Path(os.environ.get("SCORER_DEPS_CACHE", str(BASE) + "-deps"))
# Training-pool builds only (never set for competition data): if the as-of-date install fails, retry with the
# newest versions; meta.json records it and gold/empty calibration decides whether the task stays valid.
FALLBACK_LATEST = os.environ.get("SCORER_FALLBACK_LATEST") == "1"
# Training-pool builds only: add the repo's [build-system] requires to its deps environment and redo the editable
# install after linking it (the scorer image only has setuptools/poetry-core/hatchling/flit-core/pdm-backend, so
# e.g. setuptools_scm repos lose their package metadata). Gold/empty calibration still decides validity.
BUILD_REQUIRES = os.environ.get("SCORER_BUILD_REQUIRES") == "1"
# Where each repo keeps its test requirements; the first source present in the task's snapshot wins.
#   req:<file>    pip requirements file (its -e/-r lines are followed)
#   group:<name>  PEP 735 [dependency-groups] in pyproject.toml
#   poetry:<grp>  [tool.poetry.dev-dependencies] (dev) or [tool.poetry.group.<grp>.dependencies], names only
# The repo itself is always installed too (its declared dependencies), with `extras` if the project defines them.
RECIPES = {
    "fastapi/fastapi": {"tests": ["req:requirements-tests.txt", "group:tests"], "extras": ["all"]},
    "psf/requests": {"tests": ["req:requirements-dev.txt"]},
    "Textualize/rich": {"tests": ["poetry:dev", "group:dev"]},
    "encode/httpx": {"tests": ["req:requirements.txt"]},
}
# Training-pool repos (not in the competition data) use this guess; the task row may add `extra_requirements`.
DEFAULT_RECIPE = {"tests": ["req:requirements-test.txt", "req:requirements-tests.txt", "req:test-requirements.txt",
                            "req:requirements/test.txt", "req:requirements/tests.txt", "req:requirements-dev.txt",
                            "req:requirements/dev.txt", "req:dev-requirements.txt", "group:test", "group:tests",
                            "group:dev", "poetry:dev", "poetry:test"],
                  "extras": ["test", "tests", "testing", "dev"]}
# Gold must pass on these before any calibration/eval run counts (one src-layout task, one flat-layout task).
CANARIES = ["httpx_3672", "rich_3061"]
GITCONFIG = "[user]\n\temail = agent@eval\n\tname = Agent\n[init]\n\tdefaultBranch = main\n"


def _run(cmd: list[str], **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout.strip()


def _python313() -> str:
    uv = _uv()
    _run([uv, "python", "install", PY_VERSION])
    return _run([uv, "python", "find", PY_VERSION])


def _uv() -> str:
    if not shutil.which("uv"):
        _run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    return shutil.which("uv") or str(Path(sys.executable).parent / "uv")


def build_base(data: Path, base: Path = BASE) -> None:
    """Build the sandbox base once (needs internet)."""
    import fcntl

    base.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base}.lock", "w") as lock:  # parallel gold/empty processes
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (base / ".ready").exists():
            _build(data, base)


def _build(data: Path, base: Path) -> None:
    py = _python313()
    _run([py, "-m", "venv", "--clear", str(base)])
    bpy = str(base / "bin" / "python3")
    _run([bpy, "-m", "pip", "install", "-q", "--no-cache-dir", *DOCKERFILE_PIP])
    sp = Path(_run([bpy, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]))
    for shim in ("imp.py", "telnetlib.py"):  # COPY lines of the Dockerfile
        shutil.copy(data / "docker" / shim, sp / shim)
    (base / "gitconfig").write_text(GITCONFIG)

    (base / "pip-freeze.txt").write_text(_run([bpy, "-m", "pip", "freeze"]) + "\n")
    (base / ".ready").write_text(_run([bpy, "-c", "import sys; print(sys.version.split()[0])"]) + "\n")


def run_env(base: Path = BASE) -> dict:
    """What every manifest records: harness wheelhouse versions, Python versions, the scorer_env git sha (this file
    holds the package rule), and the deps environments built."""
    import hashlib
    import importlib.metadata as md

    src = Path(__file__).read_bytes()
    return {
        "wheelhouse": {d: md.version(d) for d in ("swegemma", "adk-submission", "adk-eval-core", "google-adk")},
        "host_python": sys.version.split()[0],
        "sandbox_python": (base / ".ready").read_text().strip() if (base / ".ready").exists() else None,
        "scorer_env_sha": hashlib.sha1(b"blob %d\0" % len(src) + src).hexdigest(),  # == git hash-object
        "package_rule": "repo deps + test requirements from PyPI as of the task month (RECIPES)",
        "deps_envs": sorted(p.name for p in DEPS_CACHE.glob("*") if (p / "meta.json").exists()),
        "canaries": CANARIES,
    }


def _point_workspace(ws: Path) -> None:
    """Point a /workspace symlink at the sandbox about to run a command. Skill scripts run from a temporary
    directory and open /workspace literally; the scorer's container has that path, the subprocess sandbox only
    rewrites it inside command strings. Safe with concurrency 1 (one live sandbox at a time); never replaces a
    real /workspace directory."""
    link = Path("/workspace")
    try:
        if link.exists() and not link.is_symlink():
            return
        if link.is_symlink() and os.readlink(link) == str(ws):
            return
        tmp = Path(f"/.workspace-{os.getpid()}")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(ws)
        os.replace(tmp, link)
    except OSError:
        pass  # not root (Mac smoke runs): skills that open /workspace fail there, as before


def _make_sandbox_class():
    from swegemma.sandbox.subprocess import SubprocessManager

    class ContainerManager(SubprocessManager):
        """Named ContainerManager on purpose: swegemma branches on type(docker).__name__ (container_setup.py:512,529,
        verification.py:655); this name makes every branch take the scorer's Docker path."""

        base: Path = BASE

        def __init__(self, timeout_seconds: int = 300, base_dir: Path | None = None, system_site_packages: bool = False):
            super().__init__(timeout_seconds=timeout_seconds, base_dir=base_dir, system_site_packages=False)

        def start(self) -> str:
            sid = str(uuid.uuid4())[:12]
            root = Path(__import__("tempfile").mkdtemp(prefix=f"swegemma_sandbox_{sid}_", dir=self.base_dir))
            paths = {"root": root, "workspace": root / "workspace", "tmp": root / "tmp",
                     "wheels": root / "wheels", "venv": root / "venv"}
            for k in ("workspace", "tmp", "wheels"):
                paths[k].mkdir(parents=True)
            _run([str(self.base / "bin" / "python3"), "-m", "venv", "--without-pip", str(paths["venv"])])
            sp = paths["venv"] / "lib" / f"python{PY_VERSION}" / "site-packages"
            base_sp = self.base / "lib" / f"python{PY_VERSION}" / "site-packages"
            # The image layer (pytest, pip, backends, typer's deps incl. rich, shims). Named to sort after the
            # editable-install and workspace_paths .pth files, so a task repo's own package in the image layer
            # (rich, via typer) does not shadow the workspace; on the scorer they share one site-packages.
            (sp / "zz_scorer_base.pth").write_text(f"{base_sp}\n")
            for name, mod in (("pip", "pip"), ("pip3", "pip"), ("pytest", "pytest"), ("py.test", "pytest")):
                script = paths["venv"] / "bin" / name
                script.write_text(f'#!/bin/sh\nexec "$(dirname "$0")/python3" -m {mod} "$@"\n')
                script.chmod(0o755)
            paths["site"] = sp
            with self._lock:
                self._sandboxes[sid] = paths
                if self._default_sandbox_id is None:
                    self._default_sandbox_id = sid
            return sid

        def _site(self, sandbox_id: str) -> str:
            with self._lock:
                return str(self._sandboxes[sandbox_id]["site"])

        def exec(self, sandbox_id, command, *, timeout=None):
            command = command.replace(SITE, self._site(sandbox_id)).replace("/var/tmp/", "/tmp/")
            with self._lock:
                ws = self._sandboxes[sandbox_id]["workspace"]
            _point_workspace(ws)
            return super().exec(sandbox_id, command, timeout=timeout)

        def extract_archive_to_container(self, sandbox_id, tar_path, dest: str) -> bool:
            # Docker API equivalent (snapshot extraction); its presence also selects the Docker setup path.
            with self._lock:
                ws = self._sandboxes[sandbox_id]["workspace"]
            target = Path(str(dest).replace("/workspace", str(ws), 1))
            target.mkdir(parents=True, exist_ok=True)
            # Same flags as sandbox/docker.py: the snapshots are owned by uid 786478, and keeping that owner (tarfile
            # as root) makes git refuse the repo as dubious ownership, so every submit_patch failed (E001 run 1).
            subprocess.run(["tar", "--no-same-owner", "--unlink-first", "-xzf", str(tar_path), "-C", str(target)],
                           check=True, capture_output=True)
            return True


    return ContainerManager


CURRENT_TASK: "contextvars.ContextVar"  # set in apply(): (instance_id, repo, created_at) of the task being set up


def _norm(name: str) -> str:
    import re

    return re.sub(r"[-_.]+", "-", name).lower()


def deps_key(repo: str, created_at: str) -> str:
    return f"{repo.rsplit('/', 1)[-1].lower()}-{created_at[:7]}"


def _requirements(ws: Path, repo: str) -> list[str]:
    """The repo itself (with extras) plus its test requirements, per RECIPES. Paths made absolute."""
    import re
    import tomllib

    recipe = RECIPES.get(repo, DEFAULT_RECIPE)
    pyproject = tomllib.loads((ws / "pyproject.toml").read_text()) if (ws / "pyproject.toml").exists() else {}
    defined = set(pyproject.get("project", {}).get("optional-dependencies", {})) | set(
        pyproject.get("tool", {}).get("poetry", {}).get("extras", {}))
    extras = [e for e in recipe.get("extras", []) if e in defined]
    reqs = [f"{ws}[{','.join(extras)}]" if extras else str(ws)]

    def from_req_file(path: Path, seen: set) -> list[str]:
        out = []
        for raw in path.read_text().splitlines():
            line = raw.split(" #", 1)[0].strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("-r ", "--requirement ")):
                inc = (path.parent / line.split(None, 1)[1]).resolve()  # pip: relative to the including file
                if inc not in seen and inc.exists():  # a missing include (pool repo, teacher pilot v1): skip it
                    seen.add(inc)
                    out += from_req_file(inc, seen)
            elif line.startswith(("-e ", "--editable ")):
                target = line.split(None, 1)[1]
                m = re.match(r"^(\.[^\[]*)(\[.*\])?$", target)
                out.append(f"{(path.parent / m.group(1)).resolve()}{m.group(2) or ''}" if m else target)
            elif not line.startswith("-"):
                out.append(line)
        return out

    def from_group(name: str, seen: set) -> list[str]:
        out = []
        for item in pyproject.get("dependency-groups", {}).get(name, []):
            if isinstance(item, dict) and "include-group" in item and item["include-group"] not in seen:
                seen.add(item["include-group"])
                out += from_group(item["include-group"], seen)
            elif isinstance(item, str):
                out.append(item)
        return out

    for src in recipe["tests"]:
        kind, name = src.split(":", 1)
        if kind == "req" and (ws / name).exists():
            return reqs + from_req_file(ws / name, set())
        if kind == "group" and name in pyproject.get("dependency-groups", {}):
            return reqs + from_group(name, {name})
        poetry = pyproject.get("tool", {}).get("poetry", {})
        table = poetry.get("dev-dependencies") if name == "dev" and "dev-dependencies" in poetry else \
            poetry.get("group", {}).get(name, {}).get("dependencies")
        if kind == "poetry" and table:
            return reqs + [n for n in table if n != "python"]
    return reqs


def _remove_dist(target: Path, name: str) -> list[str]:
    """Uninstall distribution `name` from a --target dir using its RECORD."""
    removed = []
    for info in target.glob("*.dist-info"):
        if _norm(info.name[: -len(".dist-info")].rsplit("-", 1)[0]) != _norm(name):
            continue
        record = info / "RECORD"
        for line in (record.read_text().splitlines() if record.exists() else []):
            f = target / line.split(",", 1)[0]
            if f.is_file() and target in f.resolve().parents:
                f.unlink()
        shutil.rmtree(info, ignore_errors=True)
        removed.append(info.name)
    for d in sorted(target.rglob("*"), reverse=True):  # empty package dirs left behind
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return removed


def _built_compiled(target: Path) -> list[str]:
    """Distributions uv built from source that contain compiled extensions (untrusted on 3.13: e.g. cffi 1.16)."""
    out = []
    for info in target.glob("*.dist-info"):
        record = info / "RECORD"
        if (info / "uv_build.json").exists() and record.exists() and any(
                line.split(",", 1)[0].endswith((".so", ".pyd")) for line in record.read_text().splitlines()):
            out.append(_norm(info.name[: -len(".dist-info")].rsplit("-", 1)[0]))
    return out


def build_deps_env(data: Path, repo: str, month: str, cache: Path = DEPS_CACHE, base: Path = BASE) -> Path:
    """Build (once) the deps environment for repo-month, as of the month's latest task. Needs internet."""
    import fcntl
    import json
    import tempfile

    key = f"{repo.rsplit('/', 1)[-1].lower()}-{month}"
    target = cache / key
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (target / "meta.json").exists() or (target / "failed.json").exists():
            return target
        tasks = [json.loads(l) for l in (data / "tasks.jsonl").read_text().splitlines()]
        # The month's latest task: its requirements, and its created_at as the cutoff (never later than any
        # task's month; at most weeks after the month's earlier tasks).
        src = max((t for t in tasks if t["repo"] == repo and t["created_at"][:7] == month),
                  key=lambda t: (t["created_at"], t["instance_id"]))
        cutoff = src["created_at"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # builds can leave files behind
            ws = Path(tmp)
            with tarfile.open(data / "snapshots" / f"{src['instance_id']}.tgz", "r:*") as tf:
                tf.extractall(ws, filter="fully_trusted")
            try:
                reqs = _requirements(ws, repo) + [f"{ws}{x[1:]}" if x.startswith(".[") else x  # .[extras]: workspace
                                                  for x in src.get("extra_requirements") or []]
            except Exception as e:  # unparseable requirements: a failed env, not a crash of every other build
                target.mkdir(exist_ok=True)
                (target / "failed.json").write_text(json.dumps({"repo": repo, "month": month, "source_task":
                                                                src["instance_id"], "error": f"{type(e).__name__}: {e}"}))
                return target
            if BUILD_REQUIRES and (ws / "pyproject.toml").exists():
                import tomllib
                reqs += tomllib.loads((ws / "pyproject.toml").read_text()).get("build-system", {}).get("requires", [])
            req_file = ws / ".scorer_env_requirements.txt"
            req_file.write_text("\n".join(reqs) + "\n")
            first_stderr = ""
            for exclude_newer in [cutoff] + ([TODAY] if FALLBACK_LATEST else []):
                exempt: list[str] = []
                for _ in range(MAX_EXEMPT + 1):
                    shutil.rmtree(target, ignore_errors=True)
                    target.mkdir()
                    cmd = [_uv(), "pip", "install", "--quiet", "--python", str(base / "bin" / "python3"),
                           "--target", str(target), "--exclude-newer", exclude_newer, "-r", str(req_file),
                           *(f"--exclude-newer-package={x}={TODAY}" for x in exempt)]
                    res = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
                    bad = {_norm(a or b) for a, b in UNBUILDABLE.findall(res.stderr)}
                    if res.returncode == 0:
                        bad = set(_built_compiled(target))
                    bad -= set(exempt)
                    if not bad:
                        break
                    exempt += sorted(bad)
                if res.returncode == 0:
                    break
                first_stderr = first_stderr or res.stderr[-4000:]
            (target / "requirements.in").write_text("\n".join(reqs).replace(str(ws), "<workspace>") + "\n")
        meta = {"repo": repo, "month": month, "exclude_newer": exclude_newer, "fallback_latest": exclude_newer != cutoff,
                "source_task": src["instance_id"], "exempt_newest": exempt, "requirements": (target / "requirements.in").read_text().splitlines()}
        if res.returncode != 0:
            (target / "failed.json").write_text(json.dumps({**meta, "stderr": res.stderr[-4000:],
                                                            "stderr_as_of_date": first_stderr}, indent=1))
            return target
        meta["removed_own_package"] = _remove_dist(target, repo.rsplit("/", 1)[-1])
        meta["installed"] = sorted(p.name[: -len(".dist-info")] for p in target.glob("*.dist-info"))
        (target / "meta.json").write_text(json.dumps(meta, indent=1))
    return target


def prepare(data: Path, task_ids: list[str] | None = None) -> dict:
    """Build the deps environments the given tasks need (all tasks if None), before any sandbox starts."""
    import json

    tasks = [json.loads(l) for l in (data / "tasks.jsonl").read_text().splitlines()]
    keys = sorted({(t["repo"], t["created_at"][:7]) for t in tasks if task_ids is None or t["instance_id"] in task_ids})
    status = {}
    for repo, month in keys:
        d = build_deps_env(data, repo, month)
        status[d.name] = "ok" if (d / "meta.json").exists() else "FAILED"
    return status


def _link_task_deps(docker, container_id: str, repo: str, config=None) -> None:
    """Replaces swegemma's wheel injection: link the task's deps environment into the task venv."""
    cur = CURRENT_TASK.get()
    if cur is None:
        raise RuntimeError("scorer_env: no task context while setting up a sandbox")
    iid, task_repo, created_at = cur
    target = DEPS_CACHE / deps_key(task_repo, created_at)
    if not (target / "meta.json").exists():
        target = build_deps_env(Path(config.tasks_path).parent, task_repo, created_at[:7])
    if (target / "meta.json").exists():
        docker.exec(container_id, f"echo {target} > {SITE}/zy_task_deps.pth")
        if BUILD_REQUIRES:  # the harness's editable install ran before the deps (and their build backends) were linked
            docker.exec(container_id, "pip install --no-index --no-build-isolation --no-deps -e /workspace "
                                      ">/dev/null 2>&1 || true")


_applied = threading.Lock()


def apply(data: Path, base: Path = BASE) -> Path:
    """Build the base if needed and make swegemma's subprocess mode use scorer-like sandboxes.

    Returns the wheels dir to pass as EvalConfig.wheels_dir (the competition's; only the editable install's
    --find-links reads it).
    """
    if sys.platform != "linux":
        raise RuntimeError("scorer_env is Linux only (manylinux wheels); Mac runs are smoke tests without it")
    with _applied:
        build_base(data, base)
        wheels = data / "wheels"
        from swegemma import evaluate
        from swegemma.sandbox import subprocess as sb

        cls = _make_sandbox_class()
        cls.base = base
        evaluate.SubprocessManager = cls

        from swegemma.harness import container_setup as cs

        import contextvars
        import functools

        from swegemma.harness import verification

        global CURRENT_TASK
        CURRENT_TASK = contextvars.ContextVar("scorer_env_task", default=None)

        def with_task(fn):
            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                task = kwargs.get("task") or next(a for a in args if hasattr(a, "instance_id"))
                token = CURRENT_TASK.set((task.instance_id, task.repo, task.created_at))
                try:
                    return await fn(*args, **kwargs)
                finally:
                    CURRENT_TASK.reset(token)
            return wrapper

        verification.verify_task = evaluate.verify_task = with_task(verification.verify_task)
        evaluate.Evaluator._run_agent_sandbox = with_task(evaluate.Evaluator._run_agent_sandbox)
        cs._ensure_container_site_packages = _link_task_deps  # no keep-newest injection from wheels/

        orig_env = sb.build_sanitized_env

        def build_env(work_dir, tmp_dir=None, extra_env=None):
            env = orig_env(work_dir, tmp_dir, extra_env)
            env.pop("PYTHONPATH", None)  # the scorer sets none; workspace paths come from setup.py's .pth
            env["GIT_CONFIG_GLOBAL"] = str(base / "gitconfig")  # Dockerfile's git config --global lines
            return env

        sb.build_sanitized_env = build_env
    return wheels


def check_git(data: Path, instance_id: str = CANARIES[1]) -> None:
    """Set up one task workspace through swegemma's own steps and run submit_patch's diff after an edit. Call after
    apply(). Catches what canaries cannot (gold verification never calls submit_patch): E001 run 1 lost every
    submission to git refusing workspaces whose files kept the snapshot's owner."""
    import asyncio

    from swegemma import evaluate
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness import container_setup as cs
    from swegemma.models import load_tasks

    task = next(t for t in load_tasks(data / "tasks.jsonl") if t.instance_id == instance_id)
    snap, base_snap, patch = resolve_task_snapshot_paths(data / "snapshots", task.instance_id, task.repo)
    mgr = evaluate.SubprocessManager()
    sid = mgr.start()
    try:
        cs.extract_snapshot(mgr, sid, snap, patch_path=patch, base_snapshot_path=base_snap)
        cs.setup_git_exclude(mgr, sid)
        cs.setup_baseline_commit(mgr, sid, "baseline")
        mgr.exec(sid, "cd /workspace && echo '# check_git' >> README.md")
        res = mgr.exec(sid, "cd /workspace && git add -N . && (git diff --binary _swegemma_baseline 2>/dev/null || "
                            "git diff --binary HEAD)")
        assert res.exit_code == 0 and "+# check_git" in res.stdout, (
            f"git in a task workspace is broken (exit {res.exit_code}): {(res.stderr or res.stdout)[-800:]}")
        print(f"check_git {instance_id}: submit_patch diff OK ({len(res.stdout)} bytes)", flush=True)
        # Skill scripts: a script file that opens /workspace literally (not rewritten, as in ADK's wrapper)
        with mgr._lock:
            ws = mgr._sandboxes[sid]["workspace"]
        (ws / ".check_skill.py").write_text("import os; os.chdir('/'); print(os.path.isdir('/workspace/.git'))\n")
        res = mgr.exec(sid, "python3 /workspace/.check_skill.py")
        (ws / ".check_skill.py").unlink()
        ok = res.exit_code == 0 and res.stdout.strip() == "True"
        if os.geteuid() == 0:
            assert ok, f"skill scripts cannot see /workspace: {(res.stderr or res.stdout)[-400:]}"
        print(f"check_git {instance_id}: skill scripts see /workspace: {ok}", flush=True)
    finally:
        mgr.stop(sid)


def check_canaries(data: Path, wheels: Path, out: Path, canaries: list[str]) -> None:
    """Run the gold patch on the canary tasks; raise if any fails (call after apply(), before a run)."""
    import asyncio

    from adk_eval_core.tracing import SessionTrace
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    cfg = EvalConfig(tasks_path=data / "tasks.jsonl", snapshots_dir=data / "snapshots", results_dir=out,
                     submission_dir=out, models=ModelRegistry(), sandbox="subprocess",
                     verification_timeout_seconds=300, task_ids=canaries, concurrency=len(canaries),
                     graph_dir=str(data / "graphs"), embeddings_dir=str(data / "embeddings"), wheels_dir=wheels,
                     display_mode="quiet")
    ev = Evaluator(cfg)

    async def gold_patch(task, snapshot_path, task_index, total_tasks, **kwargs):
        return task.patch, None, SessionTrace()

    ev._run_agent_sandbox = gold_patch
    res = asyncio.run(ev.run())
    if res.resolved != len(canaries):
        raise SystemExit(f"canary check failed: gold resolved {res.resolved}/{len(canaries)} {canaries}; see {out}")
    print(f"canaries ok: {canaries}")
