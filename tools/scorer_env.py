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

One deviation, for the dev set only: the public wheels/ contains the dev repos' own packages (fastapi, rich,
requests, httpx). Injected into site-packages they shadow the workspace (site-packages precedes the .pth paths),
so tests would run against the PyPI release instead of the patch. A hidden task's own (private) package cannot be
in its wheels, so after injection the task repo's own distribution is removed (_drop_own_package), and the base layer is linked
after the workspace paths (rich also comes into the image layer through typer).

EXTRA_WHEELS are the only additions: dependencies of packages in the public wheels/ that the wheels/ dir lacks
(without them pydantic, httpx and Starlette's TestClient cannot import). They are merged into a wheels dir next
to the base; nothing else is added, pinned or hidden per task.
"""
from __future__ import annotations

import os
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
# Requires-Dist of wheels in the public wheels/ dir that wheels/ lacks (checked 2026-10-27 with
# packaging markers for cp313 linux): h11 (httpcore), typing-inspection (pydantic, fastapi), annotated-doc
# (fastapi, typer), blinker (flask), greenlet (sqlalchemy). pathspec, trove-classifiers, shellingham come
# from the Dockerfile's own pip install (hatchling, typer deps).
EXTRA_WHEELS = ["h11==0.16.0", "typing-inspection==0.4.4", "annotated-doc==0.0.5", "blinker==1.9.0",
                "greenlet==3.5.6"]
# Gold must pass on these before any calibration/eval run counts (one src-layout task, one flat-layout task).
CANARIES = ["httpx_3672", "rich_3061"]
GITCONFIG = "[user]\n\temail = agent@eval\n\tname = Agent\n[init]\n\tdefaultBranch = main\n"


def _run(cmd: list[str], **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout.strip()


def _python313() -> str:
    if not shutil.which("uv"):
        _run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    _run([uv, "python", "install", PY_VERSION])
    return _run([uv, "python", "find", PY_VERSION])


def build_base(data: Path, base: Path = BASE) -> Path:
    """Build the sandbox base once (needs internet) and the merged wheels dir. Returns the wheels dir."""
    import fcntl

    wheels = base / "wheels"
    base.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base}.lock", "w") as lock:  # parallel gold/empty processes
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (base / ".ready").exists():
            _build(data, base, wheels)
    return wheels


def _build(data: Path, base: Path, wheels: Path) -> None:
    py = _python313()
    _run([py, "-m", "venv", "--clear", str(base)])
    bpy = str(base / "bin" / "python3")
    _run([bpy, "-m", "pip", "install", "-q", "--no-cache-dir", *DOCKERFILE_PIP])
    sp = Path(_run([bpy, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]))
    for shim in ("imp.py", "telnetlib.py"):  # COPY lines of the Dockerfile
        shutil.copy(data / "docker" / shim, sp / shim)
    (base / "gitconfig").write_text(GITCONFIG)

    extra = base / "extra-wheels"
    _run([bpy, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "-d", str(extra), *EXTRA_WHEELS])
    wheels.mkdir(exist_ok=True)
    for w in [*(data / "wheels").glob("*.whl"), *extra.glob("*.whl")]:
        if not (wheels / w.name).exists():
            (wheels / w.name).symlink_to(w.resolve())

    (base / "pip-freeze.txt").write_text(_run([bpy, "-m", "pip", "freeze"]) + "\n")
    (base / ".ready").write_text(_run([bpy, "-c", "import sys; print(sys.version.split()[0])"]) + "\n")


def run_env(base: Path = BASE) -> dict:
    """What every manifest records: harness wheelhouse versions, Python versions, scorer_env git sha."""
    import hashlib
    import importlib.metadata as md

    src = Path(__file__).read_bytes()
    return {
        "wheelhouse": {d: md.version(d) for d in ("swegemma", "adk-submission", "adk-eval-core", "google-adk")},
        "host_python": sys.version.split()[0],
        "sandbox_python": (base / ".ready").read_text().strip() if (base / ".ready").exists() else None,
        "scorer_env_sha": hashlib.sha1(b"blob %d\0" % len(src) + src).hexdigest(),  # == git hash-object
        "extra_wheels": EXTRA_WHEELS,
        "canaries": CANARIES,
    }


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
            return super().exec(sandbox_id, command, timeout=timeout)

        def extract_archive_to_container(self, sandbox_id, tar_path, dest: str) -> bool:
            # Docker API equivalent (snapshot extraction). Its presence also makes swegemma inject wheels.
            with self._lock:
                ws = self._sandboxes[sandbox_id]["workspace"]
            target = Path(str(dest).replace("/workspace", str(ws), 1))
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(target, filter="fully_trusted")
            return True

        def _stream_tar_via_exec_socket(self, sandbox_id, fileobj, sp_dir: str) -> bool:
            dest = sp_dir.replace(SITE, self._site(sandbox_id))
            with tarfile.open(fileobj=fileobj, mode="r|") as tf:
                tf.extractall(dest, filter="fully_trusted")
            return True

    return ContainerManager


def _drop_own_package(docker, container_id: str, repo: str, config) -> None:
    """Remove the injected wheel of the task repo's own distribution (see module docstring)."""
    import re
    import shlex
    import zipfile

    from swegemma.harness.container_setup import _deduplicate_wheels, resolve_wheels_dir

    wheels = resolve_wheels_dir(config)
    own = re.sub(r"[-_.]+", "_", repo.rsplit("/", 1)[-1]).lower()
    if not wheels or not own:
        return
    for w in _deduplicate_wheels([str(p) for p in wheels.glob("*.whl")]):
        if re.sub(r"[-_.]+", "_", Path(w).name.split("-")[0]).lower() != own:
            continue
        tops = sorted({n.split("/", 1)[0] for n in zipfile.ZipFile(w).namelist()} - {""})
        docker.exec(container_id, "cd " + SITE + " && rm -rf " + " ".join(shlex.quote(t) for t in tops))


_applied = threading.Lock()


def apply(data: Path, base: Path = BASE) -> Path:
    """Build the base if needed and make swegemma's subprocess mode use scorer-like sandboxes.

    Returns the merged wheels dir to pass as EvalConfig.wheels_dir.
    """
    if sys.platform != "linux":
        raise RuntimeError("scorer_env is Linux only (manylinux wheels); Mac runs are smoke tests without it")
    with _applied:
        wheels = build_base(data, base)
        from swegemma import evaluate
        from swegemma.sandbox import subprocess as sb

        cls = _make_sandbox_class()
        cls.base = base
        evaluate.SubprocessManager = cls

        from swegemma.harness import container_setup as cs

        orig_ensure = cs._ensure_container_site_packages

        def ensure_site_packages(docker, container_id, repo, config=None):
            orig_ensure(docker, container_id, repo, config)
            _drop_own_package(docker, container_id, repo, config)

        cs._ensure_container_site_packages = ensure_site_packages

        orig_env = sb.build_sanitized_env

        def build_env(work_dir, tmp_dir=None, extra_env=None):
            env = orig_env(work_dir, tmp_dir, extra_env)
            env.pop("PYTHONPATH", None)  # the scorer sets none; workspace paths come from setup.py's .pth
            env["GIT_CONFIG_GLOBAL"] = str(base / "gitconfig")  # Dockerfile's git config --global lines
            return env

        sb.build_sanitized_env = build_env
    return wheels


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
