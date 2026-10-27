"""Fidelity fixes for swegemma's subprocess sandbox (Kaggle notebooks, the Mac). Import and call apply().

The scorer runs each task in python:3.13-slim with `pip install -e /workspace` and /wheels unpacked. The
subprocess sandbox skips both (container_setup.py:512,529) and inherits the host's site-packages, so:

  1. src-layout repos (src/<pkg>) are tested against the host's installed copy, not the workspace.
     Fix: a .pth in the per-task venv that inserts /workspace/src at the front of sys.path.

This runs only for the subprocess sandbox; the judge (verify_task, pytest command, JUnit checks) is unchanged.
"""
from __future__ import annotations

import shlex
from pathlib import Path

_PTH = r'''
import site, sys
from pathlib import Path
ws = Path(sys.argv[1]); sp = Path(site.getsitepackages()[0])
src = ws / "src"
if src.is_dir():
    # An import line, not a bare path: the harness's _host_env.pth sorts first and would win.
    (sp / "_swegemma_ws_src.pth").write_text(f"import sys; sys.path.insert(0, {str(src)!r})\n")
print(sp)
'''


def _is_subprocess(docker) -> bool:
    return type(docker).__name__ in {"SubprocessManager", "SubprocessSandbox"}


def _venv_site_packages(docker, cid) -> str | None:
    res = docker.exec(cid, f"python3 -c {shlex.quote(_PTH)} /workspace")
    out = (res.stdout or "").strip().splitlines()
    return out[-1] if res.exit_code == 0 and out else None


def apply() -> None:
    from swegemma.harness import container_setup, verification

    orig_editable = container_setup.install_editable_package

    def install_editable_package(docker, container_id):
        if not _is_subprocess(docker):
            return orig_editable(docker, container_id)
        _venv_site_packages(docker, container_id)  # writes the src .pth when src/ exists

    for mod in (container_setup, verification):
        mod.install_editable_package = install_editable_package
