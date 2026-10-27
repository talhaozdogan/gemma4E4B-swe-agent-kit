#!/usr/bin/env python3
"""Validate a Gemma 4 Developer Agent bundle and optionally zip it.

Checks mirror rules reported from the official harness (verify against your wheelhouse's
adk-submission validator, which is the source of truth):

  - agent.yaml at the bundle root
  - no symlinks, no '..' in any config path string
  - file extensions in an allow-list (edit ALLOWED_EXT to match the official list)
  - total size <= 3 GiB
  - prompts/YAML contain no brace placeholder except {problem_description}
  - every skills/<dir>/SKILL.md has frontmatter name == <dir>, kebab-case
  - every `adapter: <name>` has adapters/<name>/adapter_config.json + adapter_model.safetensors
  - every agent YAML names the same model
  - worst-case 12-hour projection from eval_config.yaml

Usage:
  python tools/validate_bundle.py agent/
  python tools/validate_bundle.py agent/ --zip dist/submission.zip
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

MAX_BYTES = 3 * 1024**3
ALLOWED_MODELS = {
    "small": {"gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct"},
    "any": {
        "gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct",
        "gemma-4-12b-it-qat-w4a16-ct", "gemma-4-31b-it-qat-w4a16-ct",
    },
}
ALLOWED_EXT = {
    ".yaml", ".yml", ".md", ".txt", ".json", ".py", ".sh",
    ".safetensors", ".jinja", ".toml", ".cfg", ".csv",
}
ALLOWED_PLACEHOLDERS = {"problem_description"}
BRACE = re.compile(r"\{([^{}\n]*)\}")
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MODEL_RE = re.compile(r"^\s*model\s*:\s*['\"]?([\w.\-/]+)", re.M)
ADAPTER_RE = re.compile(r"^\s*adapter\s*:\s*['\"]?([\w.\-]+)", re.M)
PATH_KEYS_RE = re.compile(r"(config_path|path|!include)\s*:?\s*['\"]?([^\s'\"]+)")

ROOT = Path(__file__).resolve().parents[1]


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def check_braces(rel: str, text: str, rep: Report) -> None:
    for m in BRACE.finditer(text):
        inner = m.group(1).strip()
        if inner not in ALLOWED_PLACEHOLDERS:
            line = text.count("\n", 0, m.start()) + 1
            rep.error(f"{rel}:{line}: brace placeholder '{{{inner}}}' would crash ADK templating")


def check_skill(path: Path, bundle: Path, rep: Report) -> None:
    rel = path.relative_to(bundle).as_posix()
    text = path.read_text(errors="replace")
    m = re.match(r"^---\n(.*?)\n---", text, re.S)
    if not m:
        rep.error(f"{rel}: missing YAML frontmatter")
        return
    name = None
    for line in m.group(1).splitlines():
        if line.startswith("name:"):
            name = line.split(":", 1)[1].strip().strip("'\"")
    if name != path.parent.name:
        rep.error(f"{rel}: frontmatter name '{name}' must equal directory '{path.parent.name}'")
    elif not KEBAB.match(name):
        rep.error(f"{rel}: skill name '{name}' must be kebab-case")
    for script in (path.parent / "scripts").glob("*.py") if (path.parent / "scripts").exists() else []:
        src = script.read_text(errors="replace")
        for mod in re.findall(r"^\s*(?:import|from)\s+([a-zA-Z_][\w]*)", src, re.M):
            if mod not in sys.stdlib_module_names and mod != "__future__":
                rep.warn(f"{script.relative_to(bundle)}: imports '{mod}', which may be missing in the offline sandbox")


def projection(bundle: Path, rep: Report, tasks: int, setup_min: float) -> None:
    cfg = bundle / "eval_config.yaml"
    if not cfg.exists():
        rep.warn("eval_config.yaml not found; cannot project the 12-hour budget")
        return
    text = cfg.read_text()
    m = re.search(r"max_time_minutes\s*:\s*([\d.]+)", text)
    if not m:
        rep.warn("eval_config.yaml has no max_time_minutes")
        return
    cap = float(m.group(1))
    worst = tasks * (cap + setup_min) / 60
    msg = f"worst case {worst:.1f} h for {tasks} tasks at {cap} min cap + {setup_min} min setup"
    if cap <= 1.5:
        rep.error(f"max_time_minutes={cap}: looks like the sample budget (1 min / 10 calls); scores near zero")
    if worst > 12:
        rep.warn(msg + " — only safe if most tasks finish early; run tools/budget_model.py")
    else:
        print(f"  budget: {msg}")


def validate(bundle: Path, tasks: int, setup_min: float, track: str = "small") -> Report:
    rep = Report()
    if not (bundle / "agent.yaml").is_file():
        rep.error("agent.yaml is missing at the bundle root")

    total = 0
    models: dict[str, set[str]] = {}
    adapters: set[str] = set()
    for path in sorted(bundle.rglob("*")):
        rel = path.relative_to(bundle).as_posix()
        if path.is_symlink():
            rep.error(f"{rel}: symlinks are not allowed")
            continue
        if path.is_dir():
            continue
        if any(part.startswith(".") for part in path.relative_to(bundle).parts) or "__pycache__" in rel:
            rep.warn(f"{rel}: hidden or cache file will be skipped when zipping")
            continue
        total += path.stat().st_size
        if path.suffix.lower() not in ALLOWED_EXT:
            rep.error(f"{rel}: extension '{path.suffix}' not in the allow-list")
        if path.suffix in {".md", ".yaml", ".yml", ".txt"} and "scripts" not in path.parts:
            text = path.read_text(errors="replace")
            check_braces(rel, text, rep)
            if path.suffix in {".yaml", ".yml"}:
                for mm in MODEL_RE.finditer(text):
                    models.setdefault(mm.group(1), set()).add(rel)
                adapters.update(ADAPTER_RE.findall(text))
                for key, ref in PATH_KEYS_RE.findall(text):
                    if key == "!include":
                        # adk_submission/yaml_loader.py: resolved from the including file's
                        # directory; only escaping the bundle root is an error.
                        target = (path.parent / ref).resolve()
                        if not target.is_relative_to(bundle.resolve()):
                            rep.error(f"{rel}: !include '{ref}' escapes the bundle")
                        elif not target.is_file():
                            rep.error(f"{rel}: !include '{ref}' not found")
                    elif ".." in ref.split("/"):
                        rep.error(f"{rel}: path '{ref}' contains '..'")
        if path.name == "SKILL.md":
            check_skill(path, bundle, rep)

    if total > MAX_BYTES:
        rep.error(f"bundle is {total / 1024**3:.2f} GiB > 3 GiB")
    if len(models) > 1:
        rep.error(f"more than one model named: { {k: sorted(v) for k, v in models.items()} }")
    if not models:
        rep.warn("no `model:` found in any agent YAML")
    for name in models:
        if name not in ALLOWED_MODELS[track]:
            rep.error(f"model '{name}' is not allowed for track '{track}' (allowed: {sorted(ALLOWED_MODELS[track])})")
    for name in sorted(adapters):
        d = bundle / "adapters" / name
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            if not (d / f).is_file():
                rep.error(f"adapter '{name}' referenced but adapters/{name}/{f} is missing")
    print(f"  size: {total / 1024**2:.1f} MiB; model(s): {sorted(models) or 'none found'}; adapters: {sorted(adapters) or 'none'}")
    projection(bundle, rep, tasks, setup_min)
    return rep


def build_zip(bundle: Path, out: Path) -> str:
    # Byte-reproducible: sorted entries, fixed timestamps and modes, stored (no zlib differences),
    # so a Kaggle notebook running the same code yields the same sha256 as the validated local zip.
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for path in sorted(bundle.rglob("*")):
            relp = path.relative_to(bundle)
            if path.is_dir() or any(p.startswith(".") for p in relp.parts) or "__pycache__" in relp.parts:
                continue
            info = zipfile.ZipInfo(relp.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_STORED)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    marker_dir = ROOT / ".state" / "validated"
    marker_dir.mkdir(parents=True, exist_ok=True)
    (marker_dir / f"{h}.ok").write_text(f"{out}\n")
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--zip", type=Path, help="write submission zip here and record a validation marker")
    ap.add_argument("--tasks", type=int, default=120)
    ap.add_argument("--setup-min", type=float, default=0.5, help="per-task sandbox/setup overhead in minutes")
    ap.add_argument("--track", choices=sorted(ALLOWED_MODELS), default="small",
                    help="'small' (default) allows only E4B/E2B; 'any' allows every competition model")
    args = ap.parse_args()

    bundle = args.bundle.resolve()
    print(f"Validating {bundle} (track: {args.track})")
    rep = validate(bundle, args.tasks, args.setup_min, args.track)
    for w in rep.warnings:
        print(f"  WARN  {w}")
    for e in rep.errors:
        print(f"  ERROR {e}")
    if rep.errors:
        print(f"NO-GO: {len(rep.errors)} error(s)")
        return 1
    print("GO")
    if args.zip:
        h = build_zip(bundle, args.zip.resolve())
        print(f"Wrote {args.zip} sha256={h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
