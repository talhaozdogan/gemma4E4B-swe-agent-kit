#!/usr/bin/env python3
"""PostToolUse hook (Edit|Write): fast checks on files under agent/.

- Prompt and YAML text may contain no brace placeholder other than {problem_description}
  (ADK templates instructions; any other {word} raises KeyError on every task).
- YAML files must parse (custom tags such as !include are accepted).
- SKILL.md frontmatter `name` must equal its directory name and be kebab-case.

Exit code 2 sends stderr back to Claude so it fixes the file immediately.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
ALLOWED_PLACEHOLDERS = {"problem_description"}
BRACE = re.compile(r"\{([^{}\n]*)\}")
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def brace_issues(text: str) -> list[str]:
    issues = []
    for m in BRACE.finditer(text):
        inner = m.group(1).strip()
        if inner not in ALLOWED_PLACEHOLDERS:
            line = text.count("\n", 0, m.start()) + 1
            issues.append(f"line {line}: brace placeholder '{{{inner}}}' is not allowed")
    if text.count("{") != text.count("}"):
        issues.append("unbalanced braces")
    return issues


def yaml_issues(text: str) -> list[str]:
    try:
        import yaml  # type: ignore
    except ImportError:
        return []

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
    try:
        yaml.load(text, Loader=Loader)
    except yaml.YAMLError as e:
        return [f"YAML parse error: {e}"]
    return []


def skill_issues(path: Path, text: str) -> list[str]:
    m = re.match(r"^---\n(.*?)\n---", text, re.S)
    if not m:
        return ["SKILL.md has no YAML frontmatter"]
    name = None
    for line in m.group(1).splitlines():
        if line.startswith("name:"):
            name = line.split(":", 1)[1].strip().strip("'\"")
    issues = []
    if not name:
        issues.append("SKILL.md frontmatter has no name")
    elif name != path.parent.name:
        issues.append(f"skill name '{name}' must equal directory '{path.parent.name}'")
    elif not KEBAB.match(name):
        issues.append(f"skill name '{name}' must be kebab-case")
    return issues


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    file_path = (payload.get("tool_input") or {}).get("file_path")
    if not file_path:
        return 0
    path = Path(file_path).resolve()
    try:
        rel = path.relative_to(ROOT)
    except ValueError:
        return 0
    if not rel.parts or rel.parts[0] != "agent" or not path.exists():
        return 0

    text = path.read_text(errors="replace")
    issues: list[str] = []
    in_scripts = "scripts" in rel.parts
    if path.suffix in {".md", ".yaml", ".yml", ".txt"} and not in_scripts:
        issues += brace_issues(text)
    if path.suffix in {".yaml", ".yml"}:
        issues += yaml_issues(text)
    if path.name == "SKILL.md":
        issues += skill_issues(path, text)

    if issues:
        print(f"[validate_on_edit] {rel}:\n  - " + "\n  - ".join(issues), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
