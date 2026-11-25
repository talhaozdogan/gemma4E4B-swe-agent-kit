"""Shared pieces of plan B (docs/context/plan-b.md): what an action targets, when two actions make the same
decision, the step-k hint, and the checks that keep hindsight out of the training text. Stdlib only, so the Kaggle
notebooks can embed it next to tools/serving_check.py.

An action is (tool name, arguments dict). Two actions make the same decision when they use the same tool on the same
target: edits of the same file (edit text is free: E4B writes its own content), reads of the same file and region,
commands of the same family on overlapping paths (searches: a shared pattern), the same skill script, a submit. The judge's correction fixes the decision;
E4B's own sample, if it makes the same decision, becomes the step-k turn.
"""
import json
import re
import shlex

PATH_KEYS = ("filepath", "file_path", "path")
# DeepSeek teachers (open weights, MIT): model name, $/1M tokens at peak for cache hit, cache miss, output; off-peak
# (weekends, weekdays outside 01-04 and 06-10 UTC) is half. api-docs.deepseek.com/quick_start/pricing, 2026-11-25.
TEACHERS = {"pro": ("deepseek-v4-pro", 0.044, 1.32, 3.96), "flash": ("deepseek-flash", 0.006, 0.30, 1.20)}
CMD_FAMILIES = {
    "test": ("pytest", "py.test", "unittest", "tox", "nox"),
    "search": ("grep", "rg", "ag", "ack", "find", "fd", "git grep"),
    "view": ("cat", "head", "tail", "sed", "nl", "less", "awk", "wc"),
    "list": ("ls", "tree"),
    "git": ("git",),
    "python": ("python", "python3"),
    "install": ("pip", "uv"),
}
LEAK = re.compile(r"\bhint\b|\bthe note\b|\bas (suggested|instructed|told)\b|\bi was told\b|\bthe instruction\b|"
                  r"\bnext step (says|is to)\b|\bgold\b|\breference (fix|patch|solution)\b", re.I)
_PATHISH = re.compile(r"[\w.\-]+(?:/[\w.\-]+)+|[\w\-]+\.(?:py|pyi|cfg|toml|ini|txt|rst|md|json|yaml|yml)\b")


def overflow_ids(run) -> set:
    """Runs ended as sandbox_error because the prompt outgrew the context window (litellm ContextWindowExceededError):
    the agent's own failure, judged and hinted like any other; other sandbox errors are infrastructure."""
    from pathlib import Path
    f = Path(run) / "agent_errors.jsonl"
    if not f.exists():
        return set()
    return {x.get("instance_id") for x in map(json.loads, f.read_text().splitlines() if f.read_text().strip() else [])
            if "ContextWindowExceeded" in str(x.get("error"))}


def norm_path(p) -> str:
    p = str(p or "").strip()
    for pre in ("/workspace/", "./"):
        while p.startswith(pre):
            p = p[len(pre):]
    return p.rstrip("/")


def parse_args(args) -> dict:
    if isinstance(args, dict):
        return args
    try:
        a = json.loads(args or "{}")
        return a if isinstance(a, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def first_action(message: dict):
    """(name, args) of the first tool call of an OpenAI-format assistant message, or None."""
    for tc in (message or {}).get("tool_calls") or []:
        fn = tc.get("function") or {}
        return fn.get("name"), parse_args(fn.get("arguments"))
    return None


def command_paths(cmd: str) -> set[str]:
    return {norm_path(m) for m in _PATHISH.findall(cmd or "") if not m.startswith(("http", "/tmp", "/usr", "/root"))}


def command_family(cmd: str) -> str:
    c = (cmd or "").strip()
    c = re.sub(r"^(cd\s+\S+\s*(&&|;)\s*)+", "", c)  # "cd /workspace && pytest ..." -> "pytest ..."
    low = c.lower()
    if re.search(r"\b(pytest|py\.test|unittest|tox|nox)\b", low):
        return "test"
    try:
        head = shlex.split(c)[:2]
    except ValueError:
        head = c.split()[:2]
    if not head:
        return ""
    joined = " ".join(head)
    for fam, words in CMD_FAMILIES.items():
        if head[0] in words or joined in words:
            return fam
    return head[0]


def target(name: str, args: dict) -> tuple:
    args = args or {}
    if name in ("read_file", "edit_file", "write_file", "get_code_neighbors", "get_code_subgraph"):
        return (name, norm_path(next((args[k] for k in PATH_KEYS if args.get(k)), "")))
    if name == "run_command":
        cmd = str(args.get("command") or "")
        return (name, command_family(cmd), tuple(sorted(command_paths(cmd))))
    if name in ("run_skill_script", "load_skill_resource"):
        return (name, args.get("skill_name"), norm_path(args.get("file_path") or args.get("script") or ""))
    if name == "load_skill":
        return (name, args.get("skill_name"))
    return (name,)


READ_SPAN = 150  # read_file returns at most 150 lines per call


def _int(x, default: int) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def read_span(args: dict) -> tuple[int, int]:
    """The lines a read_file call returns: [start, end], at most READ_SPAN lines (no range = the first 150)."""
    s = max(1, _int((args or {}).get("start_line"), 1))
    e = _int((args or {}).get("end_line"), s + READ_SPAN - 1)
    return s, min(max(e, s), s + READ_SPAN - 1)


def spans_overlap(a: tuple, b: tuple, frac: float = 0.5) -> bool:
    """The two line spans share at least `frac` of the shorter one."""
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    return inter > 0 and inter >= frac * min(a[1] - a[0] + 1, b[1] - b[0] + 1)


_VALUE_FLAGS = {"-A", "-B", "-C", "-m", "--max-count", "--include", "--exclude", "--exclude-dir", "-t", "--type",
                "-g", "--glob", "-f", "--file"}


def raw_search_patterns(cmd: str) -> list[str]:
    """The pattern arguments of a grep/rg/ag/ack/git grep (first positional or -e values) or find (-name/-path ...)
    command, as written."""
    seg = re.split(r"\s(?:\||&&|;)\s", cmd or "")[0].strip()
    seg = re.sub(r"^(cd\s+\S+\s*(&&|;)\s*)+", "", seg)
    try:
        toks = shlex.split(seg)
    except ValueError:
        toks = seg.split()
    pats = []
    if toks and toks[0] in ("find", "fd"):
        pats = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t in ("-name", "-iname", "-path", "-ipath", "-regex")]
        if toks[0] == "fd" and len(toks) > 1 and not toks[1].startswith("-"):
            pats.append(toks[1])
    elif toks:
        i = 2 if toks[:2] == ["git", "grep"] else 1
        while i < len(toks):
            t = toks[i]
            if t in ("-e", "--regexp") and i + 1 < len(toks):
                pats.append(toks[i + 1])
                i += 2
                continue
            if t.startswith("-"):
                i += 2 if t in _VALUE_FLAGS else 1
                continue
            if not pats:
                pats.append(t)
            break
    return pats


def search_patterns(cmd: str) -> set[str]:
    """raw_search_patterns split on regex alternation, lowercased, without anchors and wildcards; parts under 3 chars
    dropped."""
    out = set()
    for p in raw_search_patterns(cmd):
        for alt in re.split(r"\\?\|", p):
            for part in re.split(r"[*?\[\]]+", alt):  # globs: "*route*.py" -> "route"
                part = re.sub(r"\.(py|pyi|txt|cfg|toml|md|rst|json|ya?ml)$", "", part).strip("^$.\\ '\"").lower()
                if len(part) >= 3:
                    out.add(part)
    return out


def same_decision(a, b) -> bool:
    """a, b: (name, args). Same tool on the same target. Reads: same file and line spans sharing half of the shorter
    one (another part of the file is another decision). Commands: same family, overlapping paths (or both none) and,
    for searches, a shared pattern (one contains the other). Edits: same file (E4B writes its own content)."""
    if not a or not b or a[0] != b[0]:
        return False
    ta, tb = target(*a), target(*b)
    if a[0] == "run_command":
        if ta[1] != tb[1]:
            return False
        pa, pb = set(ta[2]), set(tb[2])
        if (pa or pb) and not pa & pb:
            return False
        if ta[1] == "search":
            sa, sb = search_patterns(str(a[1].get("command") or "")), search_patterns(str(b[1].get("command") or ""))
            if (sa or sb) and not any(x in y or y in x for x in sa for y in sb):
                return False
        return True
    if a[0] in ("read_file", "edit_file", "write_file") and (not ta[1] or not tb[1]):
        return False
    if a[0] == "read_file":
        return ta == tb and spans_overlap(read_span(a[1]), read_span(b[1]))
    return ta == tb


def describe(action) -> str:
    name, args = action
    t = target(name, args)
    if name == "run_command":
        return f"run_command: {str(args.get('command') or '')[:200]}"
    if name == "read_file" and t[1] and (args.get("start_line") or args.get("end_line")):
        s, e = read_span(args)
        return f"read_file on {t[1]} lines {s}-{e}"
    if len(t) > 1 and t[1]:
        return f"{name} on {t[1]}" if name != "run_skill_script" else f"run_skill_script {t[1]} {t[2]}"
    return name


def hint_text(correction, justification: str) -> str:
    """The step-k hint. A Python snippet is named, not shown: the judge writes it knowing the grading tests, and the
    hinted turn should be E4B's own reproduction."""
    j = " ".join(str(justification or "").split())[:400]
    name, args = correction
    if name == "run_command" and command_family(str((args or {}).get("command") or "")) == "python":
        what = "run_command: a short Python snippet that reproduces the behaviour described in the issue"
    else:
        what = describe(correction)
    return f"\n\n[Next step: {what}. Reason: {j}]"


def add_hint(messages: list, hint: str) -> list:
    """The request with the hint appended to the last tool output (or the task text at step 0). A new user message
    would move the template's last-user index and drop every earlier thought from the context."""
    msgs = [dict(m) for m in messages]
    for m in reversed(msgs):
        if m.get("role") in ("tool", "user"):
            c = m.get("content")
            if isinstance(c, str):
                m["content"] = c + hint
            elif isinstance(c, list):
                m["content"] = c + [{"type": "text", "text": hint}]
            break
    return msgs


def thought_of(message: dict) -> str:
    return str((message or {}).get("reasoning_content") or (message or {}).get("reasoning") or "")


def leaks(message: dict) -> bool:
    return bool(LEAK.search(thought_of(message)) or LEAK.search(str((message or {}).get("content") or "")))


def _pattern_pieces(p: str) -> list[str]:
    """A search pattern's literal pieces (regex syntax and globs removed), whitespace-collapsed, lowercased."""
    q = re.sub(r"\\[swdbSWDB][+*?]?|\.[*+?]|[()\[\]{}^$|?+*]", "\x00", p).replace("\\", "")
    out = []
    for x in q.split("\x00"):
        x = re.sub(r"^(async def|def|class|import|from|self\.)\s*", "", " ".join(x.split()).lower())
        if len(x) >= 3:  # "class Info" -> "info": guessing the definition of a visible name is not hindsight
            out.append(x)
    return out


def visible_patterns_ok(action, seen: str) -> bool:
    """Every literal piece of a search command's patterns appears in what was visible at that step (a hindsight
    judge must not grep for code only the reference fix shows)."""
    name, args = action
    if name != "run_command" or command_family(str(args.get("command") or "")) != "search":
        return True
    low = " ".join(seen.split()).lower()
    return all(x in low for p in raw_search_patterns(str(args.get("command") or "")) for x in _pattern_pieces(p))


def visible_paths_ok(action, seen: str) -> bool:
    """Every file the action names appears (by path or basename) in what was visible at that step."""
    name, args = action
    paths = []
    if name == "run_command":
        paths = sorted(command_paths(str(args.get("command") or "")))
    else:
        p = norm_path(next((args[k] for k in PATH_KEYS if args.get(k)), ""))
        if p and name != "write_file":
            paths = [p]
    for p in paths:
        base = p.rsplit("/", 1)[-1]
        if p not in seen and base not in seen:
            return False
    return True


_VOLATILE = [(re.compile(r"/tmp/[^\s\"'\\]+"), "/tmp/X"), (re.compile(r"0x[0-9a-fA-F]+"), "0xH"),
             (re.compile(r"\b[0-9a-f]{8,}\b"), "H"), (re.compile(r"\d+(\.\d+)?"), "N"), (re.compile(r"\s+"), " ")]


def volatile_norm(s: str) -> str:
    for rx, rep in _VOLATILE:
        s = rx.sub(rep, s)
    return s.strip()
