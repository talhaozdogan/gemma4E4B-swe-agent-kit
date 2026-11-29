#!/usr/bin/env python3
"""BM25 + identifier localizer for an issue in a Python repo. Stdlib only (offline sandbox).

Usage: python localize.py --query "identifiers, error messages, option names from the issue" [--repo DIR]
       python localize.py --issue-file FILE      (offline benchmarks; the agent passes --query)
"""
import argparse
import ast
import math
import os
import re
import sys
from collections import Counter

SKIP_DIRS = {".git", ".hg", ".tox", ".nox", ".venv", "venv", "env", "node_modules", "build", "dist",
             "__pycache__", "site-packages", "docs", "doc", "examples", "benchmarks", ".eggs", "scripts"}
SKIP_FILES = {"__main__.py", "setup.py", "noxfile.py", "conftest.py"}  # demos and tooling, rarely the fix
TEST_DIR_NAMES = {"tests", "test", "testing"}
STOP = set("""a an the and or not no of to in on for with by from at as is are was were be been being this that these
those it its if then else when while do does did done can could should would will shall may might must have has had
i we you he she they them our your their there here what which who whom how why where also just only very more most
some any all each every such than too into over under up down out about after before again once same other new use
used using get set none true false self return def class import python file line error issue bug fix expected actual
behavior behaviour work works working example code would like""".split())
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def split_ident(tok):
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").split()
    return [p.lower() for p in parts if len(p) > 1]


def tokens(text):
    out = []
    for w in WORD.findall(text):
        low = w.lower()
        if low not in STOP and len(low) > 1:
            out.append(low)
        sub = split_ident(w)
        if len(sub) > 1:
            out.extend(s for s in sub if s not in STOP)
    return out


def is_test_path(rel):
    parts = rel.split(os.sep)
    name = parts[-1]
    return (any(p in TEST_DIR_NAMES for p in parts[:-1]) or name.startswith("test_")
            or name.endswith("_test.py") or name == "conftest.py")


def walk(repo):
    src, tests = [], []
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for f in files:
            if f.endswith(".py") and f not in SKIP_FILES:
                rel = os.path.relpath(os.path.join(root, f), repo)
                (tests if is_test_path(rel) else src).append(rel)
    return src, tests


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def score(self, i, query):
        d, dl, s = self.docs[i], self.lens[i], 0.0
        for t, qf in query.items():
            if t in d:
                tf = d[t]
                s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avg)) * (1 + math.log(qf))
        return s


def code_identifiers(issue):
    """Identifiers that look like code: backticked, dotted, snake_case or CamelCase."""
    ids = set(re.findall(r"`([^`]+)`", issue))
    ids |= set(re.findall(r"\b[A-Za-z_]+(?:\.[A-Za-z_]+)+\b", issue))
    ids |= set(re.findall(r"\b[a-z]+_[a-z0-9_]+\b", issue))
    ids |= set(re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z]+\b", issue))
    out = set()
    for i in ids:
        for part in re.split(r"[.\s()\[\],:=]+", i):
            if part and WORD.fullmatch(part) and part.lower() not in STOP:
                out.add(part)
    return out


def find_repo(arg):
    """The task repo: --repo, else the sandbox's working directory ($PWD; skill scripts run from a temp dir), else
    /workspace (the scorer's path)."""
    for c in (arg, os.environ.get("PWD"), "/workspace"):
        if c and os.path.isdir(os.path.join(c, ".git")):
            return c
    return arg or os.environ.get("PWD") or "/workspace"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    ap.add_argument("--query")
    ap.add_argument("--issue-file")
    ap.add_argument("--top-files", type=int, default=10)
    ap.add_argument("--top-funcs", type=int, default=15)
    args = ap.parse_args()
    args.repo = find_repo(args.repo)

    if args.query:
        issue = args.query
    elif args.issue_file:
        issue = open(args.issue_file, encoding="utf-8", errors="replace").read()
    else:
        print("pass --query with identifiers, error messages and option names from the issue")
        return 2
    query = Counter(tokens(issue))
    idents = code_identifiers(issue)
    src, tests = walk(args.repo)
    if not src:
        print("no Python source files found under", args.repo)
        return 1

    texts, funcs = {}, []
    for rel in src:
        try:
            text = open(os.path.join(args.repo, rel), encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        texts[rel] = text
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                end = getattr(node, "end_lineno", node.lineno)
                if isinstance(node, ast.ClassDef):
                    end = min(end, node.lineno + 40)
                body = "\n".join(lines[node.lineno - 1:end])
                kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else ("class" if isinstance(node, ast.ClassDef) else "def")
                funcs.append((rel, node.name, kind, node.lineno, end, body))

    file_list = list(texts)
    path_tokens = [tokens(f.replace(os.sep, " ").replace(".py", "")) for f in file_list]
    fdocs = [tokens(texts[f]) + path_tokens[i] * 3 for i, f in enumerate(file_list)]
    fbm = BM25(fdocs)
    fscores = []
    for i, f in enumerate(file_list):
        s = fbm.score(i, query)
        defs = set(re.findall(r"^\s*(?:async\s+def|def|class)\s+(\w+)", texts[f], re.M))
        s += 3.0 * len(defs & idents)
        fscores.append((s, f))
    fscores.sort(reverse=True)

    print(f"ISSUE TERMS: {', '.join(t for t, _ in query.most_common(12))}")
    if idents:
        print(f"CODE IDENTIFIERS: {', '.join(sorted(idents)[:15])}")
    # At most 2 near-duplicates (same directory and name stem before the first digit, e.g. tutorial001..009)
    per_dir, shown_files = Counter(), []
    for s, f in fscores:
        if s <= 0 or len(shown_files) >= args.top_files:
            break
        d = os.path.join(os.path.dirname(f), re.split(r"\d", os.path.basename(f))[0])
        if per_dir[d] < 2:
            per_dir[d] += 1
            shown_files.append((s, f))
    print("\nTOP FILES (tests excluded)")
    top_files = [f for s, f in shown_files]
    for s, f in shown_files:
        print(f"  {s:7.2f}  {f}")

    if funcs:
        fdoc = [tokens(b) + tokens(n) * 3 for _, n, _, _, _, b in funcs]
        fn_bm = BM25(fdoc)
        file_rank = {f: r for r, (_, f) in enumerate(fscores)}
        scored = []
        for i, (rel, name, kind, a, b, _) in enumerate(funcs):
            s = fn_bm.score(i, query) + (4.0 if name in idents else 0.0)
            s *= 1.0 + 0.5 / (1 + file_rank.get(rel, 999) / 5)
            scored.append((s, rel, name, kind, a, b))
        scored.sort(reverse=True)
        print("\nTOP FUNCTIONS / CLASSES")
        for s, rel, name, kind, a, b in scored[:args.top_funcs]:
            if s > 0:
                print(f"  {s:7.2f}  {rel}:{a}-{b}  {kind} {name}")

    print("\nRELATED TESTS")
    shown = 0
    for f in top_files[:5]:
        stem = os.path.splitext(os.path.basename(f))[0].lstrip("_")
        if not stem or stem == "init":
            stem = os.path.basename(os.path.dirname(f))
        hits = [t for t in tests if stem and stem in os.path.basename(t)]
        if hits:
            print(f"  {f} -> {', '.join(sorted(hits)[:3])}")
            shown += 1
    if not shown:
        print("  none matched by name; try: grep -rln '<function name>' tests | head")
    return 0


if __name__ == "__main__":
    sys.exit(main())
