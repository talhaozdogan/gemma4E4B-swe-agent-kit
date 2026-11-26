#!/usr/bin/env python3
"""code-nav (E023 'alternative'): AST symbol ranker, line-numbered reader, test mapper, multi-site packet writer.
Stdlib only. The agent calls it with args mode and one of query / symbol / file / sites:

    mode search       query  -> Top-5 path::Symbol [start:end] with normalized scores
    mode read_symbol  symbol -> the body with L<n>: prefixes (+15 lines), callers and callees
    mode find_tests   file   -> up to 2 ranked existing pytest targets (-k <stem> for files with > 40 tests)
    mode write_packet sites  -> Target A (locator_a) or Target B (locator_b): 1-3 sites, comma-separated

Offline (Step 2 benchmark): import nav; idx = nav.build_index(repo); nav.rank(idx, query, weights).
"""
import argparse
import ast
import os
import re
import sys

SKIP_DIRS = {".git", ".hg", ".tox", ".nox", ".venv", "venv", "env", "node_modules", "build", "dist", "__pycache__",
             "site-packages", ".eggs", ".mypy_cache", ".pytest_cache"}
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
STOP = set("""a an the and or not no of to in on for with by from at as is are was were be been being this that these
those it its if then else when while do does did done can could should would will shall may might must have has had
we you he she they them our your their there here what which who whom how why where also just only very more most
some any all each every such than too into over under up down out about after before again once same other new use
used using get set none true false self return def class import python file line error issue bug fix expected actual
behavior behaviour work works working example code would like when should currently instead""".split())
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
QUOTED = re.compile(r"`([^`\n]{4,200})`|'([^'\n]{4,200})'|\"([^\"\n]{4,200})\"")
DEFAULT_W = {"name": 5.0, "literal": 6.0, "path": 3.0, "body": 1.0, "body_ident": 2.0, "test": 3.0}
MAX_FILES, MAX_BYTES = 4000, 400_000


def split_ident(tok):
    return [p.lower() for p in re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").split() if len(p) > 2]


def words(text):
    out = set()
    for w in WORD.findall(text or ""):
        out.update(x for x in split_ident(w) if x not in STOP)
    return out


def codeish(t):
    return bool("_" in t.strip("_") or re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]|[A-Za-z]\d", t))


def py_files(repo):
    out = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(files):
            if f.endswith(".py") and not f.startswith("."):  # .adk_exec_<hash>.py: ADK's call wrapper (Step 1)
                p = os.path.join(root, f)
                rel = os.path.relpath(p, repo).replace(os.sep, "/")
                try:
                    if os.path.getsize(p) <= MAX_BYTES:
                        out.append(rel)
                except OSError:
                    pass
        if len(out) >= MAX_FILES:
            break
    return out


def module_name(rel):
    m = rel[:-3].replace("/", ".")
    if m.startswith("src."):
        m = m[4:]
    return m[:-9] if m.endswith(".__init__") else m


def _start(node):
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def parse_file(repo, rel):
    try:
        src = open(os.path.join(repo, rel), encoding="utf-8", errors="replace").read()
        return src, ast.parse(src)
    except (SyntaxError, ValueError, OSError, RecursionError):
        return None, None


def symbols_of(src, tree):
    lines = src.splitlines()
    out = []

    def add(node, qual, cls):
        s, e = _start(node), getattr(node, "end_lineno", node.lineno)
        body = "\n".join(lines[s - 1:e])
        out.append({"qual": qual, "name": node.name, "cls": cls, "start": s, "end": e,
                    "sig": lines[node.lineno - 1].strip() if node.lineno - 1 < len(lines) else "",
                    "body": body, "words": words(body), "idents": set(WORD.findall(body)),
                    "kind": "class" if isinstance(node, ast.ClassDef) else "def"})

    for n in _defs(tree.body):
        add(n, n.name, None)
        if isinstance(n, ast.ClassDef):
            for m in _defs(n.body):
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(m, f"{n.name}.{m.name}", n.name)
    return out


def _defs(stmts):
    """def/class statements, also inside if/try/with blocks (Step 1 run 3: add-trailing-comma's _plugins/match.py
    defines everything under 'if sys.version_info >= (3, 10):', so read_symbol listed no symbols at all)."""
    for n in stmts:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield n
        elif isinstance(n, (ast.If, ast.Try, ast.With, ast.AsyncWith)) or type(n).__name__ == "TryStar":
            for field in ("body", "orelse", "finalbody"):
                yield from _defs(getattr(n, field, None) or [])
            for h in getattr(n, "handlers", None) or []:
                yield from _defs(h.body)


def imported_modules(tree):
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module)
            mods.update(f"{n.module}.{a.name}" for a in n.names)
    return mods


def build_index(repo):
    """{'files': {rel: {'symbols', 'path_words', 'module'}}, 'tests': {rel: {'imports', 'words', 'n_tests', 'src'}}}"""
    idx = {"repo": repo, "files": {}, "tests": {}}
    for rel in py_files(repo):
        src, tree = parse_file(repo, rel)
        if tree is None:
            continue
        if TEST_PATH.search(rel):
            names = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name.startswith("test")]
            idx["tests"][rel] = {"imports": imported_modules(tree), "n_tests": len(names), "src": src,
                                 "words": words(rel + " " + " ".join(names) + " " + (ast.get_docstring(tree) or ""))}
        else:
            idx["files"][rel] = {"symbols": symbols_of(src, tree), "module": module_name(rel),
                                 "path_words": words(rel.replace("/", " ").replace(".py", "")),
                                 "lines": len(src.splitlines())}
    return idx


def parse_query(q):
    q = q or ""
    lits = [next(g for g in m.groups() if g) for m in QUOTED.finditer(q)]
    idents = {t for t in WORD.findall(q) if len(t) > 2 and t.lower() not in STOP}
    paths = {t for t in re.findall(r"[\w./-]+\.py\b|[\w-]+/[\w./-]+", q)}
    return {"literals": [l for l in lits if len(l.strip()) >= 4], "idents": idents,
            "code_idents": {t for t in idents if codeish(t)}, "words": words(q),
            "path_words": set().union(*[words(p.replace("/", " ").replace(".py", "")) for p in paths]) if paths else set()}


FEATURES = ("name", "literal", "path", "body", "body_ident", "test")


def features(idx, query):
    """Per symbol with any signal: dict(site, sig, file, start, end, kind, f=[name, literal, path, body, body_ident,
    test]). rank() is the weighted sum of f; the Step 2 benchmark tunes the weights on exactly these features."""
    q = parse_query(query)
    boosted = set()
    for t in idx["tests"].values():  # reverse lookup: test files that match the issue's words
        if q["words"] & t["words"]:
            boosted.update(t["imports"])
    out = []
    for rel, f in idx["files"].items():
        path_hit = len(q["path_words"] & f["path_words"]) + (1 if any(p in rel for p in q["idents"] if "/" in p) else 0)
        test_hit = 1 if (f["module"] in boosted or any(m.startswith(f["module"] + ".") for m in boosted)) else 0
        for s in f["symbols"]:
            fv = [sum(1 for t in q["idents"] if t == s["name"] or t == s["cls"] or t == s["qual"]),
                  sum(1 for l in q["literals"] if l in s["body"]), path_hit, min(10, len(q["words"] & s["words"])),
                  min(5, len(q["code_idents"] & s["idents"])), test_hit]
            if any(fv):
                out.append({"site": f"{rel}::{s['qual']}", "sig": s["sig"], "file": rel, "start": s["start"],
                            "end": s["end"], "kind": s["kind"], "f": fv})
    return out


def rank(idx, query, w=None):
    """(symbols ranked [{'site','score','sig','file','start','end'}], file scores {rel: max symbol score})."""
    w = {**DEFAULT_W, **(w or {})}
    wv = [w[k] for k in FEATURES]
    out, files = [], {}
    for s in features(idx, query):
        score = sum(a * b for a, b in zip(wv, s["f"]))
        if score > 0:
            out.append(dict(s, score=score))
            files[s["file"]] = max(files.get(s["file"], 0), score)
    out.sort(key=lambda x: (-x["score"], x["kind"] == "class", len(x["file"]), x["start"]))
    return out, files


def localize_rank(repo, issue, top_files=10, top_funcs=15):
    """The localize skill's ranking, line for line (agent/skills/localize/scripts/localize.py main(), shipped beside
    this file as localize.py): BM25 over source files with path tokens x3 plus +3 per defined name the issue names,
    then BM25 over functions/classes boosted by their file's rank. Returns (top files [(score, rel)], top functions
    [(score, rel, name, kind, start, end)], all file scores [(score, rel)]). User decision 2026-11-26: code-nav's
    search uses this ranker (Step 2: localize 0.88 vs code-nav 0.87 held-out file@5)."""
    import math  # noqa: F401  (localize's BM25 needs it in that module)
    from collections import Counter
    import localize as L
    query = Counter(L.tokens(issue))
    idents = L.code_identifiers(issue)
    src, _tests = L.walk(repo)
    src = [r for r in src if not os.path.basename(r).startswith(".")]  # ADK's .adk_exec_<hash>.py wrapper holds the query
    texts, funcs = {}, []
    for rel in src:
        try:
            text = open(os.path.join(repo, rel), encoding="utf-8", errors="replace").read()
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
                kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else (
                    "class" if isinstance(node, ast.ClassDef) else "def")
                funcs.append((rel, node.name, kind, node.lineno, end, body))
    if not texts:
        return [], [], []
    file_list = list(texts)
    path_tokens = [L.tokens(f.replace(os.sep, " ").replace(".py", "")) for f in file_list]
    fdocs = [L.tokens(texts[f]) + path_tokens[i] * 3 for i, f in enumerate(file_list)]
    fbm = L.BM25(fdocs)
    fscores = []
    for i, f in enumerate(file_list):
        s = fbm.score(i, query)
        defs = set(re.findall(r"^\s*(?:async\s+def|def|class)\s+(\w+)", texts[f], re.M))
        s += 3.0 * len(defs & idents)
        fscores.append((s, f))
    fscores.sort(reverse=True)
    per_dir, shown = Counter(), []
    for s, f in fscores:
        if s <= 0 or len(shown) >= top_files:
            break
        d = os.path.join(os.path.dirname(f), re.split(r"\d", os.path.basename(f))[0])
        if per_dir[d] < 2:
            per_dir[d] += 1
            shown.append((s, f))
    scored = []
    if funcs:
        fdoc = [L.tokens(b) + L.tokens(n) * 3 for _, n, _, _, _, b in funcs]
        fn_bm = L.BM25(fdoc)
        file_rank = {f: r for r, (_, f) in enumerate(fscores)}
        for i, (rel, name, kind, a, b, _) in enumerate(funcs):
            s = fn_bm.score(i, query) + (4.0 if name in idents else 0.0)
            s *= 1.0 + 0.5 / (1 + file_rank.get(rel, 999) / 5)
            scored.append((s, rel, name, kind, a, b))
        scored.sort(reverse=True)
    return shown, [x for x in scored[:top_funcs] if x[0] > 0], fscores


def search(repo, query, k=5):
    """What code-nav's search mode prints and records, and what the Step 2 benchmark scores: the localize ranking,
    each function/class mapped to its path::Name site (decorators included in the span, as read_symbol uses)."""
    files, funcs, fsc = localize_rank(repo, query)
    syms, cache = [], {}
    for score, rel, name, kind, a, b in funcs:
        if rel not in cache:
            src, tree = parse_file(repo, rel)
            cache[rel] = symbols_of(src, tree) if tree is not None else []
        s = next((x for x in cache[rel] if x["name"] == name and x["start"] <= a <= x["end"]), None)
        site = f"{rel.replace(os.sep, '/')}::{s['qual']}" if s else f"{rel.replace(os.sep, '/')}:{a}:{b}"
        syms.append({"site": site, "file": rel.replace(os.sep, "/"), "start": s["start"] if s else a,
                     "end": s["end"] if s else b, "kind": "class" if kind == "class" else "def",
                     "sig": s["sig"] if s else name, "score": score})
        if len(syms) >= k:
            break
    top = syms[0]["score"] if syms else 1.0
    ftop = fsc[0][0] if fsc and fsc[0][0] > 0 else 1.0
    return {"files": [f.replace(os.sep, "/") for _, f in files[:k]],
            "syms": [dict(x, score=x["score"] / top) for x in syms],
            "file_scores": {f.replace(os.sep, "/"): round(s / ftop, 3) for s, f in fsc[:10] if s > 0}}


def resolve(repo, site):
    """'path::Qual' or 'path:start:end' -> (rel, symbol dict or None, start, end, src)."""
    site = module_site(repo, site.strip().strip("`'\"").strip())
    qual, a, b = None, 0, 0
    m = re.match(r"(.+?\.py)(?:::?|\s+)(.*)$", site)  # path::Name, path:Name, path:12, path:12:40, path:12-40
    rel, rest = (m.group(1), m.group(2).strip()) if m else (site, "")
    nums = re.fullmatch(r"L?(\d+)(?:\s*[:-]\s*L?(\d+))?", rest)
    if nums:
        a = int(nums.group(1))
        b = int(nums.group(2)) if nums.group(2) else a
    elif rest:
        qual = rest.split("(")[0].strip()
    rel = rel.strip().lstrip("./")
    src, tree = parse_file(repo, rel)
    if tree is None:
        return rel, None, 0, 0, src
    syms = symbols_of(src, tree)
    if qual:
        for s in syms:
            if s["qual"] == qual:
                return rel, s, s["start"], s["end"], src
        for s in syms:  # Class.method given as method, or a dotted tail
            if s["name"] == qual.split(".")[-1]:
                return rel, s, s["start"], s["end"], src
        return rel, None, 0, 0, src
    if a:  # a single line: its innermost enclosing symbol, else 30 lines around it
        if a == b:
            inner = [s for s in syms if s["start"] <= a <= s["end"] and s["kind"] != "class"] or \
                    [s for s in syms if s["start"] <= a <= s["end"]]
            if inner:
                s = min(inner, key=lambda x: x["end"] - x["start"])
                return rel, s, s["start"], s["end"], src
            return rel, None, max(1, a - 15), a + 15, src
        return rel, None, a, b, src
    return rel, None, 0, 0, src


def module_site(repo, site):
    """A dotted module name -> its file: 'sqlglot.dialects.tsql' -> sqlglot/dialects/tsql.py, 'pkg.mod.Name' ->
    pkg/mod.py::Name (Step 1 run 3: locator_b sent sqlglot.dialects.tsql as a site). Anything else is returned as is."""
    base, _, tail = site.partition("::")
    if ".py" in base or "/" in base or "." not in base or not re.fullmatch(r"[\w.]+", base):
        return site
    parts = base.split(".")
    for k in range(len(parts), 0, -1):
        for root in ("", "src/"):
            for cand in (root + "/".join(parts[:k]) + ".py", root + "/".join(parts[:k]) + "/__init__.py"):
                if os.path.isfile(os.path.join(repo, cand)):
                    rest = ".".join(x for x in (".".join(parts[k:]), tail) if x)
                    return cand + (f"::{rest}" if rest else "")
    return site


def file_ranked(repo, rel, query):
    """(all symbols of rel, the ones the search ranker scores above 0 for query, best first)."""
    src, tree = parse_file(repo, rel)
    syms = symbols_of(src, tree) if tree is not None else []
    hits = []
    if query and syms:
        for score, r, name, kind, a, b in localize_rank(repo, query, top_funcs=10 ** 6)[1]:
            if r.replace(os.sep, "/") == rel:
                s = next((x for x in syms if x["name"] == name and x["start"] <= a <= x["end"]), None)
                if s and s not in hits:
                    hits.append(s)
    return syms, hits


def outline(repo, rel, query="", k=25):
    """rel's symbols as ready-to-copy sites, the best match for the last search query first."""
    syms, hits = file_ranked(repo, rel, query)
    order = hits + [s for s in syms if s not in hits]
    return "\n".join(f"{rel}::{s['qual']} [{s['start']}:{s['end']}]  {s['sig'][:90]}" for s in order[:k]) or "(none)"


def numbered(lines, a, b):
    return "\n".join(f"L{i}: {lines[i - 1]}" for i in range(max(1, a), min(len(lines), b) + 1))


def read_symbol(repo, site, ctx=15, cap=4300, query=""):
    rel, s, a, b, src = resolve(repo, site)
    if src is None:
        res = search(repo, site)
        return (f"NOT FOUND: {rel} is not a file. Search results for it (use one of these sites):\n" + "\n".join(
            f"{r['score']:.2f}  {r['site']} [{r['start']}:{r['end']}]  {r['sig'][:100]}" for r in res["syms"])
            if res["syms"] else f"NOT FOUND: {rel} (give path::Name exactly as search printed it)")
    if not a:  # a bare path or an unknown name: the file's sites to copy (run 3 listed bare names, then got bare paths)
        named = re.match(r".+?\.py(?:::?|\s+)(.+)$", site.strip())
        return (f"NOT FOUND: {('no symbol ' + named.group(1).strip() + ' in ' + rel) if named else rel + ' is a file'}. "
                f"Give one of its sites exactly as written here (path::Name):\n" + outline(repo, rel, query))
    lines = src.splitlines()
    head = f"{rel} lines {a}-{b}" + (f" ({s['qual']})" if s else "")
    text = numbered(lines, a - ctx, b + ctx)
    if len(text) > cap - 900:
        top, bot = numbered(lines, a - 5, a + 60), numbered(lines, b - 20, b + 5)
        text = top + "\n[... middle lines cut: read_symbol with path:start:end for them]\n" + bot
    rel_out = [head, text]
    if s:
        tree = ast.parse(src)
        defs = {x["name"]: x for x in symbols_of(src, tree)}
        node = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and _start(n) == s["start"]), None)
        callees = []
        for n in ast.walk(node) if node else []:
            if isinstance(n, ast.Call):
                nm = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else None)
                if nm in defs and nm != s["name"] and nm not in callees:
                    callees.append(nm)
        if callees:
            rel_out.append("Callees: " + "; ".join(f"L{defs[c]['start']}: {defs[c]['sig']}" for c in callees[:8]))
        callers = [f"{rel}:L{x['start']} {x['qual']}" for x in defs.values()
                   if x["name"] != s["name"] and re.search(r"\b" + re.escape(s["name"]) + r"\(", x["body"])][:5]
        if callers:
            rel_out.append("Callers in this file: " + "; ".join(callers))
    return "\n".join(rel_out)[:cap]


def find_tests(repo, rel, symbol=None, idx=None, k=2):
    idx = idx or build_index(repo)
    mod = module_name(rel)
    base = os.path.basename(rel)[:-3]
    names = {s["name"] for s in (idx["files"].get(rel) or {}).get("symbols", [])}
    scored = []
    for t, info in idx["tests"].items():
        if os.path.basename(t) == "conftest.py":
            continue
        sc = 5 if any(m == mod or m.startswith(mod + ".") for m in info["imports"]) else 0
        sc += 2 if base in os.path.basename(t) else 0
        sc += min(5, sum(1 for n in names if re.search(r"\b" + re.escape(n) + r"\b", info["src"])))
        if sc > 0:
            scored.append((sc, t, info["n_tests"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    stem = (symbol or "").split("::")[-1].split(".")[-1] if symbol else None
    return [t + (f" -k {stem}" if (n > 40 and stem) else "") for sc, t, n in scored[:k]]


def build_packet(repo, sites, idx=None, cap=4400):
    """(text, error, tests, spans): the four blocks of a target packet, capped at cap characters (the harness prints
    at most 5,000 characters of a tool's output, so the spec's ~2,000/3,000-token caps cannot be printed whole)."""
    idx = idx or build_index(repo)
    res = [resolve(repo, s) for s in sites]
    bad = [s for s, r in zip(sites, res) if not r[2]]
    if bad:
        return None, f"NOT FOUND: {', '.join(bad)} (use path::Name exactly as search printed it)", [], {}
    files = []
    for r in res:
        if r[0] not in files:
            files.append(r[0])
    blocks, spans = [], {}
    for rel in files:  # 1. imports and module constants
        lines = (res[[x[0] for x in res].index(rel)][4] or "").splitlines()
        blocks.append(f"### {rel} (lines 1-35)\n" + "\n".join(lines[:35])[:700])
    for site, (rel, s, a, b, src) in zip(sites, res):  # 2. class skeleton for methods
        if s and s.get("cls"):
            tree = ast.parse(src)
            cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == s["cls"]), None)
            if cls:
                lines = src.splitlines()
                sk = [lines[cls.lineno - 1]]
                for m in cls.body:
                    if isinstance(m, (ast.Assign, ast.AnnAssign)):
                        sk.append(lines[m.lineno - 1])
                    elif isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if m.name == "__init__" and m.name != s["name"]:
                            sk += lines[_start(m) - 1:min(m.end_lineno, _start(m) + 34)]
                        elif m.name != s["name"]:
                            sk.append(lines[m.lineno - 1])
                blocks.append(f"### class skeleton {rel}::{s['cls']}\n" + "\n".join(sk)[:900])
    tests = []
    for rel in files:
        for t in find_tests(repo, rel, sites[0], idx):
            if t not in tests:
                tests.append(t)
    tests = tests[:2]
    used = sum(len(x) for x in blocks) + 200
    room = max(800, (cap - used) // len(sites))
    for site, (rel, s, a, b, src) in zip(sites, res):  # 3. the target bodies, numbered, +10 lines
        lines = src.splitlines()
        body = numbered(lines, a - 10, b + 10)
        if len(body) > room:
            body = numbered(lines, a - 3, a + 30) + "\n[... cut: read_symbol for the rest]\n" + numbered(lines, b - 8, b + 3)
            body = body[:room]
        blocks.append(f"### TARGET {site} (lines {a}-{b})\n{body}")
        spans[site] = [rel, a, b]
    blocks.append("### Tests that eval_candidate.py will run\n" + ("\n".join(f"pytest -q {t}" for t in tests)
                                                                  or "(none found)"))
    text = "\n\n".join(blocks)
    return text[:cap], None, tests, spans


MODES = ("search", "read_symbol", "find_tests", "write_packet")


def infer_mode(a, stage):
    """The mode key if it names a mode, else the mode the given keys imply (Step 1: E4B sent symbol, sites or query
    alone in 244 of 342 calls, and read_file, read, list or read_lines as modes)."""
    m = (a.mode or "").strip().strip("'\"").lower().replace("-", "_")
    if m in MODES:
        return m
    if m in ("write", "packet", "write_target") or a.sites:
        return "write_packet" if stage in ("locator_a", "locator_b") and a.sites else "read_symbol"
    if m.startswith(("read", "show", "open", "view", "get")) or a.symbol:
        return "read_symbol"
    if m.startswith(("test", "find_test")) or a.file:
        return "find_tests" if a.file and not a.symbol else "read_symbol"
    return "search" if a.query or m in ("", "find", "grep", "list", "locate") else "unknown"


KEYS = ("mode", "query", "symbol", "file", "sites", "site", "path", "file_path")


def norm_argv(argv):
    """ADK turns args into --key value. Step 1 run 3: E4B also wrapped keys in quotes (--"mode" "read_symbol") and sent
    lists of strings, which ADK passes as they are ('mode: read_symbol', or a bare mode and site)."""
    out, want, loose = [], False, []
    for t in argv:
        if not want and t.startswith("--"):
            k, eq, v = t[2:].partition("=")
            out.append("--" + k.strip().strip("'\"").strip() + (eq + v if eq else ""))
            want = not eq
            continue
        m = None if want else re.match(r"\s*['\"]?([a-z_]+)['\"]?\s*[:=]\s*(.*)$", t, re.S)
        if m and m.group(1) in KEYS:
            out += ["--" + m.group(1), m.group(2).strip().strip("'\"")]
        elif want:
            out.append(t)
        else:
            loose.append(t.strip().strip("'\""))
        want = False
    for t in loose:  # positional leftovers: a mode name, a site, else query words
        key = "mode" if t.lower() in MODES else ("symbol" if (".py" in t or "::" in t) else "query")
        if "--" + key not in out:
            out += ["--" + key, t]
    return out


def cli() -> int:
    sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import alt_state as S
    sys.argv[1:] = norm_argv(sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="")
    ap.add_argument("--query", default="")
    ap.add_argument("--symbol", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--sites", default="")
    ap.add_argument("--site", default="")
    ap.add_argument("--path", default="")
    ap.add_argument("--file_path", default="")
    a, _ = ap.parse_known_args()
    a.sites = a.sites or a.site
    a.symbol = a.symbol or a.path or a.file_path
    st = S.load()
    msg = S.guard(st, "nav")
    mode = infer_mode(a, st.get("active_stage") or "")
    S.count_call(st, f"nav.{mode}")
    if msg:
        S.save(st)
        print(msg)
        return 0
    repo, stage = S.repo(), st.get("active_stage") or ""
    last_q = (st.get("search_last") or {}).get("query") or (st.get("search_a") or {}).get("query") or ""
    if mode == "search":
        res = search(repo, a.query)
        if not res["syms"]:
            out = "No match. Use other words from the issue: identifiers, error messages, option or file names."
        else:
            st["search_a" if stage == "locator_a" else "search_last"] = {
                "top": [{"site": r["site"], "score": round(r["score"], 3), "sig": r["sig"]} for r in res["syms"]],
                "files": res["file_scores"], "query": a.query[:2000]}
            out = ("Top-5 (normalized score, site [start:end], signature):\n" + "\n".join(
                f"{r['score']:.2f}  {r['site']} [{r['start']}:{r['end']}]  {r['sig'][:100]}" for r in res["syms"])
                + "\nTop files: " + ", ".join(res["files"]))
        S.save(st)
        print(S.clip(out))
    elif mode == "read_symbol":
        S.save(st)
        print(S.clip(read_symbol(repo, a.symbol or a.sites.split(",")[0] or a.query or a.file, query=last_q)))
    elif mode == "find_tests":
        S.save(st)
        t = find_tests(repo, (a.file or a.symbol).split("::")[0].lstrip("./"), a.symbol or None)
        print("\n".join(f"pytest -q {x}" for x in t) or "No test file imports this module.")
    elif mode == "write_packet":
        if stage not in ("locator_a", "locator_b"):
            S.save(st)
            print("ERROR: write_packet is for locator_a and locator_b only.")
            return 0
        which = "a" if stage == "locator_a" else "b"
        sites = [s.strip() for s in re.split(r"[,;\n]", a.sites or a.symbol) if s.strip()][:3]
        if not sites:
            S.save(st)
            print("ERROR: give sites: 1 to 3 path::Name values separated by commas, as search printed them.")
            return 0
        a0 = ((st["targets"].get("a") or {}).get("sites") or [None])[0] if which == "b" else None
        picked = []
        for i, s in enumerate(sites):  # a bare file path (run 3: sent 3 times in a row) -> its best-ranked symbol
            s = sites[i] = module_site(repo, s.strip().strip("`'\"").strip())
            rel, sym, lo, _, src = resolve(repo, s)
            if src is not None and not lo and not re.match(r".+?\.py(?:::?|\s+)\S", s):
                syms, hits = file_ranked(repo, rel, last_q)
                pool = [h for h in hits if h["kind"] != "class"] + [h for h in hits if h["kind"] == "class"]
                pick = next((f"{rel}::{h['qual']}" for h in pool if f"{rel}::{h['qual']}" != a0), None)
                if pick:
                    sites[i] = pick
                    picked.append(f"{s} -> {pick}")
        if which == "b":  # diversity: never Target A's primary site
            fs = sorted(((st.get("search_a") or {}).get("files") or {}).items(), key=lambda x: -x[1])
            need_file = len(fs) > 1 and fs[1][1] >= 0.6 * fs[0][1]
            if a0 and ((need_file and sites[0].split("::")[0] == a0.split("::")[0]) or sites[0] == a0):
                S.event(st, "packet_rejected", stage=stage, sites=sites)
                S.save(st)
                print("REJECTED: Target B must differ from Target A (" + a0 + "). " +
                      ("Choose a site in a DIFFERENT FILE (the runner-up file scored within 60% of the top)." if need_file
                       else "Choose a DIFFERENT SYMBOL (a different file is also fine).") + " Then call write_packet again.")
                return 0
        text, err, tests, spans = build_packet(repo, sites)
        if err:
            S.save(st)
            bad = next((s for s in sites if not resolve(repo, s)[2]), sites[0])
            rel, _, _, _, src = resolve(repo, bad)
            print(err + ("" if src is None else f"\nSites in {rel} (best match first):\n" + outline(repo, rel, last_q, k=15)))
            return 0
        (S.sdir() / f"target_{which}.md").write_text(text)
        st["targets"][which] = {"sites": sites, "tests": tests, "spans": spans}
        st["stage_done"] = True
        S.event(st, "packet", stage=stage, which=which, sites=sites, tests=tests, chars=len(text))
        S.save(st)
        if picked:
            S.event(st, "site_picked", stage=stage, picked=picked)
            S.save(st)
        print(f"PACKET WRITTEN (Target {which.upper()}): {', '.join(sites)}"
              + (f" (picked by the search ranking: {'; '.join(picked)})" if picked else "")
              + f" | tests: {tests or 'none'} — output DONE")
    else:
        S.save(st)
        print("ERROR: give args mode (search, read_symbol, find_tests or write_packet) and its key: query, symbol, file or "
              "sites.")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
