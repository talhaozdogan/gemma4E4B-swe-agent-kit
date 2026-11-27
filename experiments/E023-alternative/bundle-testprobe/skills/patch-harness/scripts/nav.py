#!/usr/bin/env python3
"""code-nav (E023 'alternative'): AST symbol ranker, line-numbered reader, test mapper, multi-site packet writer.
Stdlib only. The agent calls it with args mode and one of query / symbol / file / sites:

    mode search       query  -> Top-5 path::Symbol [start:end] with normalized scores
    mode read_symbol  symbol -> the body with L<n>: prefixes (+15 lines), callers and callees; no function or class
                      found -> the file's outline, the places a name or text appears, or a bare name's code
    mode find_tests   file   -> up to 2 ranked existing pytest targets (-k <stem> for files with > 40 tests)
    mode write_packet sites  -> Target A (locator_a) or Target B (locator_b): 1-3 sites, comma-separated

Offline (Step 2 benchmark): import nav; idx = nav.build_index(repo); nav.rank(idx, query, weights).
"""
import argparse
import ast
import keyword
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

    def scope(stmts):  # module level, also inside top-level if/try blocks (Step 1 run 3: add-trailing-comma match.py)
        for n in stmts:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(n, n.name, None)
            elif isinstance(n, ast.ClassDef):
                klass(n, n.name)
            elif isinstance(n, ast.If) or isinstance(n, ast.Try) or type(n).__name__ == "TryStar":
                for field in ("body", "orelse", "finalbody"):
                    scope(getattr(n, field, None) or [])
                for h in getattr(n, "handlers", None) or []:
                    scope(h.body)

    def klass(n, qual):  # a class, its methods, and classes nested in it with their methods (sqlglot dialects)
        add(n, qual, None)
        for m in n.body:
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(m, f"{qual}.{m.name}", qual)
            elif isinstance(m, ast.ClassDef):
                klass(m, f"{qual}.{m.name}")

    scope(tree.body)
    return out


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


def module_index(repo):
    """module name -> file (pkg/mod.py and pkg/__init__.py; a src/ layout drops src.)"""
    return {module_name(rel): rel for rel in py_files(repo)}


def normalize(repo, site):
    """The site forms E4B sent in Step 1 runs 3-4 that name one place, rewritten as path::Name (or a bare path):
    a literal path: or path:: in front (path::einsumt), 'Name in path.py', a def/class keyword before the name, and a
    dotted module name (sqlglot.dialects.tsql.TSQL.sql_date_from_parts). Any other site is returned unchanged."""
    s0 = (site or "").strip().strip("`'\"").strip()
    s = re.sub(r"(?i)^path::?\s*", "", s0)
    m = re.fullmatch(r"(?:(?:async\s+)?(?:def|class)\s+)?([A-Za-z_][\w.]*)\s+in\s+(\S+\.py)", s)
    if m:
        s = f"{m.group(2)}::{m.group(1)}"
    m = re.match(r"(.+?\.py)(::?|\s+)(?:async\s+)?(?:def|class)\s+([A-Za-z_].*)$", s)
    if m:
        s = f"{m.group(1)}{m.group(2)}{m.group(3)}"
    s = re.sub(r"^(?:async\s+)?(?:def|class)\s+(?=[A-Za-z_])", "", s)
    if ".py" not in s and "/" not in s and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", s):
        mods, parts = module_index(repo), s.split(".")
        for i in range(len(parts), 0, -1):
            rel = mods.get(".".join(parts[:i]))
            if rel:
                rest = ".".join(parts[i:])
                s = f"{rel}::{rest}" if rest else rel
                break
    return s if s != s0 else site


def split_site(site):
    """'path::Qual', 'path:Qual', 'path Qual', 'path:12', 'path:12:40', 'path:12-40' or a bare path or name ->
    (rel, qual or None, start, end, rest); a lone keyword after the path (einsumt.py:def) counts as no name."""
    site = site.strip().strip("`'\"").strip()
    qual, a, b = None, 0, 0
    m = re.match(r"(.+?\.py)(?:::?|\s+)(.*)$", site)  # path::Name, path:Name, path:12, path:12:40, path:12-40
    rel, rest = (m.group(1), m.group(2).strip()) if m else (site, "")
    nums = re.fullmatch(r"L?(\d+)(?:\s*[:-]\s*L?(\d+))?", rest)
    if nums:
        a = int(nums.group(1))
        b = int(nums.group(2)) if nums.group(2) else a
    elif rest:
        qual = rest.split("(")[0].strip() or None
        if qual and keyword.iskeyword(qual):
            qual = None
    return rel.strip().lstrip("./"), qual, a, b, rest


def resolve(repo, site):
    """'path::Qual' or 'path:start:end' (or a form normalize rewrites) -> (rel, symbol dict or None, start, end, src)."""
    rel, qual, a, b, _ = split_site(normalize(repo, site))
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


def numbered(lines, a, b):
    return "\n".join(f"L{i}: {lines[i - 1]}" for i in range(max(1, a), min(len(lines), b) + 1))


def text_hits(src, needle):
    """Line numbers where needle appears: an identifier as a whole word; other text literally, then ignoring case,
    then ignoring spacing."""
    needle = (needle or "").strip()
    if not needle:
        return []
    lines = src.splitlines()
    if re.fullmatch(r"[A-Za-z_]\w*", needle):
        p = re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)")
        return [i + 1 for i, l in enumerate(lines) if p.search(l)]
    flat = " ".join(needle.split())
    for test in (lambda l: needle in l, lambda l: needle.lower() in l.lower(), lambda l: flat in " ".join(l.split())):
        hits = [i + 1 for i, l in enumerate(lines) if test(l)]
        if hits:
            return hits
    return []


def windows(hits, ctx, maxlen=30):
    """Hits grouped into places: a hit within 2*ctx lines of the previous one joins its place (at most maxlen lines)."""
    out = []
    for h in hits:
        if out and h - out[-1][1] <= 2 * ctx and h - out[-1][0] + 2 * ctx <= maxlen:
            out[-1][1] = h
        else:
            out.append([h, h])
    return out


def enclosing(syms, line):
    inner = [s for s in syms if s["start"] <= line <= s["end"] and s["kind"] != "class"] or \
            [s for s in syms if s["start"] <= line <= s["end"]]
    return min(inner, key=lambda x: x["end"] - x["start"]) if inner else None


def show_places(rel, src, hits, ctx, syms, max_places=3, maxlen=30):
    lines, out = src.splitlines(), []
    ws = windows(hits, ctx, maxlen)
    for lo, hi in ws[:max_places]:
        a, b = max(1, lo - ctx), min(len(lines), hi + ctx)
        enc = enclosing(syms, lo)
        out.append(f"--- {rel} lines {a}-{b}" + (f" (inside {rel}::{enc['qual']} [{enc['start']}:{enc['end']}])"
                                                  if enc else "") + " ---")
        out.append(numbered(lines, a, b))
    if len(ws) > max_places:
        out.append(f"[{len(ws) - max_places} more places, lines " + ", ".join(str(w[0]) for w in ws[max_places:max_places + 10]) + "]")
    return out, ws


def outline(rel, src, limit=50):
    """A bare file path (Step 1: sqlglot/dialects/tsql.py, einsumt.py): its functions and classes, ready to copy."""
    lines = src.splitlines()
    syms = symbols_of(src, ast.parse(src))
    if not syms:
        return f"{rel} ({len(lines)} lines) has no functions or classes. Lines 1-60:\n" + numbered(lines, 1, 60)
    sig = len(syms) <= 25
    out = [f"{rel} is a file ({len(lines)} lines). Its functions and classes (read one with symbol path::Name, or "
           "lines with path:start:end):"]
    out += [f"{rel}::{x['qual']} [{x['start']}:{x['end']}]" + (f"  {x['sig'][:80]}" if sig else "") for x in syms[:limit]]
    if len(syms) > limit:
        n = syms[limit]["start"]
        out.append(f"[... {len(syms) - limit} more from line {n}: read a line range, for example {rel}:{n}:{n + 60}]")
    f = syms[0]
    out.append(f"For example: symbol {rel}::{f['qual']}, or {rel}:{f['start']}:{min(f['end'], f['start'] + 60)}")
    return "\n".join(out)


def in_file_text(rel, src, rest, qual):
    """A name or code text in a file that is no function or class there (Step 1 run 4: einsumt.py:jslice,
    einsumt.py:if dim > 1): the places it appears, else a plain NOT FOUND and the file's outline."""
    syms = symbols_of(src, ast.parse(src))
    needle = re.sub(r"^(?:async\s+)?(?:def|class)\s+", "", rest.strip())
    orig, hits = needle, text_hits(src, needle)
    for alt in (qual, (qual or "").split(".")[-1]):  # the name without its call or code around it, then its last part
        if not hits and alt and alt != needle:
            hits = text_hits(src, alt)
            needle = alt if hits else needle
    if not hits:
        return f"NOT FOUND: {orig!r} does not appear in {rel}.\n" + outline(rel, src)
    ctx = 10 if len(windows(hits, 10)) <= 2 else 6
    places, ws = show_places(rel, src, hits, ctx, syms)
    head = (f"{needle!r} is not a function or class in {rel}; it appears on line" + ("s " if len(hits) > 1 else " ")
            + ", ".join(map(str, hits[:12])) + (" ..." if len(hits) > 12 else "") + ":")
    a = max(1, ws[0][0] - ctx)
    return "\n".join([head] + places + [f"To read other lines: symbol {rel}:START:END, for example {rel}:{a}:{a + 50}."])


def lookup_name(repo, name, ctx=15, cap=4300):
    """A bare name (Step 1 runs 3-4: DateFromParts, mpc_tan, GroundedProposer.__init__): one function or class with
    that name -> its code; several -> the choices; none -> the first places the word appears in the code."""
    idx = build_index(repo)
    found = [(rel, x) for rel, f in idx["files"].items() for x in f["symbols"]
             if x["qual"] == name or x["qual"].endswith("." + name)]
    if len(found) == 1:
        rel, x = found[0]
        return (f"{name} is {rel}::{x['qual']}\n" + read_symbol(repo, f"{rel}::{x['qual']}", ctx, cap - 200))[:cap]
    if found:
        return (f"SEVERAL: {name} names {len(found)} functions or classes; read one with symbol path::Name:\n" +
                "\n".join(f"{rel}::{x['qual']} [{x['start']}:{x['end']}]  {x['sig'][:90]}" for rel, x in found[:12]) +
                (f"\n[... {len(found) - 12} more]" if len(found) > 12 else ""))
    places = []
    for rel in sorted(idx["files"]) + sorted(idx["tests"]):  # code files first, then tests
        try:
            src = idx["tests"][rel]["src"] if rel in idx["tests"] else open(os.path.join(repo, rel), encoding="utf-8",
                                                                                 errors="replace").read()
        except OSError:
            continue
        hits = text_hits(src, name)
        if hits:
            places.append((rel, src, hits))
    if places:
        out = [f"{name} is not a function or class name; it appears in {len(places)} file" + ("s" if len(places) > 1 else "")
               + " (the first places):"]
        for rel, src, hits in places[:3]:
            shown, _ = show_places(rel, src, hits, 5, symbols_of(src, ast.parse(src)), max_places=1, maxlen=16)
            out += shown
        if len(places) > 3:
            out.append("Also in: " + ", ".join(f"{rel} (line {h[0]})" for rel, _, h in places[3:11]))
        rel, _, hits = places[0]
        out.append(f"To read more: symbol {rel}:{max(1, hits[0] - 20)}:{hits[0] + 30}")
        return "\n".join(out)
    res = search(repo, name)
    return (f"NOT FOUND: {name} is not a function, class or word in this repository's code. Search results for it "
            "(use one of these sites):\n" + "\n".join(
                f"{r['score']:.2f}  {r['site']} [{r['start']}:{r['end']}]  {r['sig'][:100]}" for r in res["syms"])
            if res["syms"] else f"NOT FOUND: {name} (give path::Name exactly as search printed it)")


def read_symbol(repo, site, ctx=15, cap=4300, hint_file=""):
    """The code at a site. Every lookup that finds no function or class still answers with something usable (Step 1
    run 4, einsumt-2: 23 bare NOT FOUND answers, then a patcher gave up): a line range with no file, a bare name, a
    file path alone, and a name or text inside a file each have their own answer below."""
    raw = (site or "").strip().strip("`'\"").strip()
    nums = re.fullmatch(r"L?(\d+)(?:\s*[:-]\s*L?(\d+))?", raw)
    if nums:  # a line range with no file (Step 1: 343:352, start 100:110)
        a, b = int(nums.group(1)), int(nums.group(2) or nums.group(1))
        return (f"NOT FOUND: the line range {raw} needs its file: give symbol as path:start:end, for example "
                f"{hint_file or 'path/to/file.py'}:{a}:{b}")
    norm = normalize(repo, site)
    _, qual, _, _, rest = split_site(norm)
    rel, s, a, b, src = resolve(repo, norm)
    if src is None:
        if "/" not in rel and not rel.endswith(".py") and re.fullmatch(r"[A-Za-z_][\w.]*", rel):
            return lookup_name(repo, rel, ctx, cap)
        res = search(repo, site)
        return (f"NOT FOUND: {rel} is not a file. Search results for it (use one of these sites):\n" + "\n".join(
            f"{r['score']:.2f}  {r['site']} [{r['start']}:{r['end']}]  {r['sig'][:100]}" for r in res["syms"])
            if res["syms"] else f"NOT FOUND: {rel} (give path::Name exactly as search printed it)")
    if not a:
        return in_file_text(rel, src, rest, qual) if qual else outline(rel, src)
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


def cli() -> int:
    sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import alt_state as S
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="")
    ap.add_argument("--query", default="")
    ap.add_argument("--symbol", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--sites", default="")
    ap.add_argument("--site", default="")
    ap.add_argument("--path", default="")
    ap.add_argument("--file_path", default="")
    ap.add_argument("--start", default="")  # Step 1 run 4: a line range sent as start 100:110
    ap.add_argument("--end", default="")
    a, _ = ap.parse_known_args()
    a.sites = a.sites or a.site
    a.symbol = a.symbol or a.path or a.file_path
    if a.start.strip():
        base = (a.symbol or a.file).split("::")[0].strip()
        rng = a.start.strip() + (f":{a.end.strip()}" if a.end.strip() else "")
        a.symbol = f"{base}:{rng}" if base.endswith(".py") else rng
    st = S.load()
    msg = S.guard(st, "nav")
    mode = infer_mode(a, st.get("active_stage") or "")
    S.count_call(st, f"nav.{mode}")
    if msg:
        S.save(st)
        print(msg)
        return 0
    repo, stage = S.repo(), st.get("active_stage") or ""
    a0 = ((st["targets"].get("a") or {}).get("sites") or [""])[0]  # a real site and file for the examples below
    hint_file = a0.split("::")[0] or next(iter((st.get("search_a") or {}).get("files") or {}), "")
    if mode == "search" and not a.query.strip():  # Step 1 run 4: 3 calls with no args got "No match"
        S.save(st)
        print("NO USABLE ARGS: to read code give mode read_symbol and symbol, for example " +
              (a0 or "path/to/file.py::name") + "; to search give mode search and query with words from the issue. "
              "(nav.py reads the args mode, query, symbol, file and sites.)")
        return 0
    if mode == "search":
        res = search(repo, a.query)
        if not res["syms"]:
            out = "No match. Use other words from the issue: identifiers, error messages, option or file names."
        else:
            st["search_a" if stage == "locator_a" else "search_last"] = {
                "top": [{"site": r["site"], "score": round(r["score"], 3), "sig": r["sig"]} for r in res["syms"]],
                "files": res["file_scores"]}
            out = ("Top-5 (normalized score, site [start:end], signature):\n" + "\n".join(
                f"{r['score']:.2f}  {r['site']} [{r['start']}:{r['end']}]  {r['sig'][:100]}" for r in res["syms"])
                + "\nTop files: " + ", ".join(res["files"]))
        S.save(st)
        print(S.clip(out))
    elif mode == "read_symbol":
        S.save(st)
        print(S.clip(read_symbol(repo, a.symbol or a.sites.split(",")[0] or a.query or a.file, hint_file=hint_file)))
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
        sites = [normalize(repo, s).strip() for s in sites]  # path::Name for the forms normalize rewrites; others as given
        if not sites:
            S.save(st)
            print("ERROR: give sites: 1 to 3 path::Name values separated by commas, as search printed them.")
            return 0
        if which == "b":  # diversity: never Target A's primary site
            a0 = ((st["targets"].get("a") or {}).get("sites") or [None])[0]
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
            for s in sites:  # Step 1 run 3 (sqlglot-4563 locator_b): a bare file path, sent 3 times -> list its sites
                rel, _, lo, _, src = resolve(repo, s)
                if src is not None and not lo and not re.match(r".+?\.py(?:::?|\s+)\S", s.strip().strip("`'\"")):
                    syms = symbols_of(src, ast.parse(src))
                    err += (f"\n{rel} is a file, not a site. Its sites (give one exactly as written, path::Name):\n" +
                            ("\n".join(f"{rel}::{x['qual']} [{x['start']}:{x['end']}]  {x['sig'][:90]}" for x in syms[:25])
                             or "(none)"))
                    break
            print(S.clip(err))
            return 0
        (S.sdir() / f"target_{which}.md").write_text(text)
        st["targets"][which] = {"sites": sites, "tests": tests, "spans": spans}
        test_next = S.TEST_WRITE and stage == "locator_a" and not st.get("test_saved") and not st.get("test_gave_up")
        st["stage_done"] = not test_next  # with test writing on, save_test.py ends locator_a
        S.event(st, "packet", stage=stage, which=which, sites=sites, tests=tests, chars=len(text))
        S.save(st)
        print(f"PACKET WRITTEN (Target {which.upper()}): {', '.join(sites)} | tests: {tests or 'none'} — " +
              ("next: write the test file issue_test.py with write_file, then call save_test.py" if test_next
               else "output DONE"))
    else:
        S.save(st)
        print("ERROR: give args mode (search, read_symbol, find_tests or write_packet) and its key: query, symbol, file or "
              "sites.")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
