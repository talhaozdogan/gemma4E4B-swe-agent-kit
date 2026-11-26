#!/usr/bin/env python3
"""Teacher request logs -> E4B SFT examples. Training data only: refuses dev/eval tasks and the four dev repos.

    python training/sft/convert.py --run <teacher run dir> [--run ...] --out data/sft/<name>.jsonl

A run dir comes from tools/agent_eval.py --log-requests (results.jsonl, requests/<iid>.jsonl, requests/tools-*.json);
its provenance.json (teacher-pilot kernel) is read from the dir or its parents. Writes <out> (one row per example:
input_ids, labels with -100 = no loss, provenance) and <out>.card.json (counts, drops, masks).

Rendering is what E4B sees in the scorer: vLLM renders the OpenAI messages with the model's chat_template.jinja
(enable_thinking as the bundle sets it; tool-call arguments parsed to dicts, as vLLM does), so one agent run is one
model turn of thought channel, tool calls and tool responses. Each main-agent call k gives a context C_k (the exact
prompt string, generation prompt included) and an output O_k (thought + tool calls + <|tool_response>, or thought +
answer + <turn|>). Calls chain into one example while C_{k+1} starts with C_k + O_k; ADK compaction (14,336-token
threshold) or a template quirk starts a new example, so every trained span follows exactly the context it was
generated from. Loss only on O_k; retained events and compaction summaries are context.

Normalised to E4B's output format: text a teacher writes next to tool calls goes into the thought channel (the
template would render it after the tool responses). Masked (context, no loss): calls whose tool call returned
status "error", calls whose thought exceeds the thinking budget, and calls that break a written rule of the bundle
prompt (rule_breaks: an edit of a file not viewed since other files were read; a submit_patch without a check-patch
OK since the last edit). --loss-on actions (adapter v2, Nov 19): no loss on the thought channel or on the
think-or-act choice either; loss starts after <channel|> (or after the leading <|tool_call> of a turn without a
thought), so E4B keeps its own reasoning and learns the teacher's actions (v1 trained on the teacher's terse thoughts
and 22% thought-less turns and stopped thinking on reads; lab notebook 2026-11-19). Dropped: unresolved or
unsubmitted tasks, examples
over 32,768 tokens, and resolved runs that passed weak tests rather than fixing the issue (SWE-bench+: ~31% of
"resolved" patches were wrong or incomplete): the final patch (<run>/patches/<iid>.patch) edits none of the gold
patch's files, edits a test file (test dirs, test_*.py, *_test.py, conftest.py, or a file of the task's
test_patch), or changes more than 3 x gold + 10 lines. Gold patches come from the run's pool/tasks.jsonl.
"""
import re
import argparse
import builtins
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "harness/tokenizers/.kh/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2"
DEV_REPOS = {"fastapi/fastapi", "Textualize/rich", "psf/requests", "encode/httpx"}
MAX_LEN = 32768


def forbidden_ids() -> set[str]:
    out = set()
    for name in ("dev.txt", "eval.txt", "invalid.txt"):
        p = ROOT / "eval" / name
        if p.exists():
            out |= {l.split()[0] for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")}
    return out


def template():
    """The chat template in a jinja environment set up like transformers' apply_chat_template (which vLLM uses)."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    tpl = env.from_string((MODEL_DIR / "chat_template.jinja").read_text())
    cfg = json.loads((MODEL_DIR / "tokenizer_config.json").read_text())
    return lambda messages, tools, gen, thinking: tpl.render(
        messages=messages, tools=tools or None, add_generation_prompt=gen, enable_thinking=thinking,
        bos_token=cfg["bos_token"], eos_token=cfg["eos_token"])


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


# Hinted re-runs (training/b/hints.py): E4B quotes the hint ("as suggested by the hint ..."). With --strip-hint-mentions
# those sentences leave every assistant message (targets and history alike, so contexts still chain), as Opera does.
STRIP_MENTIONS = False
MENTION = re.compile(r"\bguidance\b|(?<!type )(?<!typing )\bhints?\b|\bthe (provided |given )?note\b|"
                     r"\bas (advised|instructed)\b", re.I)
_SENT = re.compile(r"(?<=[.!?:])\s+")


_MARKER = re.compile(r"^\W*(\d+[.)]|[-*•>]|#+|\*\*[^*]{0,60}\*\*:?|[A-Z][\w /'-]{0,30}:)\W*$")


def strip_mentions(text: str, bad=None, tidy=False, split=None) -> str:
    """The text without the sentences that mention the hint; lines without a mention are kept as they are.
    bad(sentence) -> bool picks the sentences to drop (default: the MENTION words). tidy (hinted runs): in a line
    that lost a sentence, also drop what is left of it that says nothing (a list number, "Check:", a closing "...:"
    intro), and drop a line ending in ":" whose next line was removed whole (it introduced the removed text).
    split(line) -> sentences (default: after . ! ? :)."""
    bad = bad or MENTION.search
    split = split or _SENT.split
    lines = (text or "").split("\n")
    out, gone = [], []
    for line in lines:
        if bad(line):
            kept = [x for x in split(line) if not bad(x)]
            if tidy:
                kept = [x for x in kept if not _MARKER.match(x.strip())]
                while kept and kept[-1].rstrip().endswith(":"):
                    kept.pop()
            line = " ".join(kept)
            gone.append(tidy and not line.strip())
        else:
            gone.append(False)
        out.append(line)
    if tidy:
        for i in range(len(out)):
            if out[i].rstrip().endswith(":") and not gone[i]:
                j = next((j for j in range(i + 1, len(lines)) if lines[j].strip()), None)
                if j is not None and gone[j]:
                    out[i], gone[i] = "", True
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# Hinted re-runs (tools/agent_eval.py --hints): E4B wrote these turns with the hint in its system message; they are
# trained from the context without it, so nothing in a trained turn may rest on the hint. Applied to hinted runs
# only (calls logged with "hinted": true); plain runs are never changed. HintGuard holds one task's hint:
#   strip:  sentences of E4B's text (thoughts, answers, compaction summaries) that refer to the hint (MENTION_HINTED:
#           in a hinted run the hint sits in the system message, so "the instructions say ..." may mean the hint) or
#           copy it (6+ consecutive words of the hint that the issue does not contain);
#   mask:   (no loss, kept as context) a turn that uses a name from the hint the environment has not shown yet in this
#           run (issue, system prompt, tool schemas, tool outputs; E4B's own words and summaries are not evidence) or
#           a quoted string from the hint the environment has not shown (a grep pattern copied from the code),
#           a turn whose tool call still copies the hint, a turn whose context shows hint text in a tool output, and
#           (as before) a turn whose thought lost most of its text to stripping.
MENTION_HINTED = re.compile(MENTION.pattern + r"|\binstructions?\b|\bsuggested by\b|"
                            r"\bas (suggested|requested|specified|stated)\b|"
                            r"\bthe provided (plan|advice|approach|guidance|steps?)\b", re.I)
HINT_NGRAM = 6  # words in a row; on the pilot, thoughts without the hint share a 6-gram with it in 0.5% of sentences
_WORDS = re.compile(r"[a-z0-9_]+")
_NAME_TOK = re.compile(r"[A-Za-z_][\w.\-/]*\w")
_FILE_EXT = re.compile(r"\.(py|pyi|pyx|toml|cfg|ini|json|ya?ml|txt|md|rst|c|h|js|ts|sh)$")
GENERIC_NAMES = {"__init__.py", "conftest.py", "setup.py", "setup.cfg", "pyproject.toml", "README.md", "tox.ini",
                 "pytest.ini", "requirements.txt"}


BUILTIN_NAMES = set(dir(builtins))  # ValueError, isinstance ...: Python, not knowledge the environment must show


def _codelike(k: str) -> bool:
    if len(k) < 4 or re.fullmatch(r"__\w+__", k) or k in GENERIC_NAMES or k in BUILTIN_NAMES:
        return False
    return bool(_FILE_EXT.search(k) or ("_" in k and k.strip("_")) or re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", k)
                or re.search(r"[A-Za-z]\d|\d[A-Za-z]", k))


def hint_names(hint: str) -> set[str]:
    """Code names a hint gives: file basenames (a path's directories are what a listing shows anyway) and the
    code-like parts of dotted names (BlobWriter._upload_chunks -> BlobWriter, _upload_chunks)."""
    keys = set()
    for t in _NAME_TOK.findall(re.sub(r"\b(?:https?://|www\.)\S+", " ", hint or "")):  # a URL's path is not code
        t = t.strip(".-/")
        if "/" in t or _FILE_EXT.search(t):
            parts = [t.rsplit("/", 1)[-1]]
        else:
            parts = t.split(".")
        keys |= {p for p in parts if _codelike(p)}
    return keys


def has_name(name: str, text: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text) is not None


# Quoted strings a hint gives that are not names: a grep pattern copied from the code ('Generating comment for PR'),
# an error or comment text, a code fragment ('if not field_meta.children'). Each quote kind on its own, so a string
# nested in a backticked command counts too. Commands, paths, bare names and short or one-word strings are left to
# the other rules (E4B composes "pytest <a path it has seen>" or "def <a name from the issue>" itself).
_QUOTED = (re.compile(r"`([^`\n]{4,})`"), re.compile(r"(?<!\w)'([^'\n]{4,})'(?!\w)"),  # an apostrophe (module's) is
           re.compile(r"(?<!\w)\"([^\"\n]{4,})\"(?!\w)"))                                # not a quote
_COMMAND = re.compile(r"^(?:pytest|python3?|find|grep|git|ls|cat|sed|head|tail|cd|echo|printf|pip|def|class|import|"
                      r"from|return)\b")


def _norm(s: str) -> str:
    return " ".join((s or "").split())


def hint_literals(hint: str, exclude: str = "") -> set[str]:
    """Quoted strings of the hint (10+ characters; 2+ words, or 3+ for plain prose such as an error message) that
    are not commands, paths or bare names and that `exclude` (the issue, the system prompt) does not contain."""
    ex = _norm(exclude).lower()
    out = set()
    # a span that starts or ends with a space or with punctuation lies between two different quotes ("`a` and `b`"
    # read as " and "): prose, not a quoted string
    raw = [m for rx in _QUOTED for m in rx.findall(hint or "")]
    for v in (_norm(m) for m in raw if not (m[0].isspace() or m[-1].isspace() or m[0] in ",;:)]}—–"
                                            or (m[0] == "." and not m[1:2].isalpha()))):  # ".take(x)" is code
        bare = re.fullmatch(r"[\w./*-]+", v) and ("/" in v or hint_names(v))  # a path or a name: the name rule's job
        prose = re.fullmatch(r"[A-Za-z' -]+", v)  # two plain words ("in translation") also occur in E4B's own text
        if (len(v) < 10 or _COMMAND.match(v) or bare or (prose and len(v.split()) < 3)
                or len(re.findall(r"[A-Za-z]{2,}", v)) < 2 or v.lower() in ex):
            continue
        out.add(v)
    return out


_CODE = re.compile(r"`[^`\n]*`|\S*[/_.]\w\S*|\S*[a-z][A-Z]\S*")  # paths, dotted names, identifiers, code spans

# Hint leaks in E4B's own words (lab notebook 2026-11-26): a hinted turn restates the hint as its plan before the
# environment has shown the evidence ("use the specifier's containment method with the appropriate option"), in words
# no name, quote or copy rule catches. A leak = a pair of consecutive content words that the hint has and that neither
# the issue, the system prompt and tool schemas, nor anything the environment has shown in this run so far contains.
# Calibration (plain E019 runs scored against another task's hint): 2 of 239 trained turns have one such pair, none two.
_PAIR_WORD = re.compile(r"[a-z][a-z0-9]+")  # identifiers split at underscores: message_processing = "message processing"
PAIR_STOP = frozenset("""a an the and or but if then else of to in on at by for with from into onto as is are was were
be been being it its this that these those there here which who whom whose what when where why how not no nor so than
too very can could should would will shall may might must do does did done have has had having i you he she we they me
my our your their them us also only just any all each every both either neither some such same other another more most
less least own one two first second new old use used using via per out up down over under again further once before
after above below off about against between through during without within upon while let lets get gets got make makes
made need needs needed file files line lines read reads run runs call calls code function method value values check
test tests""".split())


def word_pairs(text: str) -> set[tuple[str, str]]:
    ws = [w for w in _PAIR_WORD.findall((text or "").lower()) if len(w) > 2 and w not in PAIR_STOP]
    return set(zip(ws, ws[1:]))


def ngrams(text: str, n: int = HINT_NGRAM) -> set[str]:
    """Word runs of the prose: each code token counts as one word ("zzcode"; names are the name rule's job), so a
    long path or a quoted line of the repository's code is not a run of words."""
    w = _WORDS.findall(_CODE.sub(" zzcode ", text or "").lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


# "the problem states / the issue points to / according to the prompt ...": in a hinted run E4B credits the hint to
# the issue; such a sentence stays only if it quotes the issue (5+ words in a row from it). "The user wants ...":
# stays unless it carries the hint (5+ words in a row from the hint, or a hint name the issue does not have).
ATTRIB = re.compile(r"\b(?:the |this )?(?:problem|issue|bug|task|prompt|pr)(?: statement| description| report| text| "
                    r"title)?(?:'s)? (?:\w+ly )?(?:says|said|states|stated|mentions|mentioned|suggests|suggested|points|"
                    r"pointed|notes|noted|requires|required|asks|asked|implies|implied|specifies|specified|indicates|"
                    r"indicated|gives|provides|describes|tells|explains)\b|\bthe requirement (?:is|was|says|states)\b|"
                    r"\b(?:according to|based on|as per|per) the (?:problem|issue|bug|task|prompt)\b", re.I)
USER_WANTS = re.compile(r"\bthe user (?:wants|asks|needs|is asking)\b", re.I)
_LISTLINE = re.compile(r"^\s*(\d+[.)]|[-*•>]|\*\*)")


class HintGuard:
    def __init__(self, hint: str, issue: str, known: str = ""):
        """known: text every run of the bundle shows (system prompt, tool schemas): its phrases are not the hint's."""
        self.hint = hint
        self.names = hint_names(hint)
        self.grams = ngrams(hint) - ngrams(issue) - ngrams(known)  # the hint's own word runs
        self.issue5 = ngrams(issue, 5)
        self.hint5 = ngrams(hint, 5) - self.issue5
        self.names_not_in_issue = {n for n in self.names if not has_name(n, issue)}
        self.literals = hint_literals(hint, issue + "\n" + known)
        self.pairs = word_pairs(hint) - word_pairs(issue) - word_pairs(known)  # the hint's own word pairs
        self.seen_pairs: set = set()  # word pairs of what the environment has shown so far (convert_task sets it)
        self._summaries: dict = {}  # summary text -> cleaned text, fixed at its first sight (contexts must chain)

    def leak_pairs(self, text: str) -> list:
        """The hint's word pairs in E4B's text that the environment has not shown so far."""
        return sorted((word_pairs(text) & self.pairs) - self.seen_pairs)

    def strip_summary(self, text: str) -> str:
        """A compaction summary ("[model] said: ...", written by E4B with the hint in view) without the sentences that
        refer to the hint, copy it, or carry its word pairs the environment had not shown when the summary first
        appeared. Fixed at first sight: the same summary recurs in later requests and must render the same."""
        if text not in self._summaries:
            self._summaries[text] = strip_mentions(self.strip(text), lambda s: bool(self.leak_pairs(s)), tidy=True,
                                                   split=self.split)
        return self._summaries[text]

    def unseen_literals(self, resp: dict, seen: str) -> list[str]:
        """The hint's quoted strings that this response (thought, answer, tool-call arguments decoded) uses while the
        environment (seen, case-insensitive) has not shown them."""
        parts = [resp.get("reasoning") or "", text_of(resp.get("content"))]
        for tc in resp.get("tool_calls") or []:
            args = (tc.get("function") or {}).get("arguments") or ""
            try:
                parts += list(_strings(json.loads(args) if isinstance(args, str) else args))
            except ValueError:
                parts.append(args)
        text, low = _norm(" ".join(parts)), _norm(seen).lower()

        def shown(v: str) -> bool:
            if re.fullmatch(r"[\w.*-]+", v):  # a dotted name (Splitter.split): E4B composes it from parts it has seen
                return all(p in ("self", "cls") or has_name(p, seen) for p in v.split(".") if p.strip("_*-"))
            return v.lower() in low
        return sorted(v for v in self.literals if v in text and not shown(v))

    def copies(self, text: str) -> set[str]:
        return self.grams & ngrams(text) if self.grams else set()

    def bad_sentence(self, s: str) -> bool:
        if MENTION_HINTED.search(s) or self.copies(s):
            return True
        if ATTRIB.search(s) and not (ngrams(s, 5) & self.issue5):
            return True  # says the issue says it, but it is not the issue's text
        if USER_WANTS.search(s) and (ngrams(s, 5) & self.hint5 or any(has_name(n, s) for n in self.names_not_in_issue)):
            return True
        return False

    @staticmethod
    def split(line: str) -> list[str]:
        """Sentences; an attribution ending in ":" keeps the rest of the line with it ("The problem states: X." is
        one claim about the issue, judged whole)."""
        parts = _SENT.split(line)
        for i, x in enumerate(parts):
            if x.rstrip().endswith(":") and ATTRIB.search(x):
                return parts[:i] + [" ".join(parts[i:])]
        return parts

    def strip(self, text: str) -> str:
        """strip_mentions with this hint's rules, plus: the block a removed attribution introduces ("The problem
        states:" then the next line and the list or quote lines after it, up to a blank line) keeps only lines that
        quote the issue; the rest is the hint restated as the issue's content."""
        lines = (text or "").split("\n")
        i = 0
        while i < len(lines):
            parts = self.split(lines[i])
            last = parts[-1] if parts else ""
            if last.rstrip().endswith(":") and ATTRIB.search(last) and not (ngrams(last, 5) & self.issue5):
                j = i + 1
                while j < len(lines) and lines[j].strip() and (j == i + 1 or _LISTLINE.match(lines[j])):
                    if not (ngrams(lines[j], 5) & self.issue5):
                        lines[j] = ""
                    j += 1
                i = j
            else:
                i += 1
        return strip_mentions("\n".join(lines), self.bad_sentence, tidy=True, split=self.split)


def _strings(x):
    """Every string inside a JSON value (tool results are JSON: their stdout's line breaks are escaped there)."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def _decoded(text: str) -> str:
    try:
        return "\n".join(_strings(json.loads(text)))
    except (json.JSONDecodeError, TypeError):
        return text


def env_text(messages: list, tools: list) -> str:
    """What the environment showed in this request: system prompt, task and nudge messages, tool outputs (decoded
    from their JSON), tool schemas. Not E4B's messages, and not ADK's "For context:" parts that quote a model
    ("[model] said: ..." compaction summaries); other quoted parts (tool results of retained events) count."""
    parts = ["\n".join(_strings(tools))]
    for m in messages:
        role, c = m.get("role"), m.get("content")
        if role == "assistant":
            continue
        if role == "user" and isinstance(c, list):
            texts = [(x.get("text") or "") if isinstance(x, dict) else str(x) for x in c]
            if texts and texts[0].strip() == "For context:":
                parts += [_decoded(t) for t in texts[1:] if not re.match(r"\[[^\]]+\] said:", t)]
                continue
        parts.append(_decoded(text_of(c)) if role == "tool" else text_of(c))
    return "\n".join(parts)


_NO_STRIP = object()


def normalize(m: dict, guard=_NO_STRIP) -> dict:
    """One message as vLLM hands it to the template, in E4B's output format. guard: a HintGuard (hinted run: E4B's
    text is stripped of hint references), None (never stripped), or unset (the --strip-hint-mentions flag decides,
    with the MENTION words: the DAgger and replay paths)."""
    if guard is _NO_STRIP:
        guard = "flag" if STRIP_MENTIONS else None
    m = dict(m)
    if m.get("role") != "assistant":
        c = m.get("content")
        if isinstance(c, str) and c:  # vLLM passes string content as text parts (openai content format); the template
            m["content"] = [{"type": "text", "text": c}]  # then puts a space before the tool declarations (smoke, Nov 16)
        c = m.get("content")
        if isinstance(guard, HintGuard) and m.get("role") == "user" and isinstance(c, list) and c and \
                isinstance(c[0], dict) and (c[0].get("text") or "").strip() == "For context:":
            m["content"] = [dict(x, text=guard.strip_summary(x["text"])) if isinstance(x, dict) and
                            re.match(r"\[[^\]]+\] said:", x.get("text") or "") else x for x in c]  # summaries
        return m
    calls = []
    for tc in m.get("tool_calls") or []:
        fn = dict(tc.get("function") or {})
        if isinstance(fn.get("arguments"), str):
            try:
                fn["arguments"] = json.loads(fn["arguments"] or "{}")
            except json.JSONDecodeError:
                pass
        calls.append({"id": tc.get("id"), "type": "function", "function": fn})
    thought = (m.get("reasoning") or m.get("reasoning_content") or "").strip()
    content = text_of(m.get("content")).strip()
    if isinstance(guard, HintGuard):
        thought, content = guard.strip(thought), guard.strip(content)
    elif guard == "flag":
        thought, content = strip_mentions(thought), strip_mentions(content)
    if calls and content:
        thought, content = (thought + "\n\n" + content).strip(), ""
    out = {"role": "assistant", "content": content}
    if thought:
        out["reasoning"] = thought
    if calls:
        out["tool_calls"] = calls
    return out


def response_message(resp: dict) -> dict:
    return (resp.get("choices") or [{}])[0].get("message") or {}


def output_text(render, msgs, resp, tools, thinking) -> tuple[str, str]:
    """(C_k, O_k): the prompt string the model saw and its output in the template's own rendering."""
    ctx = render(msgs, tools, True, thinking)
    full = render(msgs + [resp], tools, False, thinking)
    base = ctx if full.startswith(ctx) else render(msgs, tools, False, thinking)  # quirk: no 2nd <|turn>model
    assert full.startswith(base), "history render is not a prefix"
    out = full[len(base):]
    if not resp.get("tool_calls"):  # a final answer: the template drops its thought from history; E4B generates it
        out = out[:-1] if out.endswith("<turn|>\n") else out
        if resp.get("reasoning"):
            out = "<|channel>thought\n" + resp["reasoning"] + "\n<channel|>" + out
    return ctx, out


def tool_errors(next_msgs: list, resp: dict) -> bool:
    ids = {tc["id"] for tc in resp.get("tool_calls") or []}
    for m in next_msgs:
        if m.get("role") == "tool" and m.get("tool_call_id") in ids:
            try:
                if json.loads(text_of(m.get("content"))).get("status") == "error":
                    return True
            except (json.JSONDecodeError, AttributeError):
                pass
    return False


def _path(p) -> str:
    p = str(p or "")
    for pre in ("/workspace/", "./"):
        p = p[len(pre):] if p.startswith(pre) else p
    return p


def rule_breaks(main: list) -> dict[int, str]:
    """Main-call index -> the written rule of the bundle prompt its output breaks (loss masked, kept as context).

    stale_edit: an edit_file of a file not viewed since other files were read: the latest read_file is of another
    file, the call before is not an edit of this file, and no shell command in the 4 calls before names it. E4B's own
    edits fail 39% from such views vs 28% right after a read (1,537 dev edits); the teacher does it in 21% of edits
    vs E4B's 12%, so training on them would teach the riskier habit. submit_unchecked: submit_patch with no check-patch
    ending in OK since the last successful edit."""
    results = {}
    for c in main:
        for m in c["messages"]:
            if m.get("role") == "tool":
                try:
                    results[m.get("tool_call_id")] = json.loads(text_of(m.get("content")))
                except (json.JSONDecodeError, AttributeError):
                    pass
    seq = []
    for k, c in enumerate(main):
        for tc in response_message(c["response"]).get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except json.JSONDecodeError:
                    args = {}
            r = results.get(tc.get("id"))
            seq.append((k, fn.get("name"), args if isinstance(args, dict) else {}, r if isinstance(r, dict) else {}))
    out, last_read, checked = {}, None, True
    for j, (k, name, args, res) in enumerate(seq):
        f = _path(args.get("filepath") or args.get("file_path"))
        if name == "edit_file":
            prev = seq[j - 1] if j else None
            viewed = (last_read == f
                      or (prev and prev[1] == "edit_file" and _path(prev[2].get("filepath") or prev[2].get("file_path")) == f)
                      or any(s[1] == "run_command" and Path(f).name and Path(f).name in str(s[2].get("command", ""))
                             for s in seq[max(0, j - 4):j]))
            if not viewed:
                out.setdefault(k, "stale_edit")
            if res.get("status") != "error":
                checked = False
        elif name == "read_file":
            last_read = f
        elif name == "run_skill_script" and args.get("skill_name") == "check-patch":
            lines = str(res.get("stdout") or "").strip().splitlines()
            checked = bool(lines) and lines[-1].strip() == "OK"
        elif name == "submit_patch" and not checked:
            out.setdefault(k, "submit_unchecked")
    return out


THINK_OPEN, THINK_CLOSE, CALL_OPEN = "<|channel>", "<channel|>", "<|tool_call>"


def action_start(out: str) -> int | None:
    """--loss-on actions: chars of O_k before its first trained char, or None to mask the whole output. A thought
    block is masked through <channel|>; without a thought the leading <|tool_call> is the think-or-act choice and is
    masked; an answer without a thought has no action token to keep apart from that choice, so it is masked whole."""
    if out.startswith(THINK_OPEN):
        j = out.find(THINK_CLOSE)
        assert j >= 0, "unclosed thought"
        return j + len(THINK_CLOSE)
    if out.startswith(CALL_OPEN):
        return len(CALL_OPEN)
    return None


def _with_thought(m: dict, new: dict) -> dict:
    """An assistant message with its thought (and, for a text answer, its answer) replaced by a re-thought sample."""
    m = dict(m)
    m.pop("reasoning", None)
    if new.get("reasoning"):
        m["reasoning"] = new["reasoning"]
    m["content"] = "" if m.get("tool_calls") else (new.get("content") or "")
    return m


def convert_task(render, tok, calls, tools_by_sha, thinking_budget, card, loss_on="all", keep=None,
                 masks=True, hint=None, issue="", report=None, rethink=None, requests=None) -> list[dict]:
    """keep (DAgger): main-call indices whose output may be trained (the teacher's label agrees); others are context.
    masks=False (RL rows with a negative advantage, training/b/rl.py): turns with tool errors, rule breaks or
    over-budget thoughts are trained too (pushed down), not masked. hint, issue: a hinted run's hint and the task's
    issue text (HintGuard); report: a list that gets one record per main call of a hinted run (for review).
    Hint leaks (HintGuard.leak_pairs) in a hinted turn that would be trained: rethink = {k: {"reasoning", "content"}}
    holds E4B's own hint-free samples for such turns (training/b/rethink.py: same action, sampled without the hint);
    a sample replaces the turn's thought in its target AND in every later request's history (contexts keep
    chaining), and is checked for leaks again. A leaky turn without one keeps loss on its action only (a text answer:
    no loss); requests, a list, gets one sampling request per such turn (--rethink-out)."""
    main = [c for c in calls if any((t.get("function") or {}).get("name") == "submit_patch"
                                    for t in tools_by_sha[c["tools_sha"]])]
    card["calls_other"] += len(calls) - len(main)
    hinted = any(c.get("hinted") for c in main)
    if hinted and not hint:
        raise SystemExit("a hinted run without its hint text: refusing (the hint guards need it)")
    known = "\n".join([text_of(m.get("content")) for m in main[0]["messages"] if m.get("role") == "system"] +
                      list(_strings(tools_by_sha[main[0]["tools_sha"]]))) if main else ""
    guard = HintGuard(hint, issue, known) if hinted else None
    rethink = rethink if hinted and rethink else {}
    by_ids = {}  # tool-call ids of a re-thought turn -> its sample: the same turn in later requests' history
    for k, new in rethink.items():
        ids = tuple(tc.get("id") for tc in response_message(main[k]["response"]).get("tool_calls") or [])
        if ids:
            by_ids[ids] = new

    def swap(m: dict) -> dict:
        if by_ids and m.get("role") == "assistant" and m.get("tool_calls"):
            new = by_ids.get(tuple(tc.get("id") for tc in m["tool_calls"]))
            if new is not None:
                return _with_thought(m, new)
        return m

    breaks = rule_breaks(main)
    examples, cur, evidence = [], None, {}
    for k, c in enumerate(main):
        thinking = bool(((c["params"].get("extra_body") or {}).get("chat_template_kwargs") or {}).get(
            "enable_thinking", True))
        tools = tools_by_sha[c["tools_sha"]]
        if hinted:  # before normalize: a summary's cleaning depends on what the environment has shown so far
            env = env_text(c["messages"], tools)
            if hash(env) not in evidence:  # everything the environment has shown in this run so far
                evidence[hash(env)] = env
                guard.seen_pairs |= word_pairs(env)
            seen = "\n".join(evidence.values())
        msgs = [swap(normalize(m, guard)) for m in c["messages"]]  # guard None (plain run): never changed
        resp = normalize(response_message(c["response"]), guard)
        replaced = k in rethink
        if replaced:
            resp = _with_thought(resp, rethink[k])
        raw = response_message(c["response"])
        raw_thought = (raw.get("reasoning") or raw.get("reasoning_content") or "").strip()
        ctx, out = output_text(render, msgs, resp, tools, thinking)
        hint_why, rec, leak = [], None, []
        if hinted:
            unseen = sorted(n for n in guard.names if has_name(n, out) and not has_name(n, seen))
            literals = guard.unseen_literals(resp, seen)
            copied_out, copied_env = guard.copies(out), guard.copies(env)
            raw_content = text_of(raw.get("content")).strip()
            stripped = not replaced and (guard.strip(raw_thought) != raw_thought or
                                         guard.strip(raw_content) != raw_content)
            leak = guard.leak_pairs((resp.get("reasoning") or "") + "\n" + text_of(resp.get("content")))
            if replaced:  # E4B wrote it without the hint: it can carry the hint only through its sampling context.
                # A pair counts when that context had it (an earlier leaky thought) and this row's context does not
                # (that thought was replaced since); pairs the final context shows, or E4B's own words, are fine.
                was = {tuple(p.split()) for p in rethink[k].get("ctx_pairs", [])}
                now = word_pairs(ctx)
                leak = [p for p in leak if p in was and p not in now]
            if unseen:
                hint_why.append("hint_only_name")
            if literals:
                hint_why.append("hint_only_literal")
            if copied_out:
                hint_why.append("hint_copy_in_output")
            if copied_env:
                hint_why.append("hint_text_in_context")
            if raw_thought and len(resp.get("reasoning") or "") < max(60, 0.6 * len(raw_thought)) and stripped:
                hint_why.append("hint_mention")  # most of the thought was about the hint: context only
            if stripped:
                card["hint_mention_turns_stripped"] += 1
            rec = {"k": k, "unseen_names": unseen, "unseen_literals": literals[:3], "copied_out": sorted(copied_out)[:3],
                   "copied_env": sorted(copied_env)[:3], "stripped": bool(stripped),
                   "where": {n: out[max(0, out.find(n) - 120): out.find(n) + len(n) + 60] for n in unseen[:2]},
                   "near_in_evidence": sorted(n for n in unseen if n.lower() in seen.lower()),
                   "leak": [" ".join(p) for p in leak[:6]], "rethought": replaced}
        train, why = True, None
        if keep is not None and k not in keep:
            train = False
        elif not masks:
            pass
        elif k + 1 < len(main) and tool_errors([normalize(m, None) for m in main[k + 1]["messages"]], resp):
            train, why = False, "tool_error"
        elif len(tok.encode(resp.get("reasoning") or "", add_special_tokens=False).ids) > thinking_budget:
            train, why = False, "thought_over_budget"
        elif k in breaks:
            train, why = False, breaks[k]
        if train and hint_why:  # after the usual masks (so their counts stay comparable); in every mode, RL included
            train, why = False, hint_why[0]
        leak_skip = None
        if train and leak:
            card["leak_turns"] += 1
            if replaced:
                card["rethink_still_leaky"] += 1
            elif requests is not None:
                requests.append({"k": k, "prompt_ids": tok.encode(ctx, add_special_tokens=False).ids,
                                 "calls": [[(tc.get("function") or {}).get("name"), (tc.get("function") or {}).get(
                                     "arguments")] for tc in resp.get("tool_calls") or []],
                                 "leak": [" ".join(p) for p in leak[:6]], "orig": out})
            if resp.get("tool_calls"):
                leak_skip = action_start(out)  # the thought gets no loss; the action (already guarded) keeps it
                card["leak_thought_masked"] += 1
            else:
                train, why = False, "hint_leak_answer"
        elif train and replaced:
            card["rethink_trained"] += 1
        if why:
            card["masked_" + why] += 1
        if rec is not None and report is not None:
            report.append(dict(rec, reasons=hint_why, trained=train, masked_by=why, thought_masked=leak_skip is not None))
        if cur is not None and ctx.startswith(cur["text"]):
            cur["text"] = ctx
        else:
            if cur is not None:
                examples.append(cur)
            cur = {"text": ctx, "spans": [], "calls": []}
        skip = 0
        if train and loss_on == "actions":
            skip = action_start(out)
            if skip is None:
                train, skip = False, 0
                card["masked_answer_without_thought"] += 1
            else:
                card["actions_thought_masked" if out.startswith(THINK_OPEN) else "actions_turn_start_masked"] += 1
        if train and leak_skip is not None:
            skip = max(skip, leak_skip)
        if train:
            cur["spans"].append((len(cur["text"]) + skip, len(cur["text"]) + len(out)))
        cur["text"] += out
        cur["calls"].append(k)
    if cur is not None:
        examples.append(cur)
    card["calls_main"] += len(main)
    return examples


def main_of(calls, tools_by_sha) -> list:
    return [c for c in calls if any((t.get("function") or {}).get("name") == "submit_patch"
                                    for t in tools_by_sha[c["tools_sha"]])]


def action_sig(resp: dict):
    """A normalized response's tool calls as comparable (name, sorted-json args) pairs; None for a text answer."""
    calls = resp.get("tool_calls") or []
    if not calls:
        return None
    return tuple(((tc.get("function") or {}).get("name"),
                  json.dumps((tc.get("function") or {}).get("arguments"), sort_keys=True)) for tc in calls)


def _seen_text(msgs: list) -> str:
    """Everything the model could copy from at this state, whitespace-normalised: decoded tool outputs, the
    arguments of earlier calls (edits change files after their last read) and message text."""
    parts = []
    for m in msgs:
        c = text_of(m.get("content")) if m.get("role") != "assistant" else (m.get("content") or "")
        if m.get("role") == "tool":
            try:
                parts += [v for v in json.loads(c).values() if isinstance(v, str)]
            except (json.JSONDecodeError, AttributeError):
                parts.append(c)
        else:
            parts.append(c if isinstance(c, str) else "")
        for tc in m.get("tool_calls") or []:
            args = (tc.get("function") or {}).get("arguments")
            parts += [v for v in args.values() if isinstance(v, str)] if isinstance(args, dict) else [str(args)]
    return " ".join(" ".join(parts).split())


def label_problem(main: list, k: int, label: dict, msgs: list, tools: list) -> str | None:
    """Why the teacher's label at student state k is not trained on, or None. The label is never executed, so the
    checks are static: a text answer (no action), an unknown tool or unparsed arguments, an edit whose old_string
    the context does not contain, and the bundle rules (rule_breaks) applied to the student's history + the label."""
    sig = action_sig(label)
    if sig is None:
        return "teacher_answer"
    names = {(t.get("function") or {}).get("name") for t in tools}
    seen = None
    for tc in label["tool_calls"]:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if fn.get("name") not in names:
            return "unknown_tool"
        if not isinstance(args, dict):
            return "bad_arguments"
        if fn.get("name") == "edit_file":
            old = " ".join(str(args.get("old_string") or "").split())
            seen = _seen_text(msgs) if seen is None else seen
            if not old or old not in seen:
                return "edit_unseen"
    synthetic = main[:k] + [{"messages": main[k]["messages"], "response": {"choices": [{"message": label}]}}]
    return rule_breaks(synthetic).get(k)


def dagger_task(render, tok, calls, labels: dict, tools_by_sha, thinking_budget, card, loss_on, max_rows) -> list[dict]:
    """DAgger rows for one student run. labels: main-call index -> the teacher's response at that state.
    Agreement (same tool calls and arguments): the student's own output is the teacher's label, so it is trained in
    place, inside the student's trajectory (one chain per compaction segment, as convert_task). Disagreement: a row
    of the student's context C_k + the teacher's output, up to max_rows per task, in this order: the first
    disagreement (the student's earliest departure from the teacher), states where the student repeated its previous
    call exactly (loops: adapter v1's failure), then the rest in order. Loss as --loss-on (actions: no thought)."""
    main = main_of(calls, tools_by_sha)
    agree, cand = set(), []
    prev_sig = None
    for k, c in enumerate(main):
        own = normalize(response_message(c["response"]))
        sig = action_sig(own)
        if k in labels:
            card["dagger_states_labelled"] += 1
            lab = normalize(response_message(labels[k]))
            if sig is not None and action_sig(lab) == sig:
                agree.add(k)
            else:
                cand.append((k, lab, sig is not None and sig == prev_sig))
        prev_sig = sig
    card["dagger_agree"] += len(agree)
    card["dagger_disagree"] += len(cand)
    examples = convert_task(render, tok, calls, tools_by_sha, thinking_budget, card, loss_on, keep=agree)
    for ex in examples:
        ex["kind"] = "agree"
    picked, ok = [], []
    for k, lab, repeat in cand:
        msgs = [normalize(m) for m in main[k]["messages"]]
        why = label_problem(main, k, lab, msgs, tools_by_sha[main[k]["tools_sha"]])
        if why:
            card["dagger_skip_" + why] += 1
        else:
            ok.append((k, lab, repeat))
    order = ok[:1] + [x for x in ok[1:] if x[2]] + [x for x in ok[1:] if not x[2]]
    for k, lab, repeat in order[:max_rows]:
        c = main[k]
        thinking = bool(((c["params"].get("extra_body") or {}).get("chat_template_kwargs") or {}).get(
            "enable_thinking", True))
        msgs = [normalize(m) for m in c["messages"]]
        ctx, out = output_text(render, msgs, lab, tools_by_sha[c["tools_sha"]], thinking)
        skip = 0
        if loss_on == "actions":
            skip = action_start(out)
            if skip is None:
                card["dagger_skip_answer_without_thought"] += 1
                continue
        picked.append({"text": ctx + out, "spans": [(len(ctx) + skip, len(ctx) + len(out))], "calls": [k],
                       "kind": "repeat" if repeat else "disagree"})
        card["dagger_rows_repeat" if repeat else "dagger_rows_disagree"] += 1
    card["dagger_disagree_unused"] += max(0, len(ok) - max_rows)
    return examples + picked


def tokenize(tok, ex: dict) -> tuple[list[int], list[int], int]:
    enc = tok.encode(ex["text"], add_special_tokens=False)
    labels, straddle = [], 0
    for tid, (a, b) in zip(enc.ids, enc.offsets):
        inside = any(s <= a < e for s, e in ex["spans"])
        if inside and not any(s <= a and b <= e for s, e in ex["spans"]):
            straddle += 1
        labels.append(tid if inside else -100)
    return enc.ids, labels, straddle


TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


def patch_files(p: str) -> set[str]:
    return set(re.findall(r"^\+\+\+ b/(\S+)", p, re.M)) | set(re.findall(r"^--- a/(\S+)", p, re.M))


def patch_lines(p: str) -> int:
    return sum(1 for l in p.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))


def weak_fix(agent: str, gold: str, test_patch: str) -> str | None:
    """Why a resolved patch should not be trained on, or None."""
    a, g = patch_files(agent), patch_files(gold)
    if not a & g:
        return "no_gold_file"
    if any(TESTY.search(f) for f in a) or a & patch_files(test_patch):
        return "test_edit"
    if patch_lines(agent) > 3 * patch_lines(gold) + 10:
        return "patch_bloat"
    return None


def tasks_for(run: Path) -> dict:
    for d in [run, *run.parents]:
        for f in (d / "tasks.jsonl", d / "pool" / "tasks.jsonl"):
            if f.exists():
                return {t["instance_id"]: t for t in map(json.loads, f.read_text().splitlines())}
    return {}


def provenance_for(run: Path) -> dict:
    for d in [run, *run.parents]:
        if (d / "provenance.json").exists():
            return json.loads((d / "provenance.json").read_text())
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thinking-budget", type=int, default=4096, help="the bundle's thinking_config.thinking_budget")
    ap.add_argument("--allow-any-task", action="store_true", help="format tests on synthetic logs only; no output row")
    ap.add_argument("--loss-on", choices=("all", "actions"), default="all",
                    help="all: thought + action (v1); actions: no loss on thoughts or the think-or-act choice")
    ap.add_argument("--labels", type=Path, action="append",
                    help="DAgger: training/dagger/label.py output for the student run given as the same-position --run")
    ap.add_argument("--dagger-rows", type=int, default=4, help="DAgger: disagreement rows per task at most")
    ap.add_argument("--exclude", type=Path, help="instance ids never trained on (plan B held-out split, data/b/heldout.txt)")
    ap.add_argument("--strip-hint-mentions", action="store_true",
                    help="DAgger/replay paths only: drop sentences with the MENTION words. Hinted re-runs are always "
                         "guarded (HintGuard, their calls are logged hinted) and plain runs never changed, flag or not")
    ap.add_argument("--rethink-out", type=Path,
                    help="hinted runs: write one sampling request per leaky turn (training/b/rethink.py sample)")
    ap.add_argument("--rethink-in", type=Path, action="append",
                    help="training/b/rethink.py pick output: E4B's hint-free samples that replace leaky turns")
    a = ap.parse_args()
    rethink_all: dict = {}  # (run key, iid) -> {k: sample}
    for f in a.rethink_in or []:
        for key, v in json.loads(f.read_text()).items():
            rk, iid, k = key.rsplit("|", 2)
            rethink_all.setdefault((rk, iid), {})[int(k)] = v
    rethink_reqs = [] if a.rethink_out else None
    global STRIP_MENTIONS
    STRIP_MENTIONS = a.strip_hint_mentions
    excluded = {l.split()[0] for l in a.exclude.read_text().splitlines() if l.strip()} if a.exclude else set()
    labels_for = dict(zip(a.run, a.labels or []))
    assert not a.labels or len(a.labels) == len(a.run), "--labels: one per --run (DAgger runs only; no mixing)"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    render = template()
    banned = forbidden_ids()
    card = Counter()
    rows, hint_report = [], []
    for run in a.run:
        prov = provenance_for(run)
        gold = tasks_for(run)
        run_hints, hints_sha = {}, None
        if prov.get("hints_dataset"):  # a hinted re-run session: its hints as staged (training/b/hints.py --stage)
            hf = ROOT / "data" / "b" / "upload" / prov["hints_dataset"].split("/")[-1] / "hints.json"
            if not hf.exists():
                raise SystemExit(f"{run}: hinted session but {hf} is missing; refusing")
            run_hints = json.loads(hf.read_text())
            hints_sha = hashlib.sha256(hf.read_bytes()).hexdigest()[:16]
        results = {r["instance_id"]: r for r in map(json.loads, (run / "results.jsonl").read_text().splitlines())}
        repos = {r["instance_id"]: r.get("repo") for r in map(json.loads, (run / "task_results.jsonl").read_text().splitlines())}
        tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (run / "requests").glob("tools-*.json")}
        replayed = None  # plan B replay runs: only tasks whose corrected step was injected (not diverged)
        if (run / "replay.jsonl").exists():
            replayed = {x["instance_id"] for x in map(json.loads, (run / "replay.jsonl").read_text().splitlines())
                        if x.get("status") == "injected"}
        for iid, r in sorted(results.items()):
            card["tasks"] += 1
            if iid in excluded:
                card["drop_excluded"] += 1
                continue
            if replayed is not None and iid not in replayed:
                card["drop_not_injected"] += 1
                continue
            log = run / "requests" / f"{iid}.jsonl"
            task_repo = repos.get(iid)
            if iid in banned or task_repo in DEV_REPOS or task_repo is None:
                if not a.allow_any_task:
                    raise SystemExit(f"{iid}: dev/eval task in training input; refusing")
            if run in labels_for:  # DAgger: the student's run, any outcome; the teacher's labels decide the loss
                lab_file = labels_for[run] / f"{iid}.jsonl"
                if r.get("skipped") or r.get("ended_by") == "sandbox_error" or not log.exists() or not lab_file.exists():
                    card["dagger_drop_task"] += 1
                    continue
                labels = {x["k"]: x["response"] for x in map(json.loads, lab_file.read_text().splitlines())
                          if "response" in x}
                calls = sorted(map(json.loads, log.read_text().splitlines()), key=lambda c: c["t"])
                try:
                    examples = dagger_task(render, tok, calls, labels, tools_by_sha, a.thinking_budget, card,
                                           a.loss_on, a.dagger_rows)
                except (AssertionError, KeyError) as e:
                    card["drop_render_error"] += 1
                    print(f"{iid}: dropped ({type(e).__name__}: {e})", file=sys.stderr)
                    continue
                lprov = provenance_for(labels_for[run])
                for i, ex in enumerate(examples):
                    ids, labels_, straddle = tokenize(tok, ex)
                    card["straddling_tokens"] += straddle
                    if len(ids) > MAX_LEN:
                        card["drop_example_over_32k"] += 1
                        continue
                    if not any(l != -100 for l in labels_):
                        card["drop_example_no_trained_tokens"] += 1
                        continue
                    card["examples"] += 1
                    card[f"examples_{ex['kind']}"] += 1
                    card["tokens"] += len(ids)
                    card["trained_tokens"] += sum(l != -100 for l in labels_)
                    rows.append({"id": f"{iid}/dagger-{ex['kind']}-{i}", "instance_id": iid, "repo": task_repo,
                                 "calls": ex["calls"], "kind": "dagger-" + ex["kind"], "n_tokens": len(ids),
                                 "input_ids": ids, "labels": labels_,
                                 "provenance": {"run": str(run), "labels": str(labels_for[run]),
                                                "teacher": lprov.get("teacher_model"),
                                                "student": (lprov.get("student_env") or {}).get("bundle"),
                                                "git_commit": lprov.get("git_commit"), "sources": prov.get("task_sources")}})
                card["tasks_used"] += 1
                continue
            if not r.get("resolved"):
                card["drop_unresolved"] += 1
                continue
            if r.get("ended_by") not in (None, "submitted"):
                card["drop_not_submitted"] += 1
                continue
            if not log.exists():
                card["drop_no_request_log"] += 1
                continue
            pf = run / "patches" / f"{iid.replace('/', '__')}.patch"
            if (iid not in gold or not pf.exists()) and not a.allow_any_task:  # format tests have no patches
                card["drop_no_patch_or_gold"] += 1
                continue
            why = weak_fix(pf.read_text(), gold[iid].get("patch") or "", gold[iid].get("test_patch") or "") \
                if iid in gold and pf.exists() else None
            if why:
                card["drop_weak_" + why] += 1
                continue
            calls = sorted(map(json.loads, log.read_text().splitlines()), key=lambda c: c["t"])
            hinted = any(c.get("hinted") for c in calls)
            first_user = next((text_of(m.get("content")) for c in calls for m in c["messages"] if m.get("role") == "user"), "")
            issue = ((gold.get(iid) or {}).get("problem_statement") or "") + "\n" + first_user
            task_report, task_reqs = [], ([] if rethink_reqs is not None else None)
            rkey = run_key(run)
            try:
                examples = convert_task(render, tok, calls, tools_by_sha, a.thinking_budget, card, a.loss_on,
                                        hint=run_hints.get(iid) if hinted else None, issue=issue, report=task_report,
                                        rethink=rethink_all.get((rkey, iid)), requests=task_reqs)
            except (AssertionError, KeyError) as e:  # one odd log drops its task, not the conversion
                card["drop_render_error"] += 1
                print(f"{iid}: dropped ({type(e).__name__}: {e})", file=sys.stderr)
                continue
            if task_reqs:
                rethink_reqs += [dict(r, key=f"{rkey}|{iid}|{r['k']}") for r in task_reqs]
            hint_report += [dict(x, instance_id=iid, run=str(run)) for x in task_report]
            card["hinted_tasks_converted"] += hinted
            for i, ex in enumerate(examples):
                ids, labels, straddle = tokenize(tok, ex)
                card["straddling_tokens"] += straddle
                if len(ids) > MAX_LEN:
                    card["drop_example_over_32k"] += 1
                    continue
                if not any(l != -100 for l in labels):
                    card["drop_example_no_trained_tokens"] += 1
                    continue
                card["examples"] += 1
                card["tokens"] += len(ids)
                card["trained_tokens"] += sum(l != -100 for l in labels)
                rows.append({"id": f"{iid}/{i}", "instance_id": iid, "repo": task_repo, "calls": ex["calls"],
                             "n_tokens": len(ids), "input_ids": ids, "labels": labels,
                             "provenance": {"run": str(run), "teacher": prov.get("teacher_model"), "kind": prov.get("kind"),
                                            "bundle_sha256_of_files": prov.get("bundle_sha256_of_files"),
                                            "git_commit": prov.get("git_commit"), "sources": prov.get("task_sources"),
                                            **({"hinted": True, "hints_sha256": hints_sha} if hinted else {})}})
            card["tasks_used"] += 1
    if a.allow_any_task:
        print("format test:", dict(card))
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    Path(str(a.out) + ".card.json").write_text(json.dumps({"runs": [str(r) for r in a.run], "loss_on": a.loss_on,
                                                           **dict(card)}, indent=1))
    if hint_report:  # one line per main call of a hinted run: what the hint guards found (manual review)
        with open(str(a.out) + ".hints.jsonl", "w") as f:
            for x in hint_report:
                f.write(json.dumps(x) + "\n")
    if rethink_reqs is not None:
        a.rethink_out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.rethink_out, "w") as f:
            for r in rethink_reqs:
                f.write(json.dumps(r) + "\n")
        print(f"rethink requests: {len(rethink_reqs)} -> {a.rethink_out}")
    print(dict(card))
    return 0


def run_key(run: Path) -> str:
    """A run dir as a stable key (rethink requests and samples): its path under the repo root."""
    p = Path(run).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


if __name__ == "__main__":
    sys.exit(main())
