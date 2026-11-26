#!/usr/bin/env python3
"""Unit tests of convert.py's hint guards (hinted re-runs). Stdlib only; run before converting hinted runs:

    .venv/bin/python -I training/sft/test_hintguard.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import convert as C  # noqa: E402

FAILED = []


def check(name, got, want):
    if got != want:
        FAILED.append(name)
        print(f"FAIL {name}: got {got!r}, want {want!r}")


# names a hint gives
hint = ("Look at `BlobWriter._upload_chunks_from_buffer` in google/cloud/storage/fileio.py: the timeout is never "
        "passed. Read the whole method and the __init__ before editing, and run tests/unit/test_fileio.py. Check: "
        "uploading with a timeout must pass that timeout to every chunk request without raising.")
check("hint_names", sorted(C.hint_names(hint)),
      sorted(["BlobWriter", "_upload_chunks_from_buffer", "fileio.py", "test_fileio.py"]))
check("dunders, generic files, URLs, builtins are not names",
      sorted(C.hint_names("edit __init__ in pkg/__init__.py and setup.py, see https://x.org/a_b.py; catch "
                          "AttributeError")), [])
check("acronym CamelCase is a name", sorted(C.hint_names("the URLBuilder class; HTTPServer; README; JSON")),
      ["HTTPServer", "URLBuilder"])
check("has_name dotted", C.has_name("_upload_chunks_from_buffer", "self._upload_chunks_from_buffer()"), True)
check("has_name word boundary", C.has_name("BlobWriter", "MyBlobWriterX"), False)
check("has_name path", C.has_name("fileio.py", "read google/cloud/storage/fileio.py now"), True)
check("has_name not a prefix of .pyc", C.has_name("fileio.py", "fileio.pyc"), False)

# evidence: environment text only, tool output decoded from JSON
msgs = [{"role": "system", "content": "SYS check-patch"},
        {"role": "user", "content": [{"type": "text", "text": "For context:"},
                                     {"type": "text", "text": "[model] said: I think BlobWriter is the culprit."},
                                     {"type": "text", "text": "[tool] returned: def _upload_chunks_from_buffer(self)"}]},
        {"role": "assistant", "content": "BlobWriter again"},
        {"role": "tool", "content": '{"status": "ok", "stdout": "kwargs.py\\nlang.py\\nmodule.py"}'}]
env = C.env_text(msgs, [{"name": "read_file"}])
check("summary is not evidence", C.has_name("BlobWriter", env), False)
check("retained tool part is evidence", C.has_name("_upload_chunks_from_buffer", env), True)
check("E4B's words are not evidence", "again" in env, False)
check("JSON-escaped listing is evidence", C.has_name("lang.py", env), True)

# stripping (hinted runs)
g = C.HintGuard(hint, issue="Blob upload ignores timeout")
check("mention and copy stripped",
      g.strip("Uploads ignore the timeout.\nThe hint suggests BlobWriter is involved. I will read the file."
              "\nThe timeout is never passed. Read the whole method and the __init__ before editing, and run the tests."),
      "Uploads ignore the timeout.\nI will read the file.\nThe timeout is never passed.")
check("type hints are Python", C.MENTION_HINTED.search("add a type hint to foo") is None, True)
check("instructions caught", bool(C.MENTION_HINTED.search("The instructions specify that I should focus on x.py")), True)
check("provided snippet kept", C.MENTION_HINTED.search("Looking at the provided snippet, the loop breaks.") is None, True)
issue = "Date fields lose the time when HH:MM:SS is 00:00:00. The format parameter should be respected."
h2 = ("Look at Date._deserialize in elasticsearch_dsl/field.py and check self._params for a format key before "
      "converting the value to a date. Check: a datetime at midnight keeps its time.")
g2 = C.HintGuard(h2, issue)
check("attribution paraphrasing a short issue is stripped", g.strip("The issue says uploads ignore the timeout."), "")
check("attribution not in the issue", g2.strip("The problem states: I should check `self._params` for a `format` key."
                                               "\nI will read field.py."), "I will read field.py.")
check("attribution quoting the issue kept", g2.strip("The issue says: The format parameter should be respected."),
      "The issue says: The format parameter should be respected.")
check("intro and quoted line", g2.strip("The hint states:\n> check self._params for a format key before converting "
                                        "the value to a date\nNext, read the file."), "Next, read the file.")
check("list debris", g2.strip("Plan: 1. Look at Date._deserialize as the problem description suggests. 2. Read the "
                              "file."), "Read the file.")
check("bare Check: debris", g2.strip("The problem states: Check: a datetime at midnight keeps its time.\nOK."), "OK.")
check("user wants with a hint name", g2.strip("The user wants me to fix `_deserialize` in field.py.\nFirst I list."),
      "First I list.")
check("user wants plain kept", g2.strip("The user wants dates at midnight to keep their time."),
      "The user wants dates at midnight to keep their time.")
check("untouched list kept", g2.strip("Steps:\n1. read\n2. edit"), "Steps:\n1. read\n2. edit")
issue3 = "iter_resp_lines fails on multi-byte UTF-8 characters when streaming resources. The event is decoded per chunk."
g3 = C.HintGuard("decode each bytes segment only once the line ends; buffer bytes. Check: a split character decodes.",
                 issue3)
check("claimed block judged line by line",
      g3.strip("The problem description states:\n1. The bug is in `iter_resp_lines`.\n2. The fix involves buffering "
               "partial events in a bytearray instead of a str.\n3. iter_resp_lines fails on multi-byte UTF-8 "
               "characters when streaming.\n\nI will read the file."),
      "3. iter_resp_lines fails on multi-byte UTF-8 characters when streaming.\n\nI will read the file.")
g4 = C.HintGuard("The real bug is in the neighbour check handed to _group: narrow what is accepted after the matched "
                 "keyword.", "group_tzcasts was including the closing parens")
check("6-word paraphrase caught", g4.strip("The goal is to make it less eager by narrowing what is accepted after the "
                                           "matched keyword. I will read grouping.py."), "I will read grouping.py.")
check("a path is one word for copies", C.ngrams("read faker/providers/address/fr_fr/__init__.py now", 6), set())
check("system prompt phrases are not the hint's",
      C.HintGuard("Always run check-patch before you submit the patch.", "x", known="always run check-patch "
                  "before you submit the patch").grams, set())

# quoted strings of the hint that are not names (grep patterns copied from the code)
h5 = ("Grep for \"Generating comment for PR\" to find process_pr; `grep -n 'def log1p' x.py`, 'Cannot parse' and "
      "'src/a/b.py' and `pytest tests/test_x.py`; grep 'if not field_meta.children'; the 'Type[' guard; 'BlobWriter'.")
check("hint literals", sorted(C.hint_literals(h5, exclude="the error says Cannot parse")),
      ["Generating comment for PR", "if not field_meta.children"])
check("apostrophes are not quotes", sorted(C.hint_literals("re-read that module's import lines; the repository's "
                                                            "provider tests and the issue's snippet")), [])
check("span between two different quotes", sorted(C.hint_literals("use `os.fspath(p)`, whose signature is `x`; a "
                                                                  "``` fence ` that creates a result in `y`")), ["os.fspath(p)"])
check("a method fragment is a literal; '. Check:' is not", sorted(C.hint_literals(
      "remove the extra `.take(indices_native)` there`. Check: invoking the CLI with`")), [".take(indices_native)"])
check("two plain words are not a literal", sorted(C.hint_literals("grep 'in translation' and 'test fragility'")), [])
check("a dotted name no name rule covers", sorted(C.hint_literals("grep `Json.__args__` under the package")),
      ["Json.__args__"])
g6 = C.HintGuard("the error is raised in `Splitter.split`; assign `self.expand_all` there", issue="add expand_all")
check("dotted name not composable yet", g6.unseen_literals({"content": "it is in Splitter.split"}, "SYS"),
      ["Splitter.split"])
check("dotted name from seen parts", g6.unseen_literals({"content": "Splitter.split"}, "class Splitter: def split"), [])
check("self.<a name from the issue>", g6.unseen_literals({"content": "self.expand_all = expand_all"}, "add expand_all"),
      [])
g5 = C.HintGuard(h5, issue="push on a tag crashes")
grep_call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_command", "arguments":
             '{"command": "grep -rn \\"Generating comment for PR\\" coverage_comment/"}'}}]}
check("unseen literal in a tool call", g5.unseen_literals(grep_call, "SYS"), ["Generating comment for PR"])
check("literal the environment showed", g5.unseen_literals(grep_call, "log.info('generating comment for pr')"), [])
check("literal in a thought", g5.unseen_literals({"reasoning": "check if not  field_meta.children first"}, ""),
      ["if not field_meta.children"])
check("no literal", g5.unseen_literals({"content": "I will read main.py"}, ""), [])

# hint leaks in E4B's own words (word pairs) and in compaction summaries
check("word pairs split identifiers, drop stopwords", sorted(C.word_pairs("Use the message_processing method")),
      [("message", "processing")])
h7 = ("Replace the membership test with the packaging specifier's containment method and pass the option that opts "
      "in explicitly. Check: a pre-release version inside the specifier reports no conflict.")
g7 = C.HintGuard(h7, issue="Allow pre-releases when detecting version conflicts", known="SYS")
check("leak: the hint's plan before the evidence",
      g7.leak_pairs("I will use the specifier containment method with the appropriate option."),
      [("specifier", "containment")])
g7.seen_pairs |= C.word_pairs("def contains(self, item, prereleases=None): specifier containment check")
check("no leak once the environment showed it",
      g7.leak_pairs("I will use the specifier containment method with the appropriate option."), [])
check("no leak in the issue's own words", C.HintGuard(h7, issue="the specifier containment is wrong").leak_pairs(
      "fix the specifier containment"), [])
g8 = C.HintGuard("Edit only the message-processing method; keep the wrapping parentheses intact. Check: it parses.",
                 issue="PolyEdit stream not synced")
summ = ("[model] said: Task: fix PolyEdit sync.\n- The agent searched for message_processing first.\n"
        "- Keep the wrapping parentheses.\n- The file is callbacks.py.")
check("summary loses the hint's pairs", g8.strip_summary(summ),
      "[model] said: Task: fix PolyEdit sync.\n\n\n- The file is callbacks.py.".replace("\n\n\n", "\n\n"))
g8.seen_pairs |= C.word_pairs("wrapping parentheses message processing")
check("summary cleaning fixed at first sight", g8.strip_summary(summ),
      "[model] said: Task: fix PolyEdit sync.\n\n- The file is callbacks.py.")

# rethink (training/b/rethink.py): E4B's tool-call syntax parses back to the arguments
sys.path.insert(0, str(Path(__file__).parents[1] / "b"))
import rethink as RT  # noqa: E402
out = ('<|channel>thought\nRead it.\n<channel|><|tool_call>call:read_file{end_line:40,filepath:<|"|>a/b.py<|"|>,'
       'start_line:1}<tool_call|><|tool_response>')
p = RT.parse_output(out)
check("rethink parse", (p["ok"], p["thought"], p["calls"]),
      (True, "Read it.", [["read_file", {"end_line": 40, "filepath": "a/b.py", "start_line": 1}]]))
check("rethink nested args", RT.parse_output('<|tool_call>call:run_skill_script{args:{query:<|"|>x, y<|"|>},'
                                             'flag:true,n:[1,2]}<tool_call|>')["calls"],
      [["run_skill_script", {"args": {"query": "x, y"}, "flag": True, "n": [1, 2]}]])
check("rethink same action: whitespace in a command", RT.same_action(
    [["run_command", {"command": "grep  -rn x ."}]], [["run_command", {"command": "grep -rn x ."}]]), True)
check("rethink different range is a different action", RT.same_action(
    [["read_file", {"filepath": "a.py", "start_line": 1}]], [["read_file", {"filepath": "a.py", "start_line": 2}]]), False)
check("rethink text answer", (RT.parse_output("<|channel>thought\nok\n<channel|>Fixed it.<turn|>")["content"]),
      "Fixed it.")

# plain runs and the old flag path are unchanged
check("plain normalize untouched", C.normalize({"role": "assistant", "content": "", "reasoning": "The hint says so."},
                                               None).get("reasoning"), "The hint says so.")
check("default strip_mentions unchanged", C.strip_mentions("The hint says x. 1. Do y.\nSteps:"), "1. Do y.\nSteps:")

print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED")
sys.exit(1 if FAILED else 0)
