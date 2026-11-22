# E018-sft-bhint1

Hypothesis: SFT on E4B's own resolved runs, including 39 training-pool tasks it solved only in re-runs (with a
hindsight hint in its system prompt, or a plain re-run), improves eval by +2 to +5 tasks over E017 in the same
session. Every trained token is E4B's own, so the style shift that made adapter v1 loop is absent; the re-runs add
behaviour E4B does not reach unaided on hard tasks (targeted localization, the second occurrence, a working check).

Diff (the only change from E017-caps-5min): `agent.yaml` gains `adapter: main_lora`; the adapter (trainer-bhint1 v1,
sha256 c9b30f4200a3...) is copied into `bundle/adapters/main_lora/` from the trainer kernel's output by the eval
notebook after a sha256 check (experiments/E018-sft-bhint1/adapter-source.json).

Data: data/sft/b-hint1.jsonl (convert.py --strip-hint-mentions --exclude data/b/heldout.txt over data/b/s1/student,
data/b/hinted1/student/{hinted,plain}, data/b/hinted2/student/hinted); dataset ozdogant/e4b-sft-bhint1.
