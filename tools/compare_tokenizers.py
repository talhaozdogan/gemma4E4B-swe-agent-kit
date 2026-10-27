#!/usr/bin/env python3
"""Check whether two Gemma 4 checkpoints share an identical tokenizer (required for on-policy distillation).

Not tested in the planning environment (no Hugging Face access there). Requires `transformers` and access to the
Gemma repos on Hugging Face (accept the Gemma terms; `huggingface-cli login`). Only tokenizer files are downloaded.

Usage:
  python tools/compare_tokenizers.py
  python tools/compare_tokenizers.py --a google/gemma-4-E4B-it --b google/gemma-4-31B-it
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="google/gemma-4-E4B-it")
    ap.add_argument("--b", default="google/gemma-4-31B-it")
    args = ap.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("pip install transformers sentencepiece")
        return 2

    ta = AutoTokenizer.from_pretrained(args.a)
    tb = AutoTokenizer.from_pretrained(args.b)
    va, vb = ta.get_vocab(), tb.get_vocab()
    print(f"{args.a}: {len(va):,} tokens | {args.b}: {len(vb):,} tokens")

    same_vocab = va == vb
    print("vocabulary identical:", same_vocab)
    if not same_vocab:
        only_a = set(va) - set(vb)
        only_b = set(vb) - set(va)
        moved = sum(1 for k in set(va) & set(vb) if va[k] != vb[k])
        print(f"only in A: {len(only_a)} | only in B: {len(only_b)} | same token, different id: {moved}")

    probe = "def parse_retry_after(value):\n    return float(value)  # Retry-After: 1.5\n"
    same_ids = ta(probe)["input_ids"] == tb(probe)["input_ids"]
    print("probe encodes identically:", same_ids)

    msgs = [{"role": "user", "content": "Fix the bug."}]
    try:
        ca = ta.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        cb = tb.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print("chat template output identical:", ca == cb)
    except Exception as e:  # templates may need extra args
        print("chat template comparison skipped:", e)

    ok = same_vocab and same_ids
    print("VERDICT:", "SHARED tokenizer — on-policy distillation is possible" if ok else "DIFFERENT — needs a vocabulary bridge")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
