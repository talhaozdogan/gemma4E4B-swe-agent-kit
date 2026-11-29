#!/usr/bin/env python3
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alt_state  # noqa: E402

alt_state.enter("patcher_1")
