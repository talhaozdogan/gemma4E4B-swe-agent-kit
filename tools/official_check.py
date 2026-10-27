#!/usr/bin/env python3
"""Run the official adk-submission / swegemma checks on a bundle (no sandbox, no model calls).

Mirrors what the scorer does before the first task: validate_directory, the single-model rule
(scripts/inference.py: validate_single_declared_model) and compile_submission with the real tools.
Needs the harness wheels installed (see docs/context/infra.md); run with .venv/bin/python.

    .venv/bin/python tools/official_check.py experiments/E001-stock-e4b/bundle
"""
import argparse
import sys
from pathlib import Path

# scripts/inference.py ALLOWED_MODEL_NAMES (HARNESS_README section 3.2); scripts/ is not in the wheel.
ALLOWED = {
    "gemma-4-31b-it-qat-w4a16-ct",
    "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct",
    "gemma-4-e2b-it-qat-w4a16-ct",
}
SMALL = {"gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    args = ap.parse_args()
    bundle = args.bundle.resolve()

    from adk_submission import compile_submission, discover_declared_models, validate_directory
    from swegemma.cli import _build_cli_model_registry
    from swegemma.config import build_submission_limits
    from swegemma.context import SwegemmaContext

    limits, gen_constraints = build_submission_limits()
    sd = validate_directory(bundle, limits=limits)
    print(f"validate_directory: ok (root config {Path(sd.root_config).name if hasattr(sd, 'root_config') else '?'})")

    models = {m.split("/")[-1] for m in discover_declared_models(bundle)}
    print(f"declared models: {sorted(models)}")
    if len(models) != 1 or not models <= ALLOWED:
        print("FAIL: need exactly one allowed model")
        return 1
    if not models <= SMALL:
        print("WARN: not a small-model bundle")

    registry = _build_cli_model_registry(submission_dir=bundle, models_yaml_path=None)
    tools = SwegemmaContext().create_tools()
    agent = compile_submission(
        submission_dir=bundle, tool_registry=tools, model_registry=registry, limits=limits,
        generation_constraints=gen_constraints,
    )

    def walk(a, depth=0):
        tool_names = [getattr(t, "name", getattr(t, "__name__", "?")) for t in getattr(a, "tools", [])]
        model = getattr(getattr(a, "model", None), "model", getattr(a, "model", None))
        print(f"{'  ' * depth}- {a.name}: model={model} tools={tool_names}")
        for t in getattr(a, "tools", []):
            if hasattr(t, "agent"):
                walk(t.agent, depth + 1)
        for s in getattr(a, "sub_agents", []):
            walk(s, depth + 1)

    print("compile_submission: ok")
    walk(agent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
