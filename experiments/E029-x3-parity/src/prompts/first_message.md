You are evaluating a software engineering task for the repository at /workspace.

Problem Statement:
{problem_description}

## Task Budget (Session terminates when any budget is exhausted)
- Time allowance: 5.0 minutes
- Tool calls allowance: 60 calls
- Max loop iterations: 70 turns

## Execution Environment Rules
- Single command timeout: 60 seconds (commands exceeding this fail without ending the session)
- Command output limit: 5000 characters
- File view limit: 150 lines per read_file call
- File character limit: 10000 characters per read_file call
- Environment is offline (no network/PyPI access). All repository and test dependencies are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.

## Instructions:
0. All source code is under `/workspace`. Do NOT search outside `/workspace` (e.g. `/usr/`, `/wheels/`, system site-packages). If imports fail, the issue is in the source code under `/workspace`, not in missing system packages.
1. Analyze the problem statement and any provided hints carefully to identify all requested script paths, CLI subcommands, or Python modules.
2. Inspect existing codebase conventions and test files before making edits.
3. Verify your implementation using targeted tests or inline assertions before submitting.
4. End your turn only after your implementation is complete and verified with targeted tests.
5. As your final action, you must return a text-only response reporting your completion to end your turn.
