# E019-verify-tests

Hypothesis: E4B often submits after a test run that collected nothing (its own wrong path), which the E017 prompt
allows ("the test cannot run for pre-existing reasons"). Saying that a test that did not run is not a pass, where tests
usually live, and how to find them should turn some of those unverified submits into verified fixes: +1 to +3 on eval.

Diff: experiments/E019-verify-tests/bundle/prompts/system.md vs E017 (one new bullet in section 3, one changed
condition in section 4).
