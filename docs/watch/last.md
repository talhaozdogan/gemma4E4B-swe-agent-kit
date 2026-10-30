# Watch report, 2026-10-30 (checked ~07:00 UTC via Kaggle MCP and CSV of the pinned notebook)

Data: pinned notebook ryanholbrook/gemma-4-developer-agent-small-model-leaderboard, latest session output
"Last Updated: 2026-10-28 23:57 UTC" (leaderboard.csv, 354 teams). Saved notebook blob is stale (data 2026-10-20).

1. Small-model leaderboard (E2B/E4B, public)
- Top: 0.10, 4 teams (Amanie El-Hajj, Smart Manoj, Civitasmass, Aji Samudra).
- At or above 0.08: 33 teams (4 at 0.10, 29 at 0.08). Previously recorded as 25 at 0.08.
- Ours: ozdogant, 0.03, rank 288 of 354 (89 teams at 0.03). Ref 57705122. Also a TalhaBacak row at 0.03 (rank 222), not us.
- Rows: 354 (previously recorded 311).

2. Host (Kaggle staff) posts since Oct 29
- None new. Latest host posts are Oct 8 (747519, queue update) and Oct 11 (748287, smaller variants).
- 747519 (Oct 8) rule to note: a pending-submission limit applies separately from the 1/day limit; a new submission is rejected while the team's previous one is still scoring.
- Participants report stuck pending submissions (753989, Oct 30, 57754507 pending about 24 h; 754000, 754023 Oct 30). Participants also report scoring over 1 day (747519 comment, Oct 28). No host reply yet.
- 748287 (Oct 29) is a participant asking Ryan Holbrook to look at 753973.

3. Harness and wheelhouse
- metric/gemma-4-developer-agent-wheelhouse: current v31, "Update 2026-10-12" (no change since Oct 12). Pins unchanged in the notes: v30 swegemma 0.2.11, v29 adk-submission 0.2.13. vLLM 0.19.1 is not named in the version notes; not verified against the wheel source.

4. Forum threads relevant to us (all unofficial, participant-written)
- 753973 (Oct 29, bug report): gemma4 tool parser loops forever on an array argument with an unquoted element containing "]" in vLLM 0.19.1; freezes the server for the rest of the run. Our E4B is directly exposed to this failure mode (array tool args). Repro given; no host reply.
- 753521 (Oct 28, MRE on vLLM 0.19.1 dropping tool calls before the thought channel closes): no new replies since Oct 28; still needs host confirmation.
- 753388 (LoRA serving, PEFT claims): no new content in this scan.
- 753793 (Oct 29-30, "Is LoRA really helpful?"): several users report no adapter beats base in repeated runs; adapters learn style (fewer calls) not skill. Unofficial, anecdotal. Fits our internal checkpoint concern (Nov 15).
- No thread found on budget settings changes.

5. Public notebooks with E4B entries
- Not re-scanned this run (no MCP notebook search performed). Carry over from prior scans.

6. Main public leaderboard
- Not retrieved: get_competition_leaderboard returned "Unauthenticated" (kaggle MCP auth needed; not attempted).
