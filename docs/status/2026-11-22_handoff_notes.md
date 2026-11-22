# Owner notes for the restart (main Opus session, 2026-11-22)

Read first: `docs/status/goals_2026-11-22.md` (goals, state, log) and `docs/status/restructure_plan_2026-11-22.md` (the next
job), both in worktree `.claude/worktrees/basestop-1116`. Rulings: `docs/status/decisions.md` (11-22 rows at the top).

## Next job after the restart (USER 11-22)
- Development is PAUSED. The next job is the restructure plan (Part A guards incl. the layout hook, Part B moves, Part C
  retire L1-L3 for a base FL-MPC). Ask the 4 open questions at the end of the plan before any move.
- New project skill `bimanual-layout` (DRAFT folder names): `/common/users/ss5772/codex_runtime/westeros/claude/safe/bimanual__638ac6c0dc/.claude/skills/bimanual-layout/SKILL.md`.
  The hook is NOT installed yet (plan Part A.1).

## Uncommitted work (local branches; nothing pushed; main untouched)
| worktree / branch | state |
|---|---|
| `yorend` / `yorend-1122` (from f2ff089) | Base segments end on the pose (YOR MOVE_TO tol 0.02 m / 0.03 rad), 2 s segment timeout (ASSUMED, USER), clock NOT scaled (USER second ruling). 65 base tests pass; 26-run re-drive 26/26 finished vs 15/26. Not run: adapters tests, full suite. Also a smoke fix (no base_flag without bmon) and an UNWIRED card `nero/results/base_card_G0d_2026-11-22/CARD.json`. Diff copy: `SP/code_yorend.diff`. |
| `fm` / `fm-1122` (from f2ff089) | failure_modes wave 1 (kinds registry, schema v3, prompt v3fm, mock v3); 51 new tests pass; full stack run not done. KINDS units partly guessed by the agent: owner must check. |
| `swfix-1122` | committed b1781d1 (steer fix), 07d9f41 (G0c card), f2ff089 (11-22 cards). Suite red only by the 27.9 mm carry route (correct refusals). basestop-1116 NOT fast-forwarded. |
| `basestop-1116` | docs only, uncommitted: goals, decisions, failure_modes plan, restructure plan. |

## Open decisions for the user
- G0d speed card: L3 heavy runs now abort at segment 0, so the L3 box would shrink (recommendation: L1/L2 from G0d, L3 = max(G0c, G0d)). Moot if Part C lands.
- Run 3b grasp failure cause (verified): `adapters/geom_world._sim_world` copies the start_support entity into the sim `counter` without checking the binding; in w01-w09 the model gave start_support to the table. User view: a prompt / scene-definition problem; VIZ-COAST (scene defined by code, VLM never names objects) was reviewed. Fix belongs in the restructure (World with fixed object ids + binding check).
- Earlier open items: steer_margin 0.05 rad ASSUMED; G0c peak rise cause; lift-phase claw force with no row; conservative claw spread at L3; the 27.9 mm route.

## Results of today (paths)
- Run 3b (code swfix3): `/common/users/ss5772/downloads/bimanual/2026-11-22_run3b/` (MANIFEST). Live: 10/10 refused at the 8-request cap; no plan reached rows or motion. Per-world page: https://claude.ai/artifact/9JeotnvmS4aiTnQckwMnu6 (source `SP/site3b`).
- Grasp diagnosis: `SP/diag3b/` (rep1d.log, solves.log).
- Re-drive tables: `SP/yorend/v2_old.json`, `v2_new.json`; G0d runs: `/common/users/ss5772/bimanual_data/contents/table_behind_G0d_2026-11-22/`.
- grasp_search on w0-9 stopped by the user (done: w01/02/03/09 in `SP/gs3b/out`). E1/loaded re-measure stopped (moot).
- SP = /common/home/ss5772/.tmp/claude-1905239669/-common-users-ss5772-bimanual/11ef0d6a-cd13-4f5b-ab60-b0fd2fa712c1/scratchpad (session scratchpad; copy anything needed before it is cleared).

## Compute
- rlab4 hold 1331849 (Slurm, ours): no steps running. Nothing of ours runs on rlab4.

## Standing rules learned this session
- Quote the user's words in rulings; mark owner readings separately (memory `rulings-quote-user-words`). The 11-09 "tracker only" row was corrected 11-22: FL-MPC "tracks and tunes and controls stuff".
- Role split: Haiku runner for pipeline mechanics, Opus reasons with the user (memory `role-split-1122`).
- Orwell/STE replies with files changed / tests run / not run / rollback.
