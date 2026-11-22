# Handoff basestop-1116
Generated: 2026-11-22T05:49:46-05:00
Repo root: /common/users/ss5772/bimanual/.claude/worktrees/basestop-1116
Current: basestop-1116 @ 481cbd4 Merge branch 'bindchk-1122' into basestop-1116
## Worktrees
- basestop-1116: 481cbd4 Merge branch 'bindchk-1122' into basestop-1116 (ahead ?, behind ?, dirty 1)
- yorend-1122: b7e85e6 feat(base): route segments end on the pose (YOR MOVE_TO tolerances)... (ahead ?, behind ?, dirty 0)
- lc-1122: 27658fa feat(base): USER 11-22 hover is not a failure (OK_KINDS); claw_dyna... (ahead ?, behind ?, dirty 1)
- g9-1121: 9295ae5 fix(base): E1/loaded tilt metric in the world frame (base body z is... (ahead ?, behind ?, dirty 3)
- int3-1120: 043168b Merge branch 'e1-1120' into int3-1120 (ahead ?, behind ?, dirty 0)
- c-queries: 5571690 Merge branch 'b1-merge' into basestop-1116 (ahead ?, behind ?, dirty 2)
- worktree-agent-a29726f390b7a2dd2: 3a87585 test(data): default hold verdicts, box_bookcase worlds 0-49 at cee4... (ahead ?, behind ?, dirty 2)
- contents-armside-2026-11-02: cee461f docs(agents): contents-armside-2026-11-02 fast-forwarded to basesto... (ahead ?, behind ?, dirty 1)
- worktree-agent-a3fdac2a214b6db5d: edba3e9 geom_zono_trial: 2-D boxes -> sound 3-D crate set (pyramids, outer ... (ahead ?, behind ?, dirty 1)
- worktree-agent-a251560b5bc1e021d: ea07178 Snapshot of contents-armside-2026-11-02 @ 0debc37 (docs and markdow... (ahead ?, behind ?, dirty 2)
- feat/pan-2026-10-29: 354bd34 docs(agents): sync AGENTS.md with the audited contents-armside2 cop... (ahead ?, behind ?, dirty 7)
- feature/safeteleop-beta: 0fe88a5 fix(safeteleop): render the pick-mode ego view from the ZED left eye (ahead ?, behind ?, dirty 0)
## Slurm
queued/running: (none)
finished:
  1331849                      bim_hold      TIMEOUT 3-00:00:19      rlab4
  1376133      20261122T040419-runacc-+    COMPLETED   00:00:02      ilab3
  1378095                        cpujob    COMPLETED   00:29:36      ilab3
## tmux sessions
(unavailable: command failed)
## Reports
- feat/pan-2026-10-29:
  (none)
- worktree-agent-a251560b5bc1e021d:
  (none)
- worktree-agent-a29726f390b7a2dd2:
  (none)
- worktree-agent-a3fdac2a214b6db5d:
  (none)
- basestop-1116:
  (none)
- c-queries:
  (none)
- contents-armside-2026-11-02:
  (none)
- g9-1121:
  (none)
- int3-1120:
  (none)
- lc-1122:
  (none)
- feature/safeteleop-beta:
  (none)
- yorend-1122:
  (none)
## Open items
- docs/status/2026-11-22_handoff_notes.md
  ## Next job after the restart (USER 11-22)
  - Development is PAUSED. The next job is the restructure plan (Part A guards incl. the layout hook, Part B moves, Part C
    retire L1-L3 for a base FL-MPC). Ask the 4 open questions at the end of the plan before any move.
  - New project skill `bimanual-layout` (DRAFT folder names): `/common/users/ss5772/codex_runtime/westeros/claude/safe/bimanual__638ac6c0dc/.claude/skills/bimanual-layout/SKILL.md`.
    The hook is NOT installed yet (plan Part A.1).
  ## Open decisions for the user
  - G0d speed card: L3 heavy runs now abort at segment 0, so the L3 box would shrink (recommendation: L1/L2 from G0d, L3 = max(G0c, G0d)). Moot if Part C lands.
  - Run 3b grasp failure cause (verified): `adapters/geom_world._sim_world` copies the start_support entity into the sim `counter` without checking the binding; in w01-w09 the model gave start_suppor...
  - Earlier open items: steer_margin 0.05 rad ASSUMED; G0c peak rise cause; lift-phase claw force with no row; conservative claw spread at L3; the 27.9 mm route.
- docs/status/restructure_plan_2026-11-22.md
  ## Open questions for the user (asked at restart)
  - Folder names in the bimanual-layout skill (DRAFT).
  - Scope: `house/`, `tray_rep/`, `testbeds/`, `constraints/`, `perception_zono/`, `vlm/`, `agentchord_probe/`, `latent_hj/`,
    `bead_rep/`, `wm_audit/`, `data/`: move into the layout, or keep as a frozen `legacy/` tree.
  - What lands before the restructure: the yorend segment end, fm wave 1, the geom_world binding check.
  - Part C design: the MPC bound certified by the checker; the achieved-vs-commanded card.
## Notes (agent-written interpretation)
# Goals and open context, 2026-11-22 (owner: main Opus session)

Read this first after a restart or a compaction. The decision ledger stays `docs/status/decisions.md`; this file keeps the goals and the open threads.

## Division of labor (USER 11-22)
- **Haiku runner subagent** does the mechanics before and during Run 3: install the cards, refilter, freeze, run the suite, collect,
  launch Run 3, write the summary files. It runs from a written recipe (`<scratchpad>/runbook_run3b.md`). It launches long jobs
  detached and stops. The main session watches the jobs and tells it to go on. It stops at every gate and reports numbers.
- **Main Opus session** reasons with the user, gates every result, commits, and diagnoses live failures.
- Sonnet subagents write code only when the user agrees on a change.

## Goal 1: Run 3 on the fixed base (USER 11-22 "fix those and do run 3")
Order:
1. Re-measure the base cards after the steer fix: G0c (done), unloaded end-error card, loaded card.
2. Install them and refilter the loaded keys.
3. Run the full suite. The gate is the last green list (38 nonzero files, `rb1.txt`).
4. On green: commit and fast-forward basestop. This is local only: no push, and main is not touched.
5. Run 3: the mock `mock:geo:oracle` first, on worlds 0-9, clean and then zed2i_lab. Then live `claude:claude-sonnet-5-5:high`,
   one world at a time.
6. Results go to `downloads/bimanual/2026-11-22_run3b/` with a manifest. Per world: the outcome, the refusal reasons and coun
## Resume
Base rules: /common/users/ss5772/codex_tools/base/AGENTS.md
Start a fresh session in /common/users/ss5772/bimanual/.claude/worktrees/basestop-1116 and say: "Read /common/users/ss5772/bimanual/.claude/worktrees/basestop-1116/docs/status/2026-11-22_handoff_auto.md and continue from its open items."
