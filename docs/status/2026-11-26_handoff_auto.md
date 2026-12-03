# Handoff route-1126
Generated: 2026-11-26T21:42:34-05:00
Repo root: /common/users/ss5772/bimanual/.claude/worktrees/route-1126
Current: route-1126 @ 37af913 fix(base_scene): use_swerve_scene restores the builder active before the block
## Worktrees
- route-1126: 37af913 fix(base_scene): use_swerve_scene restores the builder active befor... (ahead ?, behind ?, dirty 0)
- basestop-1116: 0b9463a test(wiring): drop the stale unset-default planner assertion (close... (ahead ?, behind ?, dirty 0)
- feature/safeteleop-release: a3ef94f docs(safeteleop): reset memory fix (cause, measurements), finger-dr... (ahead ?, behind ?, dirty 0)
- int-1124: 09116b2 fix(geom_world): an empty bc_dims stays out of the set key (box_boo... (ahead ?, behind ?, dirty 0)
- ac-1124: 386f048 feat(agentchord port): box_bookcase_v2 on the table-behind port (pr... (ahead ?, behind ?, dirty 0)
- rules-1124: 5e23d2a test: recorded bookcase reply lifted to CLEAR_M; coverage round tri... (ahead ?, behind ?, dirty 0)
- bcv2-1124: 028500b feat(card): box_bookcase_v2 loaded drive at the plan lift (zc + Tas... (ahead ?, behind ?, dirty 0)
- bugfix-1124: 1b7467c test(check_world): truth-mode re-ask carries the run's own world (ahead ?, behind ?, dirty 0)
- restructure-rest: 7aee68c feat(planner): closed-chain for every carry task (ahead ?, behind ?, dirty 0)
- foxglove-1123: 7351915 feat(recorder): Foxglove .mcap run recorder (B.2b) (ahead ?, behind ?, dirty 0)
- scenefix-1123: bc84c3a feat(run3): world screen (USER 11-23 'Screen worlds on truth'): moc... (ahead ?, behind ?, dirty 0)
- basempc-1123: 74c2179 fix(base_mpc): a_max inverses: back-off, |alpha|, negative limit, a... (ahead ?, behind ?, dirty 0)
- fm-w2-1123: c70dc91 feat(failure_modes): wave 2 - grade + re-ask evidence lines (ahead ?, behind ?, dirty 0)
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
## Slurm
queued/running: (none)
finished:
  1435974                      cdxneeds    COMPLETED   00:00:06      ilab4
  1435975                      cdxneeds    COMPLETED   00:00:14      ilab2
  1435976                      cdxneeds    COMPLETED   00:00:05      ilab1
  1435993      20261126T031959-s6smoke+    COMPLETED   00:06:33      rlab2
  1436013      20261126T040034-env-329+    COMPLETED   00:06:14      rlab2
## tmux sessions
(unavailable: command failed)
## Reports
- feat/pan-2026-10-29:
  (none)
- ac-1124:
  (none)
- worktree-agent-a251560b5bc1e021d:
  (none)
- worktree-agent-a29726f390b7a2dd2:
  (none)
- worktree-agent-a3fdac2a214b6db5d:
  (none)
- basempc-1123:
  (none)
- basestop-1116:
  (none)
- bcv2-1124:
  (none)
- bugfix-1124:
  (none)
- c-queries:
  (none)
- contents-armside-2026-11-02:
  (none)
- fm-w2-1123:
  (none)
- foxglove-1123:
  (none)
- g9-1121:
  (none)
- int-1124:
  (none)
- int3-1120:
  (none)
- lc-1122:
  (none)
- restructure-rest:
  (none)
- route-1126:
  (none)
- rules-1124:
  (none)
- feature/safeteleop-release:
  (none)
- scenefix-1123:
  (none)
- yorend-1122:
  (none)
## Open items
- docs/status/restructure_plan_2026-11-22.md
  ## Open questions for the user (asked at restart)
  - Folder names in the bimanual-layout skill (DRAFT).
  - Scope: `house/`, `tray_rep/`, `testbeds/`, `constraints/`, `perception_zono/`, `vlm/`, `agentchord_probe/`, `latent_hj/`,
    `bead_rep/`, `wm_audit/`, `data/`: move into the layout, or keep as a frozen `legacy/` tree.
  - What lands before the restructure: the yorend segment end, fm wave 1, the geom_world binding check.
  - Part C design: the MPC bound certified by the checker; the achieved-vs-commanded card.
## Notes (agent-written interpretation)
# Handoff notes, 2026-11-26 (bimanual, main Opus session)

## Role split (USER 11-26, memory role-split-1122)
Opus: judgments, commits, reading results with the user. Haiku: recipe steps, stops at anything unexpected. Tell the user the split
before delegating. Short single commands: Opus runs them itself (said so to the user 11-26).

## Branch state: worktree .claude/worktrees/route-1126, branch route-1126 (local, not pushed; basestop-1116 NOT fast-forwarded: user's call)
- 0b9463a (= basestop-1116) -> f26a283 route change -> e5e963e goldens fix -> 0e4d582 store path via core/results.py GOLDEN_STORE -> dd70c38 mock/run3 fixes (audit C F1-F3). Fast tier 966 passed / 13 skipped.
- Route plan (approved): ~/.claude/plans/give-plan-luminous-dragon-of-1d858c6a-ef4a-4ef3-973c-3b9f9c1f0196.md.
- Goldens plan (approved, done): ~/.claude/plans/okay-then-so-what-golden-honey-of-c442e24b-8396-4d2c-beae-ce71aebd9db6.md.
- f26a283: default_route_form = ranges + skip only; closed_chain.first_passing_route (skip a form only on base_sweep refusal);
  default_waypoint(_form)(lift_extra_m) + hold_q grasp check; mock oracle routes by default_waypoint at its real lift, fails closed on
  base_route_form / grasp_unreachable. test_box_bookcase_v2 line 127 uses v1 world 1 (USER "change").
- e5e963e: new golden store bimanual_data/results/restructure_goldens_2026-11-26_route (OSMesa, written at f26a283, README.txt with
  cause + ruling per smoke, MANIFEST.sha256); GOLDEN_DIR points there; --write refu
## Resume
Base rules: /common/users/ss5772/codex_tools/base/AGENTS.md
Start a fresh session in /common/users/ss5772/bimanual/.claude/worktrees/route-1126 and say: "Read /common/users/ss5772/bimanual/.claude/worktrees/route-1126/docs/status/2026-11-26_handoff_auto.md and continue from its open items."
