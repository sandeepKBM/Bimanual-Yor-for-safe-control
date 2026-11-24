# Overnight 2026-11-21 (user asleep): state + parked items

Instruction (relayed in-session for the user): get to Run 3 and run it. Safety bounds = the more conservative of the current and the
measured value, tagged ASSUMED, listed below for a morning ruling; never loosen a gate. Performance knobs after a green suite.
Commit locally only on green; no push; main untouched. Park user-only decisions here and continue.

## Rule update (relayed, replaces part of rule 1)
- Values: pick realistic values, tag ASSUMED, ledger row each (value, why, evidence). Every value backed by a sweep (range, n, metric, where
  plans work / fail). Safety bounds: realistic = measured; the value must cover the measured error distribution, never chosen for admit rate.
- Plan failures: classify scripted (fixture / oracle mock) vs live VLM. Scripted failures after a number change are expected (script not
  updated): fix the mock if cheap, else note; never block Run 3. Only a live VLM failure after its re-asks is diagnosed (file:line).

## Branches (worktrees under .claude/worktrees/)
- basestop-1116 @ c4e4900 (G6 in). int6-1121 @ 70eefee = basestop + g7 (362ab50 exact_readings + fixtures w10-49) + p3 (ec8db42 inventory + sweep tool).
- g8-1121 (uncommitted): grasp_rows no-move -> nominal pose (USER 11-21), mock _world_of >= 100, test_missing_card_refuses moved to a pre-base plan.
- g9-1121 (uncommitted): E1 path_dev + pre-grasp margin from card (fail closed); extension running: loaded carry path_dev + carry/continuation margin.
- d1-1121: grasp stall w100 debug (agent running).

## Running (rlab4 hold 1331849)
- step .80: E1 tucked L1/L2 remeasure with path_dev -> g9/world_model/v2/nero/results/base_end_error_2026-11-21 (script scratchpad/e1b.sh, log e1b.log).
- P3 batch A: heldout 100-149 / redraw / bind (scratchpad/p3sweep/run_a.sh, out p3sweep/out).
- g8 gate (scratchpad/g8gate.sh).

## Safety bounds (overnight rule: max(current, measured), ASSUMED pending ruling)
| bound | current | measured | used tonight |
|---|---|---|---|
| CAPTURE_MARGIN_M | 5 mm | TCP error at grasp: pending (grasp_settle batch B) | max(5 mm, measured max) |
| COM yaw bound | < 0.03 rad | max 0.0266 rad (n = 200, zed2i_lab synthetic) | 0.03 rad (current) |
| COM yaw double count | counted twice (+5.8 mm) | - | kept (more conservative) |
| unloaded drive card | MEASURED E1 unloaded card | n/a | MEASURED card |
| pre-grasp tracking margin | 0 (ASSUMED) | path_dev = max over n=702 of lat + abs(dyaw)*R (R 0.238 m MODEL): L1 16.9 mm (p50 8.4, p95 11.0), L2 18.8 mm (p50 13.7, p95 17.8) | max over n (MEASURED), installed in the 11-20 card (g9) |
| loaded carry / continuation margin | 0 (ASSUMED) | path_dev loaded (to be measured) | measured; missing -> refuse |
| loaded carry margin population | - | heavy 5.25 kg: claw_payload refuses (cap from the 3 kg rating, centre COM short by 0.7 N); tip row refused even 0.5 kg in 13/18 worlds (harness, not diagnosed) | population filter = claw row only (MODEL lever split); tip recorded not filtered (wider population = conservative); variants 0.5/2.5/4.5 kg centre + 4.5 kg two diagonal COM corners (ASSUMED grid); jobs T108 R200 G200 (ASSUMED subsets); U in any driven run invalidates the level |
| arm tracking margin (grasp approach) | none (planner checks the planned path only); smoke w102 n=1: max 45.6 mm (right finger1, travel leg), q_err 0.049 rad, min executed clearance 26 mm, 0 contacts | D1: executed approach touched pan_table_top on w100 (lag 0.03-0.06 rad, ~20-30 mm TCP); the w100 cell is refused by grasp_approach | measure arm_dev over admitted held-out grasps; required clearance = 5 mm + measured max (D1 agent building) |
| no-move grasp base box | top-level L2 box | - | nominal (USER 11-21 ruling) |

## Parked for the user
- (none yet)

## Queued AFTER Run 3 (relayed user request; do not disturb the pipeline; engineering, not claims)
A. Cheaper worst-case checks:
  1. per-row factor lists, corners only over those;
  2. per row/factor monotonicity probe once (sampled interior points), cached direction, bad end only;
  3. closed-form rows (support, torque, COM) by interval arithmetic in one evaluation;
  4. collision rows: inflate geometry by position half-widths + r*sin(dyaw), one GJK;
  5. last-failing corner first, stop at first failure;
  6. admission cache by box (subset of admitted Theta stays admitted).
  Sanity: a non-monotone row (worst inside the box) -> branch-and-bound (bound, split if inconclusive), never corners only.
  Report: admissions per step + wall before/after, same verdicts on a fixed world set (no refuse -> admit change).
B. Level-set sampling (bisection along rays from a known-pass point, or GP level-set estimation; samples near the boundary) for the
   performance-knob sweeps, the feasibility map over world parameters, and the sampled dynamic rows (tilt, carry). Used to pick
   values and to falsify, not as a certificate. Report samples used vs the grid and the boundary found.

## Performance knob results (held-out worlds 100-149, code int6; examples are counts over n)
| knob | current | sweep range | metric | n | result | chosen |
|---|---|---|---|---|---|---|
| BIND_FRAC | 0.6 | 0.4..0.8 (step 0.1), FULL_FRAC 0.9 fixed | bind ok / wrong / refused under MEASURED step-10 Sonnet box errors | 50 worlds x 20 draws = 1000 per value | crate-only perturbation: 942 ok / 0 wrong / 58 ambiguous at EVERY value; all-roles perturbation: 0 ok / 1000 ambiguous at every value | 0.6 kept (no value changes the outcome; 0 wrong-binds at all values) |
| MAX_REDRAW | 1000 | caps 100/300/1000/3000; natural sets + stress a = 0.1..3 (ASSUMED stress) | redraws p50/p95/max; failures at cap | 50 sets x 10000 members | natural: max 0 redraws; stress a=3: p95 192, max 646, 0 failures at 1000 (2064 at 100, 90 at 300) | 1000 kept |
Note for Run 3: with the step-10 Sonnet support/counter box errors, binding the roles refuses (ambiguous) in 1000/1000 draws. If live Sonnet boxes are as poor, Run 3 worlds will refuse at binding and re-ask.

## STATE SNAPSHOT (before compaction, 2026-11-21 ~19:00 EST)
Scratchpad SP = /common/home/ss5772/.tmp/claude-1905239669/-common-users-ss5772-bimanual/11ef0d6a-cd13-4f5b-ab60-b0fd2fa712c1/scratchpad. rlab4 = Slurm hold 1331849 (ssh rlab1 "srun --jobid=1331849 --overlap -t N bash <script>"); GPU locks /freespace/local/ss5772/gpu_locks.

### Branches (worktrees .claude/worktrees/<name>)
- basestop-1116 @ c4e4900 (last green suite int5). Not yet advanced past G6.
- int6-1121 @ 70eefee = basestop + g7 (362ab50) + p3 (ec8db42).
- int7a-1121 @ d7ae074 = int6 + g8 (6009f86) + d1 (bb95bd5 + flags commit). Conflict in grasp_rows.py resolved (G8 n=1 note + D1 per-geom margin).
- g9-1121: UNCOMMITTED. path_dev (E1) + pre-grasp/carry/continuation margins fail-closed; loaded harness; synthetic test card; installed tucked path_dev into nero/results/base_end_error_2026-11-20/CARD.json (tag still absolute: rerun --install-path-dev after G9's rel-tag change); remeasure output nero/results/base_end_error_2026-11-21/ (702 runs/key).
- p3-1121, g7-1121, g8-1121, d1-1121: committed, merged as above.

### Done tonight
- P1 perception audit (relayed). P2 moved-start: gate wrong for pregrasp only (roundoff in 13 s jpath); tucked 1e-14.
- G6 merged (basestop c4e4900, suite green). Oracle sweep 0-49: 0 reach carry (scripted; expected).
- G8: no-move grasp -> nominal pose (USER 11-21); mock _world_of >= 100; set-backend guard (TypeError on point world); truth backend for outcome_carry:29, runtime_rules:106, tilt_measure inline episodes. Gate: 29 passed + 1 xfail (before tilt fix).
- w2 exact smoke (before tilt fix): full run phase (grasp TCP 0.99 mm, probe ok), refused path_rows (obj_tilt 20 episodes errored -> fixed in g8 tilt_measure, NOT yet confirmed; collision missing RotTrack follows from it).
- E1 tucked remeasure with path_dev: L1 16.9 mm / L2 18.8 mm max over 702 (boxes identical to 11-20).
- P3 batch A: heldout 100-149 classes (base_move 16, none 33, default_ok 1); BIND_FRAC keep 0.6; MAX_REDRAW keep 1000 (rows above).
- D1: w100 stall = physical (cell refused by grasp_approach); arm-track monitor + per-geom nearest-config margin, fail closed (card nero/results/arm_track_2026-11-21/CARD.json not yet installed). Run 1 (100-149, card box): n=2, max 9.3 mm, exec min clearance 6.7 mm, 0 contacts.

### Running (check before acting)
- rlab4: arm-track run 2 (script SP/arm_track2.sh; heldout 150-199 -> SP/heldout150, merged classes -> grasp_settle 100-199 --admit-box nominal --cells all; out SP/arm_track_run2; log SP/arm_track2.log; done marker "rc=" in SP/arm_track2.out). Watcher task bhs5tbkd4.
- rlab4: w2 tilt-fix confirm smoke (SP/g8smoke.sh, code SP/code_g8 synced from g8 with tilt fix; out SP/g8smoke/rec2.json; task bgzmt1ujm). Check rec2.json outcome / path_rows.
- Agent G9 (af5d36fb89ee39f55): loaded harness changes (claw-only filter, 5 mass variants, T108/R200/G200, synthetic card on 9 tests, grasp_args_gate diagnosis). Then owner runs loaded measurement -> nero/results/base_end_error_loaded_2026-11-21 and --install-keys.
- ilabu tray grasp search (pid 1677774, SP/tray_search; watcher bzd08rspf).

### Next steps to Run 3
1. Install arm_track card (from arm_track_run2/grasp_settle/CARD.json) into int7a (d1 path), fresh plan cache. Choose GRASP_SETTLE_MAX_S from run-2 settle times (cover max over n with margin; performance knob).
2. G9 report -> commit g9 -> run loaded measurement -> install keys; rerun --install-path-dev (relative tags).
3. int7b = int7a + g9; full suite (SP/suite_genP.sh CODE OUT, compare SP/suite14/results.txt); fix reds; on green ff basestop.
4. Run 3: mock worlds 0-9 clean, then zed2i_lab (run3_geo --spec mock:geo:oracle and mock:geo:ok); then live Sonnet claude:claude-sonnet-5-5:high worlds 0-49 sequential --timeout-s 900; set TMPDIR to a scratch dir; results + MANIFEST to /common/users/ss5772/downloads/bimanual/2026-11-21_run3/; summary (per-world outcome, refusal counts, safety violations = 0, ASSUMED list).
5. After Run 3: queued items A/B above.

### Open questions for the morning (ASSUMED meanwhile)
- Loaded population rule (claw filter only; tip recorded) and the 5-variant mass grid.
- Arm-track measurement population (nominal-pose admission, zero margin) and WINDOW_S 3.0 / STRIDE 25 ms.
- COM yaw double count kept (+5.8 mm, conservative).
- P2: pregrasp moved-start gate (proposal: tucked 1e-9 gate; pregrasp vs roundoff spread).
- Tip row refusing 0.5 kg loads in 13/18 G9 harness worlds (not diagnosed).
- 19:30 g9 committed 26a9e6e (code + cards; raw tucked runs archived to downloads/bimanual/2026-11-21_base_path_dev with MANIFEST). Loaded measurement running on rlab4 (SP/loaded.sh, code SP/code_g9_26a9, 490 jobs x 3 levels, procs 24; out g9/.../base_end_error_loaded_2026-11-21; done marker rc_run in SP/loaded.out). After it: aggregate, --install-keys, --install-path-dev (relative tags), commit. Open: test_bookcase_gate TiltMissing (check vs int6 in the suite); test_grasp_args_gate key depends on absolute paths (skip on int6).
- 19:45 w2 exact smoke with tilt fix (g8): tilt episodes complete (fix confirmed). Rule 1 refuses: path collision REFUTED, [s1_lift] right_arm_finger1_col4 vs pan_table_top -16.2 mm at t = 0.005 s. Scripted (oracle) plan -> noted per rule (b). Watch item: grasp_hold passed for the same hold; check in live runs whether the carry collision row and grasp_hold disagree on finger-vs-table at the hold (possible exemption mismatch).
- 20:30 Loaded measurement done (490 jobs x 3 levels): all loaded keys INVALID (U: claw_payload, wheel_liftoff, + collisions/drops at L2/L3). Tip-admitted subset: L1 60/307 (16 lift-off, 7 claw), L2 43/307, L3 0. Suspect harness bug: tilt_max_deg == first turn angle (yaw leaks into tilt). G9 agent diagnosing (task: which signal raises wheel_liftoff/claw_payload; true roll/pitch, wheel normal forces, claw force). Until resolved the loaded keys stay invalid -> base-move carries refuse missing_card (fail closed). If real: park for Sandeep (static tip row not conservative for loaded drives).

## PARKED for Sandeep (blocks every base-move carry; Run 3 adjusted)
**Loaded drives lift the back wheel pair while the tip row admits them.** Loaded card (g9 results base_end_error_loaded_2026-11-21, 490 jobs x 3 levels):
- Tip-admitted drives: L1 60/307 (21 with an unsafe U: wheel_liftoff, claw_payload); L2 43/307 (12 wheel_liftoff); L3 0/307.
- Physics (G9 hook, n = 2 runs): the base stays level (0.06 deg). The back axle carries ~17% of 375 N, and the back pair has zero normal force for >= 10 steps (monitors.py:62-75, LIFTOFF_STEPS = 10 ASSUMED).
- claw_payload: the 4.5 kg static load is ~0.1 N under F_cap = 25.0 N; inertia exceeds it (carry.py:852).
- The tip margin does NOT separate these: L1 lift-off runs at margins up to 0.035, clean runs down to 0.0098. No tip threshold fixes it.
- E1 ruling: wheel_liftoff invalidates a key, so all loaded keys are INVALID. carry_tracking_margin fails closed (missing_card), so every box_bookcase / box_behind carry refuses at compile.

Decision needed:
- (a) Is a back-pair hover with a level base an unsafe event for the carry (keep the E1 rule)? Or
- (b) Add a dynamic lift-off/claw row (measured per route class / mass)? Or
- (c) Restrict the carry, for example lower speed or mass, then re-measure?

Tonight I keep the E1 rule (no loosening).
Run 3 adjusted per rule 6:
- Mock worlds 0-9 run (clean and zed2i_lab).
- Live Sonnet runs worlds 0-9 only (pipeline evidence: geometry, binding, proposals, compile).
- Live worlds 10-49 are held until the ruling, because no carry can be admitted.
Tilt metric bug fixed (g9 commit); it does not change any verdict.
- 22:00 Arm-track run 2 done: n = 55 grasps (held-out 100-199, nominal pose admission, <= 4 cells/world). Two runs touched the world during the approach (w100_c0 266 mm, w116_c1 190 mm; min exec clearance -0.2 / -2.0 mm): the deviation there is the jam, not tracking. Card built from the other 53: max 36.4 mm (final leg, right finger1_col4), p50 8.3; per geom installed (int7b 1c58a6a, nero/results/arm_track_2026-11-21/CARD.json, population_rule ASSUMED, exclusions listed). PARK: the exclusion of the two contact runs (rule: contact runs are refusals of the measured rule, not tracking samples).
- GRASP_SETTLE_MAX_S 10 -> 15 s (performance knob; first entry 1 mm/1 deg p50 9.9 p95 12.3 max 12.9 s, n = 48 of 55 reached in 15 s; 7 never within 15 s).
- int7b-1121 = int7a + g9 (26a9e6e, 9295ae5) + 1c58a6a + e3103f1 (path_dev tags relative). Full suite launched on rlab4 (SP/code_int7b -> SP/suite_int7b; watcher running).
- 23:30 int7b suite: 48 nonzero files vs 40 in suite14. 10 new red files:
  - (a) missing loaded card, fail closed by design: test_arm_track_margin, test_geom_vary, test_grasp_rows_gate, test_set_mass_tilt, test_set_rows, test_set_keys.
  - (b) installed arm-track card: world 2 approach refuses at -4.4 mm (50/35 mm standoff) and -0.7 mm (20 mm). Files: test_pregrasp_world_gate (6), test_grasp_episode (4).
  - (c) test_grasp_rows_nomove: a test lambda lacks the clearance_min keyword.
  - (d) test_bookcase_gate: TiltMissing, a regression.
  - The fix agent is running in the int7b worktree: synthetic fixtures for plumbing tests, a production pin for world 2, and a diagnosis of (d).
  - Consequence for Run 3: with the measured arm-track card, world 2 (oracle) refuses at the grasp approach. This is a scripted plan, so it is expected per rule (b).
- 01:30 GREEN: int7b suite with the fixes = 38 nonzero files, all of them nonzero with identical counts in the suite14 baseline (40). Committed int7b 6e860a6; basestop-1116 fast-forwarded to 6e860a6 (local only; not pushed; main untouched).
- 01:35 RUN 3 started. Code frozen = SP/code_run3 (basestop 6e860a6). Step 1: mock:geo:oracle on worlds 0-9, clean then zed2i_lab, offline, procs 10 (SP/run3/mock_{clean,zed2i_lab}; watcher bv3yif4ce). Step 2 next: live claude:claude-sonnet-5-5:high on worlds 0-9, one at a time, on rlab4 (the claude CLI 2.1.330 is reachable there by absolute path; PATH set in the script). Worlds 10-49 are held for the lift-off ruling.
- 02:40 Run 3 mock (mock:geo:oracle, scripted) worlds 0-9, clean and zed2i_lab: 20/20 refused, 0 runs on the robot, so 0 safety violations.
  - Refusal causes:
    - 6 worlds per noise (1, 2, 3, 5, 6, 9): the carry base_move refused missing_card (loaded keys INVALID, the parked lift-off ruling). The oracle re-sends the same plan 3 times -> "identical rejected reply" -> proposer_error.
    - 4 worlds per noise (0, 4, 7, 8): GraspUnreachable (no hold pose with >= 5 mm clearance). These are class `none` on truth too.
  - Truth in the measured set: clean 76-77/77 fields; zed2i_lab 58-77/77.
  - Scripted plan -> expected per rule (b). Outputs: SP/run3/mock2_{clean,zed2i_lab}. Attempt 1 (SP/run3/mock_*) is invalid: --offline launch error.
- 02:45 Run 3 live started: claude:claude-sonnet-5-5:high, zed2i_lab, worlds 0-9, procs 1, timeout 900 s (SP/run3/live_zed2i_lab).
- 05:00 Live Run 3, worlds 0-5 so far: all refused request_cap in phase geometry.
  - Sequence: 1 geometry request + 7 binding re-asks; the binding never bound. Refusal kinds: split, ambiguous, uncovered, role_entity (Sonnet splits the bookcase into parts).
  - This is a LIVE VLM failure after re-asks, so it is diagnosed per rule (b). A read-only debug agent is checking the binder rule vs the prompt vs the model, with file:line (SP/bind_diag/REPORT.md).
  - No robot motion: 0 safety violations.
- 05:40 Live Run 3 STOPPED after worlds 0-6 (rlab4 step 1331849.96 cancelled; 7 worlds x 8 requests = 56 Sonnet requests used). All 7 refused request_cap in binding; 0 robot motion, 0 safety violations.
  - Diagnosis (debug agent, SP/bind_diag/REPORT.md; the A bug was verified by the owner):
    - (A) BUG: world_model/v2/proposer/prompt.py:596 `_binding_lines` reads entity/photo, but ambiguous items carry entities/photos (world_model/v2/backends/geom_bind.py:166). Sonnet received "entity None: its boxes match different objects in different photos" for the most common refusal kind. Fix agent running (worktree r3fix, branch r3fix-1122).
    - (B) prompt/scene gap: see PARKED below.
    - (C) model: secondary; not a fair test while (A) holds.
  - Live worlds 7-9 were not run: they would repeat the same bug.

## PARKED for Sandeep (2): binding granularity — blocks every live box_bookcase world
- The binder objects are sim geoms (geom_probe.ENTITY_NAMES): the bookcase is 8 boxes. The "lower board" is 3 stacked geoms (bookcase_l1_floor, _base, _plinth; world_model/v2/backends/scenes/base_scene.py:141-145) that no photo separates.
- So any box on the goal support is a `split` of 3 (USER 11-20: no auto-split), and binding of goal_support cannot succeed for any model.
- pan_table is a binder object that Sonnet never names; its "counter" box wins pan_table.
- Options:
  - (a) bind against physical objects: group visually inseparable geoms (the 3 lower boards = one object). This is a scene table, MODEL-tagged.
  - (b) keep geoms and tell the model the object list. This leaks scene facts, against the 11-20 no-scene-number rule.
  - (c) allow the split when all the covered geoms belong to one rigid body/assembly.
- My proposal: (a). It is a change to the binder input, not to the checker's geometry.
- Without a ruling, no live bookcase world can reach planning, so a live rerun waits for the ruling plus the (A) fix.
- 07:00 GREEN: r3fix suite = 38 nonzero files, identical to the last green. Committed 6864c6a, and basestop fast-forwarded to it (local only). A live rerun of box_bookcase waits for PARKED (2), the binding granularity ruling.
- 10:00 Task A step 0 (profiling baseline): SP/a0/REPORT.md, tables.md. Sum over 11 runs, 7673 s:
  - tilt measurement 42%, static_cell 28% (bisection rebuilds per mass point), pre-grasp rows 22%, Rule 1 rows ~1%.
  - The queued A1-A6 target Rule 1 rows (~1%). Step 1 (agent, worktree a1) targets the three hot spots: a static_cell path cache (only if mass-independent, proven by file:line), parallel tilt carries (same record), and pre-grasp caching / early stop on refusal (records say so). Verdicts must be identical.
  - QUESTION for the morning: keep A1-A6 as queued on Rule 1 rows, or re-scope to the measured hot spots? I proceeded with the hot spots (no verdict may change).
- 13:00 Task A step 1 (worktree a1). The agent reports a verdict diff of 0 on 7 comparable runs. Admission time over those runs: 7673 -> 5361 s. Changes:
  - Tilt carries in parallel (TILT_PROCS = 4, performance knob): w2 tilt 2823 -> 780 s, box 417 -> 91 s.
  - static_cell path memo: barely helps, because successes were already cached and the refusals are the cost.
  - Owner edit: PlanRefused memoized in the same _GEO / _APPROACH dicts, so the tests that clear those dicts also clear the refusals. The agent's experiment (separate dicts) gave a 0 verdict diff, and w3 980 -> 572 s, w9 831 -> 486 s.
  - probe_select planned_path_rows: the default is now parallel tilt.
  - Early stop on refused rows: not done, because the reason text names the worst corner and an early stop could change it.
  - Full suite running (SP/suite_a1).
- 15:00 GREEN a1 (a949c48): 38 nonzero, identical. Committed; basestop ff to a949c48 (local only).
- 15:15 Task B agent launched (worktree b1, new files only: world_model/v2/checks/levelset.py + world_model/v2/runs/carry/levelset_maps.py; static map 6x6 vs ray bisection, one knob 1-D; tilt/carry rows documented as stubs). agent_check scope added (backup .bak.2026-11-22_b1).
- 18:00 GREEN b1 (cefaa98): task B level-set sampler + 2 maps. basestop ff to cefaa98 (local only).
  - New ASSUMED for the morning: OK_MIN = 0.9 (pass level of the knob map).
  - Finding: on the static map (linear margin) the grid is cheaper than the level set; on the knob map, the 1-D bisection found the boundary (0.934) that the existing 5-value grid misses.
  - Queue state: Run 3 is done as far as possible without rulings (1) and (2). Tasks A and B are done (A re-scoped; see the 10:00 note). Nothing else is queued. Waiting for the morning rulings.
- 19:30 Session restart.
  - watch95 re-armed.
  - The tray6_behind grasp search on ilabu (SP/tray_search, code_k1 = old code) had died on 11-20 22:11 after 7 of 50 worlds (all 7 reachable with the default grasp, w06-w08, w11, ...). It has no rc line and no process; the watcher bzd08rspf was waiting on a dead job.
  - Not relaunched. Step 12 (tray) should rerun on the current basestop (cefaa98) when it is scheduled.
- 22:40 lc agent report (hover rule + claw_dynamic row):
  - R1: OK_KINDS += wheel_liftoff (USER 11-22). It also applies to pre-grasp keys.
  - R2: new MODEL row claw_dynamic in pick_level, using the same acceleration corners as base_tip.
    - Validation, n = 7 runs: max measured/predicted = 0.9993 (d306 m2.5 L1). No under-prediction, but the margin is thin.
    - Without the spread term the row under-predicts by 1.05-1.32.
  - Refiltered loaded keys: L1 / L2 valid (m0.5 + m2.5); L3 valid (m0.5 only; the spread bound refuses m2.5, predicted 40.8 N vs measured 15.6 N).
  - OPEN for the user (safety): in m4.5 the claw overload starts in the LIFT (t = 0.025 s, peak 28.19 N vs cap 25.0 N) at every level. No row models the lift claw force. Today m4.5 is refused only via the spread term (right outcome, wrong cause).
    - Next: diagnose whether the lift spike is a weld-start transient or a real lift acceleration, then a lift claw row.
  - Owner: reinstalling the loaded keys with --refilter (the first plain install put the old INVALID keys; overwritten).
- 23:30 lc 27658fa + bindc ec866d4 committed (suite pending); loaded keys installed after restoring the card (first install was wrong, never-overwrite rule). Raw loaded runs archived: downloads/bimanual/2026-11-22_base_loaded. int8 = basestop 458ddfa + lc + bindc; full suite running (bavxi4tij).
- 00:30 int8 suite RED (48 vs 38): loaded path_dev 204 mm from stalled routes -> 209 mm clearance refuses base moves. Not ff. USER: diagnose drift first (load in general, not weight; G routes stall most). Drift diag agent launched (SP/drift, read-only). User mentioned 'stella' and 'kraft' papers: titles asked.
- 01:00 drift diag in (SP/drift/REPORT.md): cause = FL steer module pinned at its +-pi joint limit. module_cmd picks a target from a near-zero rest-gap twist (no hysteresis, v_floor 1 mm/s); th_cmd accumulates past +-pi (swerve.py:197); align_gate then slows the last turn while the open-loop profile clock runs -> yaw/lateral error, route_unfinished. 3/3 failing runs pinned; finished + no-load controls never near pi. Slip and accel/jerk not the cause (smoother would not fix). Owner verified the code lines. Fix not applied: awaiting user.
- 23:50 USER 11-22 'fix those and do run 3'. swfix-1122 (from int8): b1781d1 steer-limit fix (v_hold 5 mm/s, steer_margin 0.05 rad ASSUMED); re-drives 12/12 unfinished loaded L1 runs now finish. 07d9f41 G0c speed card (12 smoke runs; tray6_light grasp_unreachable today -> carried from G0b; peaks UP: L1 a_lin 0.85->0.92, alpha 1.77->2.62) + card paths -> 11-22 dirs. E1 unloaded + loaded re-measure running on rlab4 (SP/e1c, SP/ldc; watcher baqe3lmfe). Next: install cards, refilter loaded keys, suite, ff basestop, Run 3.
- 00:20 USER 11-22: Haiku runner does the pipeline (runbook SP/runbook_run3b.md); Opus reasons with the user. Goals: docs/status/goals_2026-11-22.md. New design topic: VLM states possible failures and why.
- 01:10 Stage A done (Haiku). New cards valid at every key. path_dev max: tucked 17/18/36 mm, pregrasp 24/44/92, loaded 33/81/122 (L1/L2/L3); loaded finished-only 33/33/32. L1 loaded: 0 unfinished (was 34). L2 loaded: 42 unfinished, the same G/R routes as before, 80 mm (was 198). Not yet diagnosed. Issue: loaded L1 margin 33 mm + 5 mm > the 27.9 mm Lift_Top-bookcase clearance of the default carry route -> those suite tests will likely still refuse. Suite (Stage B) launched to see.
