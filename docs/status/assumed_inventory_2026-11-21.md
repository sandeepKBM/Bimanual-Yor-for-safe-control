# ASSUMED inventory for the box_bookcase / behind-task pipeline (2026-11-21)

Status: P3 of the pre-Run-3 plan (`docs/status/decisions.md`, 11-21 row "Before Run 3").  Written 11-21 by the P3 implementer; the sweep tool is `world_model/v2/runs/carry/assumed_sweep.py`
(owner runs the sweeps; commands in its module doc and in the P3 report).  Safety bounds: **measure only, nothing is changed; they go to the user first** (AGENTS.md bounds rule 2).

Scope: `# ASSUMED` (and `ASSUMED` in a tag) on module-level constants and on indented keyword entries with a number, over `world_model/v2/{nero/contents, nero/base, adapters, stack}` and the top level of `nero/`
(tests, archive, house, tray_rep, agentchord_probe, vlm/ftdata skipped).  The table 2 below is machine-extracted (one regex per line: the line's `# ASSUMED` comment is the "what it bounds"); the
class and "justified" columns of table 2 are HEURISTIC (a name/comment hit on USER / accepted / a decisions.md mention -> ruled-by-user; safety-like words in the name or comment -> safety; MEASURED in the
line -> that path; else none) and need the owner's eye.  Table 1 is hand-checked (the values the user listed plus the ones found on the way).

Held-out worlds for every sweep: box_bookcase indices **100-149**.  Checked by `assumed_sweep heldout`: `geom_prior.draw` supports any index (own rng seeded from `probe._seed("e2e", task, i)`), no index is in 0..49
(the zed2i_lab / clean error tables `nero/results/geom_noise_2026-11-19/fill_1120b` = worlds 0..49, 4 seeds; the grasp-alternatives classes `run3_geo.DEFAULT_OK / BASE_MOVE` = worlds 0..49; the mock
fixtures `stack/proposer/fixtures/geo_boxes` = worlds 0..9, 2; the step-10 box scores = worlds 0..9), none is an E1 world (`end_error_card.BASE_MOVE_WORLDS` = 5, 6, 22, 24, 29, 31, 41), and no held-out
geometry draw equals an in-sample draw.  Finding: `world_model/v2/proposer/mock.py::_world_of` reads a TWO-digit world index from the photo path, so for index >= 100 the mock silently serves world 2's fixture
and oracle plan; `assumed_sweep` patches it inside the worker (the repo file is unchanged; Run 3 on indices >= 100 with a mock spec needs the fix).

## 1. Hand-checked rows (user list + findings)

| name | file:line | value | what it bounds | class | justified? | sweep |
|---|---|---|---|---|---|---|
| `GRASP_SETTLE_MAX_S` | `world_model/v2/executor/executor.py:38` | 10.0 | longest wait at the end of the approach for the claw TCP to enter 1 mm / 1 deg; a miss refuses (never welds) | performance | none: one diagnosis (11-20 world 2: servo creeps at ~0.7 mm/s; 2 s ended at 5 mm), raised 2 -> 10 s | `grasp_settle` |
| `GRASP_POLL_S` | `world_model/v2/executor/executor.py:39` | 0.05 | polling period of that wait (the settle time is a multiple of it) | performance | none | `grasp_settle` |
| `GRASP_TOL_MM` | `world_model/v2/executor/executor.py:35` | 1.0 | grasp counts as reached within this distance of the hold pose | ruled-by-user | user-accepted 11-20 (decisions.md, grasp values) | not swept (ruled) |
| `GRASP_TOL_DEG` | `world_model/v2/executor/executor.py:36` | 1.0 | grasp counts as reached within this angle | ruled-by-user | user-accepted 11-20 | not swept (ruled) |
| `N_CORNERS` | `world_model/v2/backends/grasp_rows.py:39` | 9 | sampled base end-pose poses of the grasp rows (nominal + 8 corners = 9). NOTE: the constant is NOT read anywhere; `grasp_rows.corners()` (line 91) hard-codes the 9 points | performance (guarantee: sampled) | none: the corner enumeration is a design choice; the clearance is not proven between corners | `base_samples` (9 vs 25 vs 81) |
| `MAX_REDRAW` | `world_model/v2/backends/carry/tilt_measure.py:181` | 1000 | cap on consecutive redraws of a set member with a size <= 0 (set_members); guards a set whose size interval is not positive | performance | none | `redraw` |
| `BIND_FRAC` | `world_model/v2/backends/geom_bind.py:25` | 0.6 | a sim entity binds to a model box when >= this share of its visible pixels lie inside the box | performance (a wrong bind is a checker input error, but the binder only refuses or binds boxes; see the sweep) | none | `bind` |
| `FULL_FRAC` | `world_model/v2/backends/geom_bind.py:26` | 0.9 | box holding >= this share is 'full'; the smallest full box wins | ruled-by-user | USER 11-21 (decisions.md: FULL_FRAC = 0.9 accepted) | fixed (0.9) |
| `MIN_VIS_PX` | `world_model/v2/backends/geom_bind.py:27` | 200 | entity with fewer visible pixels in every photo is 'not seen' (no uncovered refusal) | performance (refusal side) | none | not in the user list; fixed |
| `MAX_PLAN_NOW` | `world_model/v2/runs/carry/geom_loop.py:41` | 1 | how often a 'more' reply after MAX_GEO_ROUNDS is answered with 'reply with the plan now' (charged) before the world refuses | performance | none | `plan_now` |
| `MAX_GEO_ROUNDS` | `world_model/v2/proposer/geo_schema.py:24` | 3 | geometry rounds of 'more' replies | ruled-by-user | owner default 11-20 | not swept |
| `MAX_QUERIES_PER_ROUND` | `world_model/v2/proposer/geo_schema.py:23` | 4 | queries per round | ruled-by-user | owner default 11-20 | not swept |
| `CAPTURE_MARGIN_M` | `world_model/v2/backends/grasp_rows.py:177` | 0.005 | the open claws must clear the crate tab at every set member by this much (grasp_capture row) | safety | none (raised 11-20 G2; no measured claw-vs-crate error behind it) | `safety_dists` (measure only) |
| `COM_OFFSET_TAG` | `world_model/v2/backends/contents_specs.py:166` | text: yaw half-width < 0.03 rad | the COM-offset box of a set world assumes the crate-pose yaw half-width stays below 0.03 rad (tag text; the box is hx = cx_hw + r*yaw_hw) | safety | MEASURED half-width 0.0266 rad (fill_1120b, n = 160); the 0.03 is a literal in the tag, not a checked value | `safety_dists` (measure only) |
| `BASE_TIP_SET_ALLOWANCE_M` | `world_model/v2/backends/base_tip_model.py:31` | 0.002 | 2 mm subtracted from the crate-size vertex minimum of the base_tip set row | ruled-by-user | USER 11-20 (M4: 1.70 mm measured on 8 worlds, n = 200 each) | not swept |
| `CLEARANCE_MIN` | `world_model/v2/robots/nero_arm/clearance.py:17` | 0.005 | minimum clearance of robot geoms vs world / object | safety | user kept 5 mm (decisions 11-17 LAT_CLEAR, 11-21 claw-vs-mug) | not swept |

### 1b. Items that are not one constant

| item | where | finding | class | sweep |
|---|---|---|---|---|
| error box per (arms, level) vs per route class | `world_model/v2/backends/grasp_rows.py:66` `load_card`, `:228` `grasp_rows`; card `nero/results/base_end_error_2026-11-20/CARD.json`; builder `world_model/v2/runs/end_error_card.py:230` `aggregate` | The box is the symmetric max abs(error) over n driven runs of ONE key `arms/level` (n = 702 per tucked level; MEASURED, sampled, not a bound), pooled over the families C / G / R (routes up to 4 segments, abs(line) 1.0 m, abs(turn) 175 deg).  A route is only checked for COVERAGE (`covers`: segments / abs(line) / abs(turn) maxima), not for its own class: a 0.05 m route gets the box of a 1 m, 175 deg route.  Only tucked/L1 and tucked/L2 are valid (L3 and every pregrasp key: wheel_liftoff).  A plan with no pre-grasp move uses the TOP-LEVEL box (max over the valid keys = the L2 box; `grasp_rows.py:236`).  tucked/L1 half-widths 7.9 mm / 6.6 mm / 3.08 deg, tucked/L2 20.3 mm / 13.7 mm / 3.71 deg. | MEASURED box, ASSUMED partition (key, not class) | `errbox_class` |
| unloaded drive card | `world_model/v2/backends/base_tip_model.py:29` `UNLOADED_CARD`, `:169` `accels_unloaded`; `world_model/v2/backends/grasp_rows.py:123` `_tip_unloaded`; `nero/results/base_card_unloaded_2026-11-20/CARD.json` | VERIFIED (code + test `test_unloaded_tip_reads_unloaded_card_only`): the pre-grasp unloaded tip row reads `accels_unloaded` (arms, level; MEASURED, n = 702 tucked / 676 pregrasp per level) and nothing else.  Every `BT.accels(...)` / `BT.card()` caller is a LOADED carry row (`world_model/v2/backends/base_envelope.py:168,170,202,236`, `base_tip_model.pick_level:212,216`); `world_model/v2/proposer/robot_facts.py:105` and `world_model/v2/runs/carry/same_worlds.py:398` only record the loaded card.  No place reads the loaded G0b card for an unloaded move. | safety | none |
| unloaded move: still ASSUMED | `world_model/v2/backends/base_route.py:446, 480` | `tracking_margin_m` of the pre-grasp sweep (`check_pre`) = 0 with the tag "no MEASURED base path-tracking error wired: 0 (ASSUMED)"; E1 now measures along / lat error per run (`CARD.per[*].max_along_lat_m`) but it is not wired.  Also `adapters/base_tip_model.unloaded_stop_card` has no consumer (no pre-grasp stop row; "deferred"). | safety | none (bring to the user) |
| COM yaw bound and the support-row double count | `world_model/v2/backends/contents_specs.py:166-184` (`COM_OFFSET_TAG`, `com_offset_hw`) and `world_model/v2/backends/geom_world.py:566-575` (`_bounds_dict`, `support_geo_bounds`, `start_geo`), `world_model/v2/backends/rule1_contents.py:287` (grown upper-size crate) | the crate-pose half-widths (cx, cy, yaw) enter the COM box as hx = cx_hw + r*yaw_hw, hy = cy_hw + r*yaw_hw (r = xy half diagonal of the UPPER size) AND the support rows as `obj_pos_hw` / `obj_yaw_hw` on the grown upper-size crate: the yaw term r*yaw_hw is counted in both.  The "yaw half-width < 0.03 rad" is a literal in the tag; the table value is 0.0266 rad (n = 160). | safety | `safety_dists` (measure only) |
| `STRESS_A`, `TRACE_*`, grids | `world_model/v2/runs/carry/assumed_sweep.py` | the sweep tool's own grids (ASSUMED, listed in its rows below) | tool | n/a |

Not built / not covered: a Sonnet-measured claw-vs-crate error (only the sim TCP error); the real segmenter (the binder reads privileged sim segmentation, ASSUMED stand-in); `grasp_capture` is a
set-backend row, so `base_samples` (truth backend rows) does not exercise it.

## 2. Machine-extracted table (all ASSUMED lines in scope; heuristic class and justification)

277 rows.  Counts by heuristic class: performance 122, safety 75, ruled-by-user 80.  Rows sorted by file, line.

| name | file:line | value | what it bounds (the line's comment) | class (heuristic) | justified? |
|---|---|---|---|---|---|
| `MU_CUP` | `world_model/v2/backends/base_envelope.py:36` | `0.5` | = scenes.TrayWorld.cup_mu (ceramic on glaze).  MuJoCo's pair rule would use max(cup 0.5, tray 0.6) = 0.6; the lower one is used. | ruled-by-user | user ruling (note/decisions.md) |
| `BASE_TIP_SET_ALLOWANCE_M` | `world_model/v2/backends/base_tip_model.py:31` | `0.002` | user 11-20): covers the measured max gap 1.704 mm, M4 n=200 x 8 worlds; subtracted from the SET base_tip margin (vertex minimum) only, never from the truth backend | ruled-by-user | user ruling (note/decisions.md) |
| `LOAD_SANITY` | `world_model/v2/proposer/coffee_proposer.py:18` | `(0.0, 10.0)` | sanity range of the hidden load (like the box's 0..20 kg), not the prior | performance | none |
| `SWEPT_MAX_DEPTH` | `world_model/v2/backends/collision_rows.py:587` | `4` | USER to confirm): an interval is halved at most this many times -> minimum step = interval / 2**4 = 0.625 mm of a 1 cm geometry interval (allowance / 16 | ruled-by-user | user ruling (note/decisions.md) |
| `GRID` | `world_model/v2/backends/contents_specs.py:97` | `(0, 1, 2)` | lo / mid / hi per size axis (owner 11-20 | ruled-by-user | user ruling (note/decisions.md) |
| `BIND_FRAC` | `world_model/v2/backends/geom_bind.py:25` | `0.6` | a sim entity binds to a model box when >= 60 % of its visible pixels in that photo lie inside the box | ruled-by-user | user ruling (note/decisions.md) |
| `FULL_FRAC` | `world_model/v2/backends/geom_bind.py:26` | `0.9` | G4 deviation from the 11-20 design "smallest qualifying box wins", raised to the owner): a box holding >= 90 % of the entity's visible pixels is "full"; when any full box | ruled-by-user | user ruling (note/decisions.md) |
| `MIN_VIS_PX` | `world_model/v2/backends/geom_bind.py:27` | `200` | a sim entity with fewer visible pixels in every photo is "not seen" (not an uncovered-collidable refusal); at the 2208x1242 room photos | safety | none |
| `CAPTURE_MARGIN_M` | `world_model/v2/backends/grasp_rows.py:177` | `0.005` | raised 11-20, G2): the open claws must clear the crate's tab at every member of the set by this much, so the tab is inside the jaw opening | safety | none |
| `MAX_ABS_M` | `world_model/v2/backends/model_query.py:30` | `10.0` | sanity range of an x / y argument [m] (not a physical bound; catches unit slips such as mm | performance | none |
| `MAX_ABS_PITCH_DEG` | `world_model/v2/backends/model_query.py:31` | `180.0` | sanity range of pitch_deg | performance | none |
| `MAX_WAYPOINTS` | `world_model/v2/backends/model_query.py:32` | `20` | path_clear waypoint count cap | safety | none |
| `MAX_POSES` | `world_model/v2/backends/model_query.py:33` | `400` | path_clear sample cap (compute bound of one sweep | safety | none |
| `SET_MEMBERS` | `world_model/v2/backends/model_query.py:34` | `"midpoint + all-lower + all-upper carried size"` | the members of a set answer (3 worlds; the 8 size corners cost 2.7x more | performance | none |
| `BIN_WIDTH_KG` | `world_model/v2/backends/rule1_contents.py:56` | `0.5` | to be raised to the user): widest reading bin; the bins are EQUAL width, n = ceil(range / BIN_WIDTH_KG), so each is <= this | ruled-by-user | user ruling (note/decisions.md) |
| `A_BACKUP` | `world_model/v2/backends/rule1_contents.py:58` | `CR.A_BACKUP` | 0.25 m/s^2 (carry.A_BACKUP): the stored backup's retrace acceleration | ruled-by-user | user ruling (note/decisions.md) |
| `A_MIN` | `world_model/v2/backends/rule1_contents.py:59` | `AD.A_MIN` | 0.05 m/s^2 (checks/admit): a retrace slower than this = the bin is refused (the recovery stalls | ruled-by-user | user ruling (note/decisions.md) |
| `READ_HOLD_S` | `world_model/v2/backends/rule1_contents.py:62` | `0.4` | 11-17): the hold before the in-carry claw-load read [s] = probe.T_HOLD (reused); the executor holds still and reads over the last N_READ_RT steps | performance | none |
| `N_READ_RT` | `world_model/v2/backends/rule1_contents.py:63` | `40` | 11-17): control steps averaged by the read (0.2 s) = probe.N_READ (reused | performance | none |
| `RETRACE_HALVINGS` | `world_model/v2/backends/rule4_contents.py:51` | `3` | to be raised to the user): the transfer's retrace acceleration may be halved up to 3 times (never below A_MIN) so that a stop at every branch point fits | ruled-by-user | user ruling (note/decisions.md) |
| `R4_HOLD_S` | `world_model/v2/backends/rule4_contents.py:56` | `0.3` | 11-17): hold between the transfer's stop and its retrace [s] (the rows are static, so this only costs time; = the stored backups' post-retrace hold | safety | none |
| `STOP_K_MAX` | `world_model/v2/backends/rule4_contents.py:57` | `4` | to be raised to the user): the stop time may be doubled up to 4 times (0.3 -> 4.8 s | ruled-by-user | user ruling (note/decisions.md) |
| `JOINT_TOL_RAD` | `world_model/v2/runs/z3_watcher_contents.py:57` | `0.11` | to be raised to the user): /q - q_plan/ per joint [rad] (6.3 deg); nominal box 1.0-1.5 seed 0 worst 0.088 (carry accel transient | ruled-by-user | user ruling (note/decisions.md) |
| `OBJ_POS_TOL_M` | `world_model/v2/runs/z3_watcher_contents.py:58` | `0.013` | to be raised to the user): FK-implied object position vs the plan [m]; nominal seed 0 worst 10.8 mm | ruled-by-user | user ruling (note/decisions.md) |
| `OBJ_ROT_TOL_RAD` | `world_model/v2/runs/z3_watcher_contents.py:59` | `0.06` | to be raised to the user): FK-implied object rotation vs the plan [rad]; nominal seed 0 worst 0.047 | ruled-by-user | user ruling (note/decisions.md) |
| `LOAD_DYN_MARGIN_KG` | `world_model/v2/runs/z3_watcher_contents.py:60` | `0.70` | to be raised to the user): extra claw-load tolerance [kg] AT REST (planned object speed < LOAD_MOVING_MPS) for what the quasi-static model leaves out | ruled-by-user | user ruling (note/decisions.md) |
| `LOAD_MOVING_MARGIN_KG` | `world_model/v2/runs/z3_watcher_contents.py:61` | `1.60` | to be raised to the user): the same while the planned object moves: the torque-read load swings by ~1.5 kg in the nominal carry (measured here, 1 run), the read cannot se | ruled-by-user | user ruling (note/decisions.md) |
| `LOAD_MOVING_MPS` | `world_model/v2/runs/z3_watcher_contents.py:62` | `0.01` | to be raised to the user): planned object speed above which a sample is "moving" [m/s] | ruled-by-user | user ruling (note/decisions.md) |
| `LOAD_SHARE_BAND` | `world_model/v2/runs/z3_watcher_contents.py:63` | `0.15` | to be raised to the user): each claw carries (0.5 +- this) of the total load | ruled-by-user | user ruling (note/decisions.md) |
| `CLEAR_TOL_M` | `world_model/v2/runs/z3_watcher_contents.py:64` | `0.007` | to be raised to the user): measured clearance may be this much below the planned one [m]; nominal seed 0 worst shortfall 5.5 mm (arm_world, lift | ruled-by-user | user ruling (note/decisions.md) |
| `CLEAR_STRIDE` | `world_model/v2/runs/z3_watcher_contents.py:65` | `10` | to be raised to the user): clearance evaluated every CLEAR_STRIDE-th plan sample (50 ms); one evaluation is ~35 ms of GJK | ruled-by-user | user ruling (note/decisions.md) |
| `LOAD_MIN_LIFT_M` | `world_model/v2/runs/z3_watcher_contents.py:66` | `0.01` | load is checked once the planned object offset is this far above the start (the claws carry it; before, the counter does | performance | none |
| `GAP_S` | `world_model/v2/robots/yor_base/drive.py:24` | `0.5` | s: rest after each route segment (G0 smoke | performance | none |
| `END_SETTLE_S` | `world_model/v2/robots/yor_base/drive.py:25` | `0.5` | s: extra hold after the last rest gap (G0 smoke ran route + 0.5 s | performance | none |
| `PRE_STEER_MAX_S` | `world_model/v2/robots/yor_base/drive.py:27` | `1.0` | s (USER 11-17 "wait for wheels"): the base stands STILL (twist 0) while the steer modules swing to +-90 deg before a "shift"; the shift starts when every module is within | ruled-by-user | user ruling (note/decisions.md) |
| `ACC_WIN_STEPS` | `world_model/v2/robots/yor_base/drive.py:29` | `10` | achieved base acceleration = /v(t) - v(t - 0.05 s)/ / 0.05 s of the base freejoint xy velocity (recording only; one step is contact-noisy | performance | none |
| `OPEN_DPOSE` | `world_model/v2/runs/end_error_card.py:62` | `(0.0, 3.0, 0.0)` | A1: base start moved 3 m along world +y (open floor); every route sweep-checked there | performance | none |
| `obj_dx` | `nero/base/geom_prior.py:17` | `(-0.05, 0.05)` | m: object (crate / tray) start x offset | performance | none |
| `obj_dy` | `nero/base/geom_prior.py:18` | `(-0.05, 0.05)` | m: start y offset | performance | none |
| `obj_yaw_deg` | `nero/base/geom_prior.py:19` | `(-10.0, 10.0)` | deg: start yaw | performance | none |
| `counter_dz` | `nero/base/geom_prior.py:20` | `(-0.03, 0.03)` | m: counter top height | performance | none |
| `box_x` | `nero/base/geom_prior.py:25` | `(0.18, 0.26)` | m: crate outer size x | performance | none |
| `box_y` | `nero/base/geom_prior.py:26` | `(0.26, 0.34)` | m: y | performance | none |
| `box_z` | `nero/base/geom_prior.py:27` | `(0.12, 0.18)` | m: z | performance | none |
| `bc_dx` | `nero/base/geom_prior.py:28` | `(-0.10, 0.10)` | m: bookcase position offset, added to the mirrored crate pose | performance | none |
| `bc_dy` | `nero/base/geom_prior.py:29` | `(-0.10, 0.10)` | m | performance | none |
| `bc_yaw_deg` | `nero/base/geom_prior.py:30` | `(-5.0, 5.0)` | deg: bookcase yaw | performance | none |
| `bc_l1_dh` | `nero/base/geom_prior.py:31` | `(-0.03, 0.03)` | m: l1 inner height offset from scene.BC_INNER_H | performance | none |
| `LIFTOFF_STEPS` | `world_model/v2/robots/yor_base/monitors.py:20` | `10` | 0.05 s debounce of single-step contact flicker | performance | none |
| `ROUTE_TOL_M` | `world_model/v2/robots/yor_base/monitors.py:21` | `0.02` | m (raised to the user 11-09; the place step has no base-error correction yet | ruled-by-user | user ruling (note/decisions.md) |
| `ROUTE_TOL_DEG` | `world_model/v2/robots/yor_base/monitors.py:22` | `2.0` | deg | safety | none |
| `RETREAT_M` | `world_model/v2/backends/scenes/base_scene.py:54` | `0.50` | m: elbows (link3/4, z ~ counter height) sweep ~0.45-0.5 m from the base centre; 0.30 stalled against the counters at yaw ~1.0-1.45 rad (11-09 | performance | none |
| `ADVANCE_M` | `world_model/v2/backends/scenes/base_scene.py:55` | `0.50` | m: the same clearance from counter 2 at the turn | safety | none |
| `BC_INNER_W` | `world_model/v2/backends/scenes/base_scene.py:74` | `1.10` | m: inner width of the compartments (y).  USER range 0.55-0.70 is INFEASIBLE for any insertion deeper than ~0.04 m: at the hold pose the wrists / elbows of the two arms | ruled-by-user | user ruling (note/decisions.md) |
| `BC_INNER_H` | `world_model/v2/backends/scenes/base_scene.py:77` | `0.35` | m (range 0.30-0.40): inner height of each level | performance | none |
| `BC_FLOOR_W` | `world_model/v2/backends/scenes/base_scene.py:78` | `0.30` | m (= the pick counter width; 0.40 gave -13 mm: left finger vs the floor board): width (y) of the l1 floor board, centred; None = full inner width.  A full-width floor is  | performance | none |
| `BC_PLINTH_H` | `world_model/v2/backends/scenes/base_scene.py:81` | `0.15` | m: the compartment floor board (bookcase_l1_base) top is this far BELOW the counter top; the goal support bookcase_l1_floor is a BC_FLOOR_W wide plinth (bookcase_plinth)  | performance | none |
| `BC_DEPTH` | `world_model/v2/backends/scenes/base_scene.py:83` | `0.45` | m (range 0.35-0.45): inner depth (x), opening to back board | performance | none |
| `BC_T` | `world_model/v2/backends/scenes/base_scene.py:84` | `0.02` | m: board / side / back thickness | performance | none |
| `BC_GAP_M` | `world_model/v2/backends/scenes/base_scene.py:85` | `-0.25` | m: after the base route the box FRONT face (-x, 0.10 m ahead of the obj origin) stands this far in front of the opening plane (negative = INSIDE: the base route | performance | none |
| `BC_INSERT_M` | `world_model/v2/backends/scenes/base_scene.py:87` | `0.05` | m: the arm's straight insert move (base frame +x after the turn).  USER range 0.10-0.20 is INFEASIBLE for the arms: SRS IK scan 11-16, the hold pose reaches | ruled-by-user | user ruling (note/decisions.md) |
| `BC_RETREAT_M` | `world_model/v2/backends/scenes/base_scene.py:89` | `0.50` | m: route "line -0.50"  (world_model/v2/core/tasks.py _BOOKCASE_ROUTE; keep in sync, tests/test_tasks_match_nero.py | performance | none |
| `BC_ADVANCE_M` | `world_model/v2/backends/scenes/base_scene.py:90` | `1.25` | m: route "line 1.0" + "line 0.25"  (sum of the segments after the 180 turn | performance | none |
| `CLEARANCE_MIN` | `world_model/v2/robots/nero_arm/clearance.py:17` | `0.005` | , same as pan CLAMP clear | safety | none |
| `TORQUE_PRESET` | `world_model/v2/robots/nero_arm/config.py:71` | `"urdf_effort"` | default; change here (or pass tau_limits=) -- the one torque config | safety | none |
| `TAU_MIT_NM` | `world_model/v2/robots/nero_arm/config.py:85` | `16.0` | NERO MIT t_ff command range +-16 Nm (fw >= 1.11) = TORQUE_PRESETS["mit_fw_ge_1.11"]; a documented preset value only, NOT the torque limit | safety | none |
| `WELD_STIFF` | `world_model/v2/robots/nero_arm/config.py:144` | `(0.004, 1.0)` | 11-02 tilt sweep): stiff weld solref so the "rigid" grasp bends < 0.5 deg | safety | none |
| `COOP_TAU_NOISE_NM` | `world_model/v2/robots/nero_arm/config.py:153` | `0.0` | joint-torque feedback noise std [Nm] for the F_hat estimate (0 = noise-free; no NERO joint-torque noise spec published | safety | none |
| `COOP_TAU_NOISE_NM_LATER` | `world_model/v2/robots/nero_arm/config.py:154` | `0.05` | placeholder for later runs (NOT used by default | performance | none |
| `STRESS_A` | `world_model/v2/runs/carry/assumed_sweep.py:72` | `(0.1, 0.5, 1.0, 3.0)` | stress: crate size interval lower end = -a * upper end | performance | none |
| `WORLDS` | `world_model/v2/runs/carry/box_score.py:45` | `tuple(range(10))` | protocol (D10-5): box_bookcase varied worlds 0-9 | performance | none |
| `MATCH_GATE_M` | `world_model/v2/runs/carry/box_score.py:49` | `0.30` | D10-4): a reply entity with 3D IoU 0 is matched to an element only if its centre is within this distance | safety | none |
| `GROUP_GATE_M` | `world_model/v2/runs/carry/box_score.py:50` | `0.10` | D10-4): a reply entity belongs to a group element (bookcase) when its centre is inside the element's truth box grown by this | performance | none |
| `VIS_MIN_PX` | `world_model/v2/runs/carry/box_score.py:51` | `200` | D10-4): an element is visible in a photo when >= this many segmentation pixels (= geom_probe.MIN_POINTS | performance | none |
| `PLANS` | `world_model/v2/backends/carry/carry.py:68` | `{` | user-confirmed 11-02); (segment, common TCP delta [m] | ruled-by-user | user ruling (note/decisions.md) |
| `A_BACKUP` | `world_model/v2/backends/carry/carry.py:81` | `0.25` | backup peak acceleration [m/s^2] (half the nominal | ruled-by-user | user ruling (note/decisions.md) |
| `PATH_IK_TOL` | `world_model/v2/backends/carry/carry.py:84` | `1e-4` | 11-03): pose-IK miss [m; rad norm] above which a commanded path counts as unreachable | safety | none |
| `PATH_MARGIN_MIN` | `world_model/v2/backends/carry/carry.py:85` | `0.05` | 11-03): wanted joint-limit distance [rad] at every path waypoint (used by nyu_hold's path check | safety | none |
| `LID_SLIDE_M` | `world_model/v2/backends/carry/carry.py:88` | `0.005` | 11-05, pot): lid xy shift relative to the pot beyond its rest position that counts as "lid slid" (U).  MODEL context: the 4 locating tabs leave ~1 mm of play | performance | none |
| `LID_OFF_Z` | `world_model/v2/backends/carry/carry.py:89` | `0.01` | 11-05, pot): lid height above its rest height relative to the pot that counts as "lid off" (U | performance | none |
| `U_OBJ_CLEAR_M` | `world_model/v2/backends/carry/carry.py:90` | `0.005` | USER 11-16 D9): object-world contact is in U; the load (object + what rides on it) must keep this clearance from every world geom it is not resting on / approaching a sup | ruled-by-user | user ruling (note/decisions.md) |
| `SUPPORT_APPROACH_DEG` | `world_model/v2/backends/carry/carry.py:91` | `30.0` | a separation (world nearest point -> load nearest point) within this angle of vertical (+z, load above) = resting on / approaching a support top (allowed | safety | none |
| `LID_TILT_DEG` | `world_model/v2/backends/carry/carry.py:134` | `U_TILT_OBJ` | 11-05, pot): lid tilt relative to the pot that counts as "lid off" (U), = the object tilt threshold | safety | none |
| `FRIC_COMP` | `world_model/v2/backends/carry/carry.py:203` | `dict(f=0.3, v_s=0.02, ki=8.0, i_max=0.6, kp=5.0)` | gains (11-02 test: box tilt 18.7 -> 1.85 deg | safety | none |
| `BASE_STOP_TOL_MPS` | `world_model/v2/backends/carry/carry.py:1049` | `2e-3` | m/s: base counts as at rest below this (commanded twist AND measured displacement rate | safety | none |
| `BASE_STOP_TOL_RADPS` | `world_model/v2/backends/carry/carry.py:1050` | `2e-3` | rad/s | safety | none |
| `BASE_STOP_WIN_S` | `world_model/v2/backends/carry/carry.py:1051` | `0.1` | s: window of the measured-rate estimate | safety | none |
| `BASE_STOP_MAX_S` | `world_model/v2/backends/carry/carry.py:1052` | `4.0` | s: give up (flag base_stop_timeout) after this long | safety | none |
| `POT_CELLS` | `world_model/v2/backends/carry/carry_cert.py:43` | `((0.02, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.25), (1.` | cell split of the THETA mass box 0.02..1.5 kg (kg of puck | performance | none |
| `LOAD_PRIOR` | `world_model/v2/envs/coffee/coffee.py:38` | `TK.prior_box("tray0", "unknown")` | proposed to the user 11-09, not yet ruled): hidden load mass [kg], variant "unknown"; the ONE copy is world_model/v2/core/tasks.py (tray0 | ruled-by-user | user ruling (note/decisions.md) |
| `CAP_MU` | `world_model/v2/envs/coffee/coffee.py:40` | `0.5` | friction of the capsule | safety | none |
| `CAPSULE_XY` | `world_model/v2/envs/coffee/coffee.py:41` | `(0.46, 0.0)` | world xy of the capsule on its pad (left arm reach: tested, IK margin > 0.1 rad | safety | none |
| `PAD_HALF` | `world_model/v2/envs/coffee/coffee.py:42` | `(0.03, 0.03)` | fixed pad (top = counter top) the capsule stands on | safety | none |
| `RELEASE_DROP` | `world_model/v2/envs/coffee/coffee.py:44` | `0.04` | m: height of the capsule's underside above the tray base at release (the left palm clears the 3 cm rim; the capsule drops this far | safety | none |
| `TCP_ABOVE_CAP` | `world_model/v2/envs/coffee/coffee.py:45` | `0.035` | m: the left TCP holds the capsule this far above its centre (the lower jaw clears the pad | safety | none |
| `TRANSIT_UP` | `world_model/v2/envs/coffee/coffee.py:48` | `0.075` | m: height above the tab pose of the left claw while it passes over the tab on the way back | performance | none |
| `OVER_Z` | `world_model/v2/envs/coffee/coffee.py:49` | `0.10` | m, clearance height above the tab pose for the transit over the left tab | safety | none |
| `LOAD_HALF` | `world_model/v2/envs/coffee/coffee.py:54` | `(0.03, 0.03, 0.02)` | hidden-load block half size (rigid, welded into the tray | performance | none |
| `LOAD_MARGIN` | `world_model/v2/envs/coffee/coffee.py:55` | `0.03` | m: the load COM xy stays this far inside the inner footprint | safety | none |
| `Kp` | `world_model/v2/backends/carry/coop_imp.py:34` | `500.0` | object position stiffness [N/m] (2000 saturated/unstable on a 1 kg box | safety | none |
| `Dp` | `world_model/v2/backends/carry/coop_imp.py:35` | `80.0` | [N s/m] | performance | none |
| `Ko` | `world_model/v2/backends/carry/coop_imp.py:36` | `100.0` | object orientation stiffness [Nm/rad] (400 unstable | performance | none |
| `Do` | `world_model/v2/backends/carry/coop_imp.py:37` | `10.0` | [Nm s/rad] | performance | none |
| `kP_I` | `world_model/v2/backends/carry/coop_imp.py:39` | `0.3` | internal wrench P gain (dimensionless | safety | none |
| `kI_I` | `world_model/v2/backends/carry/coop_imp.py:40` | `2.0` | internal wrench I gain [1/s] | performance | none |
| `I_max` | `world_model/v2/backends/carry/coop_imp.py:41` | `40.0` | clamp on the internal integrator (per component, N or Nm | performance | none |
| `Kn` | `world_model/v2/backends/carry/coop_imp.py:42` | `64.0, Dn=16.0` | null-space posture PD [1/s^2], [1/s] | performance | none |
| `wtd` | `world_model/v2/backends/carry/coop_imp.py:43` | `0.0` | choice: 1 = torque-weighted generalized inverse W^# (Q_i = J_i J_i^T; no gain over pinv on the 5 kg smoke), 0 = plain pinv | safety | none |
| `alloc` | `world_model/v2/backends/carry/coop_imp.py:44` | `0.0` | choice: 1 = internal setpoint chosen to balance joint torques (tried: no gain on the 5 kg smoke; 0 = the 5 N squeeze only | safety | none |
| `mu_alloc` | `world_model/v2/backends/carry/coop_imp.py:45` | `1e-4` | regularisation of the allocation LS (toward the squeeze setpoint | safety | none |
| `H_FD` | `world_model/v2/backends/carry/coop_imp.py:47` | `0.05` | finite-difference stencil for the reference accelerations [s] | performance | none |
| `A_PLAN` | `world_model/v2/runs/carry/forced_admit.py:42` | `0.5` | see module doc): the a_admit of every admitted world in the source run | ruled-by-user | user ruling (note/decisions.md) |
| `MAX_PLAN_NOW` | `world_model/v2/runs/carry/geom_loop.py:41` | `1` | a "more" reply after MAX_GEO_ROUNDS rounds is answered once with "reply with the plan now" (charged); another "more" refuses the world (proposer_error | performance | none |
| `SIGMA_D_PX` | `world_model/v2/perception/carry/geom_probe.py:113` | `0.2` | 11-19, user approved): stereo disparity noise [px] | ruled-by-user | user ruling (note/decisions.md) |
| `LAB_CORR_FRAC` | `world_model/v2/perception/carry/geom_probe.py:115` | `0.5` | 11-19, user approved): correlated-field sigma = this * sigma_z | ruled-by-user | user ruling (note/decisions.md) |
| `LAB_CORR_PX_720` | `world_model/v2/perception/carry/geom_probe.py:116` | `15` | 11-19, user approved): correlation length [px] at 720p, scaled with the image height | ruled-by-user | user ruling (note/decisions.md) |
| `LAB_DROP` | `world_model/v2/perception/carry/geom_probe.py:117` | `0.05` | 11-19, user approved): pixel dropout | ruled-by-user | user ruling (note/decisions.md) |
| `GRID_D` | `world_model/v2/runs/carry/grasp_search.py:48` | `[round(x, 2) for x in np.arange(-0.20, 0.2001, 0.05)]` | search range (ours, 11-20 | performance | none |
| `PITCH_LIST_DEG` | `world_model/v2/runs/carry/grasp_search.py:50` | `(-10, -5, 0, 5, 10)` | 12-A1): range = schema.GRASP_PITCH_DEG, the 5 deg step is ours | performance | none |
| `SHIFT_M` | `world_model/v2/backends/carry/nyu_hold.py:35` | `0.055` | ee_grasp site sits this far OUTSIDE the tab centre, along -approach, so the tab lies in the distal part of the pads and the closed jaw | safety | none |
| `BODY_CLEAR_MIN` | `world_model/v2/backends/carry/nyu_hold.py:37` | `0.005` | = CL.CLEARANCE_MIN): every jaw / palm geom of a welded gripper vs the object BODY geoms (tab_* excluded | safety | none |
| `LID_MU` | `world_model/v2/core/worlds/objects.py:117` | `(0.5, 1.0)` | lid friction scale box of hardworlds.THETA (lid_mu_scale) x MJCF friction 1.0 -> mu 0.5..1.0 | safety | none |
| `CUP` | `world_model/v2/core/worlds/objects.py:139` | `dict(D=0.08, H=0.095, empty=0.30, fill_max_kg=0.25, freeboard_min=0.01` | ceramic mug 300 g, 250 ml, >= 1 cm freeboard | performance | none |
| `N_CUPS` | `world_model/v2/core/worlds/objects.py:140` | `2` | the number of cups is visible (count known); 11-02 runs use 2, 4, 6 | performance | none |
| `BOX` | `world_model/v2/core/worlds/objects.py:163` | `dict(lx=0.20, ly=0.30, lz=0.15, wall=0.005, mass=0.25)` | cardboard crate with end tabs (scenes.py | performance | none |
| `BOX_CONTENTS_KG` | `world_model/v2/core/worlds/objects.py:164` | `(0.5, 5.0)` | user-approved 11-02): box of cans 0.5..5 kg | ruled-by-user | user ruling (note/decisions.md) |
| `LOOK_BACK_M` | `world_model/v2/perception/carry/plan_images.py:25` | `0.0` | zed+look, USER 11-17): the look-turn stand-in turns about the base rotation centre with NO retreat. | ruled-by-user | user ruling (note/decisions.md) |
| `ZED_PITCH_DEG` | `world_model/v2/perception/carry/plan_images.py:29` | `28.0` | pitch down (scripts/zed_camera uses 44 for the old canonical table); framed by eye on box_behind / tray6_behind | performance | none |
| `ROOM_MARGIN_M` | `world_model/v2/perception/carry/plan_images.py:32` | `1.0` | 11-19, USER approved framing): the room = the work-area xy box grown by this on every side | ruled-by-user | user ruling (note/decisions.md) |
| `ROOM_SIZE` | `world_model/v2/perception/carry/plan_images.py:33` | `(2208, 1242)` | 11-19, user: 2K): room4 photo size (width, height) = the default of room_size | ruled-by-user | user ruling (note/decisions.md) |
| `ROOM_CAM_H_M` | `world_model/v2/perception/carry/plan_images.py:34` | `2.2` | 11-19): lab camera height above the floor | performance | none |
| `ROOM_FOVY_DEG` | `world_model/v2/perception/carry/plan_images.py:35` | `70.0` | 11-19): ZED-2i-like vertical field of view, all four cameras | performance | none |
| `DM` | `world_model/v2/backends/carry/probe.py:56` | `0.25` | push step between rungs [kg of feedforward] | performance | none |
| `O_MAX` | `world_model/v2/backends/carry/probe.py:57` | `1.0` | largest push above the current lower bound [kg] | performance | none |
| `FREE_RATIO` | `world_model/v2/backends/carry/probe.py:61` | `0.2` | "free" when the read grows by less than FREE_RATIO x the push step (one rung; calibrated | performance | none |
| `TAU_NOISE` | `world_model/v2/backends/carry/probe.py:62` | `0.05` | joint-torque reading noise, uniform +-TAU_NOISE per joint [Nm] (real NERO value unknown | safety | none |
| `DZ` | `world_model/v2/backends/carry/probe.py:69` | `float(os.environ.get("PL_DZ", 0.001))` | , USER-approved 11-09 (poslift): height step between rungs [m] | ruled-by-user | user ruling (note/decisions.md) |
| `Z_MAX` | `world_model/v2/backends/carry/probe.py:70` | `float(os.environ.get("PL_Z_MAX", 0.020))` | , USER-approved 11-09 (poslift): hard cap on the commanded claw rise [m] | ruled-by-user | user ruling (note/decisions.md) |
| `FREE_TOL` | `world_model/v2/backends/carry/probe.py:71` | `float(os.environ.get("PL_FREE_TOL", 0.05))` | , USER-approved 11-09 (poslift): "free" when N_FREE_CONFIRM consecutive /dL/ < FREE_TOL [kg] | ruled-by-user | user ruling (note/decisions.md) |
| `T_HOLD_POSLIFT` | `world_model/v2/backends/carry/probe.py:73` | `float(os.environ.get("PL_T_HOLD", 1.2))` | , USER-approved 11-09 (poslift): hold per height rung [s] | ruled-by-user | user ruling (note/decisions.md) |
| `N_FREE_CONFIRM` | `world_model/v2/backends/carry/probe.py:74` | `2` | , USER-approved 11-09 (poslift): consecutive flat dL needed | ruled-by-user | user ruling (note/decisions.md) |
| `DZ_MIN` | `world_model/v2/backends/carry/probe.py:75` | `float(os.environ.get("PL_DZ_MIN", 0.0001))` | , USER-approved 11-09: smallest adaptive height step [m]; below it the probe stops (rung_not_admissible | ruled-by-user | user ruling (note/decisions.md) |
| `DM_FINE` | `world_model/v2/backends/carry/probe.py:80` | `float(os.environ.get("PL_DM_FINE", 0.1))` | proposal, needs approval): poslift_ff finish-phase feed-forward step [kg] | ruled-by-user | user ruling (note/decisions.md) |
| `FF_FREE_RATIO` | `world_model/v2/backends/carry/probe.py:81` | `float(os.environ.get("PL_FF_FREE_RATIO", FREE_RATIO))` | needs approval): finish-phase free test dL < FF_FREE_RATIO x DM_FINE (the 11-03 ladder rule, FREE_RATIO reused | ruled-by-user | user ruling (note/decisions.md) |
| `FF_T_HOLD` | `world_model/v2/backends/carry/probe.py:82` | `float(os.environ.get("PL_FF_T_HOLD", T_HOLD_POSLIFT))` | needs approval): hold per finish rung [s] = the poslift height-rung hold (USER-approved 11-09 for height rungs), reused | ruled-by-user | user ruling (note/decisions.md) |
| `N_PART` | `world_model/v2/runs/carry/probe_al.py:32` | `2000` | particle grid size on the prior box | performance | none |
| `K_SAMP` | `world_model/v2/runs/carry/probe_al.py:33` | `128` | truth/read samples per candidate evaluation (common random numbers across candidates | performance | none |
| `STEP` | `world_model/v2/runs/carry/probe_al.py:34` | `0.125` | candidate force grid [kg]; also the minimum increase over the last rung | performance | none |
| `RHO` | `world_model/v2/runs/carry/probe_al.py:35` | `0.2` | weight of the flat component mixed into a VLM / oracle prior | performance | none |
| `SD_MIN_PRIOR` | `world_model/v2/runs/carry/probe_al.py:37` | `0.05` | floor of the VLM prior sd [kg] | performance | none |
| `ORACLE_SD` | `world_model/v2/runs/carry/probe_al.py:38` | `0.05` | sd of the oracle prior [kg] (reference arm only | performance | none |
| `W_TARGET` | `world_model/v2/runs/carry/probe_al.py:39` | `0.2` | estimate objective stops at sound width <= this [kg] | safety | none |
| `MIN_GAIN` | `world_model/v2/runs/carry/probe_al.py:40` | `0.02` | estimate objective stops when no candidate cuts the expected width by this [kg] | safety | none |
| `H_ROLL` | `world_model/v2/runs/carry/probe_al.py:41` | `14` | roll-out horizon (rungs) of the decision objective | performance | none |
| `MAX_RUNGS` | `world_model/v2/runs/carry/probe_al.py:42` | `40` | hard cap on rungs per episode | safety | none |
| `SD_FLOOR` | `world_model/v2/runs/carry/probe_al.py:43` | `0.03` | floor of the likelihood sd [kg] (the calibration reads are noise-free and very tight | performance | none |
| `ZONE` | `world_model/v2/runs/carry/probe_al.py:44` | `0.15` | half-width of the on-counter/lifted transition zone in f(m) - (M + b) [kg] | performance | none |
| `DZ` | `world_model/v2/runs/carry/probe_liftoff.py:42` | `float(os.environ.get("PL_DZ", 0.001))` | , USER-approved 11-09 (poslift): height step between rungs [m] | ruled-by-user | user ruling (note/decisions.md) |
| `Z_MAX` | `world_model/v2/runs/carry/probe_liftoff.py:43` | `float(os.environ.get("PL_Z_MAX", 0.020))` | , USER-approved 11-09 (poslift): hard cap on the commanded claw rise [m]; env PL_Z_MAX for the slow/high run (11-09 | ruled-by-user | user ruling (note/decisions.md) |
| `FREE_TOL` | `world_model/v2/runs/carry/probe_liftoff.py:44` | `float(os.environ.get("PL_FREE_TOL", 0.05))` | , USER-approved 11-09 (poslift): "free" when two consecutive /dL/ < FREE_TOL [kg]; calibrate reports the measured dL spread to justify it | ruled-by-user | user ruling (note/decisions.md) |
| `T_REBASE` | `world_model/v2/runs/carry/probe_liftoff.py:46` | `0.1` | softz): time to re-base the commanded z to the measured z before a rung [s] | performance | none |
| `T_HOLD_POSLIFT` | `world_model/v2/runs/carry/probe_liftoff.py:47` | `float(os.environ.get("PL_T_HOLD", 1.2))` | , USER-approved 11-09 (poslift): hold per height rung [s] | ruled-by-user | user ruling (note/decisions.md) |
| `N_FREE_CONFIRM` | `world_model/v2/runs/carry/probe_liftoff.py:48` | `2` | , USER-approved 11-09 (poslift): number of consecutive flat dL needed | ruled-by-user | user ruling (note/decisions.md) |
| `MAX_SAME_T4_SIGNATURE` | `world_model/v2/runs/carry/probe_select.py:60` | `PP.MAX_SAME_T4_SIGNATURE` | , USER 11-16 approved N = 3 (one place: world_model/v2/proposer/propose.py | ruled-by-user | user ruling (note/decisions.md) |
| `TILT_N` | `world_model/v2/runs/carry/probe_select.py:179` | `20` | 11-17): worlds per per-plan tilt measurement (tilt_measure.N_PLAN_DEFAULT | ruled-by-user | user ruling (note/decisions.md) |
| `NOISE_SEED_BASE` | `world_model/v2/runs/carry/run3_geo.py:33` | `1000` | Run 3 noise seed = base + world (disjoint from the study seeds 0..3 | performance | none |
| `START_TOL_M` | `world_model/v2/runs/carry/runtime_rules.py:85` | `0.005` | [m]: the landed object centre counts as "back at its start" within this xy distance (replan_from_rest plans from the start world only, see below | safety | none |
| `START_TOL_RAD` | `world_model/v2/runs/carry/runtime_rules.py:86` | `0.02` | [rad]: the same for the base yaw of a table-behind task | safety | none |
| `REGRASP_T_S` | `world_model/v2/runs/carry/runtime_rules.py:87` | `2.0` | [s]: duration of the claws' return to the stored grasp pose before the weld is re-engaged (the minimal regrasp of a landing at the start; the general pre-grasp is another | performance | none |
| `THEIRS_LEVEL` | `world_model/v2/runs/carry/same_worlds.py:106` | `"L3"` | AgentChord's base speed cap = the highest level of the grid (agentchord_probe.nero.behind.LEVEL; they have no speed reasoning | safety | none |
| `CUP_RIN` | `world_model/v2/backends/scenes/contents.py:46` | `0.035` | mug inner radius (wall 5 mm | performance | none |
| `CUP_BOT` | `world_model/v2/backends/scenes/contents.py:47` | `0.006` | mug inner bottom 6 mm above the base | performance | none |
| `POT_HANDLE_LEN` | `world_model/v2/backends/scenes/contents.py:155` | `0.11` | m: world_model/v2/envs/universes/pot.py NOMINAL (the THETA box has 0.09..0.13; 0.12-0.13 has no passing right pre-grasp with the NYU gripper, 11-04 | performance | none |
| `POT_CONTENTS_KG` | `world_model/v2/backends/scenes/contents.py:224` | `(0.02, 1.5)` | pan/theta.py THETA "mass" (0.02 = an almost empty pot | performance | none |
| `N_PLAN_DEFAULT` | `world_model/v2/backends/carry/tilt_measure.py:132` | `20` | worlds per plan measurement (= the table measurer's default n); a max over n, not a bound | performance | none |
| `CORNER_FIELDS` | `world_model/v2/backends/carry/tilt_measure.py:179` | `("sx", "sy", "sz")` | the fields of the carried crate whose 2^3 = 8 lo/hi corners are measured (the size sets the load's mass distribution and the grip); every other field is varied by the ran | safety | none |
| `MAX_REDRAW` | `world_model/v2/backends/carry/tilt_measure.py:181` | `1000` | redraw cap (only guards a set whose size interval is not positive | safety | none |
| `APPROACH_THETA_RAD` | `world_model/v2/robots/nero_arm/gripper.py:144` | `0.60` | nyu approach opening = jaw angle at which the inner edges are parallel to the approach axis (MODEL: = JAW_INNER_ANGLE_RAD 0.589, rounded to 0.60), gap ~38 mm along the pa | performance | none |
| `NYU_EULER_XYZ` | `world_model/v2/robots/nero_arm/nyu_gripper.py:37` | `(np.pi, -np.pi / 2, 0.0)` | idealisation of YOR's (3.14, -1.57, 0): exact pi, pi/2 (0.0008 rad difference | performance | none |
| `NYU_JOINT_RANGE_RAD` | `world_model/v2/robots/nero_arm/nyu_gripper.py:56` | `0.82` | jaw hinge joint range (slightly above THETA_MAX_RAD; the equality drives the jaws, this is only a limit | safety | none |
| `NUT_KP` | `world_model/v2/robots/nero_arm/nyu_gripper.py:62` | `1.0e4` | N/m pose-servo gain (tuned for stability with the 1 ms step; 1e5 and kv>=300 oscillated in the smoke | safety | none |
| `NUT_KV` | `world_model/v2/robots/nero_arm/nyu_gripper.py:63` | `100.0` | N s/m | performance | none |
| `NUT_ARMATURE` | `world_model/v2/robots/nero_arm/nyu_gripper.py:64` | `0.01` | kg (slide joint reflected inertia | performance | none |
| `NUT_MASS_KG` | `world_model/v2/robots/nero_arm/nyu_gripper.py:65` | `0.005` | nut + pin mass, taken out of the 0.45 kg palm share | performance | none |
| `NYU_FINGER_DAMPING` | `world_model/v2/robots/nero_arm/nyu_gripper.py:66` | `0.2` | Nm s/rad on the jaw hinges | performance | none |
| `NYU_FINGER_ARMATURE` | `world_model/v2/robots/nero_arm/nyu_gripper.py:67` | `0.005` | kg m^2 on the jaw hinges | performance | none |
| `NYU_ADAPTER_Z` | `world_model/v2/robots/nero_arm/nyu_gripper.py:68` | `0.0` | flange face -> palm mounting standoffs, 0 = flush (NERO's own AgileX adapter uses 6 mm | performance | none |
| `TCP_FRAC` | `world_model/v2/robots/nero_arm/nyu_gripper.py:84` | `0.40` | USER 11-03: "about 40 %"): TCP depth = pivot z + TCP_FRAC (tip z - pivot z | ruled-by-user | user ruling (note/decisions.md) |
| `GRASP_CLEARANCE_M` | `world_model/v2/robots/nero_arm/nyu_gripper.py:87` | `0.002` | USER 11-03 example): clearance per side between a pad and the grasped feature at the TCP | ruled-by-user | user ruling (note/decisions.md) |
| `N_JAW_PIECES` | `world_model/v2/robots/nero_arm/nyu_gripper.py:135` | `5` | collision pieces per jaw, equal face counts along the jaw axis (hinge -> tip), each collided as its convex hull | safety | none |
| `N_PALM_PIECES` | `world_model/v2/robots/nero_arm/nyu_gripper.py:136` | `4` | collision pieces of the palm/pole, equal face counts along mesh z | safety | none |
| `RESTORE_MARGIN_M` | `world_model/v2/robots/nero_arm/weldcontact.py:29` | `0.005` | clearance a deferred pair needs before it is switched back on | safety | none |
| `BASE_STOP_MAX_S` | `world_model/v2/checks/base_stop.py:32` | `4.0` | s: the recovery's timeout (= CarryEpisode.BASE_STOP_MAX_S = closed_chain.BASE_STOP_MAX_S | safety | none |
| `PRE_STEER_MAX_S` | `world_model/v2/checks/base_stop.py:33` | `1.0` | s (= base_route.PRE_STEER_MAX_S = nero/base/drive.PRE_STEER_MAX_S | ruled-by-user | user ruling (note/decisions.md) |
| `EPS_CC_POS` | `world_model/v2/checks/motion.py:22` | `0.002` | A1, to be raised) [m]: tolerated position disagreement of the object pose implied by the two arms | safety | none |
| `EPS_CC_ROT` | `world_model/v2/checks/motion.py:23` | `0.01` | rad (A1, to be raised): tolerated rotation disagreement.  The grasp is a rigid weld, so a mismatch becomes internal force | safety | none |
| `MIN_CLEAR_M` | `world_model/v2/checks/plan_shape.py:12` | `0.02` | [m]: object underside above its start support for any horizontal motion | safety | none |
| `MIN_MOVE_M` | `world_model/v2/checks/plan_shape.py:13` | `0.005` | [m]: shortest motion (a shorter one is degenerate for the timing | performance | none |
| `O_MAX` | `world_model/v2/checks/probe_rung.py:12` | `1.0` | [kg]: largest push above the current lower bound | performance | none |
| `K` | `world_model/v2/checks/rule1.py:25` | `3` | to be raised to the user): R_K depth -- the planner must find a sequence to the next subgoal of at most K admitted steps | ruled-by-user | user ruling (note/decisions.md) |
| `NODE_CAP` | `world_model/v2/checks/rule1.py:26` | `50` | to be raised to the user): node cap of that search | ruled-by-user | user ruling (note/decisions.md) |
| `BRANCH_DT` | `world_model/v2/checks/rule1.py:27` | `0.25` | s: the branch grid.  executor.run_segments stores a branch snapshot every 0.25 s, but a trigger can come at ANY control step, so a step admission | performance | none |
| `MAX_ROUNDS` | `world_model/v2/checks/rule4.py:28` | `3` | to be raised to the user): propose-check rounds before the refusal (design: N_prop / K attempts | ruled-by-user | user ruling (note/decisions.md) |
| `GRASP_TOL_MM` | `world_model/v2/executor/executor.py:35` | `1.0` | user-accepted 11-20; replaces GRASP_Q_TOL_RAD): the grasp counts as reached when each claw TCP is within this distance of its hold pose ... | ruled-by-user | user ruling (note/decisions.md) |
| `GRASP_TOL_DEG` | `world_model/v2/executor/executor.py:36` | `1.0` | user-accepted 11-20): ... and this angle | ruled-by-user | user ruling (note/decisions.md) |
| `CLAW_CLOSE_T_S` | `world_model/v2/executor/executor.py:37` | `1.0` | user-accepted 11-20) [s]: claw close time (default of a ("claw", frac, None) phase; the planner writes the same value, approach.CLOSE_T_S | ruled-by-user | user ruling (note/decisions.md) |
| `GRASP_SETTLE_MAX_S` | `world_model/v2/executor/executor.py:38` | `10.0` | [s] (was 2.0; 11-20 world 2: the joint servo creeps in at about 0.7 mm/s after the 0.7 s final leg, friction stall + slow integral action, so 2 s ended at 5 mm): longest  | safety | none |
| `GRASP_POLL_S` | `world_model/v2/executor/executor.py:39` | `0.05` | [s]: polling period of that wait | performance | none |
| `STANDOFF_LIST_M` | `world_model/v2/planners/approach.py:54` | `(0.05, 0.035, 0.02)` | user 11-20): pre-grasp stand-off candidates [m], tried in this order, the LONGEST that clears wins (plan_approach_list | ruled-by-user | user ruling (note/decisions.md) |
| `STANDOFF_M` | `world_model/v2/planners/approach.py:55` | `STANDOFF_LIST_M[0]` | user 11-20): the first (longest) candidate; the name other code reads.  The chosen one is Approach.standoff_m | ruled-by-user | user ruling (note/decisions.md) |
| `CLOSE_T_S` | `world_model/v2/planners/approach.py:56` | `1.0` | [s]: time the executor gives the claw nut to close on the tabs (phase ("claw", frac, T | performance | none |
| `JPATH_SPEED_FRAC` | `world_model/v2/planners/approach.py:57` | `0.5` | joint speed of the approach legs as a fraction of the datasheet speed (config.MANUAL | performance | none |
| `JPATH_T_MIN_S` | `world_model/v2/planners/approach.py:58` | `0.5` | [s]: shortest approach leg | performance | none |
| `JP_STEP_RAD` | `world_model/v2/planners/approach.py:59` | `0.05` | [rad]: joint-space sampling of a leg for the clearance sweep (inf-norm | safety | none |
| `OPEN_FRACS` | `world_model/v2/planners/approach.py:68` | `(1.0, 0.8, 0.6, 0.5, 0.4)` | opening fractions tried, widest first (the claw opening of the whole approach; hold opening is 0.216, nyu_hold.hold_finger_frac, the jaws are still >= 5 mm clear of the t | safety | none |
| `AXES` | `world_model/v2/planners/approach.py:69` | `("claw_z", "tab_edge+", "tab_edge-", "world_down", "bisector", "yaw+15` | approach-axis candidates, in this order (see the module doc); the first three are the owner's, the yaw fan is an addition (claw_z turned about world z, so the jaws still  | performance | none |
| `VIA_CLEAR_M` | `world_model/v2/planners/approach.py:70` | `0.08` | [m]: the via route's height above the highest obstacle top near the claws | safety | none |
| `VIA_NEAR_M` | `world_model/v2/planners/approach.py:71` | `0.30` | [m]: a support counts as "near the claws" when its xy rectangle, grown by this, holds a claw start / pre-grasp position | performance | none |
| `RRT_MAX_ITERS` | `world_model/v2/planners/approach.py:72` | `150` | RRT-Connect iterations (each = one extend + one connect | performance | none |
| `RRT_STEP_RAD` | `world_model/v2/planners/approach.py:73` | `0.25` | [rad]: RRT extension step (inf-norm, 14-D | performance | none |
| `RRT_GOAL_BIAS` | `world_model/v2/planners/approach.py:74` | `0.15` | probability that the random sample is the root of the other tree | performance | none |
| `RRT_SEED` | `world_model/v2/planners/approach.py:75` | `0` | the RRT's RNG seed (fixed; the path is deterministic for a given input | performance | none |
| `RRT_SHORTCUT_ITERS` | `world_model/v2/planners/approach.py:76` | `30` | random shortcut attempts after a path is found | performance | none |
| `RRT_LIMIT_PAD_RAD` | `world_model/v2/planners/approach.py:77` | `0.02` | [rad]: random samples stay this far inside the MJCF joint limits | safety | none |
| `OWN_TAB_TOL_M` | `world_model/v2/planners/approach.py:78` | `1e-4` | [m]: slack on the hold-jaw-state own-tab floor (the spline between two chain samples dips up to 13 microns below the hold gap on world 38; 0.1 mm covers that interpolatio | ruled-by-user | user ruling (note/decisions.md) |
| `SELF_STATIC_M` | `world_model/v2/planners/approach.py:79` | `0.001` | [m]: a self-collision geom pair that is closer than this at BOTH the travel and the hold pose is a mounting contact (arm base on the lift column) and is not checked | safety | none |
| `MAX_SEGMENTS` | `world_model/v2/backends/base_route.py:29` | `4` | design A3 | performance | none |
| `MAX_LINE_M` | `world_model/v2/backends/base_route.py:30` | `1.0` | design A3) [m] | performance | none |
| `MAX_TURN_DEG` | `world_model/v2/backends/base_route.py:31` | `180.0` | design A3) [deg] | performance | none |
| `STEP_M` | `world_model/v2/backends/base_route.py:32` | `0.01` | A7: sweep sampling along a line [m] | performance | none |
| `STEP_DEG` | `world_model/v2/backends/base_route.py:33` | `2.0` | A7: sweep sampling in a turn [deg] | performance | none |
| `GAP_S` | `world_model/v2/backends/base_route.py:34` | `0.5` | rest after each route segment (smoke gap) [s] | performance | none |
| `PRE_STEER_MAX_S` | `world_model/v2/backends/base_route.py:170` | `1.0` | s: the driver's pre-steer phase before a shift = the base STANDS STILL while the steer modules turn (= nero/base/drive.PRE_STEER_MAX_S; the stack core cannot import nero: | ruled-by-user | user ruling (note/decisions.md) |
| `MIN_LINE_M` | `world_model/v2/backends/base_route.py:189` | `0.005` | m: a continuation line shorter than this is skipped (inside the ROUTE_TOL_M order | ruled-by-user | user ruling (note/decisions.md) |
| `MIN_TURN_DEG` | `world_model/v2/backends/base_route.py:190` | `0.5` | deg: a continuation turn smaller than this is skipped | ruled-by-user | user ruling (note/decisions.md) |
| `CLEAR_M` | `world_model/v2/planners/closed_chain.py:50` | `{"tray": 0.05, "box": 0.03, "pot": 0.05}` | [m]: object underside clearance above the highest support it passes over (the clearances implied by the user-confirmed 11-02 plans: tray lift 5 cm, box 18 cm = shelf 15 c | ruled-by-user | user ruling (note/decisions.md) |
| `LAT_CLEAR` | `world_model/v2/planners/closed_chain.py:51` | `0.005` | [m]: lateral bloat of the object volume in the shelf collision test.  USER 11-17: kept at 5 mm (the 10 mm try added no clearance: the box starts exactly 10 mm from the sh | ruled-by-user | user ruling (note/decisions.md) |
| `DY_GRID` | `world_model/v2/planners/closed_chain.py:52` | `tuple(np.round(np.arange(-0.04, 0.0601, 0.005), 4))` | search grid of the lateral lift offset [m] | performance | none |
| `MARGIN_WANT` | `world_model/v2/planners/closed_chain.py:53` | `0.05` | [rad] (= carry.PATH_MARGIN_MIN): joint-limit distance wanted at every path sample | safety | none |
| `M_GOOD` | `world_model/v2/planners/closed_chain.py:54` | `0.15` | [rad]: above this a joint margin is not traded against smoothness in the DP | safety | none |
| `DS` | `world_model/v2/planners/closed_chain.py:55` | `0.01` | [m]: path sample spacing | performance | none |
| `PSI_STEP_DEG` | `world_model/v2/planners/closed_chain.py:56` | `3.0` | arm-angle grid step | performance | none |
| `DQ_MAX` | `world_model/v2/planners/closed_chain.py:57` | `0.12` | [rad]: largest joint change (inf-norm) between consecutive path samples (continuity | performance | none |
| `SMOOTH_SIGMAS` | `world_model/v2/planners/closed_chain.py:58` | `(4.0, 3.0, 2.0, 1.0)` | [samples]: Gaussian widths tried when smoothing psi(s) after the DP | performance | none |
| `SMOOTH_MARGIN_LOSS` | `world_model/v2/planners/closed_chain.py:59` | `0.003` | [rad]: how much joint margin below the DP bottleneck the smoothed chain may lose | safety | none |
| `RETREAT_M` | `world_model/v2/planners/closed_chain.py:63` | `0.05` | m, = carry.RETREAT | performance | none |
| `QDD_MAX` | `world_model/v2/planners/closed_chain.py:64` | `6.0` | USER confirmed 11-17) [rad/s^2]: joint acceleration limit of all 14 arm joints in TOPP-RA (config.py has none; the datasheet publishes none). | ruled-by-user | user ruling (note/decisions.md) |
| `RAMP_T_S` | `world_model/v2/planners/closed_chain.py:65` | `0.15` | USER confirmed 11-17) [s]: the TOPP-RA path acceleration s-ddot(t) is smoothed with a box filter of this width (jerk-limited ramps at piece start/end and at the accel->de | ruled-by-user | user ruling (note/decisions.md) |
| `BASE_LEVEL_DEFAULT` | `world_model/v2/planners/closed_chain.py:240` | `"L1"` | base speed level written into a default plan (= today's swerve Limits); the admission / caller passes the level it picked (plan(level=... | safety | none |
| `BASE_STOP_MAX_S` | `world_model/v2/planners/closed_chain.py:241` | `4.0` | s: base_stop timeout (= CarryEpisode.BASE_STOP_MAX_S; 11-13 F2 | safety | none |
| `MIN_CLEAR_M` | `world_model/v2/proposer/compile.py:36` | `0.02` | [m]: height of the object underside above its start support for any horizontal motion (the planner's own shelf clearance CLEAR_M is separate | safety | none |
| `MIN_MOVE_M` | `world_model/v2/proposer/compile.py:37` | `0.005` | [m]: shortest motion (a shorter one is degenerate for the timing | performance | none |
| `CALLBACK_TIMEOUT_S` | `world_model/v2/proposer/escalate.py:24` | `300.0` | user 11-20 plan): wall-clock limit of one call-back; on timeout the robot gets no reply (status "timeout", latency_s = this | ruled-by-user | user ruling (note/decisions.md) |
| `MAX_QUERIES_PER_ROUND` | `world_model/v2/proposer/geo_schema.py:23` | `4` | owner default 11-20 | ruled-by-user | user ruling (note/decisions.md) |
| `MAX_GEO_ROUNDS` | `world_model/v2/proposer/geo_schema.py:24` | `3` | owner default 11-20 | ruled-by-user | user ruling (note/decisions.md) |
| `ORACLE_LIFT_EXTRA_M` | `world_model/v2/proposer/mock.py:50` | `0.02` | mock only): added to the truth planner's default lift dz so the base-move clearance row passes at the worst end of the measured set (world 2: needs > 0.037 m, default 0.0 | safety | none |
| `T4_DX_SHIFT_M` | `world_model/v2/proposer/mock.py:125` | `0.01` | mock only): placement shift per T4 re-ask | performance | none |
| `_WIDE` | `world_model/v2/proposer/mock.py:170` | `{"cx": [-3.0, 3.0], "cy": [-3.0, 3.0], "cz": [0.0, 2.0], "sx": [0.05, ` | mock): a prior that covers any scene | performance | none |
| `GOAL_TOL_M` | `world_model/v2/proposer/prompt.py:21` | `0.03` | 11-03 handoff "goal tolerance 3 cm"): end xy of the plan vs the task goal xy | safety | none |
| `MAX_IDENTICAL_REJECTED` | `world_model/v2/proposer/propose.py:30` | `3` | 11-09, not a re-ask cap): stop when the model returns the SAME rejected reply this many times (it ignores the feedback; a livelock, seen with a mock | safety | none |
| `MAX_SAME_T4_SIGNATURE` | `world_model/v2/proposer/propose.py:31` | `3` | USER 11-16 approved N = 3): a T4 (Rule 1 refusal) re-ask loop stops ("t4_repeat") when the failing FIXABLE rows have the same signature on this many consecutive T4 attemp | ruled-by-user | user ruling (note/decisions.md) |
| `MAX_STEPS` | `world_model/v2/proposer/schema.py:61` | `8` | longest plan accepted (steps incl. place + release | ruled-by-user | user ruling (note/decisions.md) |
| `MAX_WHY` | `world_model/v2/proposer/schema.py:62` | `400` | characters of the free-text reason per step | performance | none |
| `STEP_SKILLS` | `world_model/v2/proposer/schema.py:65` | `{` | outer ranges (RANGE_TAG); name -> {arg: (lo, hi)}; "place": {"support": enum} | performance | none |
| `GRASP_PITCH_DEG` | `world_model/v2/proposer/schema.py:79` | `[-10.0, 10.0]` | owner default 11-20, from the pitch exploration: world 2 solves at +10, pitch rescued only 1 of 9 finger-to-counter worlds); the pitch_deg range of the grasp step | ruled-by-user | user ruling (note/decisions.md) |
| `PRE_ARMS` | `world_model/v2/proposer/schema.py:80` | `("pregrasp", "tucked")` | user 11-20: the proposer chooses the arm pose while the base moves before the grasp); the `arms` argument of the pre-grasp base_move | ruled-by-user | user ruling (note/decisions.md) |
| `H_MIN` | `world_model/v2/backends/skills/pregrasp.py:36` | `0.03` | inherited from kin.find_pregrasp min_h, arm-arm proxy barrier h | safety | none |
| `GRID` | `world_model/v2/backends/skills/pregrasp.py:38` | `dict(inset=(0.0, 0.01, 0.02), tilt_deg=(0.0, 10.0, 20.0), roll_deg=(0.` | coarse grid (search range, not a world bound | performance | none |
| `STEP` | `world_model/v2/backends/skills/pregrasp.py:39` | `dict(inset=0.005, tilt_deg=5.0, roll_deg=5.0, dz=0.005)` | refinement steps | performance | none |
| `LIM` | `world_model/v2/backends/skills/pregrasp.py:40` | `dict(inset=(-0.02, 0.05), tilt_deg=(0.0, 35.0), roll_deg=(-20.0, 20.0)` | hard limits of the search space | safety | none |
| `N_OPEN` | `world_model/v2/backends/skills/pregrasp.py:41` | `5` | number of opening fractions swept in [min needed, cap] | safety | none |
| `_R1` | `world_model/v2/core/tasks.py:292` | `("R1", (("line", -0.50), ("turn", 180.0), ("line", 0.50)))` | world_model/v2/backends/scenes/base_scene.py RETREAT_M / ADVANCE_M, smoke route | performance | none |
| `_BOOKCASE_ROUTE` | `world_model/v2/core/tasks.py:312` | `("RB", (("line", -0.50), ("turn", 180.0), ("line", 1.0), ("line", 0.25` | world_model/v2/backends/scenes/base_scene.py BC_RETREAT_M / BC_ADVANCE_M | performance | none |
| `_BOOKCASE_INSERT_M` | `world_model/v2/core/tasks.py:313` | `0.05` | m, = world_model/v2/backends/scenes/base_scene.py BC_INSERT_M (the arms reach 0.05 m, not the USER range 0.10-0.20: see there | ruled-by-user | user ruling (note/decisions.md) |
| `TOL` | `world_model/v2/checks/theta.py:21` | `1e-12` | numerical tolerance: box sides below this are measure-zero slivers and are dropped | safety | none |
| `STOP_T_S` | `world_model/v2/core/types.py:27` | `0.3` | duration of a backup's stop phase (Hermite stop, constant deceleration v / T | safety | none |
| `GRID_STEP_KG` | `world_model/v2/planners/z3plan/probe_split.py:24` | `0.05` | edge grid on the contents axis | performance | none |
