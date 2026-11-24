# Closed-chain as the default planner: measured differences (2026-11-23)

User ruling 11-23: "Closed-chain as default". `BIMANUAL_PLANNER` defaults to `closed_chain` (`core/config.py`); `BIMANUAL_PLANNER=scripted` reproduces old runs (no new flag).
`carry.resolve_planner(planner=None, task=None)` returns `scripted` for a task in `carry.SCRIPTED_ONLY` when nothing selects a planner (no `planner=`, no env, no waypoint plan);
an explicit planner always wins. A waypoint plan was already closed_chain only. Nothing is re-baselined: the failing tests below stay failing.
Run: commit 287528c plus this change, CPU sim tier 4 files in parallel, fast tier, goldens under EGL on gpu6 (`gold_par.sh`); before = the same tree on `scripted`.

## Tasks and entry points without a closed_chain route (left on scripted, named in `carry.SCRIPTED_ONLY`)
Measured with `closed_chain._nominal_inputs(task)` + `ClosedChainPlanner().plan` on each task's default world:
| task | closed_chain result | reason |
|---|---|---|
| tray0 | AssertionError | a tray with no cups has no layout (`core/worlds/contents.py:113`) |
| tray6 | PlanRefused `grasp_unreachable` | no hold pose with >= 5 mm clearance (12/12 IK solutions incl. exact SRS) |
| tray6_behind | PlanRefused `grasp_unreachable` | same |
| box_behind | PlanRefused `missing_card` | no MEASURED path deviation for `loaded:box_behind/L1` in the base end-error card |
| box_bookcase | PlanRefused | no default base route passes the whole-route check (`left_arm_link4_col` vs `pan_table_top` 24.0 mm, needs 38.1 mm) |
Planned fine (default world, 4 segments): box, pot, tray0_general, tray2, tray4. The coffee_tray and pan_* tasks do not use `CarryEpisode`.
These five refusals are the "new refusals" of the default: a run that selects closed_chain explicitly (env or `--planner`) on them is refused before it moves.
Entry points that pass `planner="scripted"` explicitly and are unchanged: `proposer/agentchord_probe/nero/{execute,coffee,behind}.py`. Entry points that already forced closed_chain: any `wp=` episode, `rule1_contents` for base tasks, `probe_select` Rule 1.
The task-aware lookup is used in `carry.CarryEpisode`, `probe.c_admit_max` / `_rest_envelope`, `rule1_contents` (fixed-base tasks) and `carry_cert` (static rows, `cell_accel`).
Not task-aware (use the process default, closed_chain): `same_worlds`, `probe_limits`, `tilt_measure`, `stack/tests/golden/make_golden.py`.

## Fast tier
Before 907 passed, 15 skipped; after 907 passed, 15 skipped.

## Sim tier (71 files in `tests/sim/`)
68 files give the same counts as before (the two skip counts, `test_collision_gate` 1 and `test_same_worlds_behind` 2, are the same as before). Three tests fail:
| test | before | after |
|---|---|---|
| `test_carry.py::test_backups_are_stored_phases_only` | pass | `assert 'retrace' in ('stop', 'to', 'hold', 'weld', 'retreat')`: closed_chain stores a `retrace` backup phase |
| `test_closed_chain.py::test_default_path_unchanged` | pass | `resolve_planner()` is `closed_chain`, the test expects `scripted` |
| `test_tasks_match_nero.py::test_probe_rung_equals_old` | pass | `r.worst["u"]` 0.5986091192062208 vs `P.rung_torque_u` 0.5986127046680304 (abs 1e-9): the probe rung on the closed_chain plan differs by 3.6e-6 |

## Goldens (stored = the SRS store of 287528c; EGL)
| golden | result |
|---|---|
| base_route | SAME |
| rows | SAME |
| run3_mock | SAME |
| run3_mock_w2 | SAME |
| carry | DIFF, 116 values (stored -> new): segment-0 nominal `cup_tilt_max` 0.4193 -> 0.4829, `e_int_deg` 0.0994 -> 0.1024, `e_int_mm` 0.0635 -> 0.0651, `e_obj_deg` 0.4133 -> 0.4769, `accel/T` 0.7746 -> 0.785; a `planner` field is added |
The carry golden is the only one that runs a default (no `wp`) episode on a fixed-base task.
