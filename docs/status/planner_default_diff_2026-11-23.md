# Closed-chain as the default planner: measured differences (2026-11-23)

User rulings 11-23 "Closed-chain as default" and 11-24 "Closed-chain everywhere". `BIMANUAL_PLANNER` defaults to `closed_chain` (`core/config.py`) for every carry task;
`BIMANUAL_PLANNER=scripted` or an explicit `planner="scripted"` reproduces old runs (no new flag). `carry.resolve_planner(planner=None)` is the one rule, used by `CarryEpisode`,
`probe`, `rule1_contents`, `carry_cert`, `same_worlds`, `probe_limits` and `tilt_measure`. A waypoint plan is closed_chain only. Where closed_chain cannot plan, the task is refused at
planning (PlanRefused with its reason) and never runs a runtime-IK path. The tests below assert the closed_chain behaviour (USER 2026-12-05 "fix the tests").
Run: sim tier 4 files in parallel on CPU, fast tier, goldens under EGL on gpu6 (`gold_par.sh`); before = the same tree on `scripted`.

## Tasks closed_chain cannot plan (refused at planning)
Measured with `closed_chain._nominal_inputs(task)` + `ClosedChainPlanner().plan` on each task's default world:
| task | closed_chain result | reason |
|---|---|---|
| tray0 | AssertionError | a tray with no cups has no layout (`core/worlds/contents.py:113`) |
| tray6 | PlanRefused `grasp_unreachable` | no hold pose with >= 5 mm clearance (12/12 IK solutions incl. exact SRS) |
| tray6_behind | PlanRefused `grasp_unreachable` | same |
| box_behind | PlanRefused `missing_card` | no MEASURED path deviation for `loaded:box_behind/L1` in the base end-error card |
| box_bookcase | PlanRefused | no default base route passes the whole-route check (`left_arm_link4_col` vs `pan_table_top` 24.0 mm, needs 38.1 mm) |
Planned fine (default world, 4 segments): box, pot, tray0_general, tray2, tray4. The coffee_tray and pan_* tasks do not use `CarryEpisode`.
Entry points that pass `planner="scripted"` explicitly and are unchanged: `proposer/agentchord_probe/nero/{execute,coffee,behind}.py`.

## Fast tier
Before 907 passed, 15 skipped; after 907 passed, 15 skipped.

## Sim tier (71 files in `tests/sim/`)
68 files give the same counts as before (the two skip counts, `test_collision_gate` 1 and `test_same_worlds_behind` 2, are the same as before). Three tests differed; each now asserts the closed_chain result:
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

## Closed-chain for every carry task: changes versus 3ad9bb8 (which kept five tasks on scripted)
`carry.SCRIPTED_ONLY` is removed; the five tasks of the refusal table above now get closed_chain and are refused at planning. Fast tier 908 passed, 14 skipped (907/15 before; the known address-reuse skip of `test_model_keyed_caches`). 69 of 71 sim files give the same result as before.
| test / golden | before (3ad9bb8) | after |
|---|---|---|
| `test_l_admit_behind.py::test_l_admit_max_tray6_behind_and_box_behind` | pass | fails: `GraspUnreachable` (a PlanRefused), tray6_behind has no hold pose with >= 5 mm clearance (12/12 IK solutions incl. exact SRS) |
| `test_probe.py::test_l_admit_max_is_the_u_boundary` | pass | fails: the same `GraspUnreachable` |
| `test_carry.py::test_backups_are_stored_phases_only`, `test_closed_chain.py::test_default_path_unchanged`, `test_tasks_match_nero.py::test_probe_rung_equals_old` | fail | fail (unchanged, listed above) |
| goldens base_route, rows, run3_mock, run3_mock_w2 | SAME | SAME |
| golden carry | DIFF, 116 values | DIFF, the same 116 values (`cup_tilt_max` 0.4193 -> 0.4829) |
New refusals: tray6 and tray6_behind (`grasp_unreachable`), box_behind (`missing_card`), box_bookcase (base route, 24.0 mm vs 38.1 mm), tray0 (no layout). `BIMANUAL_PLANNER=scripted` runs them on the old plan.
