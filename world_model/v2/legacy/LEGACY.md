# legacy/ -- code only old runs use

Phase 2 of the tasks-yaml plan (branch `tasks-yaml-p2`, base 523f1ba). Everything below was MOVED with `git mv` (history kept), not changed, except
the import paths inside the moved files and the schema split in section 3. **Delete: pending user approval** for every item.
Tests under `legacy/tests/` are out of the default collection (`legacy/conftest.py`: `collect_ignore_glob = ["tests/*"]`); run one by naming the file:
`python -m pytest world_model/v2/legacy/tests/<file> -p no:cacheprovider`. `legacy/` is allowed by `tests/fast/layout_rules.json` (prefix and the top layer, with `runs`).
"Last run as-is" = `git log -1 --format=%h -- <old path>` (last commit that touched the file, so the last state any run used).

No current (non-legacy, non-test) code imports any moved module. Re-verified before moving: grep for each module name over world_model/, docs/, scripts/.
Old paths of the nine run scripts under `nero/contents/` were one-line alias shims (`sys.modules[__name__] = import_module(...runs.carry.X)`); they moved with the scripts to
`legacy/shims/contents_<X>.py` (retargeted to the new path; they are not importable at the old path any more).

## 1. Stand-alone old run scripts (runs/carry -> legacy/runs)

| path before | path now | what it is | tests moved with it | referenced by (records) | last run as-is | delete |
|---|---|---|---|---|---|---|
| runs/carry/levelset_maps.py | legacy/runs/levelset_maps.py | level-set sampling applied to feasibility maps and knob sweeps | tests/fast/test_levelset_maps.py -> legacy/tests/test_levelset_maps.py | docs/status/overnight_2026-11-21.md; imports module path `nero.results.geom_noise_2026-11-19.study`; /common/users/ss5772/bimanual_data/results/bookcase_layout_sim_2026-11-24/GIT_REV*.txt list it as a modified file; tests/fast/dated_paths_baseline.json key renamed | f30fcd9 | pending user approval |
| runs/carry/probe_al.py | legacy/runs/probe_al.py | active-learning choice of the lift-probe rungs (11-03) | tests/sim/test_probe_al.py -> legacy/tests/test_probe_al.py | docs/status/assumed_inventory_2026-11-21.md; comment in backends/carry/probe.py (no import) | 78189e3 | pending user approval |
| runs/carry/probe_compare.py | legacy/runs/probe_compare.py | probe-only comparison of the weigh-probe methods on one world list (Stage 0b) | none | nero/contents/PROBE_FIX_RUN.md | f30fcd9 | pending user approval |
| runs/carry/probe_liftoff.py | legacy/runs/probe_liftoff.py | lift-off detection options for the weighing probe | none | docs/status/decisions.md; docs/status/checker_measured_set_plan_2026-11-19.md; docs/status/assumed_inventory_2026-11-21.md; nero/contents/PROBE_FIX_RUN.md; comments in backends/carry/probe.py | 78189e3 | pending user approval |
| runs/carry/probe_limits.py | legacy/runs/probe_limits.py | probe limits table for box / tray tasks | none | docs/status/probe_limits_2026-11-05.md; docs/paper/claims_2026-11-02.md; docs/status/planner_default_diff_2026-11-23.md | 78189e3 | pending user approval |
| runs/carry/segment_report.py | legacy/runs/segment_report.py | per-segment view of a same_worlds run | none | none found | 78189e3 | pending user approval |
| runs/carry/diag_place_backup.py | legacy/runs/diag_place_backup.py | diagnosis of the stored recovery of the place step | none | comment in executor/executor.py (`ep.backup_runner` hook, no import) | 78189e3 | pending user approval |
| runs/carry/coop_check.py | legacy/runs/coop_check.py | control-layer A/B on the welded carry | none | none found | 78189e3 | pending user approval |

## 2. Demo bundle (box_behind only)

| path before | path now | what it is | tests moved with it | referenced by | last run as-is | delete |
|---|---|---|---|---|---|---|
| eval/demo_runner.py | legacy/runs/demo_runner.py | one harness: a world list x a set of arms (Stage 0d) | eval/test_demo_runner.py -> legacy/tests/test_demo_runner.py; `test_load_records_counts_corrupt` (B8) from tests/fast/test_runtime_fallbacks.py -> legacy/tests/test_demo_runner_fallbacks.py | docs/status/decisions.md; restructure_plan_2026-11-22.md; restructure_partB_report_2026-11-22.md; archive/README.md; docstrings in runs/carry/probe_select.py, behind_job.py, core/worlds/objects.py | f30fcd9 | pending user approval |
| runs/carry/forced_admit.py | legacy/runs/forced_admit.py | forced-admit run on the table-behind worlds | none | docs/status/decisions.md; assumed_inventory_2026-11-21.md. Importers: demo_runner (docstring only) and probe_compare (real import, both moved) | 7881bfb | pending user approval |

`eval/__init__.py` stays (empty package; `tests/fast/legacy_layers.json` still maps `eval` to `runs`); its two `eval.demo_runner*` rows were removed from that file.
Config files touched for the moves: `tests/fast/layout_rules.json`, `layout_baseline.txt` (11 paths removed), `dated_paths_baseline.json` (one key renamed), `legacy_layers.json`.

## 3. Reply schema v1 / v2 (proposer/schema.py -> legacy/proposer/schema_v2.py)

Moved: `validate_v2`, `_phenomena_probes`, `V2_KEYS`, new `reply_of_v2` (the v2 branch of `reply_of`).
Removed from schema.py (dead after the move, v1 only): the `with_covers=True` / `belief` branch of `_recovery` and `_plan_parts` (signature is now `_plan_parts(d, task, supports, errs)`,
`_recovery(r, what, errs)`; a `covers` key is still rejected, same message as before), and `_interval`.
Behaviour: `schema.validate()` on a reply with `phenomena` and no `failure_modes` raises `PlanRejected("schema")` whose reason names `legacy/proposer/schema_v2`; `schema.reply_keys(plan)` /
`reply_of(plan)` on a v1/v2 plan dict raises `PlanRejected` the same way. No silent fallback.
Kept in schema.py: `TaskPlan` (the dataclass and its `to_dict` branches; `validate_v2` builds one), `_keys`, `_numbers`, `_st`, `_text_ok`, `_plan_parts`, `_recovery`, `_failure_modes_probes`, `phenomena_of`.
Tests moved: tests/sim/test_proposer.py `test_v2_fixture_validates`, `test_v2_every_bad_reply_class_is_rejected_with_its_reason`, `test_v2_new_phenomenon_is_accepted_and_recorded`,
`test_v2_compile_accepts_a_v2_plan_dict` (now asserts the rejection) -> legacy/tests/test_proposer_v2.py; tests/fast/test_failure_modes.py `test_v2_still_parses_and_reply_of_keeps_format` and the last
line of `test_phenomena_roundtrip` -> legacy/tests/test_failure_modes_v2.py (plus a test that the dispatcher names the legacy module).
Tests adapted, assertions unchanged: tests/sim/test_proposer.py kept tests build their input with `MK.fixture_plan_v3` instead of `MK.fixture_plan` / `fixture_plan_v2` (the v2 dict is no longer a valid reply).
Same swap (`fixture_plan` / `fixture_plan_v2` -> `fixture_plan_v3`, assertions unchanged) in: tests/fast/test_reask_rejected.py, tests/sim/test_base_route.py, test_geo_prompts.py, test_coverage.py,
nero/contents/tests/test_plan_images.py, adapters/tests/test_{grasp_rows,pregrasp_world,reach_text}_gate.py, and in two kept scripts that validate the fixture reply: runs/carry/same_worlds.py:113, runs/carry/assumed_sweep.py:284.
Last run as-is: proposer/schema.py f30fcd9.

### proposer/mock.py: NOT moved (no mock_v2.py)
Every v2 fixture there feeds v3 code: `fixture_plan_v3 = to_v3(fixture_plan_v2(...))`, `omit_ph1` is the first reply of `t2_reask` and of geo `contents_outside_B`, and `numeric`,
`wrong_skill`, `new_phenomenon` are inputs of current v3 tests (tests/fast/test_failure_modes.py `_v3(...)`, `test_mock_backend_replies_are_v3`). Moving them would break current v3 tests, so they stay;
`fixture_plan` / `fixture_plan_v2` are kept as the v2-shaped source that `to_v3` converts.

## Kept, still imported (not moved)
- AgentChord port: `proposer/agentchord_probe/`, `world_model/v2/agentchord_probe/` -- `nero/coffee_run.py` lines 55 and 107 import `world_model.v2.proposer.agentchord_probe.nero.coffee`.
- Scripted planner (`carry.PLANS`, `planner="scripted"`): `runs/goldens.py:119` runs its smokes with it; the regression goldens depend on it.
- `runs/probe_run.py`, `runs/carry/same_worlds.py`, `screen_worlds.py`, `box_score.py`, `assumed_sweep.py`, `proposer_compare.py`, `probe_trace.py`: not in this task's list (imported by current code or separate decision).
- mpc7 / experiments (outside world_model): separate decision. `latent_hj`, `wm_audit`, `bead_rep`, `tray_rep`, `house`: imported by current code.
