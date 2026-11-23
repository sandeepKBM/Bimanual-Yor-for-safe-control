# Restructure Part B: what moved, how it was checked, what needs a ruling (2026-11-22)

Scope (USER 2026-11-22): "Part B through the moves". Branch `basestop-1116`, local commits only (nothing pushed).
Move plan: `restructure_moves_2026-11-22.md`. Layout: the bimanual-layout skill and `world_model/v2/tests/fast/layout_rules.json`.

## What moved (one commit per step)
| Step | Commit | Old | New |
|---|---|---|---|
| B.0 | be00a6a | | `runs/goldens.py`: five fixed sim smokes, canonical JSON + sha256 |
| P0 | 922e703 | relative imports (917 in 233 files) | absolute imports; nothing else changed |
| core | d4265ac | | `core/_alias.py`: an old package path gives the same module objects as the new one |
| 1 | 9747775, bd81fc0 | `flmpc/`, `qp_safety/` | `controllers/flmpc/`, `controllers/qp_safety/` (named `control/` until the rename below) |
| 2 | c6fedca | `nero/{config,gjk_numba,clearance,urdf_fk,gripper,nyu_gripper,proxy,weldcontact,build_variant,urdf_to_mjcf}` | `robots/nero_arm/` |
| 3 | 0e28870, 7596c60 | `nero/base/{swerve,monitors,drive}` | `robots/yor_base/` |
| 4 | 1e0dafb | `stack/{state,registry}` | `core/` |
| 5 | e67c073 | `stack/{outcome,theta,levelset}` | `checks/` |
| 6 | 9825a8d | `stack/planners`, `stack/z3plan`, `stack/executor.py` | `planners/`, `planners/z3plan/`, `executor/executor.py` |
| 7 | eda6ccf | `nero/{intrusion_test,variant_checks,verify_arm,arm_track_card,nullspace}`, `nero/base/end_error_card` | `runs/` |
| rename | 9bb284b | `control/` | `controllers/` (USER: "rename to controllers/, keep going") |

Every old path still imports (a shim: same module object, so `mock.patch` on the old name patches the real module), except
`nero/intrusion_test.py`: pytest collects `*_test.py` files and the shim broke collection, so that path is gone
(`python -m world_model.v2.runs.intrusion_test`).

The wave 3 prep (0e28870) is the one change beyond moving files: the base driver no longer imports the stop checker or the
smoke script. The speed-level table (`LEVELS`, `level_limits`, ASSUMED, same values) lives in `swerve.py`; smoke keeps the
same objects under its old names. The two import-time asserts that the driver, route planner and stop checker share
`PRE_STEER_MAX_S` and `SEG_TIMEOUT_S` are `tests/sim/test_base_constants.py` (a mismatch now fails a test, not an import).

## How each step was checked
- Goldens (`python -m world_model.v2.runs.goldens --check`): carry, base_route, rows, run3_mock (world 0, refused),
  run3_mock_w2 (world 2). SAME after every step. `run3_mock*` were rewritten twice (waves 3 and 6): the proposer prompt prints
  each robot limit with its source file, so a moved file changes the prompt text and its hash. Both times every field was
  identical after mapping the new paths back to the old ones; only `request_hash` fields differed. The earlier goldens and
  the comparison script are in `restructure_goldens_2026-11-22/before_wave3/` and `before_wave6/`.
- Fast tier + `test_dependency_rules.py` green after every step; layout baseline only shrank.
- Every test file importing a moved module, per step. Each red file was red before the moves with the same counts
  (merge gate 11-22 or a run on be00a6a): arm_track_margin, geom_vary, grasp_rows, pregrasp_world, reach_text, set_mass_tilt,
  set_keys, grasp_args_gate (BoxWorld key vs commit 3a87585), grasp_episode and run3_geo (the 27.9 mm route refusal).
- Whole-suite A/B (all 242 test files, tree before the moves vs after, same node and settings): see the last section.

## Defects the moves exposed (fixed)
- depcheck bucketed modules by their old path only, so moved modules fell out of every bucket rule (from wave 1 on).
  `MOVED_PREFIX` maps a new path to its old place; no violations appeared.
- `nyu_hold._FP_SOURCES` (the hold-pose cache key) hashed `nero/{config,gripper,nyu_gripper,clearance}.py`, which became
  shims in wave 2: an edit of the real files would not have changed the key. It names `robots/nero_arm/<file>` now.
- The git-ignored plan cache moved with `stack/planners/` (git mv renames the folder); `nyu_hold` and `assumed_sweep` built
  the old path and wrote 288 recomputed hold poses there. Both point at `planners/plan_cache` now.
- Paths counted up from a file (`parents[n]`, `parent / "results"`) changed depth: `config.REPO`, `qp_safety.impl.REPO`,
  `base_route._card_file`, the flmpc bit-identical test, the run scripts' `nero/results` outputs.
- `robot_facts.py` names each fact's source file; the gate reads the tag on that line. Its rows name the moved files.
- The new folder `control/` shared the bare name `control` with the repo-root `control/` package (cup-demo stack). pytest puts
  `world_model/v2` on `sys.path`, so under pytest `from control import realgrasp_flmpc` in `experiments/realtime/fast_barriers.py`
  found the new folder, the import failed and `house/zono_rows/rows.py` fell back to `_fb = None` (`test_zono_rows` red). The
  folder is `controllers/` now; `test_zono_rows` passes (4 passed).

## Import cycles and upward imports
The import graph (every `world_model.v2` import, lazy ones included, string specs in `core/registry.py` excluded) had
cycles that crossed layers and cycles inside one layer. Each was cut by moving the shared piece down or by handing the
caller the dependency (a registry name or an argument). Old names stay importable as re-exports.

| Commits | Cycle or upward import | Cut |
|---|---|---|
| 71836e4..0529cb9, 02ec7c5 | planners / backends / executor / proposer (one large cycle) | pure pieces to `core/types`, `robots/nero_arm/chain_kin`, `stack/tasks`; `base_route` to backends; rows and the carry episode take planner and executor from `core/registry` |
| 8901656 | house teleop, people_track, tray_rep, agentchord (five cycles) | `controllers/house/teleop_cmd.py`; `install_split_hook(cls)`; `parse_cond` to `source`; `make_env` to `pc_env`; `TRAY_FILTERS`; `backends/strict_claw.py`; `_wrap_edges` to `atoms` |
| 7d894bc | base scene ↔ contents scene | `backends/scenes/base_geometry.py` |
| e6a45c4 | controllers and backends importing house/phase1, phase2, hold_test, plan_images, run_study | `controllers/house/fl_ctl.py`, `backends/hold_ctl.py`, `WORLD_LISTS`, `mix_scene` to `perception_zono/geometry` |
| 5a646ca | seven same-layer cycles | approach ↔ closed_chain (`GRASP_APPROACH`), probe_select ↔ runtime_rules, detect_v2 ↔ perception, anchored ↔ fp_source (`backends/house/ocs/measurement.py`), plan_cert ↔ spec_cert (`backends/house/tamp/cert_belief.py`), base_envelope → base_tip_model → rule1_contents, schema ↔ catalog ↔ robot_card ↔ robot_facts (`BASE_TASKS`/`GRASP_TASKS` in `stack/tasks.py`, `FACTS`) |

Left: one 11-module cycle inside backends (`adapters/{base_sweep,contents_specs,geom_world,payload_envelope,static_admission}`,
`backends/{base_route,swerve_episode}`, `nero/contents/{carry,carry_cert,coop_imp,probe}`), and three upward imports into
`runs/arm_track_card` that the planned move of that file to `robots/nero_arm/` removes.

18cc2f4: the shims of moved scripts forward `python -m <old path>` to the new module (before, the old path imported the
module and ran nothing). `move.py` writes that form for every module with a `__main__` block.

## Placement audit (2026-11-23)
Four Haiku auditors read the draft placement against the layout table. Tables and scripts:
`/common/users/ss5772/bimanual_data/test_runs/2026-11-22_restructure/placement/` (`placement.tsv`, `overrides.tsv`, `proposed.tsv`:
532 planned moves).
63 rows were corrected (scripts to `runs/`, data generators to `runs/data/`, the VLM daemon to `vlm_service/`, MuJoCo rigs and
cameras to `backends/` and `perception/`). About 50 files mix a library with a `__main__` block; each needs a split before it
moves (`carry`, `carry_cert`, `rule1_contents`, `stack/{goal,tasks}`, `closed_chain`, many pan, tray_rep and house harnesses).

## Defects found after the moves
- 7596c60 committed a test-regenerated `assets_nero/nero_arm.xml` whose mesh paths name the basestop-1116 checkout. e81f217
  restores the vendored file. `nero/tests/test_nero.py` still rewrites it with the absolute paths of the checkout it runs in.

## Needs a ruling (each blocks the moves listed)
1. **`house/ocs/state.py` (state types) and `tray_rep/sets/ir.py` (the constraint IR, 788 lines, 41 importers).**
   `stack/types.py` re-exports the first; the first imports the second. Blocks: `stack/types.py`, `TaskDef` (needs
   `types.Bound`), `stack/checks/` and `stack/goal.py` (import `stack.tasks`), `stack/proposer` (reaches `house.lang.backend`),
   `stack/skills`, `stack/producers`. Proposal: state types -> `core/`; the IR -> `checks/` (a checker language) or `core/`.
2. **`agentchord_probe/`** (blocks `nero/coffee_run.py`, `eval/demo_runner.py`) and **`nero/fl_log.py`** (blocks
   `nero/hold_test.py`).
3. **`nero/base/smoke.py`**: 54 importers use it as a library (`behind_world`, `run_loaded`); `runs/` or the task folders.
4. **`stack/geometry.py`** (scene geometry the proposer fills) and **`stack/u_groups.py`** (summary-table grouping): no clear row.
5. **`nero/contents/` split per task** and **`adapters/` -> `backends/`** (43 imports of nero/contents go up; the shared pieces
   move down with the B.2 contracts).
6. **B.1** (config object, results registry) and **B.2** (contracts): designs.

## For you to delete (the tools refused or the rules say only you delete)
- `world_model/v2/stack/planners/plan_cache/` in basestop-1116: 288 hold-pose files written under a shim-based key
  (never read again; git-ignored).
- `twist_mj.json` at the basestop-1116 root (written by an import side effect).
- From before: `.git/config.lock`, the G0d card copy in the yorend worktree, the 8 rescued worktree folders, `wt_before`.
- The three A/B worktrees `.claude/worktrees/{pre,post,post2}-restructure` once you have read the A/B.

## Whole-suite A/B
Every tracked test file under `world_model/v2` (archive excluded), per file, on ilab3 (Slurm jobs 1378810 and 1378865), the
tree before the moves (`pre-restructure` @ be00a6a, 240 files) and after (`post-restructure` @ eda6ccf, 242 files; the 57
nero files that hit the intrusion_test shim rerun on `post2-restructure` @ 4c90b6a). Same node, threads 1,
`MUJOCO_GL=disable` (ilab3 has no OSMesa; the rendering tests fail on both sides), timeout 2400 s per file.
Data and logs: `/common/users/ss5772/bimanual_data/test_runs/2026-11-22_restructure/` (`AB.md`, `compare_ab.py`).

| Result | Files |
|---|---|
| same exit code and counts | 238 |
| red before, green after: `tests/fast/test_no_dated_paths.py` (the goldens path got its baseline entry) | 1 |
| green before, red after: `house/zono_rows/tests/test_zono_rows.py` (the `control` name clash; green after the rename) | 1 |
| new, green: `tests/fast/test_alias.py` (4), `tests/sim/test_base_constants.py` (3) | 2 |
| red on both sides with the same counts (58 failed, 4 collection errors, 4 no tests; 32 in house/) | 66 of the 238 |

The 9 files that read `/data/local` (red on both sides on the node) ran on westeros (osmesa), be00a6a against 014cf13:
the same result on both sides for all 9 (6 green; `agentchord_probe/nero/tests/test_{behind,nero_port}.py` and
`vlm/ftdata/tests/test_ftdata.py` skip their only test on both). Logs: `.../2026-11-22_restructure/local/`.
