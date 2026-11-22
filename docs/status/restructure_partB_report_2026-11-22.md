# Restructure Part B: what moved, how it was checked, what needs a ruling (2026-11-22)

Scope (USER 2026-11-22): "Part B through the moves". Branch `basestop-1116`, local commits only (nothing pushed).
Move plan: `restructure_moves_2026-11-22.md`. Layout: the bimanual-layout skill and `world_model/v2/tests/fast/layout_rules.json`.

## What moved (one commit per step)
| Step | Commit | Old | New |
|---|---|---|---|
| B.0 | be00a6a | | `runs/goldens.py`: five fixed sim smokes, canonical JSON + sha256 |
| P0 | 922e703 | relative imports (917 in 233 files) | absolute imports; nothing else changed |
| core | d4265ac | | `core/_alias.py`: an old package path gives the same module objects as the new one |
| 1 | 9747775, bd81fc0 | `flmpc/`, `qp_safety/` | `control/flmpc/`, `control/qp_safety/` |
| 2 | c6fedca | `nero/{config,gjk_numba,clearance,urdf_fk,gripper,nyu_gripper,proxy,weldcontact,build_variant,urdf_to_mjcf}` | `robots/nero_arm/` |
| 3 | 0e28870, 7596c60 | `nero/base/{swerve,monitors,drive}` | `robots/yor_base/` |
| 4 | 1e0dafb | `stack/{state,registry}` | `core/` |
| 5 | e67c073 | `stack/{outcome,theta,levelset}` | `checks/` |
| 6 | 9825a8d | `stack/planners`, `stack/z3plan`, `stack/executor.py` | `planners/`, `planners/z3plan/`, `executor/executor.py` |
| 7 | eda6ccf | `nero/{intrusion_test,variant_checks,verify_arm,arm_track_card,nullspace}`, `nero/base/end_error_card` | `runs/` |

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

## Needs a ruling (each blocks the moves listed)
0. **The name `control` is taken twice**: the repo-root `control/` package (old cup-demo stack; imported by
   `experiments/realtime/fast_barriers.py`, `control/realgrasp_flmpc.py`, `experiments/grasp_audit/*`) and the new
   `world_model/v2/control/`. Options: (a) rename the new folder (e.g. `controllers/`); (b) rename the root package;
   (c) make `world_model/` and `world_model/v2/` regular packages, so pytest stops putting `world_model/v2` on `sys.path`
   (this also ends bare `nero` / `stack` / `house` imports resolving under pytest; every test module gets a new name).
   Until then `test_zono_rows` is red.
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
| green before, red after: `house/zono_rows/tests/test_zono_rows.py` (ruling 0 below) | 1 |
| new, green: `tests/fast/test_alias.py` (4), `tests/sim/test_base_constants.py` (3) | 2 |
| red on both sides with the same counts (58 failed, 4 collection errors, 4 no tests; 32 in house/) | 66 of the 238 |

Not run: the 8 files that read `/data/local` on westeros (red on both sides on the node).

`test_zono_rows`: under pytest, `world_model/v2` itself is on `sys.path` (it has no `__init__.py`), so a bare
`import control` finds the new `world_model/v2/control/` before the repo-root `control/` (the cup-demo stack).
`experiments/realtime/fast_barriers.py` does `from control import realgrasp_flmpc`; the import fails and `house/zono_rows/rows.py`
falls back to `_fb = None`. Outside pytest the order depends on `sys.path`.
