# Restructure Part B: move plan (overnight 2026-11-22/23)

Scope (USER 2026-11-22): Part B through the moves. Parent plan: `restructure_plan_2026-11-22.md`. Layout: the bimanual-layout skill and
`world_model/v2/tests/fast/layout_rules.json`. Branch `basestop-1116`; one package per commit; local only.

## Gate for every commit
1. `python -m world_model.v2.runs.goldens --check`: all four smokes SAME (goldens in
   `/common/users/ss5772/bimanual_data/results/restructure_goldens_2026-11-22/`).
2. `pytest world_model/v2/tests/fast world_model/v2/stack/tests/test_dependency_rules.py` green. The layout and dated-path
   baselines are rewritten in the same commit (moved files leave the layout baseline; it only shrinks).
3. `py_compile` of every changed file; `git grep` finds no import of the old module path outside its shim.
At the end of the night: the full cluster suite against the 11-22 swfix3 list.

## How a move works
- Step P0 (one commit): relative imports under `world_model/v2` become absolute (234 files). No behavior change.
- A move = `git mv` of the package, every `world_model.v2.<old>` reference in `.py` files (imports, importlib strings,
  `mock.patch` targets) rewritten to the new path, and a shim at the old path:
  `import importlib, sys; sys.modules[__name__] = importlib.import_module("<new>")`. The shim keeps module identity, so a
  patch on the old name patches the real module. Shims go when nothing reads the old path (saved records, plan caches).
- Data files that sit next to a module move with it.
- A move must not add a `layer_order` violation. An upward import is fixed first by moving the shared piece down.
- Tool: `/common/users/ss5772/bimanual_data/restructure_tools/move.py` (outside the repo).

## Waves (bottom-up where the imports allow; each line is one commit)
| Wave | Old | New | Blocker to fix first |
|---|---|---|---|
| 1 | `flmpc/` | `controllers/flmpc/` | none |
| 1 | `qp_safety/` | `controllers/qp_safety/` | none |
| 2 | `nero/{config,gripper,nyu_gripper,urdf_fk,clearance,gjk_numba,proxy,nullspace,weldcontact,build_variant,urdf_to_mjcf}` and `stack/kin/` | `robots/nero_arm/` | none known |
| 2 | `nero/ik.py`, `nero/adapters.py` | `robots/nero_arm/`, `backends/` | lazy import of `testbeds.b_tray_ball.tray_env` (tray path): leave until the testbeds move |
| 3 | `nero/base/{swerve,monitors,drive}` | `robots/yor_base/` | `drive.py` imports `stack.checks.base_stop` for `PRE_STEER_MAX_S`: the constant moves to `robots/yor_base/` and base_stop imports it |
| 4 | `house/ocs/state.py` types, `stack/{types,state,registry}` | `core/` | `stack.types` re-exports `house.ocs.state` |
| 5 | `stack/checks/`, `stack/{outcome,goal,theta,geometry,levelset,u_groups}` | `checks/` | `goal` imports `stack.tasks` (envs): task facts are read through an argument, or `goal` waits |
| 6 | `stack/proposer/`, `stack/planners/`, `stack/executor.py`, `stack/skills/`, `stack/z3plan/`, `stack/probing.py`, `stack/producers.py` | `proposer/`, `planners/`, `executor/` | proposer reaches `house.lang.backend` (LLM backend): map it with the house move |
| 7 | run scripts (`__main__` modules: `nero/{hold_test,intrusion_test,variant_checks,verify_arm,coffee_run,arm_track_card}`, `nero/base/{smoke,end_error_card}`, `eval/`) | `runs/` | none (top layer) |

## Not tonight (needs the user)
- `adapters/` -> `backends/`: 43 imports of `nero/contents` (envs) go up; the cycle is broken by moving the shared pieces of
  `nero/contents` down (contracts, B.2). Needs the per-module split below.
- `nero/contents/`, `nero/pan/`, `nero/democ/`, `nero/base/{scene,geom_prior}`, `stack/{tasks,universes}` -> `envs/<task>/`:
  `nero/contents` holds three tasks (tray6, box, box_bookcase) plus shared carry code; the split per task, and where shared
  task code goes, is a naming call for the user (the skill table has `envs/<task>/` only).
- `house/`, `tray_rep/`, `testbeds/`, `constraints/`, `perception_zono/`, `vlm/`, `agentchord_probe/`, `latent_hj/`,
  `bead_rep/`, `wm_audit/`, `data/` (USER: move them): each needs a target row; proposed per tree in the morning report.
- B.1 (config object, results registry) and B.2 (contracts): their schemas are design calls; drafts in the morning report.
