# Architecture of the bimanual stack, as built (branch fix-1202, 2026-12-02)

What exists in the code today, where each part lives, and where the code splits from its own contracts. The target and the
migration order are at the end. Paths are under `world_model/v2/` unless given in full. Sources: the 12-02 audit
(`/common/users/ss5772/downloads/bimanual/2026-12-02_codebase_audit/02_architecture.md`) and a read of the code at fix-1202.

## Layers
Imports go down this order only (`tests/fast/layout_rules.json`, enforced by `tests/fast/test_dependency_rules.py`):

| # | Layer | Holds |
|---|---|---|
| 1 | `core/` | types, task table, registry, config, results paths, stats, reply parser, worlds |
| 2 | `robots/` | NERO arm (`robots/nero_arm`: config, limits, clearance, gripper), YOR base (`robots/yor_base`) |
| 3 | `controllers/` | FL-MPC (`controllers/flmpc`, basic FL-MPC for the carry), QP safety, house controllers |
| 4 | `checks/` | pure admission rows: `row.py` (Row, combine), support, payload, collision, motion, tilt, base_tip, rule1/rule4, admit |
| 5 | `backends/`, `perception/`, `vlm_service/` | physics adapters (MuJoCo episodes, sweeps, exact torque, card readers), sensing, the VLM file queue |
| 6 | `envs/` | scene and task environments |
| 7 | `proposer/`, `planners/`, `executor/` | VLM plan proposals and re-asks; closed-chain, scripted, HPP, approach planners; segment execution |
| 8 | `runs/` | entry points, sweeps, goldens |

Same-tier imports exist both ways between `backends` and `perception`, and among `proposer`/`planners`/`executor`. About half of the
internal imports sit inside functions; they hide one 10-module cycle inside `backends/`.

## Core types (one home each)
| Type | Home | Role |
|---|---|---|
| `TaskDef` | `core/task_types.py:42`; table `core/tasks.py` | per-task facts: goals, priors, U/R bounds, rows, shape |
| `Bound`, `ThetaBox`, `WorldSpec`, `Sim`, `TaskSpec`, `GraspSpec` | `core/types.py` | worlds, parameter boxes, tagged bounds |
| `Segment`, `BimanualPlan` | `core/types.py:129,144` | the plan the executor runs |
| `Planner` (Protocol), `PlanRefused` | `core/types.py:194,41` | `plan(ws, task, sim, theta) -> BimanualPlan`; a refusal is an exception, never a fallback |
| `Row`, `combine` | `checks/row.py` | one admission row; `combine` -> `Verdict` (a missing row blocks admission, USER 2026-12-02) |
| `Verdict` | `core/types.py:152` | admit, guarantee (`proof` / `sampled` / `refuted` / `missing`), margins, assumptions |
| `Config` | `core/config.py:44` | every setting; no code reads a `BIMANUAL_*` variable itself |
| `Episode` (ABC) | `core/contracts.py:19`; `backends/carry/carry.py` `CarryEpisode` | the simulated run |
| registry | `core/registry.py` | `PLANNERS` (scripted, closed_chain, hpp), `PLANNER_MODULES`, lazy component strings |
| reply parser | `core/reply_json.py` | the last top-level JSON object; a reply cut at the token cap is no answer |

## The carry flow (geometry-mode run)
1. Entry: `runs/carry/run3_geo.py` `job` -> `runs/carry/geom_loop.py` `run_world_geo`.
2. Propose: `proposer/propose.py` `propose` / `reask_rejected` / `geo_request`; backend from `make_backend`.
3. Compile: `proposer/compile.py` `compile_plan`; a planner refusal becomes `PlanRejected("planner")` with the refusal as its cause, so
   the run ends as `planner_refused` / `grasp_unreachable`, never `proposer_error` (USER 2026-11-28).
4. Plan: `planners/closed_chain.py` `plan_for` (default planner, USER 2026-11-23); `scripted` reproduces old runs; `hpp`
   (`planners/hpp_planner.py` `HPPPlanner`) plans whole-body and is run through `executor.run_segments`.
5. Admission rows: `backends/grasp_rows.py` `pre_records`, `checks/admit.py` `admit`, the row modules in `checks/`; each row says its
   guarantee: exact under its model = `proof`, checked at path samples only = `sampled` with n (USER 2026-12-02).
6. Episode: `backends/carry/carry.py` `CarryEpisode` (closed_chain or scripted only; `carry_planner()` refuses other planners).
7. Execute: `executor/executor.py` `run_segments(plan: BimanualPlan)`.
8. Control: the basic FL-MPC in `controllers/flmpc` (`ctl.tau(d)`); torque limit `config.tau_limit()`.
9. Record: `runs/eval/schema.py` `build_record` (only the eval harness uses it today).

## Where the code splits from its contracts
- Two `run_segments`: `executor/executor.py:712` and `backends/carry/carry.py` (different signatures; the eval harness calls the second).
- Records: `geom_loop.py` builds its own record dict; about 175 run scripts write their own JSON; two runs call `core.results.finish_run_dir`.
- Task facts: each carry task is `envs/<task>/task.yaml` (loaded into `TaskDef`); task sets are TaskDef fields (`sets`, `fixed_of`, `seed_id`,
  `grasp`). Literal task and support names left in library code are listed, with counts that may only fall, in `tests/fast/test_no_task_literals.py`.
- `core.types` Protocols `Skill`, `Checker`, `Executor` have no implementations.
- HPP: registered as a planner (2026-12-02); its problem build reaches `backends/` through registry strings; the server
  (`planners/hpp/server.py`, about 1000 lines) runs in another conda env.
- House (about 48k lines) runs the stock YOR Piper rig beside this stack: see `house_attach_2026-12-02.md`.

## Target and order
Target: the eight core types above are the only cross-layer contracts; every planner is in the registry; every run writes one
record shape; every task fact is in the task's YAML. Steps, smallest first, each guarded by `tests/fast` and `runs.goldens --check`:
1. One `run_segments` (the executor's); the carry one becomes a thin adapter.
2. One record writer (`build_record` + `finish_run_dir`) for `geom_loop`, then the other live runs.
3. The literal task names in the no-task-literals list go to zero.
4. Remove the unused Protocols or give them their implementations.
5. House attach steps (separate doc).
