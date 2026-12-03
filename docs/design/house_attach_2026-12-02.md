# How the house stack attaches to the current architecture (design, 2026-12-02)

House stays in scope (USER 2026-12-02: "house still in scope design and give me how it will be cleanly attached along with the proper
current architecture designs"). This doc says what house is today and the steps that attach it to the stack in
`architecture_2026-12-02.md`. Nothing here is built yet. Paths are under `world_model/v2/`.

## What house is today
- About 48k lines of real code under the layer folders (`backends/house` 19.3k, `runs/house` 12.8k, `perception/house` 5.2k,
  `planners/house` 4.2k, `controllers/house` 2.8k, `executor/house` 2.8k, `proposer/house` 2.5k, `checks/house`, `core/house`,
  `envs/house`), plus about 7k lines of old-path shims in `house/` (the shims stay, USER 2026-12-02).
- Robot: the stock YOR rig with Piper 6-DoF arms (`backends/house/build.py:29` loads `scenes/yor_robot_derived.mjcf`), not NERO.
- It runs beside the carry stack with its own copies of: task tables (`envs/house/scenarios`, `flagship`), planners
  (`planners/house/{tamp,mppi,pick}`), an admission function (`planners/house/tamp/rh/api.py:10` `admit()`), executors
  (`executor/house/{tamp,pick,gatekeeper}`), a controller torque law (`controllers/house/fl_ctl.py`), a scene builder
  (`backends/house/build.py`), camera rigs, a VLM path (`proposer/house/lang`), and ad hoc JSON records.
- Tests live in the shim folders (`house/*/tests/`, about 30 files), not in `tests/`.

## Attachment points
| # | House part | Attaches to | Change |
|---|---|---|---|
| 1 | Piper arms on YOR | `robots/` | a robot profile `robots/yor_piper/` (limits from the unmodified YOR model, tagged) beside `robots/nero_arm/`; `TaskDef` names its robot |
| 2 | scenarios, flagship tasks | `core/tasks.py` `TaskDef` | house tasks as `TaskDef` rows (goals, priors, bounds, rows); `envs/house` reads them |
| 3 | tamp, mppi, pick planners | `core/registry.py` `PLANNERS` | each registered under its name with the `Planner` protocol (`plan(ws, task, sim, theta) -> BimanualPlan`) |
| 4 | tamp `admit()` | `checks/admit.py` + `checks/row.py` | house rows become `Row`s; one `combine`, one `Verdict`, the same guarantee labels and missing-row rule |
| 5 | house executors | `executor/executor.py` | house phases (gatekeeper, pick, tamp steps) as phases `run_segments` knows; no second executor |
| 6 | `fl_ctl.tau` | `controllers/` | one controller interface (`tau(d)`); the house law registered as a controller, limits from its robot profile |
| 7 | camera rigs | `perception/cameras.py` | one camera module (USER 2026-12-02 "Both, one model"): YOR navigation ZED (MODEL, `YOR/robot/zed_pub_node.py`) and one proposed head ZED (ASSUMED); wrist cameras from the YOR model |
| 8 | `proposer/house/lang` | `proposer/propose.py` | a `make_backend` backend and the shared reply parser (`core/reply_json.py`) |
| 9 | JSON records | `runs/eval/schema.build_record` + `core.results.finish_run_dir` | one record shape |
| 10 | tests in shim folders | `tests/fast`, `tests/sim` | moved in one planned move commit when the user lifts the shim hold |

## Order (smallest first) and guards
1. Step 7 (camera module): in progress on fix-1202. Guard: `tests/fast/test_cameras.py`; house perception results change.
2. Step 1 (robot profile) and step 2 (TaskDef rows). Guard: `tests/fast`, the house fast tests (`test_house_pick_planner`,
   `test_zono_rows`, `test_ocs`, `test_teleop_unit`, `test_gate_lib`).
3. Step 3 (registry) and step 8 (proposer backend). Guard: as above plus `tests/sim/test_house_tamp_planner.py`.
4. Step 4 (rows and `combine`): changes house admission verdicts (missing rows now block). Needs a before/after table on the same
   worlds; a user ruling before it lands.
5. Steps 5 and 6 (executor phases, controller interface). Guard: house sim tests and a house demo run, same seeds, before/after.
6. Step 9 (records), then step 10 (tests move) when the user asks to touch the shims.

## Needs a ruling
- Step 4: house verdicts move to the shared rules (missing row blocks, sampled labels).
- Whether house keeps the Piper arms or moves to NERO (the carry robot).
