# Add a carry task, or change a task's environment

A carry task is one YAML file: `world_model/v2/envs/<task>/task.yaml`. The loader `world_model/v2/core/task_load.py` reads every
such file into `core.tasks.TASKS` (one `TaskDef` per task, type in `core/task_types.py`). Library code reads TaskDef fields; it
does not name tasks (`tests/fast/test_no_task_literals.py` enforces this).

## 1. Add a task

1. Make `world_model/v2/envs/<task>/task.yaml`. Start with `extends: <closest existing task>` and write only what differs.
   `extends` merges mappings key by key; lists and scalars replace the parent's. `envs/carry_defaults.yaml` holds the shared
   defaults (backend, start support, rows, planners, bounds).
2. Fill the fields the task needs. The loader is strict: an unknown key is an error.

   | Field | What it is |
   |---|---|
   | `kind` | object type: `box`, `tray` or `pot`; it selects the object builder and checks |
   | `world_ref`, `spec_ref` | the world class and the hidden-contents spec, as `module:Name` |
   | `start_support`, `goal_support`, `goal_dxy` | where the object starts and where it must end |
   | `base` | empty for a fixed base, `swerve` when the base drives |
   | `fixed_of` | for a base task: the fixed-base task with the same object |
   | `seed_id` | integer that seeds this task's world draws |
   | `grasp` | `true` if the plan starts with the grasp (the object stands on its support, claws open) |
   | `sets` | named task sets this task belongs to (`proposer`, `contents`, `rule1`, ...) |
   | `planners` | ordered planner list (`closed_chain`, `hpp`), tried in order |
   | `rows`, `U`, `R`, `goal_terms`, `prior` | admission rows and the bounds the checkers use |
   | `scene` | the environment: `supports` (name, type, geom, goal flag, parameters), `draws` (random world ranges, in draw order), `groups` |
   | `prompt` | the VLM wording: `object_name`, `instruction`, `goal_text` (with `src`), `support_aliases`, `base_block` |

3. Every bound and every scene parameter carries `tag` (`MEASURED`, `MODEL`, `ASSUMED` or `USER <date>`) and `src`. A value
   without them does not load. A new `ASSUMED` number goes to the user before any result rests on it (AGENTS.md, bounds rule).
4. The order of `scene.draws` fixes the random numbers of every world. Add new draws at the end; never reorder existing ones.

## 2. Change an environment

Edit the task's YAML: a support's parameters (for example a counter's position or a shelf level's height) under
`scene.supports`, a random range under `scene.draws`, the goal under `goal_support` / `goal_dxy`. A new arrangement of the
existing support types (`counter`, `mirror_counter`, `wall_shelf`, `shelf_unit`) needs no code. A new furniture type needs a
builder in `world_model/v2/backends/scenes/`.

## 3. Check the task

```
python -m world_model.v2.runs.task_check <task>      # or --all
```

It reports, one line each: the YAML loads, the scene builds, the prompts build, the mock plan compiles, and which measured
items are present or missing (the loaded base end-error card for base tasks, the claw calibration, the Run 3 truth classes,
the geometry noise tables). For each missing item it prints the command that produces it. It exits 0 only if the first four
pass.

Then run `tests/fast` and `tests/sim/test_task_conformance_sim.py`.

## 4. What to measure for a new task

| Item | Needed for | Produced by |
|---|---|---|
| loaded base end-error card entry | base tasks: the goal check of any plan with a base move | `python -m world_model.v2.runs.end_error_card all --arms loaded --task <t> --out <dir>` |
| geometry noise tables | geometry mode (measured sets from camera captures) | `python -m world_model.v2.runs.geom_noise_study --task <t> ...`, then `--aggregate` |
| Run 3 truth classes | scoring Run 3 outcomes (without them every world scores `none`) | `runs/carry/grasp_search.py` (box_bookcase and tray6_behind only today) |

A missing item refuses at run time with its name (for example `missing_card`); it is never filled with a default.
