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
| `truth_classes` | Run 3 scoring: `{default_ok: [worlds], base_move: [worlds], tag, src}`, or `null`. The two lists must not share a world. A task without it scores every world `unscored` |
| `mock` | the mock proposer's data: `fixture_dir` (a path under `world_model/v2`; default `proposer/fixtures/geo_boxes_<task>`) and `oracle_premove` (`{tag, src, table: {world: [dx, dy, dyaw]}}`, the pre-grasp base offset per world, or `null`) |

3. Every bound and every scene parameter carries `tag` and `src`. The tag is `MEASURED`, `MODEL`, `ASSUMED` or `USER <date>`
   (any string that starts with `USER`). A value without them does not load; neither do `truth_classes` and
   `mock.oracle_premove` without them. A new `ASSUMED` number goes to the user before any result rests on it (AGENTS.md,
   bounds rule).
4. The order of `scene.draws` fixes the random numbers of every world. Add new draws at the end; never reorder existing ones.
5. Run the task through Run 3 with `python -m world_model.v2.runs.carry.run3_geo --task <task> --out <dir>`. `--task` is
   required (only `--summarize` runs without it) and must be a registered carry task; `--noise` is `clean` (default) or
   `zed2i_lab`.

## 2. Change an environment

Edit the task's YAML: a support's parameters (for example a counter's position or a shelf level's height) under
`scene.supports`, a random range under `scene.draws`, the goal under `goal_support` / `goal_dxy`. A new arrangement of the
existing support types (`counter`, `mirror_counter`, `wall_shelf`, `shelf_unit`) needs no code. A new furniture type needs a
builder in `world_model/v2/backends/scenes/`.

## 3. Check the task

```
python -m world_model.v2.runs.task_check <task>      # or --all (every task of the `proposer` set)
```

It prints one line per item: `<task> <item> PASS | FAIL(<reason>) | MISSING(<item>, <command that produces it>)`. The four
gating items are `yaml` (the file loads and the task is registered), `scene` (the MuJoCo scene of world 0 compiles),
`prompts` (the prompt texts build) and `mock` (the mock fixture plan compiles). The exit code is 0 only if all four pass.
The measured items are reported and never gate the exit code:

| Item | PASS means |
|---|---|
| `end_error_card` | base tasks: a loaded base end-error card entry exists; a fixed-base task prints `n/a` |
| `claw_calib` | the `claw_guard` calibration of the task's base key exists |
| `truth_classes` | the YAML has `truth_classes` (`n/a` for a task without `prompt.goal_text`) |
| `noise_tables` | an error-table key of the task's kind exists (`n/a` for a task without `prompt.goal_text`) |

`noise_tables` reads the bookcase table (`geom_loop.err_table_path`), not the scene table the tray / pot / box tasks use at run
time (`geom_loop.scene_err_table_path`). For a tray, pot or box task it prints MISSING while the scene table holds the keys; check
that table with section 4. The command that MISSING line prints has no `--worlds`, `--seeds` or `--noise`; use the one in section 4.

Then run `tests/fast` and `tests/sim/test_task_conformance_sim.py`.

## 4. What to measure for a new task

| Item | Needed for | Produced by |
|---|---|---|
| loaded base end-error card entry | base tasks: the goal check of any plan with a base move | `python -m world_model.v2.runs.end_error_card all --arms loaded --task <t> --out <dir>` |
| claw calibration | the `claw_guard` probe | `python -m world_model.v2.runs.probe_run calibrate --method claw_guard --tasks <t> --n 20 --out <dir>` |
| geometry noise tables | geometry mode (measured sets from camera captures) | the noise-table step below |
| Run 3 truth classes | scoring Run 3 outcomes (without them every world scores `unscored`) | `python -m world_model.v2.runs.carry.grasp_search --task <t> --worlds 0-49 --out <dir>`, then copy the classes into `truth_classes` by hand; `--task` takes the tasks of the `grasp_search` set (`box_bookcase`, `tray6_behind` today) |

A missing item refuses at run time with its name; it is never filled with a default. A base task without its end-error card
refuses with `missing_card`; a geometry run without an error table refuses with `err_table_missing` (the message names the
file and the noise model); a field missing from the table gives no reading, and the geometry set is rejected as `geometry_missing`.

### Noise-table step

The error of the scene probe is measured per entity and field on the task's own scene, by `runs/geom_noise_study.py`
(CPU, osmesa, no network). Run it for the task, one command per shard if the sweep is split:

```
python -m world_model.v2.runs.geom_noise_study --task <t> --worlds 0:50 --seeds 0,1,2,3 --noise clean,zed2i_lab --out <dir>
```

- `--worlds A:B` is half-open (`A-B` is inclusive); `--shard K/N` takes every N-th world of the range; `--targets a,b` limits
  the entities (default: the entities of the task's scene, mug bodies excluded). `clean` runs seed 0 only. One JSON per
  (task, world, noise, seed) lands in `<dir>/runs/`; a record already there is skipped, so a rerun resumes.
- `--out` is required. The defaults are `--task box_bookcase --worlds 0:1 --seeds 0`, so a command without the flags above
  measures one world.
- Aggregate: `python -m world_model.v2.runs.geom_noise_study --aggregate <dir> [--train A:B]`. It writes
  `<dir>/halfwidth_clean.json`, `<dir>/halfwidth_zed2i_lab.json` and `<dir>/ERRORS_FILL.md` (n, p50, p95, max per key and
  field). The half-width of a key and field is the maximum absolute error over n; the keys are `<kind>:<target>` with `kind`
  from `geom_probe_run.scene_kind(task)` (`tray`, `pot`, `box`). Tasks of one kind are pooled; yaw is in radians in the JSON.
- `geom_loop` reads `halfwidth_<noise>.json` from `core/results.GEOM_NOISE_SCENES` (`geom_loop.scene_err_table_path`), takes the
  keys that start with the task's kind, and resolves `<kind>:<target>` before a plain `<target>` (`geom_probe_run.scene_tables`).
  `run3_geo --err-table` replaces only the bookcase table, not this one.
- A new task of an existing kind changes the pooled half-widths: aggregate the records of every task of that kind together, in
  one folder, and set `GEOM_NOISE_SCENES` to it. A result folder is never edited; write a new one.
