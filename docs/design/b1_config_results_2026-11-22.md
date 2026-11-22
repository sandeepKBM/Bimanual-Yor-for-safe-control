# B.1: one config object and one results registry (design for a ruling, 2026-11-22)

Restructure plan step B.1 (`docs/status/restructure_plan_2026-11-22.md`). Nothing here is built; a file named here that
does not exist yet is a proposed new one. Folders are under `world_model/v2/`.

## What is there today
- 35 `BIMANUAL_*` names in 122 tracked `.py` files (archive and `_snap` excluded). 26 are read with `os.environ.get`, at
  44 places; a few through a module constant (`world_model/v2/house/teleop/fastpath.py` `ENV_FAST`); the rest appear only
  in docstrings, usage lines or `os.environ[...] = ` in run scripts and tests (`BIMANUAL_PLANNER` is set by 17 files, read
  by 4).
- Groups:
  - run selection: `PLANNER`, `PROBE`, `FLMPC_IMPL`, `COFFEE_VARIANT`, `PICK_VETO_MODE`;
  - services and paths: `VLM_SVC`, `NO_NETWORK`, `PLAN_CACHE`, `MU_EFF_FILE`, `GATE_OUT`;
  - house teleop, grasp and filter tuning: `TELEOP_FAST`, `TELEOP_SPLIT`, `GRASP_{FAST,FUSE,LOOK,PLACE}`,
    `FRIC_{COMP,E0,FF}`, `JINT_KI`, `PROPRIO_{ONLY,OPERATOR}`, `ALIGN_CUE`, `GPUSENSE`, `F5_EPS_A`, `FL_RESIDUAL`,
    `GEOM_PROBE`, `PADDLE_M`, `BASE_BACKUP`;
  - legacy switches: `LEGACY_PIN` (read in 4 files), `LEGACY_RULE1_SKIP`, `LEGACY_NO_T4`, `LEGACY_NO_PATH_ROWS`.
- Result paths: 62 dated `results/..._YYYY-MM-DD` literals in 37 files
  (`world_model/v2/tests/fast/dated_paths_baseline.json`); 57 lines under `world_model/v2/` name `nero/results/` or
  `bimanual_data/results`. The cards themselves are in git under `nero/results/` (3154 files).

## Proposal
1. **`core/config.py`**: a frozen dataclass `Config`, one typed field per setting, each with its current default and a tag
   (USER, ASSUMED, MEASURED, MODEL). `config()` builds it once per process: defaults, then the legacy env names, each
   read in this one file and warned about once on use. Code reads `config().planner`, never `os.environ`. Tests set values
   with `config.override(planner="closed_chain")`, a context manager, instead of writing env vars. No new `BIMANUAL_*`
   name (the layout rule).
2. **`core/results.py`**: a registry `name -> (path, kind, tag)`. Writers and readers both go through `results.path(name)`
   or `results.read(name)`. Every dated literal becomes a registry name; `dated_paths_baseline.json` shrinks to empty.
   A run output goes to `/common/users/ss5772/bimanual_data/results/<name>_<YYYY-MM-DD>/`; the registry entry names the
   current one.
3. **Guards**: a fast test fails on any `os.environ` read of a `BIMANUAL_*` name outside `core/config.py` (shrink-only
   baseline, like the layout and dated-path baselines). Each converted reader keeps the goldens SAME.
4. **Order**: config first (one commit per group above), then the registry (one commit per card family). Moving cards out of
   `nero/results/` is a separate later step: copy, checksum, you run the delete, symlink back; never while a running job or
   a frozen tree reads them.

## Needs a ruling
1. The four `LEGACY_*` switches: your 11-19 rule says no legacy env flags. Delete them (and the code paths only they reach),
   or carry them into `Config` as they are?
2. The `house/` and `tray_rep/` tuning flags (about 20): into `Config` now with the rest, or only when those trees move?
3. Cards out of the code tree (`nero/results/` -> `bimanual_data/results/`): as part of B.1, or after B.2?
