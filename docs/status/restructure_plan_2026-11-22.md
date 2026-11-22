# Plan: restructure the bimanual code, then retire L1-L3 for a base FL-MPC (USER 11-22)

**Status: PARKED.** USER 11-22: "put it in the side ... implement after we restarted cdx-agent". Nothing below starts until
cdx-agent has been updated and restarted. On approval, the owner only copies this file to
`docs/status/restructure_plan_2026-11-22.md` and adds a pointer in `docs/status/goals_2026-11-22.md`. The layout hook also waits.

## Context
- USER 11-22: "pause our development ... focus on getting our test environments, sandboxes, code structure, APIs, class
  structures better"; "retire this L1 to 3 system"; FL-MPC "tracks and tunes and controls stuff"; "our constraints sit inside
  like nero folder isn't it for the arm".
- Today's bugs came from structure: a copied route sequencer (`nero/base/smoke.py`), a role-to-geom map with no check
  (`adapters/geom_world.py:292-301`, the Run 3b grasp failure in 9 of 10 worlds), and a harness episode with no base monitor.
- Facts from three read-only maps (11-22, tree `yorend`):
  - **Packages:** `nero/` (the arm by name) also holds the YOR base (`nero/base/`), all task code (`nero/contents/`, 38 modules,
    16k lines), pan/democ tasks, run scripts and measured cards (`nero/results/`).
  - **Cycles:** a 30+ file import cycle between `adapters/` (74 edges into `nero/contents`) and `nero/contents/` (54 edges
    back), with `nero/base/{drive,smoke,geom_prior}`; smaller cycles in `stack/planners`, `stack/proposer/schema` <->
    `stack/skills/catalog`. `stack/universes`, `stack/proposer`, `stack/eval` import `nero/`. 29 recorded dependency exceptions.
  - **Duplicates:** 2 episode classes (`carry.py:242`, `pan/segments.py:360`); about 12 world/scene builders; 4 IK wrappers
    (`nero/ik.py`, `democ/kin.py`, `pan/skills/kin.py`, `stack/kin/srs_ik.py`); 7 card readers; 2 `pick_level`; 4 level
    tables; 5 route helpers (`drive.route_to_segments`, `base_route.route_poses/route_end`, two `cell_route`, `random_routes`).
  - **Hidden contracts:** start_support -> counter fields; `FIXED_OF`; level names -> card keys; card writer path = reader
    path only by comment; dated card paths hard-coded in about 20 places.
  - **Tests:** 234 files, one pytest per file, 48 in parallel on one cluster node, about 25 min wall, 14.8k s summed; 44 red
    (mostly `house/`). Slowest files 1527 s / 1195 s / 878 s. 3 conftest files; no shared sandbox worlds.
  - **Flags:** 35 `BIMANUAL_*` variables, most read at import time as module constants; no central config.
  - **Levels:** L1-L3 are a closed key in about 10 places (`smoke.LEVELS`, `drive.run`, `base_route` card keys and
    `route_duration`, `closed_chain` `WaypointPlan.base`, `compile_plan(level=)`, `robot_card`, `base_tip_model.accels/
    pick_level`, `base_envelope.pick_level`, `rule1_contents.base_stop_card`, `executor` resume, `eval/demo_runner`). Every
    base row reads one `Accel` box from `base_tip_model.accels(level)` (`adapters/base_tip_model.py:140`). No base MPC exists;
    `flmpc/basic.py` is arm-only (torque box + joint speed rows, DT 0.005 s). Closed-form a_max exists only for tip
    (`stack/checks/base_tip.py:126 a_tip`); torque, claw and open-content rows are pass/fail and need inverses.

## Part A: guards (first)
1. **Layout hook** (USER "yes add the hook"): `/common/users/ss5772/bimanual/.claude/hooks/layout_guard.py`, PreToolUse on
   `Write`, merged into `/common/users/ss5772/bimanual/.claude/settings.local.json` (keep `permissions`, `skillOverrides`).
   - Acts only on a NEW file under `world_model/v2/` of the main checkout or any `.claude/worktrees/<name>/`.
   - Allowed prefixes = the bimanual-layout skill table. Else deny with the target row; `nero/results/` -> "results go to
     bimanual_data/results/".
   - Pipe-tests: new file in `nero/contents/` deny; new in `checks/` allow; existing file allow; outside repo allow. `jq -e`
     on the settings. One denied dummy Write to prove it fires.
2. **Layout test** `tests/fast/test_layout.py`: fails on any file outside the table (catches Bash-created files).
3. **Dependency test** extended to the layers: an import may only go down core -> robots -> control -> checks -> backends ->
   envs -> proposer/planners/executor -> runs. Exceptions file may only shrink (today's rule kept).
4. **No dated paths**: a fast test fails on a `results/...20YY-MM-DD` literal outside `core/results.py`.

## Part B: restructure (one package per commit, re-export shim at the old path until its last caller moves)
0. **Baseline:** land or park the open work first (yorend segment end, fm failure_modes wave 1; both uncommitted). Record
   goldens on the base commit: fast-test results, plus 4 sim smokes with fixed seeds (one carry episode, one base route, one
   row evaluation on a fixed world, one Run 3 mock world). Every later commit must reproduce them exactly.
1. **Config and results registry** (`core/config.py`, `core/results.py`): one config dataclass loaded once; the env flags are
   read only there (warning on use) until their last reader goes. Every card has one registry name; writer and readers use it.
   Cards move to `/common/users/ss5772/bimanual_data/results/` (copy, checksum, the user runs the delete, symlink back), only
   when no running job or frozen tree uses them.
2. **Contracts** (`core/`): base classes `World` (scene object list with fixed ids, types, measured boxes), `Episode`,
   `Driver`, `Controller`, `Card`, `Skill`; `Row` stays (`stack/checks/row.py`). One route module replaces the 5 route helpers.
   The role-to-geom binding is checked; a mismatch refuses.
2b. **Run recorder (Foxglove):** one recorder behind the `Episode` contract writes one `.mcap` file per sim run: scene boxes,
   robot link poses (frame transforms), base path planned vs driven, joint torques, base speed and acceleration against the
   card bounds, claw force, checker row verdicts, flags, proposer requests and refusals, on one timeline. Opened in the free open-source
   Foxglove Studio from GitHub (or its fork Lichtblick); no paid or cloud features. Offline files only. Writer in `backends/`, files under `/common/users/ss5772/bimanual_data/results/`.
3. **Moves, bottom up:** `robots/nero_arm/` (config, ik + srs_ik as the one IK, gripper, nyu_gripper, urdf_fk, clearance),
   `robots/yor_base/` (swerve, drive, monitors), `controllers/` (flmpc), `checks/` (stack/checks + kinds), `backends/` (adapters
   physics rows), `envs/<task>/` (box_bookcase first: scene, task def from `stack/tasks.py`, geom binding, prompts, fixtures;
   then tray6, box, pan, democ, coffee), `proposer/`, `planners/`, `executor/`, `runs/` (sweeps, card measurements, smoke
   harness, run3_geo, demo_runner). Breaking the adapters <-> nero/contents cycle is the main work: shared pieces move down.
4. **Unify duplicates:** one Episode (carry and pan behind the base class), one World builder per task, one card reader.
5. **Test tiers:** `tests/fast` (pure, whole tier in minutes, runs before every commit), `tests/sim` (workstation, sandbox
   worlds from `envs/<task>/fixtures`), `tests/cluster` (the gates over about 200 s). Tests read fixtures, never live results.
6. **Docs:** AGENTS.md and docs/README to the new layout; drop DRAFT from the bimanual-layout skill; trim stale docs.

## Part C: retire L1-L3 (after Part B; design rulings needed first)
- `controllers/base_mpc.py`: acceleration-planning MPC on the base (x, y, yaw double integrator, rate 200 Hz like the arms), with
  the steer alignment as a constraint and an acceleration bound a_max(state, contents set) = min over the constraint rows.
- Needed inverses: torque, claw_dynamic and open_content rows give a_max in closed form (tip already has `a_tip`).
- The checker certifies the bound function over the prior box (sampled or proof, named), not the MPC; one MEASURED card of
  achieved vs commanded acceleration replaces the per-level cards (peaks are about 3x the command today).
- Replace the level key in the about 10 places listed above; stop rows use the MPC's bound; prompt and robot card lose the
  level text.

## Verification
- Every commit: fast tier green and identical goldens (numbers equal, not only pass).
- End of each Part: the full cluster suite against the last list; the 4 sim goldens; dependency and layout tests.
- Part C: re-drive the 26 runs of 11-22 and the Run 3 mock worlds; tip/claw rows vs measured runs.

## Open questions for the user (asked at restart)
- Folder names in the bimanual-layout skill (DRAFT).
- Scope: `house/`, `tray_rep/`, `testbeds/`, `constraints/`, `perception_zono/`, `vlm/`, `agentchord_probe/`, `latent_hj/`,
  `bead_rep/`, `wm_audit/`, `data/`: move into the layout, or keep as a frozen `legacy/` tree.
- What lands before the restructure: the yorend segment end, fm wave 1, the geom_world binding check.
- Part C design: the MPC bound certified by the checker; the achieved-vs-commanded card.
