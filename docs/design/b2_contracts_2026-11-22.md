# B.2: contracts, one route module, the scene split (2026-11-22)

Restructure plan step B.2 (`docs/status/restructure_plan_2026-11-22.md`), with the user's 11-22 rulings (`docs/status/decisions.md`):
the layer order stays core, robots, controllers, checks, backends (+ perception, vlm_service), envs, proposer/planners/executor,
runs (+ data); a scene file that the physics imports splits into a physics-free spec (`core/worlds/`) and a MuJoCo builder
(`backends/`). Folders are under `world_model/v2/`.

## Contracts (`core/contracts.py`)
Base classes for what the implementations already share; `tests/fast/test_contracts.py` checks each listed implementation
subclasses its base.

| Contract | Methods | Implementations |
|---|---|---|
| `Episode` | `snapshot`, `restore`, `reset_track`, `tcp`, `weld`, `claw_wrench`, `in_R` | `nero/contents/carry.CarryEpisode`, `nero/pan/segments.Episode` |
| `BaseDriver` | `reset`, `start_route`, `finished`, `abort` | `robots/yor_base/drive.BaseDriver` (and `envs/table_behind/base_episode.BaseDrive`) |
| `Controller` | `tau(d)` | carry `TwoCtl` / `LeverCtl` / `CoopImpCtl`; house `Ctl` / `Ctl2` / `ArmCtl` / `FFArmCtl` / `ZonoCtl` |
| `MPC` | `step(model, data, ...)` | `controllers/flmpc` `FLMPC`, `FLMPCBasic` |

- `World` (scene object list with fixed ids, types, measured boxes) comes with the scene split: each spec in `core/worlds/` is a
  `World`. Today the world dataclasses (`scenes.TrayWorld`, `BoxWorld`, `PotWorld`, `CoffeeWorld`, `GeomWorld`, house `World`)
  share no method.
- `Card`: the results registry (B.1 part 2) gives each card one name; one reader replaces the 7 card readers (B.4).
- `Skill`: `stack/skills/catalog.SkillCard` stays the skill record.
- The role-to-geometry binding check already exists (`world_model/v2/backends/geom_bind.py`, commit 780bc0a: a mismatch refuses).

## One route module (`core/route.py`)
The base-route geometry, pure (no physics; shared by the planner and the driver, so it sits in `core/`): `normalize_route`, `route_to_segments`, `nominal_end`, `route_end`, `route_start`,
`route_poses` (with `STEP_M`, `STEP_DEG`) and `turn_line_turn` (the body of `nero/contents/assumed_sweep.cell_route`).
`world_model/v2/backends/base_route.py` and `robots/yor_base/drive.py` import these names (same function objects; every caller unchanged).
Stays where it is: `planners/base_route.continuation_route` (uses the planner limits `MAX_LINE_M`, `MAX_SEGMENTS`, which the
robot card names by file and line), `runs/end_error_card.cell_route` (calls the planner), `runs/end_error_card.random_routes`
(the card's own draw), `house/tamp/spec_zono.route_poses` (a polyline, not a base route).
`nominal_end` (numpy) and `route_end` (math) compute the same pose by two code paths; both stay, so no recorded number moves.

## Scene split, then the moves
1. Per scene module: the dataclass fields, ids, sizes and draws go to `core/worlds/<scene>.py`; the MJCF/MjSpec building goes to
   `backends/scenes/<scene>.py`; the old module re-exports both until its importers move. Order by importers (placement survey):
   `world_model/v2/backends/scenes/contents.py` + `world_model/v2/backends/scenes/base_scene.py` + `world_model/v2/backends/scenes/pan.py` (one commit: they import each other),
   `world_model/v2/backends/tray_rep/env.py`, `world_model/v2/backends/testbeds/b_tray_ball/tray_env.py`, `world_model/v2/backends/house/build.py`, `world_model/v2/backends/house/teleop/scene.py`, `data/contents.py`.
2. Then the episodes and physics rows go down to `backends/` (carry, probe, envelope, nyu_hold, the adapters), the task
   definitions and fixtures to `envs/<task>/`, the per-world run scripts to `runs/`.
3. Every commit: goldens identical (or the request-hash-only rewrite with a field diff of 0), fast tier green, the affected test
   files on the cluster identical to the tree before the moves.
