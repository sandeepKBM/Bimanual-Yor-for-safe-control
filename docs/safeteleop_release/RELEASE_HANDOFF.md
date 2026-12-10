# SafeTeleop release handoff (2026-11-24)

This file tells the next person how to get, install, start and check the SafeTeleop release. It runs only in simulation. The
"server" is a local process on one machine. It is not a hosted application. The package is source code, not an executable.

## 1. Where things are

| Item | Location |
|---|---|
| Code | repo `bimanual`, branch `feature/safeteleop-release`, tag `safeteleop-release-2026-11-24` (both local, not pushed) |
| Previous snapshot | tag `safeteleop-beta-2026-11-12` = `0fe88a5`, branch `feature/safeteleop-beta` (unchanged) |
| Worktree used for the work | `/common/users/ss5772/bimanual/.claude/worktrees/safeteleop-beta` |
| Release documents | `docs/safeteleop_release/` (this folder) |
| Validation results | `/common/users/ss5772/bimanual_data/results/safeteleop_*_2026-11-24/` (index: `VALIDATION_RESULTS.md`) |
| Package | `/common/users/ss5772/downloads/bimanual/2026-11-24_safeteleop_release/` (section 6) |
| Robot model | submodule `YOR` at `2cc6dd2` (github.com/YOR-robot/YOR, unmodified) |

## 2. Requirements

- Linux with an NVIDIA GPU and EGL for rendering (`MUJOCO_GL=egl`). Without a GPU, `MUJOCO_GL=osmesa` works, at about 1 to 10
  rendered frames per second.
- Python 3.12. Tested only in the conda environment `mujoco_ur5e`
  (`/common/users/ss5772/miniforge3/envs/mujoco_ur5e`). A fresh install was not tested.
- Packages the server needs, at the pinned versions of `requirements.txt`: `mujoco==3.9.0`, `numpy==2.4.3`, `scipy==1.17.1`,
  `numba==0.66.0`, `aiohttp==3.13.3`, `Pillow==12.3.0`, `opencv-python==4.13.0.92`.
- For the screenshot and recording tool only: Google Chrome (`/usr/bin/google-chrome`). With `ffmpeg` on the PATH the video is
  re-encoded to H.264; without it the tool keeps OpenCV's `mp4v` file.
- House data (not in git, about 3.2 GB): the MolmoSpaces assets at `data/molmospaces/assets` (ProcTHOR house shard and THOR
  object meshes). The runs on rlab1 and rlab3 used this set of folders from `/data/local/ss5772/molmospaces` (westeros):
  `assets office lang pick teleop flagship nav_cache meta src`. The smallest set that is enough was not determined.

## 3. Install

```bash
git -C /common/users/ss5772/bimanual worktree add ../st_release safeteleop-release-2026-11-24   # or unpack the package (section 6)
cd ../st_release
git submodule update --init YOR                                  # YOR at 2cc6dd2
ln -s /data/local/ss5772/molmospaces data/molmospaces            # or copy the folders listed in section 2
```

## 4. Start the server

Carry task (tray with a cup of beads):

```bash
cd <source folder>
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> \
  /common/users/ss5772/miniforge3/envs/mujoco_ur5e/bin/python -m world_model.v2.runs.house.teleop.web.server \
  --scene h5 --task carry --shield --people off --fps 30 --port 8765
```

Assisted picking: use `--task pick` instead of `--task carry`. The pick planner defaults to `--pick-planner rule
--pick-backend mock` (offline). Do not use `--pick-backend live` without the owner's approval: it calls a live model service.

The server prints a URL with an access token. From a laptop: `ssh -L 8765:localhost:8765 <server host>`, then open that URL.
Press Enter (or pad Start) to arm. Press `/` or the "Controls (?)" button for the full key list.

Expected start-up: the server prints its URL within a few seconds. The page then shows "DISARMED - press Enter (or pad Start)
to start" and the start card. An episode reset rebuilds the scene; that takes about 10 to 26 s on the hosts measured here.

## 5. Check it

Unit tests (CPU, about 2.5 minutes):

```bash
MUJOCO_GL=osmesa python -m pytest -q world_model/v2/house/pick/tests world_model/v2/house/teleop/tests \
  world_model/v2/tests/fast/test_{inputs,tuck,episode,pick_link,render_link,static_ui,browser_capture,validate_harness,viz_magnitude,state_machine,teleop_unit,assign,propose_geometry,veto_probe}.py \
  world_model/v2/tests/sim/test_{close_settle,session_cancel,session_protocol}.py
```

Expected: all pass (169 at commit `eee67d5` of branch `feature/safeteleop-release`, 138 s on westeros).

Scripted validation (starts its own servers on ports 8850 and up; GPU recommended, about 15 to 25 minutes):

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> python -m world_model.v2.runs.house.teleop.validate.run_validation \
  --port-base 8850 --out <dir> --fps 30 --wall-factor 20
```

Expected: 21 of 21 pass. Results: `<dir>/summary.md` and `<dir>/results.jsonl`. On a loaded or CPU-only host, raise
`--wall-factor` (40 on CPU).

10-minute soak (start a server first, as in section 4, on port 8890):

```bash
python -m world_model.v2.runs.house.teleop.validate.soak --port 8890 --token <token> --out <dir> --minutes 10 --server-pid <pid>
```

Screenshots and recordings (a server must be running; Chrome needs `--no-sandbox` in some environments):

```bash
python -m world_model.v2.runs.house.teleop.validate.browser_capture --port 8765 --token <token> --out <dir> --shots --no-sandbox
python -m world_model.v2.runs.house.teleop.validate.browser_capture --port 8765 --token <token> --out <dir> --record carry --no-sandbox
```

On a Slurm node, copy the source and the house data to the node's local disk first. The scripts used for this release are in
`/common/users/ss5772/bimanual_data/results/safeteleop_slurm_2026-11-24/run_node*.sh`.

## 6. Package

Folder: `/common/users/ss5772/downloads/bimanual/2026-11-24_safeteleop_release/`, with `MANIFEST.sha256`.

| File | Content |
|---|---|
| `01_safeteleop_release_src.tar.gz` | `git archive` of tag `safeteleop-release-2026-11-24` (source and these documents) |
| `02_YOR_2cc6dd2.tar.gz` | `git archive` of the YOR submodule at `2cc6dd2` (unpack into `YOR/`) |
| `03_screenshots/` | carry and pick screenshots (headless Chrome, scripted input) |
| `04_carry.mp4`, `05_pick.mp4` | screen recordings of the carry and the assisted-pick workflows (scripted input) |
| `MANIFEST.sha256` | SHA-256 of every file |

The house data is not in the package (section 2).

## 7. Open items for the next person

The known issues are in `RELEASE_NOTES.md`. The ones that most affect an operator:

1. Episode reset stalls the page for 10 to 26 s (`VALIDATION_RESULTS.md`, section 4).
2. The picture-in-picture inset can cover a proposal box in the pick scene.
3. A box marked "feasible" can still fail planning with `UNREACHABLE`.
4. Speed is below the Beta handoff figures (RTF 0.34 at best here, against 0.77).

Display constants that are ASSUMED (display choices, not safety bounds) and not yet reviewed by the user: `VIZ_TAU 0.20 s`,
`VIZ_DRAW_MIN 0.02`, `ARM_ARROW_SCALE 4`, `LIFT_ARROW_SCALE 4`, `LIFT_ARROW_Z0 0.9`, `ARC_RADIUS 0.55` (6 segments), arrow shaft
radius and alpha 0.012 / 0.45 (requested) and 0.030 / 0.95 (permitted). See `VISUALIZATION_DESIGN.md`.

## 8. Safety rule for anyone who continues this work

This release drives a simulated robot only. Do not connect it, or any tool started from it, to a real robot, arm, gripper or
motor, or to a live remote service, without the owner's explicit approval in the current session.
