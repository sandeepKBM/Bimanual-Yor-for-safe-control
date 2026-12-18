"""runs/base_smoke.py -- smokes of the swerve base (SIMULATION ONLY, CPU).

  python -m world_model.v2.runs.base_smoke nl       # (a) no load: rest drift, turn 180 deg, drive 0.5 m
  python -m world_model.v2.runs.base_smoke light|heavy [seed] [--task box_stand] [--cmd X] [--g0 [--video out.mp4]]   # G0: loaded route R1 + monitor
      --task box_stand = the box of task box_stand (core/tasks.py); light = prior low end, heavy = heaviest of 40 e2e seeds
"""
from __future__ import annotations

import json
import os
import sys

import world_model.v2.core.base_box as BX
from world_model.v2.envs.table_behind.base_episode import run_loaded, smoke_noload
from world_model.v2.envs.table_behind.worlds import heaviest_seed, task_world


DZ = float(os.environ.get("SMOKE_DZ", "0.02"))     # lift height [m] before the turn

def _opt(name, default=None):
    """pop `--name value` from sys.argv"""
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


if __name__ == "__main__":
    CMD_S = _opt("--cmd")                              # base command x of core/base_box.box_of (any float, required; the card grid is BX.CARD_GRID)
    if CMD_S is None:
        sys.exit("base_smoke: --cmd X is required (a base command; card grid: %s)" % (BX.CARD_GRID,))
    CMD = float(CMD_S)
    TASK = _opt("--task", "box_stand")
    G0 = "--g0" in sys.argv
    if G0:
        sys.argv.remove("--g0")
    VIDEO = _opt("--video")
    which = sys.argv[1] if len(sys.argv) > 1 else "nl"
    if which == "nl":
        print(json.dumps(smoke_noload(BX.box_of(CMD), dz=DZ), indent=1, default=float))
    elif which == "seeds":
        print(heaviest_seed(task=TASK))
    elif which in ("light", "heavy", "heavy_still", "light_still", "heavy_fixed", "light_fixed"):
        kind = which.split("_")[0]
        mode = which.split("_")[1] if "_" in which else "turn"
        w = task_world(TASK, None if kind == "light" else (int(sys.argv[2]) if len(sys.argv) > 2 else heaviest_seed(task=TASK)[1]))
        print(json.dumps(run_loaded(w, BX.box_of(CMD), base=("fixed" if mode == "fixed" else "swerve"), turn=(mode == "turn"), dz=DZ, g0=G0, video=VIDEO), indent=1, default=float))
