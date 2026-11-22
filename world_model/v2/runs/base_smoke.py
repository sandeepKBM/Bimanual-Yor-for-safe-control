"""runs/base_smoke.py -- smokes of the swerve base (SIMULATION ONLY, CPU).

  python -m world_model.v2.runs.base_smoke nl       # (a) no load: rest drift, turn 180 deg, drive 0.5 m
  python -m world_model.v2.runs.base_smoke light|heavy [seed] [--task tray6|box] [--level L1|L2|L3] [--g0 [--video out.mp4]]   # G0: loaded route R1 + monitor
      --task box = the crate of task box_behind (BoxWorld(shelf=False), stack/tasks.py); light = prior low end, heavy = heaviest of 40 e2e seeds
  python -m world_model.v2.runs.base_smoke loaded   # (b) tray6 welded, lifted 2 cm, base turns 180 deg  (+ (c) fixed-vs-floating hold comparison)
"""
from __future__ import annotations

import json
import os
import sys

from world_model.v2.envs.table_behind.base_episode import LEVELS, run_loaded, smoke_noload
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
    LEVEL = _opt("--level", "L1")                      # {L1, L2, L3}; default L1 = today's limits
    TASK = _opt("--task", "tray6")                     # tray6 | box
    assert LEVEL in LEVELS, LEVEL
    G0 = "--g0" in sys.argv
    if G0:
        sys.argv.remove("--g0")
    VIDEO = _opt("--video")
    which = sys.argv[1] if len(sys.argv) > 1 else "nl"
    if which == "nl":
        print(json.dumps(smoke_noload(DZ), indent=1, default=float))
    elif which == "seeds":
        print(heaviest_seed(task=TASK))
    elif which in ("light", "heavy", "heavy_still", "light_still", "heavy_fixed", "light_fixed"):
        kind = which.split("_")[0]
        mode = which.split("_")[1] if "_" in which else "turn"
        w = task_world(TASK, None if kind == "light" else (int(sys.argv[2]) if len(sys.argv) > 2 else heaviest_seed(task=TASK)[1]))
        print(json.dumps(run_loaded(w, base=("fixed" if mode == "fixed" else "swerve"), turn=(mode == "turn"), dz=DZ, level=LEVEL, g0=G0, video=VIDEO), indent=1, default=float))
