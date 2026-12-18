"""runs/ac_grasp_variants.py -- one scripted box_stand run (run3_geo, mock:geo:oracle, the fixed scene, world 2) whose plan's grasp choices are changed, to see what HPP does with them (actor-critic, 2026-12-15).
SIMULATION ONLY, no model call.  The mock oracle's plan is the same as the scripted run's except the named field(s).

  run    --variant {base,a,b,c,d} --seed S --out DIR
         base  the oracle's plan as it is (side same, roll null, no pre-grasp route)
         a     side swap, roll null                       b  side same, roll 0                  c  side same, roll 180
         d     a pre-grasp route (tucked arms) that ends D_LEFT_M to the robot's LEFT (+y of its start frame) of the oracle's grasp base (the base HPP solved for the base plan:
               ORACLE_GRASP_BASE, MEASURED in /data/local/ss5772/box_stand_work/acint2_scripted/out/hpp/box_stand_w02_clean/solution.json, seed 0)
  collect DIR...   one line per run directory: the outcome, the refusal, the HPP seed / solve times / solved tilts / the grasp base pose
The HPP problem seed is --seed (planners/hpp_planner.run retries a no_path refusal with the next seeds, SEED_TRIES; the solution.json "seed" says which one won).
PYTHONPATH=. python -m world_model.v2.runs.ac_grasp_variants run --variant a --seed 0 --out DIR"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

D_LEFT_M = 0.10                                                                     # ASSUMED (coordinator 2026-12-15 "0.1 m left of the oracle's grasp base")
ORACLE_GRASP_BASE = (-0.00782233111741435, -0.21801904748865034, 0.004485989898672409)   # MEASURED (world 2, seed 0, the scripted oracle plan, x y yaw of the base rotation centre)
START_BASE = (0.0, -0.20955, 0.0)                                                    # the scene's start base pose (problem.start_base_pose)
FIELDS = {"base": {}, "a": dict(side="swap"), "b": dict(roll_deg=0), "c": dict(roll_deg=180), "d": {}}


def _patch(variant, seed):
    from world_model.v2.proposer import mock as MK
    from world_model.v2.runs.carry import geom_loop as GL
    real = MK.oracle_plan

    def oracle_plan(*a, **k):
        d = real(*a, **k)
        d = copy.deepcopy(d)
        g = next(st for st in d["steps"] if st["skill"] == "grasp")
        g["args"] = dict(g["args"], **FIELDS[variant])
        return d
    MK.oracle_plan = oracle_plan
    if variant == "d":                                                              # the mock's own premove: a tucked pre-grasp route to this offset from the START pose, the carry route re-aimed from it
        MK.ORACLE_PREMOVE[2] = (ORACLE_GRASP_BASE[0] - START_BASE[0], ORACLE_GRASP_BASE[1] + D_LEFT_M - START_BASE[1], float(__import__("math").degrees(ORACLE_GRASP_BASE[2] - START_BASE[2])))
    real_opts = GL._Run.hpp_opts

    def hpp_opts(self):
        return dict(real_opts(self), seed=int(seed))
    GL._Run.hpp_opts = hpp_opts


def run(a):
    _patch(a.variant, a.seed)
    from world_model.v2.runs.carry import run3_geo as R3
    return R3.main(["--task", "box_stand", "--spec", "mock:geo:oracle", "--noise", "clean", "--worlds", "2", "--nominal", "--out", a.out,
                    "--cause", f"ac-int-1215: grasp fields into HPP, variant {a.variant}, HPP seed {a.seed}"])


def collect(dirs):
    for d in dirs:
        d = Path(d)
        w = json.loads((d / "worlds" / "w02.json").read_text())
        sol = next(iter((d / "hpp").glob("*/solution.json")), None)
        s = json.loads(sol.read_text()) if sol else {}
        t = s.get("tilt") or {}
        parts = {k: round(float(v.get("wall_s", 0.0)), 1) for k, v in (s.get("parts") or {}).items()}
        ref = w.get("refusal")
        print(json.dumps(dict(dir=d.name, outcome=w.get("outcome"), refused_by=w.get("refused_by"), refusal=(str(ref)[:240] if ref else None), hpp_seed=s.get("seed"), hpp_refused=s.get("refused"),
                              hpp_part=s.get("part"), total_s=s.get("total_s"), parts_wall_s=parts, tilt_deg=t.get("tilt_deg"), grasp_base_pose=s.get("grasp_base_pose"),
                              wall_s=w.get("wall_s"))), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--variant", required=True, choices=sorted(FIELDS))
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    c = sp.add_parser("collect")
    c.add_argument("dirs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect(a.dirs)
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
