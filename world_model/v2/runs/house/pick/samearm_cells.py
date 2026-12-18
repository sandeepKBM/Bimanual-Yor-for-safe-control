"""runs/house/pick/samearm_cells.py -- plan the listed reach-sweep cells with the pick planner and record plan / refusal, the same-arm rule and the joint vectors of every plan.
SIMULATION ONLY, CPU, no stepping.

    HOUSE_DATA=<assets> OFFICE_OUT=<office> MUJOCO_GL=disable python -m world_model.v2.runs.house.pick.samearm_cells \
        --sweep-script <path of the teleop-sweep reach_sweep.py> --cells <cells_planned.jsonl> --ids <file with one cell id per line> --out <cells.jsonl>

The cell definitions and `run_cell` come from the reach-sweep script (a separate checkout, loaded by path).  One JSON line per cell: id, outcome, why, wall time, the plan's arms / label /
clearance / pair / joint vectors `q` (stage -> arm -> 7 joint angles), and the same-arm record (rule, card per arm, binding pair).
"""
import argparse
import importlib.util
import json
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-script", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-only", action="store_true", help="candidate set = the base set only (roll / depth / tilt variants off)")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these ids (appends to --out)")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("reach_sweep", a.sweep_script)
    RS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RS)
    from world_model.v2.planners import pick_grasp as PG
    cells = {}
    for l in open(a.cells):
        c = json.loads(l)
        cells[c["id"]] = c
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    if a.only:
        ids = [i for i in ids if i in a.only]
    cfg = PG.PickCfg(side_rolls_deg=(), depth_shallower_m=(), tilts_deg=()) if a.base_only else PG.PickCfg()
    with open(a.out, "a" if a.only else "w") as out:
        for cid in ids:
            t = time.time()
            rec = RS.run_cell(cells[cid], cfg, "main", do_dense=False)
            ev = rec.get("evidence") or {}
            o = dict(id=cid, outcome=rec["outcome"], why=(rec.get("why") or "")[:400], t=round(time.time() - t, 1), same_arm=ev.get("same_arm"))
            if rec["outcome"] == "PLAN":
                o.update(arms=rec["arms"], label=rec["grasp_label"], clearance_min_m=rec["clearance_min_m"], clearance_pair=rec["clearance_pair"], q=rec["q"])
            print(json.dumps({k: v for k, v in o.items() if k not in ("q", "same_arm")})[:400], flush=True)
            out.write(json.dumps(o, default=str) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
