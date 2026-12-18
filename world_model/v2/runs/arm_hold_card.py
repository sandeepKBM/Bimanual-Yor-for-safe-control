"""runs/arm_hold_card.py -- build the arm hold card (core/results.ARM_HOLD_CARD) from runs/hpp_wb_smoke --hold-dev 1 outputs.  SIMULATION ONLY.

  python -m world_model.v2.runs.arm_hold_card --out <CARD.json> <run.json> [<run.json> ...] [--note "..."]

Each run.json = hpp_wb_smoke --out file with parts[<part>]["arm_geom_dev_m"] = dict(max, p50, n): the arm collision geoms' largest hull-point displacement between FK(q actual) and FK(q commanded) at the actual
base pose, sampled every 0.25 s of the part (tube_clearance.arm_geom_dev).  Only parts whose PLANNED arms are still are hold data: G0 (the arms stay at the tucked pose, only the base moves).  P2's planned arms change by up to 1.3e-3 rad per
waypoint interval (HPP's path is not exactly still), so P2 is NOT hold data (the travel deviation applies there); G1 / G2 / P1 / P3 move the arms.  The card keeps, per part, max / p50 / p95 over the pooled samples' per-run maxima: `max_m` = the max over runs of the per-run max (statistic "max over
n runs"), n_runs, n_samples.  Never a bound.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

HOLD_PARTS = ("G0",)


def build(files, note=""):
    by = {}
    for f in files:
        d = json.loads(pathlib.Path(f).read_text())
        for part in HOLD_PARTS:
            r = (d.get("parts") or {}).get(part)
            if r and r.get("arm_geom_dev_m"):
                g = r["arm_geom_dev_m"]
                by.setdefault(part, []).append(dict(src=str(f), world=d.get("world"), max=float(g["max"]), p50=float(g["p50"]), n=int(g["n"])))
    out = {}
    for part, rows in by.items():
        mx = np.array([r["max"] for r in rows])
        out[part] = dict(max_m=float(mx.max()), p50_of_run_max_m=float(np.median(mx)), p95_of_run_max_m=float(np.percentile(mx, 95)), n_runs=len(rows), n_samples=int(sum(r["n"] for r in rows)),
                         statistic="max over n runs of the max over the samples (every 0.25 s)", runs=rows)
    return dict(schema="arm_hold/1", tag="MEASURED (sim truth, no sensor noise): hpp_wb_smoke --hold-dev 1, tube_clearance.arm_geom_dev", by_part=out,
                what_it_leaves_out="sampled every 0.25 s (not every control step); worlds = the box_stand solutions listed in runs; base cmd 0.1 without the tube (the plan's own box); no hardware; the load = the world's contents mass",
                note=note)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    c = build(a.files, a.note)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(c, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in c["by_part"].items()}, indent=1))


if __name__ == "__main__":
    main()
