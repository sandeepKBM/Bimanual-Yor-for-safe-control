"""Cross-track card of the whole-body pick transit (review 2026-12-10).

Reads the rows written by `runs.house.pick.hpp_smoke --record-track --no-pause --out <dir>/<row>.json` (HPP-planned whole-body transits executed in the sim by the PickSkill with the path-clock holds
OFF) and writes CARD.json: per channel, the max over all ticks of all transits, the p95 over transits of the per-transit max, and the pooled-tick p50 / p95.

Channels (error of the MEASURED whole-body state against the planned path, in the planned path's own units):
  cart_<phase>_m   (phase = transit | approach | lift) the CARTESIAN deviation of the robot's hull points (the 8 AABB corners of every collision geom) from the planned path, sim truth
                   (executor/house/pick/cart_dev.py).  The margin each leg is validated with (env and target pairs) is CLEARANCE_MIN + the max of its phase.
  cross_m          (transit rows) the same Cartesian deviation; base_xy_m, yaw_rad, lift_m, arm_rad: the weighted per-channel components (diagnostics; the old max-of-components metric)
  along_*          the lag behind the time reference (not a path deviation: the clock would wait on these)
Used by: backends/hpp_pick_problem (the transit is validated at CLEARANCE_MIN + cards cross_m max) and executor/house/pick/skill (the pause thresholds).  MEASURED in the sim only: the controller, the arm
following and the base slew are the sim's; the real robot's own following error is NOT in it.

    python -m world_model.v2.runs.house.pick.cross_track_card <rows dir> [<rows dir> ...] <out CARD.json>
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

PHASES = ("transit", "approach", "lift")
CHANNELS = ("cross_m", "base_xy_m", "yaw_rad", "lift_m", "arm_rad", "along_xy_m", "along_yaw_rad", "along_lift_m", "along_arm_rad")


def build(rows_dirs):
    rows_dirs = [rows_dirs] if isinstance(rows_dirs, str) else list(rows_dirs)
    rows, series = [], {c: [] for c in CHANNELS}
    per_max = {c: [] for c in CHANNELS}
    ph_series = {p: [] for p in PHASES}
    for f in sorted(sum((glob.glob(os.path.join(d_, "*.json")) for d_ in rows_dirs), [])):
        r = json.load(open(f))
        ts = r.get("track_series") or []
        tr = [t for t in ts if t.get("phase") == "transit"]
        if not tr:
            rows.append(dict(file=os.path.basename(f), outcome=r.get("outcome"), n_ticks=0))
            continue
        for c in CHANNELS:
            v = np.array([t[c] for t in tr], float)
            series[c].append(v)
            per_max[c].append(float(v.max()))
        for p_ in PHASES:
            v = [t["cross_m"] for t in ts if t.get("phase") == p_]
            if v:
                ph_series[p_].append(np.array(v, float))
        rows.append(dict(file=os.path.basename(f), scene=r.get("scene"), object=r.get("object"), standoff=r.get("standoff"), seed=r.get("seed"), hpp_seed=r.get("hpp_seed"), outcome=r.get("outcome"),
                         ff=r.get("ff"), speed_scale=r.get("speed_scale"), n_ticks=len(tr), plan_s=r.get("plan_s"), wb_hold_ticks=r.get("wb_hold_ticks"), no_pause=r.get("no_pause"),
                         cart_dev_max_m=r.get("cart_dev_max_m")))
    card = dict(n_transits=len(per_max["cross_m"]), channels={}, rows=rows,
                noise_model="sim execution: PickSkill whole-body path clock (holds OFF), base mocap slew + lift + arm position servo as in TeleopSim; no real-robot following error; no sensor noise on the state used for the "
                            "reference (sim truth pose); HPP seeds / scenes / props as in the rows",
                guarantee="MEASURED: max over n transits (not a bound); p95 over transits of the per-transit max")
    for p_ in PHASES:
        if ph_series[p_]:
            pm = np.array([float(v.max()) for v in ph_series[p_]])
            pooled = np.concatenate(ph_series[p_])
            card["channels"][f"cart_{p_}_m"] = dict(max=float(pm.max()), p95_of_run_max=float(np.percentile(pm, 95)), p50_of_run_max=float(np.percentile(pm, 50)), pooled_tick_p95=float(np.percentile(pooled, 95)),
                                                    n_runs=int(len(pm)), n_ticks=int(len(pooled)))
    for c in CHANNELS:
        if not series[c]:
            continue
        pooled = np.concatenate(series[c])
        pm = np.array(per_max[c])
        card["channels"][c] = dict(max=float(pm.max()), p95_of_transit_max=float(np.percentile(pm, 95)), p50_of_transit_max=float(np.percentile(pm, 50)),
                                   pooled_tick_p95=float(np.percentile(pooled, 95)), pooled_tick_p50=float(np.percentile(pooled, 50)), n_ticks=int(len(pooled)))
    return card


if __name__ == "__main__":
    card = build(sys.argv[1:-1])
    os.makedirs(os.path.dirname(sys.argv[-1]) or ".", exist_ok=True)
    json.dump(card, open(sys.argv[-1], "w"), indent=1)
    print(json.dumps(card["channels"], indent=1), "n =", card["n_transits"])
