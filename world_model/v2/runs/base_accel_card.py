"""runs/base_accel_card.py -- achieved-vs-commanded card of the base MPC (Part C step 4; SIMULATION ONLY, CPU).

  python -m world_model.v2.runs.base_accel_card RUN_DIR [--only UNIT_ID ...] [--list]
  python -m world_model.v2.runs.base_accel_card RUN_DIR --card            # write RUN_DIR/CARD.json from the units

One unit = (task, load, command x): the G0 loaded route of runs/base_smoke.py (envs/table_behind/base_episode.run_loaded, unchanged: retreat,
turn 180 deg, advance) driven by controllers/base_mpc.MPCFollower at the command box
    v = x, a = x, w = min(2x, 1.57), alpha = min(2x, 1.57)        (ASSUMED grid shape: the L1-L3 ratios, capped at the YOR yaw caps)
The swerve Limits take the same four numbers (sb.lim; gate, servo and steer values unchanged).  Each unit writes RUN_DIR/units/<id>.json atomically;
a finished unit is skipped on resume.  Per unit: achieved peak |a_xy| and |alpha| (the G0Monitor 0.05 s window over the base-centre velocity),
commanded peaks, segment end errors, timeouts, MPC fallbacks, the G0 flags, the top peaks with their phase, and per segment kind the
peaks that act together (G0Monitor base_acc_joint: max |a_xy|, |alpha|, |w|; for the joint rows, USER 2026-12-03).
"""
from __future__ import annotations

import json
import os
import sys
import time

from world_model.v2.core.base_box import CARD_GRID as GRID   # noqa: E402  ASSUMED command grid x [m/s, m/s^2]
CASES = (("box", "light"), ("box", "heavy"), ("tray6", "light"), ("tray6", "heavy"))    # the G0c card's four loads


def box_of(x):
    from world_model.v2.controllers import base_mpc as BM
    return BM.CommandBox(v=x, a=x, w=min(2 * x, 1.57), alpha=min(2 * x, 1.57), src=f"card grid x={x} (ASSUMED)")


def units():
    return [(f"{t}_{k}_x{x:g}", t, k, x) for t, k in CASES for x in GRID]


def run_unit(uid, task, kind, x):
    import dataclasses
    import numpy as np
    from world_model.v2.controllers import base_mpc as BM
    from world_model.v2.envs.table_behind import base_episode as BE
    from world_model.v2.envs.table_behind.worlds import heaviest_seed, task_world
    from world_model.v2.runs import base_peak_diag as PD

    box = box_of(x)
    w = task_world(task, None if kind == "light" else heaviest_seed(task=task)[1])
    logs, orig = [], BE.make_ep

    class Log(PD.StepLog):
        def __call__(self, ep):
            first = self.drv is None
            super().__call__(ep)
            if first and self.drv is not None:
                sb = self.drv.sb
                sb.lim = dataclasses.replace(sb.lim, v_max=box.v, a_max=box.a, w_max=box.w, alpha_max=box.alpha)

    def make_ep(*a, **k):
        ep = orig(*a, **k)
        lg = Log(ep, box)
        ep.step_hooks.append(lg)
        logs.append(lg)
        return ep

    BE.make_ep = make_ep
    t0 = time.time()
    try:
        res = BE.run_loaded(w, base="swerve", turn=True, dz=0.02, level="L1", g0=True)
    finally:
        BE.make_ep = orig
    lg = logs[0]
    summ, _ = PD.analyse(lg.rows, lg.phases)
    g0 = res.get("g0") or {}
    return dict(unit=uid, task=task, kind=kind, x=x, box=dict(v=box.v, a=box.a, w=box.w, alpha=box.alpha), sim_only=True,
                achieved=summ["max_achieved"], commanded=summ["max_commanded"], top_lin=summ["lin"][:3], top_ang=summ["ang"][:3],
                T=res.get("T"), seg_pos_err_mm=res.get("seg_pos_err_mm"), seg_yaw_err_deg=res.get("seg_yaw_err_deg"),
                seg_timeouts=res.get("seg_timeouts"), route_end_err_mm=g0.get("route_end_err_mm"), U_base_flags=g0.get("U_base_flags"),
                g0_card_peaks={k: g0.get(k) for k in ("base_acc_ach_lin_smooth", "base_acc_ach_ang_smooth")}, joint=g0.get("base_acc_joint"),
                mpc=None if lg.drv is None or lg.drv.last is None or not hasattr(lg.drv.last, "mpc") else dict(n_fallback=lg.drv.last.mpc.n_fallback),
                consts={k: getattr(BM, k) for k in ("DT", "DT_P", "N", "K", "Q_P", "Q_V", "Q_YAW", "Q_W", "R", "R_D")}, wall_s=time.time() - t0)


def failed(r):
    """the pre-registered failure: raised, a segment timed out, or the route ended outside ROUTE_TOL (G0 'route_unfinished')."""
    return "error" in r or bool(r.get("seg_timeouts")) or "route_unfinished" in (r.get("U_base_flags") or [])


def write_card(run_dir):
    """RUN_DIR/CARD.json from the unit files: per command x, per segment kind, the joint achieved peaks (max over the loads that ran), the loads, the
    failures and G0 flags; usable = no unit of x failed (PREREG pass rule).  Values are max over n (sampled, in-sample), not bounds."""
    import glob
    units = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(run_dir, "units", "*.json")))]
    out = dict(source=os.path.abspath(run_dir), prereg="PREREG.md", guarantee="sampled (max over the loads that ran, n = 1 run each, in-sample; not a bound)",
               filter="G0Monitor: 0.05 s moving average of the finite-differenced module-pivot-centre velocity; per segment kind, rest phases count for both",
               grid_rule="box v = x, a = x, w = alpha = min(2x, 1.57) (ASSUMED grid)", commands={})
    for x in GRID:
        us = [u for u in units if abs(u["x"] - x) < 1e-12]
        ran = [u for u in us if "error" not in u]
        joint = {}
        for kind in ("line", "turn"):
            vals = [u["joint"][kind] for u in ran if u.get("joint") and kind in u["joint"]]
            if vals:
                joint[kind] = {k: max(v[k] for v in vals) for k in ("a_lin", "alpha", "w")}
        out["commands"][f"{x:g}"] = dict(x=x, box=box_of(x).__dict__ | {"src": box_of(x).src}, joint=joint, n=len(ran),
                                        loads=[u["unit"] for u in ran], not_built=[dict(unit=u["unit"], error=u["error"][:120]) for u in us if "error" in u],
                                        failed=[u["unit"] for u in ran if failed(u)], flags={u["unit"]: u.get("U_base_flags") for u in ran if u.get("U_base_flags")},
                                        usable=bool(ran) and not any(failed(u) for u in ran))
    tmp = os.path.join(run_dir, "CARD.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(tmp, os.path.join(run_dir, "CARD.json"))
    return out


def main(argv):
    run_dir = argv[1]
    if "--card" in argv:
        c = write_card(run_dir)
        for k, v in c["commands"].items():
            print(k, "usable" if v["usable"] else "NOT usable", v["joint"], "failed", v["failed"])
        return
    only = argv[argv.index("--only") + 1:] if "--only" in argv else None
    todo = [u for u in units() if only is None or u[0] in only]
    if "--list" in argv:
        print("\n".join(u[0] for u in todo))
        return
    os.makedirs(os.path.join(run_dir, "units"), exist_ok=True)
    for uid, task, kind, x in todo:
        out = os.path.join(run_dir, "units", uid + ".json")
        if os.path.exists(out):
            continue
        try:
            r = run_unit(uid, task, kind, x)
        except Exception as e:                                        # a refused world (e.g. GraspUnreachable) is recorded, not dropped
            r = dict(unit=uid, task=task, kind=kind, x=x, error=f"{type(e).__name__}: {e}"[:400], sim_only=True)
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(r, f, indent=1, default=float)
        os.replace(tmp, out)
        print(uid, "error" if "error" in r else r["achieved"], flush=True)


if __name__ == "__main__":
    main(list(sys.argv))
