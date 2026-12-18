"""runs/stela_drive_card.py -- the STELA-style base drive (USER 2026-12-15, arXiv 2504.20009) over drawn task worlds: the P2 carry (wb_track) at each admitted command.  SIMULATION ONLY.

    PYTHONPATH=<worktree root> python -m world_model.v2.runs.stela_drive_card --task box_stand --worlds 0 1 2 --cmds 0.25 0.5 --solution-dir <dir/ per world: <dir>/w<k>/...> --out <dir>

Each run = runs/hpp_wb_smoke.main(--tube 1): the HPP solution of the world is timed with the planned-clearance tube (planners/hpp_plan.attach_tube; base speed <= v_allow(r(s)) in the one TOPP-RA call),
run through wb_track with the tube rows of the base MPC (controllers/base_mpc), the base_tube_exit stop and the believed-clearance stop (robots/yor_base/monitors).  Per run it records the P2 values:
J2 end error (base pose at the end of P2 vs the plan's last knot), min clearance (believed = truth: the world's own MJCF, ASSUMED no map error), tube r(s) min and where, slack max, deviation / r max,
stops (U flags), the path-clock overrun (wall_T - clock_T), the tracker id.  A run that PlanRefused (tube_too_thin, missing_card, ...) is recorded as refused with its reason.
Wording of the numbers: sampled, max over n, deterministic sim, truth pose (no odometry error, ASSUMED); no clearance guarantee; truth contact is detected, not prevented.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

TRACKER_ID = "controllers/base_mpc.BaseMPC tube rows (soft, SOFT_WEIGHT) + drive.BaseDriver tube stop"


def _row(world, cmd, res, err):
    if err is not None:
        return dict(world=world, cmd=cmd, refused=True, reason=err[0], detail=err[1], tracker=TRACKER_ID)
    p2 = (res.get("parts") or {}).get("P2") or {}
    b = p2.get("base") or {}
    t = b.get("tube") or {}
    end, ref = np.asarray(b.get("end", [np.nan] * 3), float), np.asarray(b.get("end_ref", [np.nan] * 3), float)
    return dict(world=world, cmd=cmd, refused=False, tracker=TRACKER_ID,
                j2_end_err_m=float(np.linalg.norm(end[:2] - ref[:2])), j2_end_err_yaw_deg=float(np.degrees(abs((end[2] - ref[2] + np.pi) % (2 * np.pi) - np.pi))),
                pos_err_max_m=(b.get("pos_err_m") or {}).get("max"), r_min_m=t.get("r_min_m"), r_min_at=t.get("r_min_at"), slack_max_m=t.get("slack_max_m"),
                dev_over_r_max=t.get("dev_over_r_max"), stop_run_ahead_max_m=t.get("stop_run_ahead_max_m"), gate_min=b.get("gate_min"), gate_frac_below_1=b.get("gate_frac_below_1"), n_slack_steps=t.get("n_slack_steps"), n_fallback=t.get("n_fallback"), exit=t.get("exit"),
                clock_overrun_s=(b.get("wall_T_s", np.nan) - b.get("clock_T_s", np.nan)) if b else None, clock_r_min=b.get("clock_r_min"),
                min_clearance_m=res.get("min_clearance_m"), viol=res.get("viol"), viol_all=res.get("viol_all"), p2_viol=p2.get("viol"), in_R=res.get("in_R"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="box_stand")
    ap.add_argument("--worlds", type=int, nargs="+", required=True)
    ap.add_argument("--cmds", type=float, nargs="+", required=True, help="the admitted base commands (core/base_box.box_of); no default")
    ap.add_argument("--solution-dir", required=True, help="a directory <dir>/w<k> per world with problem.json + workers/*/solution.json (runs/hpp_wb_smoke.load_solution)")
    ap.add_argument("--nominal", type=int, default=0)
    ap.add_argument("--a-plan", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.runs import hpp_wb_smoke as WS
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for w in a.worlds:
        for c in a.cmds:
            f = out / f"run_w{w}_c{c:g}.json"
            err = None
            try:
                rc = WS.main(["--task", a.task, "--world", str(w), "--nominal", str(a.nominal), "--solution-dir", str(pathlib.Path(a.solution_dir) / f"w{w}"), "--cmd", str(c),
                              "--a-plan", str(a.a_plan), "--tube", "1", "--recheck", "0", "--out", str(f)])
            except PlanRefused as e:
                err = (e.info.get("reason"), str(e)[:300])
            res = json.loads(f.read_text()) if err is None and f.exists() else {}
            rows.append(_row(w, c, res, err))
            print(json.dumps(rows[-1], default=str), flush=True)
    ok = [r for r in rows if not r["refused"]]
    mx = lambda k: (max(r[k] for r in ok if r.get(k) is not None) if any(r.get(k) is not None for r in ok) else None)
    summ = dict(n=len(rows), n_refused=len(rows) - len(ok), n_flagged=sum(1 for r in ok if r["viol"]), j2_end_err_max_m=mx("j2_end_err_m"), dev_over_r_max=mx("dev_over_r_max"), slack_max_m=mx("slack_max_m"),
                clock_overrun_max_s=mx("clock_overrun_s"), wording="sampled, max over n, deterministic sim, truth pose (no odometry error, ASSUMED); no clearance guarantee; truth contact is detected, not prevented")
    (out / "stela_drive_card.json").write_text(json.dumps(dict(rows=rows, summary=summ, task=a.task, worlds=a.worlds, cmds=a.cmds), indent=1, default=str))
    print(json.dumps(summ, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
