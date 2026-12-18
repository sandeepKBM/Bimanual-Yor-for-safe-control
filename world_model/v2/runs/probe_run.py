"""runs/probe_run.py -- the probe ladder's runs: calibrate (eps), end-to-end (probe -> static admission -> carry or refuse) and the one-poke
ablation, over seeded worlds in a process pool.  The probe itself is backends/carry/probe.py.  SIMULATION ONLY.

    python -m world_model.v2.runs.probe_run calibrate --tasks box_stand,pot --n 30 --procs 4 --out DIR
    python -m world_model.v2.runs.probe_run e2e --tasks box_stand,pot --n 30 --procs 4 --calib DIR/CALIB.json --out DIR2
    python -m world_model.v2.runs.probe_run onepoke --tasks box_stand,pot --n 10 --procs 4 --out DIR3     (ablation)
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import pathlib
import time

import numpy as np

from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.carry import probe as P


def _rest_at_hold(task, w, ep):
    """context: the probe's rest-pose rows on the arms the episode holds the object with (ep.q0 = the hold pose of world w; base frame = world frame)."""
    from world_model.v2.backends import hpp_static as HS
    q = np.r_[0.0, 0.0, 0.0, 0.0, ep.q0["left"], ep.q0["right"]]
    env = HS.rest_envelope(w, q, np.eye(3), P.interval_spec(task, *P.prior_contents(task)))
    return P.rest_pose(env, tag=f"hold:{task}:{q.round(9).tobytes().hex()[:32]}")


def _calib_job(args, method=None):
    """noise-free ladder to free (no stop rule): record per-rung read vs truth.  method None -> PROBE_METHOD (make_probe)."""
    task, i = args
    seed = P._seed("calib", task, i)
    t0 = time.time()
    try:
        w = P._world(task, seed)
        ep = P._episode(w)
        M = P.true_mass(ep)
        extra = dict(k_step_claw=P.calib_step_k_claw(), weigh_com="calib") if (method or P.PROBE_METHOD) == "claw_guard" else {}   # k_step_claw sizes the calibration height step only (the run measures K_STEP_CLAW); weigh_com="calib" (A2) records the wrench-COM errors against the sim truth
        with _rest_at_hold(task, w, ep):
            pr = P.make_probe(ep, task, eps_lo=0.0, eps_free=0.0, noise=False, method=method, **extra)
            pr.M_lo = P.empty_mass(task)                          # calibration: start soft from the empty object, ignore the stop rule
            why = pr.run(M_stop=None)
        free = [r for r in pr.rungs if r["free"]]
        on = [r for r in pr.rungs if not r["free"]]
        return dict(task=task, i=i, seed=seed, probe_method=P.method_of(pr), M_true=M, why=why, rungs=pr.rungs,
                    res_free=(free[-1]["L"] - M) if free else None,
                    res_on_max=max((r["L"] - M for r in on), default=None),
                    viol=ep.track["viol"], **pr.track, wall_s=round(time.time() - t0, 1),
                    **({} if P.method_of(pr) in ("poslift", "ladder") else      # Stage 0b methods only (additive; poslift/ladder records unchanged)
                       dict(probe_time_s=getattr(pr, "probe_time_s", None), peak_u=round(getattr(pr, "peak_u", 0.0), 4), interval=[pr.M_lo, pr.M_hi],
                            truth_inside=bool(pr.M_lo - 1e-9 <= M <= pr.M_hi + 1e-9), probe_summary=getattr(pr, "summary", None),
                            guard_events=list(getattr(pr, "guard_events", [])), u_read_max=round(float(getattr(pr, "u_read_max", 0.0)), 4),
                            **({} if getattr(pr, "com", None) is None else dict(com=pr.com)))))
    except Exception as e:
        import traceback
        return dict(task=task, i=i, seed=seed, error=repr(e), tb=traceback.format_exc()[-1500:])


def calibrate_summary(rows):
    out = {}
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task and "error" not in r]
        fr = [r["res_free"] for r in rs if r["res_free"] is not None]
        on = [r["res_on_max"] for r in rs if r["res_on_max"] is not None]
        out[task] = dict(n=len(rs), n_free=len(fr), n_error=sum("error" in r for r in rows if r["task"] == task),
                         free_res_max_abs=round(max(map(abs, fr)), 4) if fr else None,
                         free_res_p50=round(float(np.median(fr)), 4) if fr else None,
                         on_res_max=round(max(on), 4) if on else None,
                         n_viol=sum(bool(r["viol"]) for r in rs), rise_mm_max=round(max(r["rise_mm"] for r in rs), 2) if rs else None,
                         tilt_max=round(max(r["tilt"] for r in rs), 2) if rs else None,
                         spill_max=round(max(r["spill"] for r in rs), 3) if rs else None,
                         not_free=[r["why"] for r in rs if r["why"] != "free"])
    fr_all = [abs(r["res_free"]) for r in rows if r.get("res_free") is not None]
    on_all = [r["res_on_max"] for r in rows if r.get("res_on_max") is not None]
    eps = dict(EPS_FREE=round(max(fr_all), 4) if fr_all else None, EPS_LO=round(max(max(on_all), 0.0), 4) if on_all else None,
               label="MEASURED: max over n calibration worlds (noise-free reads; the ASSUMED torque-noise bound is added per read)")
    return dict(per_task=out, eps=eps)


def claw_summary(rows, tol=0.05):
    """claw_guard CLAW values from the per-rung records (rec["claw"]: per-claw read L, noise bound, sim-truth load): per task and pooled over the rows.
    EPS_CLAW = max |per-claw read - sim-truth claw load| over rungs and both claws; K_STEP_CLAW = max per-claw dL_s/dz over height rungs with L < M_true - tol [kg/mm];
    JUMP_CLAW = max per-claw per-rung load increase.  Each: value, n, label.  Max over n worlds, not a bound.  A task with no value in a field has no entry."""
    def one(rs):
        res, rate, jump = [], [], []
        for r in rs:
            prev = None
            for k in r.get("rungs", []):
                c = k.get("claw")
                if not c:
                    prev = None
                    continue
                for s in ("left", "right"):
                    res.append(c["L"][s] - c["truth"][s])
                if prev is not None and k.get("dz_mm"):
                    for s in ("left", "right"):
                        d = c["L"][s] - prev["L"][s]
                        jump.append(d)
                        if k["L"] < r["M_true"] - tol:
                            rate.append(d / k["dz_mm"])
                prev = c
        out = {}
        if res:
            out["EPS_CLAW"] = dict(value=round(float(np.max(np.abs(res))), 4), n=len(res), n_worlds=len(rs),
                                   label="MEASURED: max |per-claw read - sim-truth claw load| over all rungs and both claws (noise-free reads; the ASSUMED torque-noise bound is added per read)")
        if rate:
            out["K_STEP_CLAW"] = dict(value=round(max(rate), 4), n=len(rate), n_worlds=len(rs), unit="kg/mm",
                                      label=f"MEASURED: max per-claw dL_s/dz over height rungs with L < M_true - {tol}")
        if jump:
            out["JUMP_CLAW"] = dict(value=round(max(jump), 4), n=len(jump), n_worlds=len(rs), label="MEASURED: max per-claw per-rung load increase, height rungs")
        return out
    ok = [r for r in rows if "error" not in r and r.get("rungs")]
    pooled = one(ok)
    pooled["per_task"] = {t: one([r for r in ok if r["task"] == t]) for t in sorted({r["task"] for r in ok})}
    return pooled


COM_LABEL = ("MEASURED: max over the calibration worlds of |noise-free wrench COM estimate - sim truth| of the TOTAL COM (claw axis = lateral, across = fore-aft, height above the claw midpoint) at the free read; "
             "the ASSUMED torque-noise bound is added per read by the estimator (probe_com module doc 2).  Max over n worlds, not a bound.")


LEVER_LABEL = ("MEASURED [N]: max over the calibration worlds (ladder ended free) and both claws of |checker lever model of the claw's static vertical load at the TRUE contents COM - the true claw load| at the "
               "probe's rest pose (the last free rung; not measured at a carry pose).  The claw rows add it to the lever model on the measured COM set.  Max over n, not a bound.")
COM_Z_LABEL = ("MEASURED: max over the calibration worlds (the ones whose ladder ended free and whose motion was admitted) and both axes of |noise-free height estimate from the probe motion - sim truth| of the "
               "TOTAL COM height above the claw midpoint; the ASSUMED torque-noise bound (very wide at a tilt <= 2.5 deg or an acceleration <= 0.3 m/s^2) is added per read by the estimator.  Max over n, not a bound.")


def com_summary(rows):
    """CALIB "COM" section from the per-world records rec["com"]["sim_truth_diag"] (probe weigh_com="calib"): per task and pooled, EPS_COM_LAT / EPS_COM_FORE [m] = max |error| of the total COM along / across the
    claw axis; EPS_COM_Z_TILT / EPS_COM_Z_ACCEL [m] = max |error| of the total COM height from the tilt / acceleration probe motion (when the run has them).  Each: value, n, label.  A task with no value in a
    field has no entry in it.  The calibration and the later evaluation use disjoint seeds (probe._seed calib / e2e)."""
    def one(rs):
        errs = dict(EPS_COM_LAT=[], EPS_COM_FORE=[], EPS_LEVER_N=[], EPS_COM_Z_TILT=[], EPS_COM_Z_ACCEL=[])
        for r in rs:
            c = r.get("com") or {}
            d = c.get("sim_truth_diag")
            if d:
                errs["EPS_COM_LAT"].append(abs(d["err_lat"]))
                errs["EPS_COM_FORE"].append(abs(d["err_fore"]))
            if (c.get("lever") or {}).get("resid_N") is not None:
                errs["EPS_LEVER_N"].append(abs(c["lever"]["resid_N"]))
            h = c.get("height") or {}
            for key, hk in (("EPS_COM_Z_TILT", "tilt"), ("EPS_COM_Z_ACCEL", "accel")):
                e = (h.get(hk) or {}).get("err_z_m")
                if e is not None:
                    errs[key].append(abs(e))
        return {k: dict(value=round(float(max(v)), 6), n=len(v), label=COM_LABEL if k in ("EPS_COM_LAT", "EPS_COM_FORE") else LEVER_LABEL if k == "EPS_LEVER_N" else COM_Z_LABEL) for k, v in errs.items() if v}
    ok = [r for r in rows if "error" not in r]
    out = one(ok)
    out["per_task"] = {t: one([r for r in ok if r["task"] == t]) for t in sorted({r["task"] for r in ok})}
    return out


def _onepoke_job(args):
    """ablation: one push straight to the strongest torque-admissible feedforward (no ladder), on the same object."""
    task, i = args
    seed = P._seed("onepoke", task, i)
    try:
        w = P._world(task, seed)
        ep = P._episode(w)
        M = P.true_mass(ep)
        m_top = P.empty_mass(task)
        with _rest_at_hold(task, w, ep):
            while P.rung_torque_u(task, m_top + P.DM) <= E.U_ADMIT and m_top < 8.0:
                m_top += P.DM
            pr = P.Probe(ep, task, 0.0, 0.0, noise=False)           # onepoke ablation = ladder rung by definition
            ep.ctl.mass = 0.0
            ep.run_phases([("hold", 0.3)])
            L, nb, rise = pr.rung(m_top)
        return dict(task=task, i=i, seed=seed, M_true=M, m_push=m_top, L=L, rise_mm=pr.track["rise_mm"], tilt=pr.track["tilt"],
                    spill=pr.track["spill"], viol=ep.track["viol"])
    except Exception as e:
        return dict(task=task, i=i, seed=seed, error=repr(e))


def _pool_run(fn, jobs, procs, out_file):
    import multiprocessing as mp
    rows = []
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=3) as pool, open(out_file, "a") as f:
        for r in pool.imap_unordered(fn, jobs):
            rows.append(r)
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            print(f"{r.get('task')} {r.get('i')} {r.get('why', '')} {r.get('outcome', '')} {r.get('error', '')[:120]}", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "onepoke"])
    ap.add_argument("--tasks", default="box_stand,pot")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--method", choices=P.METHODS, default=None, help="probe method (default: env BIMANUAL_PROBE, else claw_guard)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.method is not None:
        P.set_method(a.method)
        os.environ["BIMANUAL_PROBE"] = a.method                    # inherited by the spawned workers
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",")
    t0 = time.time()
    if P.PROBE_METHOD == "poslift":                                   # drop the ladder-only fields
        for k in ("DM", "O_MAX", "FREE_RATIO"):
            P.ASSUMPTIONS.pop(k, None)
    P.ASSUMPTIONS.update(P.method_assumptions())
    if a.cmd == "calibrate":
        rows = _pool_run(functools.partial(_calib_job, method=P.PROBE_METHOD), [(t, i) for t in tasks for i in range(a.n)], a.procs, out / "calib.jsonl")
        s = calibrate_summary(rows)
        if P.PROBE_METHOD == "claw_guard":
            s["CLAW"] = claw_summary(rows)
            s["COM"] = com_summary(rows)                                  # A2: the wrench-COM residuals (probe_com), read by probe._com_calib
        s.update(method=P.PROBE_METHOD, date=time.strftime("%Y-%m-%d"), assumptions=P.ASSUMPTIONS, n_per_task=a.n, wall_s=round(time.time() - t0))
        (out / "CALIB.json").write_text(json.dumps(s, indent=1, default=float))
        print(json.dumps(s, indent=1, default=float))
    else:
        rows = _pool_run(_onepoke_job, [(t, i) for t in tasks for i in range(a.n)], a.procs, out / "onepoke.jsonl")
        (out / "SUMMARY.txt").write_text("\n".join(json.dumps({k: r.get(k) for k in ("task", "i", "M_true", "m_push", "rise_mm", "tilt",
                                                                                    "spill", "viol", "error")}, default=float)
                                                   for r in rows) + "\n")


if __name__ == "__main__":
    main()
