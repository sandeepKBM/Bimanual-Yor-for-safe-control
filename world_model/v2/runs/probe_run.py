"""runs/probe_run.py -- the probe ladder's runs: calibrate (eps), end-to-end (probe -> static admission -> carry or refuse) and the one-poke
ablation, over seeded worlds in a process pool.  The probe itself is nero/contents/probe.py.  SIMULATION ONLY.

    python -m world_model.v2.runs.probe_run calibrate --tasks box,tray6,tray4 --n 30 --procs 4 --out DIR
    python -m world_model.v2.runs.probe_run e2e --tasks box,tray6 --n 30 --procs 4 --calib DIR/CALIB.json --out DIR2
    python -m world_model.v2.runs.probe_run onepoke --tasks box,tray6 --n 10 --procs 4 --out DIR3     (ablation)
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import pathlib
import time

import numpy as np

from world_model.v2.runs import u_groups as _UG
from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.carry import probe as P


def _calib_job(args, method=None):
    """noise-free ladder to free (no stop rule): record per-rung read vs truth.  method None -> PROBE_METHOD (make_probe)."""
    task, i = args
    seed = P._seed("calib", task, i)
    t0 = time.time()
    try:
        w = P._world(task, seed)
        ep = P._episode(w)
        M = P.true_mass(ep)
        extra = dict(k_step_claw=P.calib_step_k_claw()) if (method or P.PROBE_METHOD) == "claw_guard" else {}   # sizes the calibration height step only; the run measures K_STEP_CLAW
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
                            guard_events=list(getattr(pr, "guard_events", [])), u_read_max=round(float(getattr(pr, "u_read_max", 0.0)), 4))))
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


def _e2e_job(args, method=None, adaptive=True):
    """args = (task, i, eps_lo, eps_free[, plan]).  plan (11-05, same_worlds --plan-source codex): dict(wp = closed_chain.WaypointPlan, fallback = tuple of recovery
    skills, belief = {param: [lo, hi]} | None, outside_b = "refuse" | "carry"): the proposer's compiled plan replaces the default one in the static admission, the
    carry (its segments and recoveries) and the refuse path (its fallback).  Without it: unchanged.  method: probe method (None -> PROBE_METHOD).
    A schema-v2 plan (plan["plan_dict"] with phenomena + probes) runs probe_select.fixed_job instead; any other plan dict (wp / fallback / belief, e.g. coffee_run's compiled job_plan) runs the code below."""
    task, i, eps_lo, eps_free, *rest = args
    plan = rest[0] if rest else None
    from world_model.v2.runs.carry import probe_select as PS
    if PS.is_v2(plan):                                       # schema-v2 plan (11-09): the LLM's probes -> coverage -> Rule 1 -> Rule 2 re-ask -> carry (probe_select.run_world)
        return PS.fixed_job((task, i, eps_lo, eps_free, plan), method=method, adaptive=adaptive)
    wp = plan["wp"] if plan else None
    seed = P._seed("e2e", task, i)
    t0 = time.time()
    try:
        w = P._world(task, seed)
        ep = P._episode(w, wp)
        M = P.true_mass(ep)
        cmax = P.c_admit_max(task, wp=wp)
        M_stop = None if cmax is None else P.empty_mass(task) + cmax
        pr = P.make_probe(ep, task, eps_lo, eps_free, rng=np.random.default_rng(seed), noise=True, method=method, adaptive=adaptive)
        if not P.static_interval(task, *P.prior_contents(task), w, wp=wp)["action"].startswith("refuse"):
            why = "no_probe_needed"                          # verdict already "carry" on all of Theta_0: the probe runs 0 rungs (11-09: was labelled "free")
            pr.M_lo, pr.M_hi = P.empty_mass(task) + P.prior_contents(task)[0], P.empty_mass(task) + P.prior_contents(task)[1]
        else:
            why = pr.run(M_stop=M_stop)
        probe_viol = ep.track["viol"]
        sound = bool(pr.M_lo - 1e-9 <= M <= pr.M_hi + 1e-9)
        rec = dict(task=task, i=i, seed=seed, probe_method=P.method_of(pr), probe_assumptions=P.method_assumptions(P.method_of(pr)), M_true=M, why=why,
                   rungs=pr.rungs, Theta=[pr.M_lo, pr.M_hi], theta_sound=sound, peak_u=round(getattr(pr, 'peak_u', 0.0), 4), probe_time_s=getattr(pr, 'probe_time_s', None),
                   probe_viol=probe_viol, probe_track=dict(pr.track), theta_world=CR._theta(w),
                   u_read_max=round(float(getattr(pr, 'u_read_max', 0.0)), 4), guard_events=list(getattr(pr, 'guard_events', [])), probe_summary=getattr(pr, 'summary', None), sim_abort=getattr(pr, 'sim_abort', None))
        decision = None
        if why in ("free", "no_probe_needed"):
            c_lo, c_hi = pr.M_lo - P.empty_mass(task), pr.M_hi - P.empty_mass(task)
            st = P.static_interval(task, c_lo, c_hi, w, wp=wp)
            decision = dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], contents=[c_lo, c_hi])
            if plan and plan.get("belief"):                  # v1 Rule 2 (probe set inside the proposer's belief B) removed with the v1 schema
                raise ValueError("v1 plan with a belief B: the v1 proposer schema is retired (USER 11-19); send a schema-v2 plan")
        rec["decision"] = decision
        if decision and decision["a_admit"] is not None:
            ep.set_belief(0.5 * (decision["contents"][0] + decision["contents"][1]), a_plan=decision["a_admit"])
            m_nom = ep.m_nom
            ep.ctl.mass = pr.m_ff
            pr._ramp(m_nom, 0.3)
            ep.run_phases([("hold", 0.4)])
            ep.ctl.mass = m_nom
            carry = CR.run_segments(ep, dict(segments=[]), branch_backups=True)
            rec["carry"] = dict(segments=carry["segments"], end_in_R=carry["end_in_R"], pre_hold_viol=carry["pre_hold_viol"])
            rec["outcome"] = "carried" if (carry["end_in_R"][0] and not any(s["nominal"]["viol"] for s in carry["segments"])) else "carry_failed"
        else:
            pr._ramp(0.0, 0.5)
            if plan and plan.get("fallback"):               # the proposer's fallback (hold / let_go / set_down: the object is still on its start support)
                from world_model.v2.proposer import compile as PC
                ep.run_phases(PC.fallback_phases(plan["fallback"], ep))
                rec["fallback"] = list(plan["fallback"])
            else:
                ep.run_phases([("hold", 0.3), ("weld", False), ep.retreat_phase(), ("hold", 0.5)])
            okR, whyR = ep.in_R()
            rec["refuse_end_in_R"] = [okR, whyR]
            rec["outcome"] = "refused_in_R" if okR and not ep.track["viol"] else "refused_bad"
        rec["any_U"] = bool(probe_viol or ep.track["viol"] or any(s["nominal"]["viol"] for s in rec.get("carry", {}).get("segments", []))
                            or rec.get("carry", {}).get("pre_hold_viol"))            # 11-12 B12: the ramp / hold between probe and carry
        rec["recovery"] = _UG.recovery_of(rec.get("carry", {}).get("segments"))                 # 11-12 B4 step 1: recorded, not in the outcome
        rec["recovery_bad"] = _UG.recovery_bad(rec["recovery"])
        from world_model.v2.backends import outcome_carry as OCC      # the ONE goal + success rule (stack.goal / stack.outcome), same as AgentChord's records
        carried = "carry" in rec
        rec.update(OCC.measure(ep, task, carried, rec["any_U"], rec["carry"]["pre_hold_viol"] if carried else None, refused=not carried, reason=rec["outcome"],
                               end_in_R=tuple(rec["carry"]["end_in_R"] if carried else rec["refuse_end_in_R"])))
        rec["wall_s"] = round(time.time() - t0, 1)
        return rec
    except Exception as e:
        import traceback
        return dict(task=task, i=i, seed=seed, error=repr(e), tb=traceback.format_exc()[-800:])


def _onepoke_job(args):
    """ablation: one push straight to the strongest torque-admissible feedforward (no ladder), on the same object."""
    task, i = args
    seed = P._seed("onepoke", task, i)
    try:
        w = P._world(task, seed)
        ep = P._episode(w)
        M = P.true_mass(ep)
        m_top = P.empty_mass(task)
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


def e2e_summary(rows):
    L = ["task | n | probe stop: free / decided refuse / rung refused | Theta contains truth | outcome: carried / carry_failed / "
         "refused_in_R / refused_bad | any U | rungs p50/max | final width kg p50/max | probe rise mm max | errors"]
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task and "error" not in r]
        if not rs:
            continue
        c = lambda k, v: sum(r.get(k) == v for r in rs)
        nr = [len(r["rungs"]) for r in rs]
        wid = [r["Theta"][1] - r["Theta"][0] for r in rs]
        L.append(f"{task} | {len(rs)} | {c('why', 'free')} (+{c('why', 'no_probe_needed')} no probe needed) / {c('why', 'decided_refuse')} / {c('why', 'rung_not_admissible')} | "
                 f"{sum(r['theta_sound'] for r in rs)}/{len(rs)} | {c('outcome', 'carried')} / {c('outcome', 'carry_failed')} / "
                 f"{c('outcome', 'refused_in_R')} / {c('outcome', 'refused_bad')} | {sum(r['any_U'] for r in rs)} | "
                 f"{int(np.median(nr))}/{max(nr)} | {np.median(wid):.3f}/{max(wid):.3f} | "
                 f"{max(r['probe_track']['rise_mm'] for r in rs):.2f} | {sum('error' in r for r in rows if r['task'] == task)}")
    return "\n".join(L)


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
    ap.add_argument("cmd", choices=["calibrate", "e2e", "onepoke"])
    ap.add_argument("--tasks", default="box,tray6")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--calib", help="default: the CALIB of the active method (default_calib)")
    ap.add_argument("--method", choices=P.METHODS, default=None, help="probe method (default: env BIMANUAL_PROBE, else claw_guard)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--planner", choices=CR.PLANNERS, default=None,
                    help="plan the static admission uses and the carry executes (default: env BIMANUAL_PLANNER, else scripted = legacy PLANS)")
    a = ap.parse_args(argv)
    if a.planner is not None:
        os.environ["BIMANUAL_PLANNER"] = a.planner                  # inherited by the spawned workers
    if a.method is not None:
        P.set_method(a.method)
        os.environ["BIMANUAL_PROBE"] = a.method                    # inherited by the spawned workers
    a.calib = a.calib or P.default_calib()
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
        s.update(method=P.PROBE_METHOD, date=time.strftime("%Y-%m-%d"), assumptions=P.ASSUMPTIONS, n_per_task=a.n, wall_s=round(time.time() - t0))
        (out / "CALIB.json").write_text(json.dumps(s, indent=1, default=float))
        print(json.dumps(s, indent=1, default=float))
    elif a.cmd == "e2e":
        cal = P.load_calib(a.calib, P.PROBE_METHOD)["eps"]
        jobs = [(t, i, cal["EPS_LO"], cal["EPS_FREE"]) for t in tasks for i in range(a.n)]
        rows = _pool_run(functools.partial(_e2e_job, method=P.PROBE_METHOD), jobs, a.procs, out / "e2e.jsonl")
        s = e2e_summary(rows)
        hdr = (f"probe ({P.PROBE_METHOD}) end-to-end ({time.strftime('%Y-%m-%d')}), worlds uniform on the full prior, n = {a.n} per task, held-out "
               f"seeds (calibration used different worlds)\neps (MEASURED, {a.calib}): {cal}\nassumptions: {P.ASSUMPTIONS}\n"
               f"static admission ceiling (MODEL): " + ", ".join(f"{t} contents <= {P.c_admit_max(t)}" for t in tasks) + "\n")
        (out / "SUMMARY.txt").write_text(hdr + s + f"\nwall {round(time.time() - t0)} s\n")
        print(hdr + s, flush=True)
    else:
        rows = _pool_run(_onepoke_job, [(t, i) for t in tasks for i in range(a.n)], a.procs, out / "onepoke.jsonl")
        (out / "SUMMARY.txt").write_text("\n".join(json.dumps({k: r.get(k) for k in ("task", "i", "M_true", "m_push", "rise_mm", "tilt",
                                                                                    "spill", "viol", "error")}, default=float)
                                                   for r in rows) + "\n")


if __name__ == "__main__":
    main()
