"""nero/contents/behind_job.py -- OUR per-world job for the table-behind tasks (tray6_behind, box_behind): probe -> Theta -> static admission -> base command -> carry.  SIMULATION ONLY.
Sibling of runs/probe_run._e2e_job (called from same_worlds._job for tasks whose TaskDef.base is set); the fixed-base job is NOT touched.

  world      nero/base/smoke.behind_world(task, i): the ONE world list of both methods (AgentChord's behind.run_world uses the same function).
  episode    CarryEpisode(world, base="swerve", goal_support="counter2", wp=...): the probe runs in the SAME swerve scene the carry uses (base standing still; the base driver
             is idle, no base_move runs during the probe).  The probe code itself is unchanged.
  Theta      the probe's contents interval [c_lo, c_hi] (as runs/probe_run._e2e_job).
  static     carry_cert.static_cell(task=*_behind, spec = interval_spec(base task, c_lo, c_hi), wp): arm rows on the planned path + the support row on counter2
             (carry_cert.support_row, base-task branch).  Refused -> let go in place (the plan's fallback).
  base command backends/base_envelope.pick_command: the highest card command at which base_tip, base_torque and (tray) base_open_content ALL pass on Theta with the "measured"
             acceleration box (guarantee: sampled, n of the base card); none -> refused (reason recorded).  Every row of every command is recorded.
  carry      the proposer's plan compiled with that command (proposer/compile.compile_plan(cmd=)) -> CarryEpisode.wp -> carry.run_segments (the closed-chain planner;
             its base_move runs through the executor phase ("base_move", ref)).
  outcome    adapters/outcome_carry.measure (stack.outcome: success = finished AND goal AND never in U AND at rest in R).  U includes the base flags (nero/base/monitors.py)
             and the per-claw payload row (same_worlds._init_worker wraps CarryEpisode with strict_claw=True).
"""
from __future__ import annotations

import dataclasses
import functools
import time

import numpy as np

from world_model.v2.backends import outcome_carry as OCC
from world_model.v2.backends import base_envelope as BE
from world_model.v2.core import base_box as BX
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends.carry import probe as P
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import carry as CR
from world_model.v2.core import tasks as TK
from world_model.v2.runs import u_groups as UG
from world_model.v2.proposer import schema as S
from world_model.v2.proposer import compile as PC

BASE_FLAGS = ("wheel_liftoff", "base_world_contact", "load_world_contact", "route_unfinished")      # nero/base/monitors.py + drive.py (as agentchord_probe.nero.behind)
CHECK_CMD = BX.ROUTE_CMD      # USER 2026-12-04 ("Always 0.1"): the base command of a validation-only compile = the route command (core/base_box.ROUTE_CMD); the route check's margin
                              # depends on it.  A driven route always uses the admitted command (capped at the same value)
SOURCE = "measured"          # acceleration box of the base rows that ADMITS: the base card (MEASURED, sampled); "command" never admits (base_tip.py header)


def base_task(task):
    return TK.fixed_task(task)          # box_bookcase -> box (stack/tasks.FIXED_OF)


def _static(task, c_lo, c_hi, w, wp, com=None):
    """com (demo_runner oracle_theta, default None = unchanged): the true contents COM point [x, y, z] (object frame) -> the COM set of the rows is that point."""
    from world_model.v2.runs.carry import probe_select as PS
    return CC.static_cell(task, PS.round_out(c_lo, c_hi), w, spec=P.interval_spec(base_task(task), c_lo, c_hi, com=com, world=w), wp=wp)


def c_admit_max(task, wp, tol=0.01, world=None):
    """as probe.c_admit_max (bisection on the point interval [c, c]) with the behind task's static rows on wp.  `world` = the world the admission rows of the
    same run use (behind_job / v2_job pass theirs, so the probe's stop threshold and the admission agree; not cached: a world is not hashable);
    None = the task's default scene (cached)."""
    if world is None:
        from world_model.v2.backends import base_route as BR
        from world_model.v2.core.config import env_snapshot
        be = BR.default_backend()
        return _c_admit_max_default(task, wp, tol, getattr(be, "__name__", repr(be)), tuple(env_snapshot()))
    return _c_admit_max_on(task, wp, tol, world)


@functools.lru_cache(maxsize=None)
def _c_admit_max_default(task, wp, tol, backend=None, cfg=None):      # backend / cfg: cache-key parts (the geometry backend and every BIMANUAL_* setting change the answer: tau limit, probe method, planner, ...)
    bt = base_task(task)
    return _c_admit_max_on(task, wp, tol, dataclasses.replace(SM.task_world(bt), **dict(TK.task(task).world_kw)))     # the TASK's scene (box_bookcase: the bookcase)


def _c_admit_max_on(task, wp, tol, w):
    bt = base_task(task)
    lo, hi = P.prior_contents(bt)
    refuse = lambda c: _static(task, c, c, w, wp)["action"].startswith("refuse")
    if refuse(lo):
        return None
    if not refuse(hi):
        return hi
    a, b = lo, hi
    while b - a > tol:
        c = 0.5 * (a + b)
        a, b = (a, c) if refuse(c) else (c, b)
    return a


def _row(r):
    return dict(ok=bool(r.ok), margin=None if r.margin is None else float(r.margin), unit=r.unit, guarantee=r.guarantee, n=r.n, why=r.why,
                worst=CR._jsonable(r.worst), assumptions=CR._jsonable(getattr(r, "assumptions", None)))


def _rows_json(rows):
    return {f"{L:g}": {k: _row(v) for k, v in rr.items()} for L, rr in rows.items()}


def _first_viol(ep, probe_viol):
    v = probe_viol or ep.track["viol"]
    return None if not v else dict(kind=v.get("kind"), t=v.get("t"))


def _record_extras(rec, ep):
    """11-13 recording only (additive keys): contents_poses = pose of the loose contents body at start / after_probe / base_start<k> / base_end<k> / end (box and pot worlds; None for
    tray worlds); base.seg_acc_peak = per route segment the peak achieved base acceleration and its time (BA4)."""
    ep.mark_contents("end")
    rec["contents_poses"] = getattr(ep, "contents_poses", None)
    if isinstance(rec.get("base"), dict):
        rec["base"]["seg_acc_peak"] = [b.get("seg_acc_peak") for b in getattr(ep, "base_log", [])]


def _job_error(task, i, seed, e, ep=None):
    """a planner refusal (closed_chain.PlanRefused: the plan or its route fails the checks) is a REFUSAL record (refused_by "planner", with the reason), not an error.  The refusal comes from the
    plan build (plan_for), which can run after the probe phase but before the carry / base route start: no plan step was executed (sim; arms at the hold pose, base at its start).  Anything else: outcome "error"."""
    from world_model.v2.planners import closed_chain as CCP
    import traceback
    if isinstance(e, CCP.PlanRefused):
        steps = getattr(ep, "k", 0) if ep is not None else 0
        return dict(task=task, i=i, seed=seed, outcome="refused_planner", refused_by="planner", reason=str(e), refusal_reason=e.info.get("reason"),
                    robot="plan refused at plan build, before any plan step: no motion executed" if not steps else f"plan refused after {steps} control steps (the probe phase ran at the hold pose; the carry and the base route did not start)")
    return dict(task=task, i=i, seed=seed, outcome="error", error=repr(e), tb=traceback.format_exc()[-1200:])


def behind_job(args, method=None, adaptive=True):
    """args = (task, i, eps_lo, eps_free, plan).  task = tray6_behind | box_behind.  plan: dict(wp = the compiled WaypointPlan (any command), plan_dict = the proposer's accepted
    plan (compile_plan recompiles it at the world's command), fallback, belief, outside_b, plan_id).  -> record dict (never raises)."""
    task, i, eps_lo, eps_free, plan = args
    bt = base_task(task)
    t0 = time.time()
    seed = None
    try:
        seed, w = SM.behind_world(task, i)
        from world_model.v2.runs.carry import probe_select as PS
        if PS.is_v2(plan):                                   # schema-v2 plan (11-09): the LLM's probes -> coverage -> Rule 1 + base command -> Rule 2 re-ask -> carry
            return v2_job(task, i, seed, w, eps_lo, eps_free, plan, method, adaptive)
        wp0 = plan["wp"]
        ep = CR.CarryEpisode(w, m_hat=0.0, fric_comp=True, weld_solref=CC.WELD_STIFF, wp=wp0, base="swerve", goal_support=TK.task(task).goal_support)
        M = P.true_mass(ep)
        cmax = c_admit_max(task, wp0, world=w)
        M_stop = None if cmax is None else P.empty_mass(bt) + cmax
        pr = P.make_probe(ep, bt, eps_lo, eps_free, rng=np.random.default_rng(seed), noise=True, method=method, adaptive=adaptive)
        ep.mark_contents("start")
        c0 = P.prior_contents(bt)
        if not _static(task, *c0, w, wp0)["action"].startswith("refuse"):
            why = "no_probe_needed"                          # verdict "carry" on all of Theta_0 (static rows only; the base command is picked below on Theta)
            pr.M_lo, pr.M_hi = P.empty_mass(bt) + c0[0], P.empty_mass(bt) + c0[1]
        else:
            why = pr.run(M_stop=M_stop)
        ep.mark_contents("after_probe")
        probe_viol = ep.track["viol"]
        sound = bool(pr.M_lo - 1e-9 <= M <= pr.M_hi + 1e-9)
        rec = dict(task=task, i=i, seed=seed, probe_method=P.method_of(pr), probe_assumptions=P.method_assumptions(P.method_of(pr)), M_true=M, why=why,
                   rungs=pr.rungs, Theta=[pr.M_lo, pr.M_hi], theta_sound=sound, peak_u=round(getattr(pr, "peak_u", 0.0), 4), probe_time_s=getattr(pr, "probe_time_s", None),
                   probe_viol=probe_viol, probe_track=dict(pr.track), theta_world=CR._theta(w), base_cmd=None, base_rows=None,
                   u_read_max=round(float(getattr(pr, "u_read_max", 0.0)), 4), guard_events=list(getattr(pr, "guard_events", [])), probe_summary=getattr(pr, "summary", None),
                   sim_abort=getattr(pr, "sim_abort", None), base_source=SOURCE)
        decision, wp = None, None
        if why in ("free", "no_probe_needed"):
            c_lo, c_hi = pr.M_lo - P.empty_mass(bt), pr.M_hi - P.empty_mass(bt)
            st = _static(task, c_lo, c_hi, w, wp0)
            decision = dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], contents=[c_lo, c_hi], refused_by=None)
            if decision["a_admit"] is None:
                decision["refused_by"] = "static"
            if plan.get("belief"):                           # v1 Rule 2 removed with the v1 schema
                raise ValueError("v1 plan with a belief B: the v1 proposer schema is retired (USER 11-19); send a schema-v2 plan")
            if decision["a_admit"] is not None:              # base command: highest card command with every base row passing on Theta
                cmd, rows = BE.pick_command(task, P.interval_spec(bt, c_lo, c_hi, world=w), None, SOURCE, wp=wp0, world=w)
                rec.update(base_cmd=cmd, base_rows=_rows_json(rows))
                if cmd is None:
                    decision = dict(decision, action="refuse (base command)", a_admit=None, refused_by="base_cmd",
                                    why_base={L: [k + ": " + v.why for k, v in rr.items() if not v.ok] for L, rr in rows.items()})
                else:
                    try:
                        wp = (PC.compile_plan(plan["plan_dict"], task, world=w, build=False, cmd=cmd).wp if plan.get("plan_dict")
                              else dataclasses.replace(wp0, base=tuple((a, r, cmd) for a, r, _ in wp0.base)))
                    except S.PlanRejected as e:
                        decision = dict(decision, action="refuse (compile at command)", a_admit=None, refused_by="compile", why_compile=[e.stage, list(e.reasons)])
        rec["decision"] = decision
        if decision and decision["a_admit"] is not None:
            ep.wp, ep.cc = wp, None                          # the carry runs the plan at the picked command (the geometry key ignores the command)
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
            if plan.get("fallback"):                          # the proposer's fallback: the object is still on its start support (counter 1)
                ep.run_phases(PC.fallback_phases(plan["fallback"], ep))
                rec["fallback"] = list(plan["fallback"])
            else:
                ep.run_phases([("hold", 0.3), ("weld", False), ep.retreat_phase(), ("hold", 0.5)])
            okR, whyR = ep.in_R()
            rec["refuse_end_in_R"] = [okR, whyR]
            rec["outcome"] = "refused_in_R" if okR and not ep.track["viol"] else "refused_bad"
        rec["any_U"] = bool(probe_viol or ep.track["viol"] or any(s["nominal"]["viol"] for s in rec.get("carry", {}).get("segments", []))
                            or rec.get("carry", {}).get("pre_hold_viol"))             # 11-12 B12: the ramp / hold between probe and carry
        rec["recovery"] = UG.recovery_of(rec.get("carry", {}).get("segments"))                  # 11-12 B4 step 1: recorded, not in the outcome
        rec["recovery_bad"] = UG.recovery_bad(rec["recovery"])
        carried = "carry" in rec
        rec.update(OCC.measure(ep, task, carried, rec["any_U"], rec["carry"]["pre_hold_viol"] if carried else None, refused=not carried, reason=rec["outcome"],
                               end_in_R=tuple(rec["carry"]["end_in_R"] if carried else rec["refuse_end_in_R"])))
        bl = getattr(ep, "base_log", [])
        fl = set(ep.bmon.flagged)
        rec["base"] = dict(base_cmd=rec["base_cmd"], n_base_edges=len(bl), n_aborted=sum(1 for b in bl if b.get("aborted")),
                           route_end_err_mm=[b.get("err_mm") for b in bl], route_end_err_m=[b.get("err_m") for b in bl],   # route_end_err_mm holds METRES (legacy name)
                            route_end_err_deg=[b.get("err_deg") for b in bl],
                           U_flags={k: (k in fl) for k in BASE_FLAGS}, first_viol=CR._jsonable(ep.track["viol"]), base_end_pose=[float(v) for v in ep.sb.pose()],
                           U_flags_ever=sorted(ep.bmon.flagged_ever))             # 11-12: never reset within the episode (nominal path)
        _record_extras(rec, ep)
        rec["first_U"] = _first_viol(ep, probe_viol)
        rec["wall_s"] = round(time.time() - t0, 1)
        return rec
    except Exception as e:
        return _job_error(task, i, seed, e, ep=locals().get("ep"))


def true_com(ep):
    """the TRUE contents COM [x, y, z] in the object frame (scenes.object_truth): for the oracle_theta arm only."""
    import mujoco
    from world_model.v2.backends.scenes import contents as SC
    mujoco.mj_forward(ep.m, ep.d)
    return tuple(float(v) for v in SC.object_truth(ep.m, ep.d)["contents_com"])


def v2_job(task, i, seed, w, eps_lo, eps_free, plan, method=None, adaptive=True, make_skills=None, ctx_extra=None, oracle_com=False, hooks=None):
    """the schema-v2 per-world run for a table-behind task (probe_select.run_world with this module's static rows, base command pick and compile-at-command) + the base summary.
    demo_runner extras (all default off = unchanged): ctx_extra = extra probe_select.Ctx fields (theta_mode, on_phase, dry, coverage_mode); oracle_com = the static rows and the base
    command are computed with the TRUE contents COM point; hooks(ep) is called once the episode exists (phase wrapper)."""
    from world_model.v2.runs.carry import probe_select as PS
    bt = base_task(task)
    t0 = time.time()
    try:
        wp0 = plan["wp"]
        ep = CR.CarryEpisode(w, m_hat=0.0, fric_comp=True, weld_solref=CC.WELD_STIFF, wp=wp0, base="swerve", goal_support=TK.task(task).goal_support)
        ep.mark_contents("start")
        com = true_com(ep) if oracle_com else None
        if hooks is not None:
            hooks(ep)
        ctx = PS.Ctx(task=task, pt=bt, i=i, seed=seed, ep=ep, world=w, plan=plan, eps_lo=eps_lo, eps_free=eps_free,
                     static=lambda lo, hi, wp: _static(task, lo, hi, w, wp, com=com), cmax=lambda wp: c_admit_max(task, wp, world=w),
                     check=lambda pl: PC.compile_plan(pl, task, world=w, cmd=CHECK_CMD), method=method, adaptive=adaptive, behind=True,
                     cmd=lambda lo, hi: BE.pick_command(task, P.interval_spec(bt, lo, hi, com=com, world=w), None, SOURCE, world=w),
                     cmd_wp=lambda lo, hi, wp_: BE.pick_command(task, P.interval_spec(bt, lo, hi, com=com, world=w), None, SOURCE, wp=wp_, world=w),
                     at_cmd=lambda pd, cmd: PC.compile_plan(pd, task, world=w, build=False, cmd=cmd).wp, rows_json=_rows_json, make_skills=make_skills,
                     **(ctx_extra or {}))
        rec_extra = dict(oracle_com=list(com)) if com is not None else {}
        rec = PS.run_world(ctx)
        rec.update(rec_extra)
        if rec.get("dry"):
            return rec
        rec["base_source"] = SOURCE
        bl = getattr(ep, "base_log", [])
        fl = set(ep.bmon.flagged)
        rec["base"] = dict(base_cmd=rec["base_cmd"], n_base_edges=len(bl), n_aborted=sum(1 for b in bl if b.get("aborted")),
                           route_end_err_mm=[b.get("err_mm") for b in bl], route_end_err_m=[b.get("err_m") for b in bl],   # route_end_err_mm holds METRES (legacy name)
                            route_end_err_deg=[b.get("err_deg") for b in bl],
                           U_flags={k: (k in fl) for k in BASE_FLAGS}, first_viol=CR._jsonable(ep.track["viol"]), base_end_pose=[float(v) for v in ep.sb.pose()],
                           U_flags_ever=sorted(ep.bmon.flagged_ever))             # 11-12: never reset within the episode (nominal path)
        _record_extras(rec, ep)
        rec["first_U"] = _first_viol(ep, rec["probe_viol"])
        rec["wall_s"] = round(time.time() - t0, 1)
        return rec
    except Exception as e:
        return _job_error(task, i, seed, e, ep=locals().get("ep"))
