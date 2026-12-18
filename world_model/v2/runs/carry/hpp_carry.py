"""runs/carry/hpp_carry.py -- the HPP carry of ONE world of the geometry loop: admission rows, the plan's recovery programs, execution through executor.run_segments.  SIMULATION ONLY.
(USER 2026-12-09 "HPP only": steps H1.2-H1.6.)

run_world(task, i, world_truth, gw, cp, ...) -> the run record dict geom_loop._map_run reads (never raises for a refusal: refused_by names it).
Input: cp = proposer/compile.CompiledPlan of a SET world with cp.hpp (the HPP plan: planners/hpp_goal_planner via planners/select, planned on the set's planning point world).
Steps, in order (the first failing one ends the run; with no probe nothing has moved before the execution step, with the probe the crate is welded and the refusal lets go in place):
  1 base_cmd        backends/base_envelope.pick_command_held at the plan's base command and its own carry configurations (the MEASURED base card rows: base_tip, base_torque, claw_dynamic, base_open_content for trays) on the PRIOR contents
  2 static          backends/hpp_static.admit_plan: the arm-side rows on the HPP samples over the PRIOR contents interval
                    + the planned-path rows (hpp_static.planned_path_rows, contents-independent, before anything moves): closed chain of the timed arm references (EPS_CC_POS / EPS_CC_ROT) -> "hpp_closed_chain", planned crate tilt vs U obj_tilt_deg -> "hpp_obj_tilt"; every timed arm sample inside the MJCF joint ranges -> "hpp_joint_limit"; run again on the timing at a_plan (step 3)
  2b probe          (USER 2026-12-10 "Always probe when needed": whether or not the plan lists it) when step 1 or 2 refuses the prior: the free parts G0 G1 G2 and the weld-on run (payload guess 0), then the contents probe (backends/carry/probe.make_probe,
                    default claw_guard, its MEASURED calibration, unchanged numbers; rest-pose rows = the planned grasp arms, hpp_static.rest_envelope; stops at e + hpp_static.c_admit_max) weighs the welded
                    crate.  Steps 1 and 2 are then judged again on the probed interval (runs/hpp_wb_smoke's decision rule): refuse -> "base_cmd" / "static", the claws let go in place.  A prior that passes both
                    runs no probe.  Re-asks (Rule 2 / T2 / T4) are not on this path (hpp_static.ROWS_NOT_COVERED)
  3 timed recheck   a_plan = min(plan a_plan, a_admit / sqrt 2)  (MODEL as runs/hpp_wb_smoke: a per-axis world-frame bound gives at most sqrt 2 times it on a rotated robot-frame axis), re-timed on the same splines;
                    planners/hpp_planner.recheck: the timed path's coal clearance against its need (USER 2026-11-29 "yes to 1"); below need -> "hpp_timed_clearance"; the checker could not run -> "hpp_error"
  4 recovery        planners/hpp_recovery.HppPlan: the proposer's per-step recovery skill becomes the stored backup of the matching part (retrace / set_down: follow the planned spline back to the start support or on to the
                    goal support; hold / let_go: stop on the path clock, then hold / release).  A skill or target the plan's path does not cover -> PlanRefused reason hpp_recovery_not_covered -> refused_by "hpp_recovery_not_covered"
  5 execute         the free parts G0 G1 G2 and the weld-on as runs/hpp_wb_smoke does (ep.run_phases, ep.set_hold at the planned grasp arms; already run before a probe), after a probe the payload feedforward ramps to the interval
                    centre, then executor.run_segments on P1 P2 P3 release (family=False: the counterfactual families are not run; branch_backups=False: no interrupt is injected here, the stored backups are armed and
                    used when a run-time event stops the plan)
                    weigh_com (A2, 2026-12-14; config().weigh_com, default prior = the lines above): xy / xy_rungs / xy_tilt / xy_accel (claw_guard only) turn the weighing's wrench reads into a measured contents-COM
                    box (probe_com.py; objects.Measured on Contents.meas), run no stop on the prior c_admit_max (M_stop None), and judge steps 1 and 2 on that box and on the measured claw loads.  Record: run["probe"]["com"].
Numbers: nothing new.  cmd = core/base_box.ROUTE_CMD (USER 2026-12-04), a_plan default = planners/hpp_planner.A_PLAN_DEFAULT (USER 2026-12-04), a_recovery = carry.A_BACKUP (ASSUMED there), the holds of the backup
programs (HOLD_S, SETTLE_S) are USER 2026-12-10 ("Approved those stuff") here (listed in `assumptions`).
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import time
import types

import numpy as np

from world_model.v2.planners import hpp_recovery as HR
from world_model.v2.core.config import config

SQRT2 = float(np.sqrt(2.0))
RECOVERY_SKILLS = ("retrace", "set_down", "hold", "let_go")          # the recovery skills of schema.STEP_SKILLS an HPP plan can run (the rest: hpp_recovery_not_covered)
HOLD_S = 1.0               # USER 2026-12-10 ("Approved those stuff") [s]: the hold after a "hold" recovery's path stop
SETTLE_S = 0.3             # USER 2026-12-10 ("Approved those stuff") [s]: the hold before the weld opens in a recovery that lets go
RELEASE_HOLD_S = 0.6       # USER 2026-12-10 ("Approved those stuff") [s]: the hold after the weld opens (= the hold of tests/sim/test_hpp_recovery_sim._tail)
PART_OF_SKILL = HR.PART_OF_SKILL        # a step's part: lift -> P1, place -> P3, every other motion step (move, base_move) -> P2 (planners/hpp_recovery; the compile checks use the same map)


def assumptions():
    return dict(HOLD_S=dict(value=HOLD_S, tag="USER 2026-12-10"), SETTLE_S=dict(value=SETTLE_S, tag="USER 2026-12-10"), RELEASE_HOLD_S=dict(value=RELEASE_HOLD_S, tag="USER 2026-12-10"),
                a_plan_rule="MODEL a_plan = min(plan a_plan, a_admit / sqrt 2) (runs/hpp_wb_smoke)", base_cmd="USER 2026-12-04 core/base_box.ROUTE_CMD",
                contents="the PRIOR interval unless the weigh probe ran (then the interval it left: its upper bound stays the prior's when the object did not hang free); the rows hold over all of it or the world is refused",
                planning_world="HPP plans on geom_world.point_world(set): the set's widths are not in the HPP clearances (hpp_problem grasp mode takes a sim world)")


def lift_reach_row(parts):
    """the lift-reachability row: every sample of the HPP P1 part (the lift that runs), both arms, against the joint limits (backends/lift_reach.check_path; JOINT_MARGIN_MIN ASSUMED).  -> LiftReach."""
    from world_model.v2.backends import hpp_static as HS_
    from world_model.v2.backends import lift_reach as LR
    q = np.asarray(parts["P1"]["q"], float)
    return LR.check_path({s: q[:, HS_.COL[s]] for s in LR.SIDES})


def refusal(code, why, **extra):
    """the run record of a refusal (decision.action / refused_by / refused), nothing moved."""
    return dict(outcome="refused", refused_by=code, refused=why, decision=dict(action=f"refuse ({code})", why=why), **extra)


def recovery_backups(cp, hplan, ep_retreat):
    """{part: stored backup phases} for P1 P2 P3 from the compiled steps' recovery skills, each checked against the plan's path (HppPlan.plan_recovery dry run at mid-part).  Raises
    core.types.PlanRefused(reason="hpp_recovery_not_covered") for a skill outside RECOVERY_SKILLS or a target off the planned path.  Steps of the grasp phase (pre-grasp base move, grasp) have no HPP
    recovery (the free parts hold nothing): skipped.  A part without a proposed step gets none (the HPP default stop / hold stays).  Steps of one part that name different recovery skills are refused by name (one stored backup per part)."""
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.planners import hpp_recovery as HR
    per = {}
    for st in cp.steps:
        part = HR.part_of_step(st)
        if part is None:
            continue
        per.setdefault(part, []).append(st["backup"])
    out, cover = {}, {}
    for part, skills in per.items():
        sk = skills[0]
        if len(set(skills)) > 1:                                             # one stored backup per part: steps of a part with different recovery skills cannot all be kept
            raise PlanRefused(f"hpp_recovery: the steps of {part} name different recovery skills {skills}; an HPP plan stores one backup per part", reason="hpp_recovery_not_covered", part=part, skills=list(skills))
        if any(x not in RECOVERY_SKILLS for x in skills):
            bad = [x for x in skills if x not in RECOVERY_SKILLS][0]
            raise PlanRefused(f"hpp_recovery: the recovery skill {bad!r} of a {part} step is not covered by an HPP plan (covered: {RECOVERY_SKILLS})", reason="hpp_recovery_not_covered", part=part, skill=bad)
        if sk in ("retrace", "set_down"):
            sup = hplan.start_support if (sk == "retrace" or part in ("P1", "P2")) else hplan.goal_support
            goal = HR.RecoveryGoal(sup)
            path = hplan.plan_recovery(HR.BranchState(part, 0.5), goal)      # raises hpp_recovery_not_covered off the path
            out[part] = [("wb_recover", goal.to_json()), ("hold", SETTLE_S), ("weld", False), ("hold", RELEASE_HOLD_S)]
            cover[part] = dict(skill=sk, target=sup, end=path.end, T_s=round(path.T, 3))
        elif sk == "hold":
            out[part] = [("wb_stop",), ("hold", HOLD_S)]
            cover[part] = dict(skill=sk, target="stop on the path clock")
        else:                                                                # let_go: stop, release in place, back off
            out[part] = [("wb_stop",), ("hold", SETTLE_S), ("weld", False), ep_retreat, ("hold", RELEASE_HOLD_S)]
            cover[part] = dict(skill=sk, target="release in place")
    return out, cover


def _solution_bytes(plan):
    meta = plan.provenance.get("meta") or {}
    pj = pathlib.Path(plan.provenance["problem"])
    f = pj.parent / "cache" / f"{meta.get('key')}.json"
    return f.read_bytes() if f.exists() else json.dumps(meta, sort_keys=True, default=str).encode()


def _ease_off(ep, pr=None):
    """after a refusal that comes once the crate is welded: ramp the feedforward to 0, open the welds in place, back the claws away (runs/hpp_wb_smoke's refuse path; the plain let-go retreat)."""
    from world_model.v2.backends.carry import carry as CR
    if pr is not None:
        pr._ramp(0.0, 0.5)
    ep.run_phases([("hold", 0.3), ("weld", False), ("retreat", CR.RETREAT, 0.8), ("hold", 0.5)])


def base_tracks(ep):
    """the base tracking error of every whole-body piece this episode ran, in order (a record, never a decision input): pos_err_m / yaw_err_deg = p50 / p95 / max over the piece; end_err_* = the base
    pose minus the planned end at the moment the piece's clock ended (the drive has no settle phase: the next piece starts there)."""
    out = []
    for r in getattr(ep, "base_log", None) or []:
        if r.get("kind") != "wb_track":
            continue
        e = np.asarray(r["end"], float)[:3] - np.asarray(r["end_ref"], float)[:3]
        out.append(dict({k: r[k] for k in ("n", "moves", "pos_err_m", "yaw_err_deg", "gate_min", "clock_r_min")}, end_err_m=float(np.hypot(e[0], e[1])),
                        end_err_deg=float(np.degrees(np.arctan2(np.sin(e[2]), np.cos(e[2]))))))
    return out


def close_grasp(ep, q_hold, run, assign=None):
    """the weld of an HPP carry, behind the executor's SERVO CHECK (executor.wait_for_grasp; USER 2026-12-14 "yes add the grip check"): reached -> the claws close, ep.set_hold(q_hold), None; missed -> nothing is
    welded, the arms keep their command, returns the refusal text.  run["hpp"]["grasp"] = the arms' error at the weld; true_claw_tab_mm = claw TCP to tab centre read from the sim (a record only,
    never a decision input: it holds the base's parking error and the measuring error too)."""
    from world_model.v2.executor import executor as XE
    from world_model.v2.robots.nero_arm import gripper as G
    ok, e, waited = XE.wait_for_grasp(ep, q_hold)                          # the claws are still open here
    g = run["hpp"]["grasp"] = dict({k: float(e[k]) for k in ("tcp_err_mm", "tcp_err_deg", "q_residual_inf")}, reached=ok, settle_s=round(waited, 3), settle_max_s=XE.GRASP_SETTLE_MAX_S,
                                   tol=dict(mm=XE.GRASP_TOL_MM, deg=XE.GRASP_TOL_DEG, tag="ASSUMED (user-accepted 11-20)"), true_claw_tab_mm=claw_tab_mm(ep, assign))
    if not ok:
        g["refused"] = XE.grasp_missed(e, waited)
        return g["refused"]
    ep.run_phases([("claw", 0.0, None)])                                   # close on the handles (the handle stops the jaws), then attach
    e = ep.tcp_error(q_hold)
    g["closed"] = dict(tcp_err_mm=float(e["tcp_err_mm"]), tcp_err_deg=float(e["tcp_err_deg"]), opening_frac={s: round(float(G.opening_frac(ep.m, ep.d, s)), 4) for s in ("left", "right")}, true_claw_tab_mm=claw_tab_mm(ep, assign))
    ep.set_hold(q_hold)
    return None


def problem_key_error(problem_json, key):
    """None when the problem.json on disk is the problem the solution `key` was solved for (planners/hpp_planner.content_key of the file equals the plan's key), else the reason text (review 2026-12-15, item 22:
    another plan written to the same folder is never read in place of this plan's problem).  A plan without a key cannot be matched: also a reason."""
    from world_model.v2.planners import hpp_planner as HPL
    if not key:
        return "the plan carries no solution key (provenance meta key): the problem.json on disk cannot be matched to it"
    on_disk = HPL.content_key(problem_json)
    return None if on_disk == key else f"the problem.json on disk ({problem_json}) has content key {on_disk[:12]}, the plan's solution key is {str(key)[:12]}: it is another plan's problem"


def plan_assign(problem_json, key=None):
    """{claw: tab} of the HPP problem's grasp record (problem["grasp"]["plan"]["assign"], backends/hpp_problem; the one source of the claw-to-tab pairing); the default pairing when the plan names none.
    key (the plan's solution key; None = not checked): raises core.types.PlanRefused(reason="planner_defect") when the file on disk is not that plan's problem."""
    if key is not None and problem_key_error(problem_json, key):
        from world_model.v2.core.types import PlanRefused
        raise PlanRefused("hpp: " + problem_key_error(problem_json, key), reason="planner_defect", part="")
    plan = (json.loads(pathlib.Path(problem_json).read_text()).get("grasp") or {}).get("plan") or {}
    return dict(plan.get("assign") or {"left": "left", "right": "right"})


def claw_tab_mm(ep, assign=None):
    """{claw: distance [mm] of the claw TCP from the centre of the tab it takes} in the sim (sim truth).  assign = {claw: tab} from the problem's grasp record (plan_assign; default: each claw its own side).
    The planned value is nyu_hold.SHIFT_M = 55 mm, not 0."""
    p = lambda n: ep.d.site_xpos[ep.m.site(n).id]
    a = assign or {"left": "left", "right": "right"}
    return {s: round(1e3 * float(np.linalg.norm(p(f"{s}_arm_ee_grasp") - p(f"obj_grasp_{a[s]}"))), 2) for s in ("left", "right")}


def com_frame(segs, gw, task):
    """the frame the weighing's wrench COM is expressed in (backends/carry/probe_com module doc 3), from the PLAN and the measured geometry (robot-side numbers; never the truth world, review 12-15):
    yaw_c = the planned crate yaw at the rest (hpp_static.quat_yaw of the crate pose of the first P1 sample), yaw_hw = the measured crate yaw half-width, e_hw / e_hz = the crate-pose half-widths in
    object axes (contents_specs.com_offset_hw of the set; zero for a sim world), o_z = the planned claw height above the box bottom (the planning point world's grasp_z), c_e_z = the empty crate's
    COM height (MODEL, the planning point world's crate), box_outer = the UPPER crate size (the clearance of a tilt)."""
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.core import tasks as TK
    bt = TK.fixed_task(task)
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    crate_rest = np.asarray(fq["P1"][0][-7:], float)
    fr = dict(yaw_c=float(HS.quat_yaw(crate_rest[3:7])))
    pw = GW.point_world(gw) if CS.is_set_world(gw) else gw
    lo, hi = P.prior_contents(bt)
    fr.update(o_z=float(pw.grasp_z), c_e_z=float(P.interval_spec(bt, lo, hi, world=pw).empty_com[2]))
    if CS.is_set_world(gw):
        hw = CS.com_offset_hw(gw)
        fr.update(yaw_hw=float(GW.geo_bounds(gw)["crate"]["yaw_hw"]), e_hw=(float(hw[0]), float(hw[1])), e_hz=float(hw[2]), box_outer=tuple(float(v) for v in GW.grown_world(gw).box_outer))      # the UPPER crate size: the clearance of a tilt
    else:
        fr.update(box_outer=tuple(float(v) for v in pw.box_outer))
    return fr


def probe_ids(plan_pd):
    """the probe skill ids of a plan dict (v2 / v3 reply forms: ["weigh"] or [{"skill": "weigh"}])."""
    return tuple(q["skill"] if isinstance(q, dict) else q for q in (plan_pd or {}).get("probes", []))


def believed_scene(gw):
    """the scene the robot believes (robots/yor_base/clearance_probe.Believed): the grown set scene the plan was made on (backends/geom_world._episode(gw)), as hull vertex sets."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.robots.yor_base import clearance_probe as CP
    be = GW._episode(gw)
    return CP.believed_from_model(be.m, be.d)


def run_world(task, i, world_truth, gw, cp, *, td, static_log, out_dir=None, timeout_s=None, probe=True, plan_probes=(), ab=None):
    """see the module doc.  td = core.tasks.task(task); static_log: the list geom_loop reads the admission rows from (every admission dict is appended).
    ab (runs/weigh_com_ab.py only; None = everything below as before): dict(options=(names of weigh_com options,)) -- ONE probe run records every option's COM box (weigh_com "all", the probe always runs), the
    verdict of every option is judged on the probed interval WITHOUT moving anything (the dry admission: steps 1-4), then the post-probe episode state is restored and the plan is carried once per distinct
    admitted a_plan; -> dict(ab=dict(options={name: verdict}, carries=[...]), probe=..., ...) (see _ab_part).
    probe (USER 2026-12-10 "Always probe when needed"): when the base or static rows refuse the PRIOR contents the weigh probe runs after the grasp, whether or not the plan lists it; probe=False (tests, a run
    with no sim) admits on the prior only and refuses before anything moves.  plan_probes: the plan's probe ids (probe_ids(plan_pd)), recorded only."""
    from world_model.v2.backends import base_envelope as BE
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends import outcome_carry as OCC
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.core import base_box as BX
    from world_model.v2.core import registry as RG
    from world_model.v2.core import tasks as TK
    from world_model.v2.core.types import BimanualPlan, PlanRefused
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.planners import hpp_recovery as HR
    from world_model.v2.backends.strict_claw import install as strict_claw
    from world_model.v2.robots.nero_arm.travel_pose import tucked_q
    from world_model.v2.backends import base_route as BR
    from world_model.v2.backends import lift_reach as LR_
    h = cp.hpp
    if h is None:
        return refusal("planner_refused", "the compiled plan carries no HPP plan (a set-world compile builds one; proposer/compile.build_hpp)")
    t0 = time.time()
    plan, parts, cmd = h["plan"], h["parts"], float(h["cmd"])
    pw = GW.point_world(gw)
    bt = TK.fixed_task(task)
    lo, hi = P.prior_contents(bt)
    want_probe = bool(probe)
    run = dict(task=task, i=i, planner=dict(name="hpp", key=(plan.provenance.get("meta") or {}).get("key"), cmd=cmd, problem=plan.provenance.get("problem"), goal=cp.planner.get("goal_candidate"),
                                          solve=dict(cached=(plan.provenance.get("meta") or {}).get("cached"), total_s=(plan.provenance.get("meta") or {}).get("total_s"),
                                                     workers=(plan.provenance.get("meta") or {}).get("workers"))),
               hpp=dict(rows_covered=list(HS.ROWS_COVERED), rows_not_covered=list(HS.ROWS_NOT_COVERED), assumptions=assumptions(), prior_contents=[float(lo), float(hi)], plan_probes=list(plan_probes)), v2=dict(attempts=[]))

    tl = (plan.provenance.get("meta") or {}).get("tilt")                    # claw tilt (2026-12-15): the tilt HPP solved at the handles, + = tips down (nyu_hold's pitch), and the closed opening for it
    if tl:
        from world_model.v2.backends.carry import nyu_hold as NH
        try:
            exact = {s_: dict(frac=float(NH.hold_opening(pitch=abs(float(v)))["frac"]), theta_rad=float(NH.hold_opening(pitch=abs(float(v)))["theta"])) for s_, v in tl["tilt_deg"].items()}     # MODEL: nyu_hold.hold_opening(pitch=), the opening for the exact solved tilt of each claw
        except RuntimeError as e:
            exact = dict(error=str(e)[:200])
        planned = tl.get("finger_theta_rad")                                  # the jaw angle the plan's collision model had (locked per part)
        agree = None if (planned is None or "error" in exact) else max(abs(planned[s_] - exact[s_]["theta_rad"]) for s_ in planned)
        run["hpp"]["claw_tilt"] = dict(tilt_deg=tl["tilt_deg"], range_deg=tl["range_deg"], range_tag=tl["range_tag"], planned_finger_theta_rad=planned, hold_opening_exact=exact,
                                       planned_vs_exact_theta_max_diff_rad=agree, claw_crate_clear_m=tl.get("claw_crate_clear_m"),
                                       note="the executor closes the claw to command 0 and the tab stops the jaws (hpp_carry.close_grasp): the plan's jaw angle is the collision model and a record, the real stop opening is set by contact")

    def base_rows(c_lo, c_hi, tag, meas=None):
        """the base command rows (the MEASURED base card, set world) at the plan's own carry configurations on the contents interval [c_lo, c_hi]; -> the picked command or None; the rows go in run["base_rows"][tag].
        meas (A2, weigh_com != prior): the weighing's measured COM box / claw loads (objects.Measured); None = the whole interior, as before."""
        best, rows = BE.pick_command_held(task, CS.upper_spec(task, c_lo, c_hi, gw) if meas is None else CS.upper_spec(task, c_lo, c_hi, gw, meas=meas), poses, (cmd,), "measured", world=gw)
        run["base_rows"] = {str(cmd): {k: dataclasses.asdict(r) for k, r in rows[cmd].items()}}          # the latest evaluation (geom_loop._rows_of reads this key); the prior's is kept apart
        if tag == "prior":
            run["base_rows_prior"] = run["base_rows"]
        bad = {k: (r.why if hasattr(r, "why") else "") for k, r in rows[cmd].items() if not r.ok}
        return best, bad

    pj = pathlib.Path(plan.provenance["problem"])
    sol_key = (plan.provenance.get("meta") or {}).get("key")
    sol_json = pj.parent / "cache" / f"{sol_key}.json"
    mismatch = problem_key_error(pj, sol_key)                   # the recheck and the claw-to-tab pairing read this file: it must be this plan's problem
    if mismatch:
        return dict(run, **refusal("planner_defect", mismatch[:400]))

    def timed_recheck(segs, only=None, skip=(), tag=""):
        """planners/hpp_planner.recheck on the timed parts of `segs` (only = just these parts; skip = not these).  -> {part: summary}; raises core.types.PlanRefused (hpp_timed_clearance | hpp_error)."""
        if problem_key_error(pj, sol_key):
            raise PlanRefused("hpp: " + problem_key_error(pj, sol_key), reason="planner_defect", part="")
        P_ = json.loads(pj.read_text())
        rows = {n: v for n, v in HP.recheck_rows(segs, P_["mapping"]).items() if (only is None or n in only) and n not in skip}
        rc = HPL.recheck(pj, sol_json, rows, pj.parent / f"recheck_w{i}{tag}.json")
        return {n: dict(ok=v["ok"], n=v["stats"]["n_samples"], min_grown=v["stats"]["min_grown_pair_real_clearance_m"]) for n, v in rc["parts"].items()}

    def recheck_refusal(e):
        code = e.info.get("reason") if e.info.get("reason") in ("hpp_timed_clearance", "claw_tilt_violation") else "hpp_error"
        run["hpp"]["recheck"] = dict(ok=False, reason=e.info.get("reason"), detail=str(e)[:600])
        return code, str(e)[:600]

    def base_refusal(bad, c_lo, c_hi):
        return refusal("base_cmd", f"no base row set passes at the plan's base command {cmd} on the contents [{c_lo:.4g}, {c_hi:.4g}] kg: {json.dumps({k: str(v)[:160] for k, v in bad.items()})}")

    try:
        HS.weld_continuity(parts)
        poses = HS.held_poses(plan.segments)
    except ValueError as e:
        return dict(run, **refusal("hpp_planned_path", str(e)[:400]))
    # 0 lift reachability (2026-12-15, shelf review 26): the lift that runs is HPP's P1 path; a sample closer than JOINT_MARGIN_MIN (ASSUMED) to a joint limit refuses (box_shelf world 9 of the first card: the
    #   lift reached a limit, margin 0.000 rad, claw 39 N > F_cap 25 N); carry.py keeps path_unreachable out of U, nothing else stops it.  Sampled at the P1 samples, nothing has moved.
    lr = lift_reach_row(parts)
    run["lift_reach"] = dict(ok=lr.ok, why=lr.why, side=lr.side, joint=lr.joint, margin_min=lr.margin_min, index=lr.index, margin_floor_rad=LR_.JOINT_MARGIN_MIN, floor_tag="ASSUMED", guarantee=lr.guarantee)
    if not lr.ok:
        return dict(run, **refusal("lift_unreachable", lr.why, evidence=dict(arm=lr.side, joint=lr.joint, margin_rad=lr.margin_min, sample=lr.index)))
    # 1 base command rows on the PRIOR contents; with no probe to run a refusal ends the world here, nothing has moved
    best, bad = base_rows(lo, hi, "prior")
    if best is None and not want_probe:
        return dict(run, **base_refusal(bad, lo, hi))
    box = BX.box_of(cmd)
    lim = (box.v, box.a, box.w, box.alpha)
    a0 = float(plan.provenance["a_plan"])

    # steps 2-5 are physics / admission on SIM worlds (the planning point world, the truth world): the truth backend, never the set override (backends/geom_world._guard)
    def truth_part():
        # 2 static rows on the HPP samples, prior contents
        st, ps, be = HS.admit_plan(task, pw, parts, plan.segments, lo, hi)
        st["hpp"] = dict(rows_covered=list(HS.ROWS_COVERED), rows_not_covered=list(HS.ROWS_NOT_COVERED), world="geom_world.point_world(set)", contents=[float(lo), float(hi)], stage="prior")
        static_log.append(st)
        refused0 = st["action"].startswith("refuse") or st["a_admit"] is None
        run["static"] = dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"])
        run["hpp"]["planned_path"] = dict(a_plan=a0, rows=st["planned_path"])
        if st["planned_path_refused"]:                                      # the planned path itself leaves the closed chain / tilts the crate: no contents interval changes that, nothing has moved
            return dict(run, **refusal(st["planned_path_refused"][0][0], "; ".join(w for _, w in st["planned_path_refused"])))
        probing = want_probe and (best is None or refused0 or ab is not None)          # ab: the probe always runs (one probe run, every option judged on its reads)
        if refused0 and not probing:
            return dict(run, **refusal("static", f"{st['action']}: u_nom {st['u_nom']}, a_admit {st['a_admit']} on the prior contents [{lo}, {hi}] kg"))
        c_lo, c_hi, pr, meas = float(lo), float(hi), None, None
        ep = None
        opt = "all" if ab is not None else config().weigh_com             # A2: the contents-COM set the admission uses after the weighing (default prior = today's rule); ab: every option's box from one run
        run["hpp"]["weigh_com"] = opt
        weigh_fallback = None
        if opt != "prior":                                                # a missing COM calibration is a NAMED refusal of the option, found before anything runs: the prior's verdicts, the reason recorded
            weigh_fallback = P.com_calib_missing(bt, opt) if P.PROBE_METHOD == "claw_guard" else f"weigh_com {opt!r} needs the claw_guard probe, not {P.PROBE_METHOD!r}"
            if weigh_fallback:
                run["hpp"]["weigh_com_requested"], opt = opt, "prior"
                run["hpp"]["weigh_com"], run["hpp"]["weigh_com_fallback"] = opt, weigh_fallback
                print(f"weigh_com fallback to prior: {weigh_fallback}", flush=True)
        if probing:
            # 2b the contents probe (weigh), after the grasp: the crate is welded, still on its support, the arms at the planned grasp.  Its rest-pose rows are the planned grasp arms (backends/hpp_static.rest_envelope)
            cm = HS.c_admit_max(task, pw, ps, be)
            if cm is None:
                return dict(run, **refusal("static", f"{st['action']}: the lightest prior member ({lo} kg) is refused on the HPP samples; the probe would not start"))
            segs0, _ = HP.segments(parts, lim, a_plan=a0, cmd=cmd)
            try:                                                           # the free parts the grasp runs are rechecked BEFORE anything moves (they do not depend on a_plan); P1-P3 after the admission
                g_parts = timed_recheck(segs0, only=("G0", "G1", "G2"), tag="_g")
            except PlanRefused as e:
                code, why = recheck_refusal(e)
                return dict(run, **refusal(code, why))
            run["hpp"]["recheck_g"] = g_parts
            strict_claw()
            ep = CR.CarryEpisode(world_truth, base=td.base, goal_support=td.goal_support, start="free", hold_q=tucked_q(), claw_open=1.0, m_hat=0.0)     # payload guess 0, as the probe's calibration runs
            ep.set_believed_scene(believed_scene(gw))          # USER 2026-12-15 STELA-style: run-time obstacle rows + base_clearance_low on the BELIEVED set scene (never the truth scene); no-op without a swerve base
            ep.hpp_plan = plan
            jg = parts["G2"]["q"][-1]
            for sg in segs0:
                if sg.meta["part"] in ("G0", "G1", "G2"):
                    ep.run_phases(sg.meta["phases"])
                elif sg.meta["part"] == "weld_on":
                    missed = close_grasp(ep, {"left": jg[4:11], "right": jg[11:18]}, run, plan_assign(pj, sol_key))
                    if missed:
                        return dict(run, **refusal("grasp_not_reached", missed))
                    break
            cal = P.load_calib(P.default_calib(P.PROBE_METHOD, task), P.PROBE_METHOD)["eps"]
            eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
            e = P.empty_mass(bt)
            rest = HS.rest_envelope(pw, jg, be.R0, P.interval_spec(bt, lo, hi))
            M_true = P.true_mass(ep)
            with P.rest_pose(rest, tag=f"hpp:{task}:{i}:{np.asarray(jg, float).round(9).tobytes().hex()[:16]}"):
                extra = {}
                if opt != "prior":
                    extra = dict(weigh_com=opt, frame=com_frame(segs0, gw, task))
                pr = P.make_probe(ep, bt, eps_lo, eps_free, rng=np.random.default_rng(P._seed("e2e", bt, i)), noise=True, adaptive=True, **extra)
                why = pr.run(M_stop=e + cm if opt == "prior" else None)      # a measured COM set can admit what the whole interior refuses: no stop on the prior's c_admit_max (the probe's own rows still guard every rung)
            c_lo, c_hi = pr.M_lo - e, pr.M_hi - e
            run["probe"] = dict(method=P.PROBE_METHOD, eps=dict(EPS_LO=eps_lo, EPS_FREE=eps_free, src=str(P.default_calib(P.PROBE_METHOD, task))), why=why, contents=[round(c_lo, 4), round(c_hi, 4)],
                                Theta=[round(pr.M_lo, 4), round(pr.M_hi, 4)], c_admit_max=cm, M_true=M_true, theta_sound=bool(pr.M_lo - 1e-9 <= M_true <= pr.M_hi + 1e-9),
                                rungs=len(pr.rungs), probe_viol=ep.track["viol"], probe_track=dict(pr.track), probe_time_s=getattr(pr, "probe_time_s", None),
                                note="diagnostic only: M_true / theta_sound read the sim truth, never a decision input")
            print(f"probe: {why}, contents [{c_lo:.3f}, {c_hi:.3f}] kg (true {M_true - e:.3f})", flush=True)
            if c_lo > c_hi:
                _ease_off(ep, pr)
                return dict(run, **refusal("static", f"the probe's contents interval is inconsistent: [{c_lo:.4g}, {c_hi:.4g}] kg"))
            run["hpp"]["probe_contents"] = [float(c_lo), float(c_hi)]
            if opt != "prior":
                meas = pr.measured()
                run["probe"]["weigh_com"] = opt
                run["probe"]["com"] = pr.com
        return dict(ps=ps, be=be, st=st, ep=ep, pr=pr, c_lo=c_lo, c_hi=c_hi, meas=meas)

    with BR.use_backend(None):
        g = truth_part()
    if "refused_by" in g:
        return g
    ps, be, ep, pr, c_lo, c_hi, st, meas = g["ps"], g["be"], g["ep"], g["pr"], g["c_lo"], g["c_hi"], g["st"], g["meas"]
    held = ep is not None                                                  # the crate is welded in `ep` (the probe ran): a refusal from here lets go in place

    ab_state = dict(dry=False)                                             # ab: True while an option's verdict is judged (nothing may move)

    def refuse_held(code, why):
        if held and not ab_state["dry"]:
            with BR.use_backend(None):
                _ease_off(ep, pr)
        return dict(run, **refusal(code, why))

    def verdict_rows(meas):
        """the base rows on the probed contents (None = the refusal record)"""
        best, bad = base_rows(c_lo, c_hi, "probed", meas)
        if best is None:
            return refuse_held("base_cmd", base_refusal(bad, c_lo, c_hi)["refused"])
        return None

    if held and ab is None:                                                # rows on the PROBED contents (the interval the probe left; its upper bound stays the prior's when the object did not hang free)
        r_ = verdict_rows(meas)
        if r_ is not None:
            return r_

    def truth_part2(meas=meas, dry=False):
        nonlocal ep
        if held:
            st = HS.admit(task, pw, c_lo, c_hi, ps, be) if meas is None else HS.admit(task, pw, c_lo, c_hi, ps, be, meas=meas)
            st["hpp"] = dict(rows_covered=list(HS.ROWS_COVERED), rows_not_covered=list(HS.ROWS_NOT_COVERED), world="geom_world.point_world(set)", contents=[float(c_lo), float(c_hi)], stage="probed")
            if meas is not None:
                st["weigh_com"] = dict(option=run["hpp"]["weigh_com"], com_box=None if meas.com_box is None else [list(map(float, b)) for b in meas.com_box], eps_lever_N=meas.eps_lever_N,
                                       record=meas.record)
            static_log.append(st)
            run["static"] = dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], contents=[round(c_lo, 4), round(c_hi, 4)])
        else:
            st = g["st"]
        if st["action"].startswith("refuse") or st["a_admit"] is None:
            return refuse_held("static", f"{st['action']}: u_nom {st['u_nom']}, a_admit {st['a_admit']} on the contents [{c_lo:.4g}, {c_hi:.4g}] kg")
        a_new = min(a0, float(st["a_admit"]) / SQRT2)
        segs, summ = HP.segments(parts, lim, a_plan=a_new, cmd=cmd)
        run["hpp"].update(a_plan_planned=a0, a_plan=a_new, a_admit=st["a_admit"], timing={k: {kk: vv for kk, vv in v.items() if kk != "limits"} for k, v in summ.items()})
        # 3 planned-path rows (closed chain, crate tilt) on the timing at a_new, then the timed-path recheck (USER 2026-11-29): the parts not yet rechecked
        try:
            pp = HS.planned_path_rows(task, segs)
        except ValueError as e:
            return refuse_held("hpp_planned_path", str(e)[:400])
        run["hpp"]["planned_path"] = dict(a_plan=a_new, rows={k: dataclasses.asdict(r) for k, r in pp.items()})
        bad = [(HS.PLANNED_REFUSAL[k], r.why) for k, r in pp.items() if not r.ok]
        if bad:
            return refuse_held(bad[0][0], "; ".join(w for _, w in bad))
        try:
            rc_parts = timed_recheck(segs, skip=("G0", "G1", "G2") if held else ())
        except PlanRefused as e:
            code, why = recheck_refusal(e)
            return refuse_held(code, why)
        run["hpp"]["recheck"] = dict(ok=True, parts={**(run["hpp"].get("recheck_g") or {}), **rc_parts})
        # 4 recovery programs
        a_rec = min(float(CR.A_BACKUP), float(st["a_admit"]) / SQRT2)       # the recovery acceleration is clamped like the nominal (CR.A_BACKUP is ASSUMED, carry.py)
        run["hpp"]["a_recovery"] = dict(value=a_rec, a_backup=float(CR.A_BACKUP), binds=bool(a_rec < float(CR.A_BACKUP) - 1e-12))
        hplan = HR.HppPlan({n: HP.time_part(parts[n], n, lim, a_plan=a_new, cmd=cmd) for n in HP.CARRY_PARTS}, lim, cmd, a_new, a_recovery=a_rec,
                           start_support=td.start_support, goal_support=td.goal_support, **_crate_xy(segs), solution_bytes=_solution_bytes(plan), recheck=run["hpp"]["recheck"])
        try:
            backups, cover = recovery_backups(cp, hplan, CR.CarryEpisode.retreat_phase(types.SimpleNamespace(planner="hpp")))
        except PlanRefused as e:
            run["hpp"]["recovery"] = dict(refused=str(e)[:400], reason=e.info.get("reason"))
            return refuse_held("hpp_recovery_not_covered", str(e)[:400])
        run["hpp"]["recovery"] = dict(programs=cover, a_recovery=a_rec, used=False, note="stored backups armed; no run-time event stops the plan in this loop (no interrupt injected, family=False)")
        segs_run, _ = hplan.segments(parts, backups=backups)
        if dry:                                                            # ab: the verdict of this option (steps 1-4 passed), nothing has moved
            return dict(admitted=True, a_plan=float(a_new), a_admit=float(st["a_admit"]), u_nom=st["u_nom"], a_recovery=float(a_rec))
        # 5 execute
        jg = parts["G2"]["q"][-1]
        if ep is None:
            strict_claw()                                              # strict_claw=True on every CarryEpisode
            ep = CR.CarryEpisode(world_truth, base=td.base, goal_support=td.goal_support, start="free", hold_q=tucked_q(), claw_open=1.0)
            ep.set_believed_scene(believed_scene(gw))          # USER 2026-12-15 STELA-style: run-time obstacle rows + base_clearance_low on the BELIEVED set scene (never the truth scene); no-op without a swerve base
            ep.hpp_plan = plan
        for sg in segs_run:
            part = sg.meta["part"]
            if held and part in ("G0", "G1", "G2"):                        # already run before the probe
                continue
            if part in ("G0", "G1", "G2"):
                ep.run_phases(sg.meta["phases"])
            elif part == "weld_on":
                q_hold = {"left": jg[4:11], "right": jg[11:18]}
                if held:                                                   # welded before the weighing (close_grasp there); the arms now carry the load
                    run["hpp"]["after_weighing"] = {k: float(v) for k, v in ep.tcp_error(q_hold).items() if k in ("tcp_err_mm", "tcp_err_deg", "q_residual_inf")}
                else:
                    missed = close_grasp(ep, q_hold, run, plan_assign(pj, sol_key))
                    if missed:
                        return dict(run, **refusal("grasp_not_reached", missed))
                break
        if held:                                                           # payload feedforward = the interval centre: the probe's ramp (runs/hpp_wb_smoke)
            ep.set_belief(0.5 * (c_lo + c_hi))
            m_nom = ep.m_nom
            ep.ctl.mass = pr.m_ff
            pr._ramp(m_nom, 0.3)
            ep.run_phases([("hold", 0.4)])
            ep.ctl.mass = m_nom
            run["hpp"]["payload_ff_kg"] = float(m_nom)
        pre_viol = ep.track["viol"]
        EX = RG.executor(getattr(ep, "executor", None))
        carry_segs = [sg for sg in segs_run if sg.meta["part"] in ("P1", "P2", "P3", "release")]
        cplan = BimanualPlan(segments=carry_segs, planner="hpp", provenance=dict(plan.provenance), assumptions=dict(plan.assumptions))
        rec = dict(planner=dict(name="hpp", key=run["planner"]["key"], base_cmd=cmd, a_plan=a_new), segments=[])
        carry = EX.run_segments(ep, cplan, rec, branch_backups=False, t0=t0, family=False)
        any_U = bool(ep.track["viol"] or any(s["nominal"]["viol"] for s in carry.get("segments", [])) or carry.get("pre_hold_viol") or pre_viol)
        carried = bool(carry.get("segments"))
        run.update(carry=carry, any_U=any_U, pre_grasp_viol=pre_viol, base_tracks=base_tracks(ep))
        run.update(OCC.measure(ep, task, carried, any_U, carry.get("pre_hold_viol"), refused=not carried, reason="hpp", end_in_R=tuple(carry["end_in_R"])))
        run["outcome"] = "carried" if (carry["end_in_R"][0] and not any_U) else "carry_failed"
        run["wall_s"] = round(time.time() - t0, 1)
        return run

    with BR.use_backend(None):
        if ab is not None:
            return _ab_part(ab, run, ep, pr, meas_of=lambda name: None if name == "prior" else pr.measured_for(name), c_lo=c_lo, c_hi=c_hi, verdict_rows=verdict_rows, truth_part2=truth_part2,
                            ab_state=ab_state, refusal=refusal, task=task)
        return truth_part2()


def _contents_pose(ep):
    """the hidden contents' position in the crate frame [m] (sim truth, a record only) and the crate's z-axis tilt of the contents block [deg]."""
    bc = ep.m.body("contents").id
    R = ep.d.xmat[ep.obj].reshape(3, 3)
    return np.asarray(R.T @ (ep.d.xipos[bc] - ep.d.xpos[ep.obj]), float)


def _carry_metrics(ep, run, c0):
    """what a carry leaves, read from the sim truth (records only): the true peak per-claw force, the peak torque utilisation, the base U flags and hover tilt, the contents drift, delivered / placement."""
    tr, c1 = ep.track, _contents_pose(ep)
    bm = ep.bmon.state() if getattr(ep, "bmon", None) is not None else {}
    return dict(outcome=run.get("outcome"), refused_by=run.get("refused_by"), any_U=run.get("any_U"), viol=(tr.get("viol") or {}).get("kind"), viol_all={k: v.get("n") for k, v in (tr.get("viol_all") or {}).items()},
                claw_Fz_max_N=float(tr["Fz_max"]), claw_cap_N=float(getattr(ep, "F_cap", float("nan"))), tau_ratio_max=float(tr["tau_ratio"]), n_sat=int(tr["n_sat"]),
                base_flags=sorted(bm.get("flagged_ever", ())), base_hover_tilt_max_deg=float(bm.get("hover_tilt_max_deg", 0.0)), base_max_wheels_off=int(bm.get("max_off", 0)),
                obj_tilt_max_deg=float(tr.get("obj_tilt_max", 0.0)), spill_ratio=float(tr.get("spill_ratio", 0.0)),
                contents_drift_mm=float(1e3 * np.linalg.norm(c1 - c0)), contents_drift_xyz_mm=[round(float(1e3 * v), 3) for v in (c1 - c0)],
                end_in_R=(run.get("carry") or {}).get("end_in_R"), placement=run.get("measured"), goal=run.get("goal"), result=run.get("result"), delivered=bool(run.get("outcome") == "carried"),
                wall_s=run.get("wall_s"))


def _ab_part(ab, run, ep, pr, *, meas_of, c_lo, c_hi, verdict_rows, truth_part2, ab_state, refusal, task):
    """runs/weigh_com_ab.py: the post-probe part of run_world.  (1) every option's verdict (the same steps 1-4 as the carry, judged dry on that option's measured COM box: nothing moves); (2) the episode state after
    the probe is restored and the plan is carried once per DISTINCT admitted a_plan with the TRUE contents (the carry of the real pipeline, same episode state); the per-carry metrics are sim truth, records only.
    -> dict(ab=dict(options={name: verdict}, carries={key: metrics}), probe=run['probe'], hpp=...)."""
    sn = ep.snapshot()
    c0 = _contents_pose(ep)
    verdicts, groups = {}, {}
    for name in ab["options"]:
        meas = meas_of(name)
        v = dict(option=name, meas=None if meas is None else dict(com_box=None if meas.com_box is None else [list(map(float, b)) for b in meas.com_box], eps_lever_N=float(meas.eps_lever_N)))
        ab_state["dry"] = True
        try:
            r = verdict_rows(meas)
            if r is None:
                r = truth_part2(meas, dry=True)
        finally:
            ab_state["dry"] = False
        v.update(admitted=bool(r.get("admitted")), **({k: r[k] for k in ("a_plan", "a_admit", "u_nom", "a_recovery") if k in r}),
                 **({} if r.get("admitted") else dict(refused_by=r.get("refused_by"), refused=str(r.get("refused"))[:300])))
        verdicts[name] = v
        if v["admitted"]:
            groups.setdefault(f"a_plan={v['a_plan']:.9f}", dict(options=[], meas=meas))["options"].append(name)
    carries = {}
    for key, gd in groups.items():
        ep.restore(sn)
        t0 = time.time()
        try:
            r = truth_part2(gd["meas"], dry=False)
            r["wall_s"] = round(time.time() - t0, 1)
            carries[key] = dict(options=gd["options"], **_carry_metrics(ep, r, c0))
        except Exception as e:                                             # noqa: BLE001 -- a crashed carry is reported (counted by the runner), never dropped
            import traceback
            carries[key] = dict(options=gd["options"], error=repr(e)[:300], tb=traceback.format_exc()[-1200:], wall_s=round(time.time() - t0, 1))
    reads = [dict(rung=r.get("rung"), free=r.get("free"), claws=r.get("claws"), sides=r.get("sides")) for r in getattr(pr, "_rung_reads", [])]      # every wrench read the probe made (ladder rungs + the extra free holds)
    return dict(outcome="ab", ab=dict(options=verdicts, carries=carries, c0_contents_pos_m=[round(float(v), 5) for v in c0], reads=reads), probe=run.get("probe"), hpp={k: v for k, v in run["hpp"].items() if k in ("probe_contents", "weigh_com", "weigh_com_fallback", "recheck_g")})


def _crate_xy(segs):
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    return dict(crate_rest_xy=np.asarray(fq["P1"][0][-7:-5], float), crate_end_xy=np.asarray(fq["P3"][-1][-7:-5], float))
