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

SQRT2 = float(np.sqrt(2.0))
RECOVERY_SKILLS = ("retrace", "set_down", "hold", "let_go")          # the recovery skills of schema.STEP_SKILLS an HPP plan can run (the rest: hpp_recovery_not_covered)
HOLD_S = 1.0               # USER 2026-12-10 ("Approved those stuff") [s]: the hold after a "hold" recovery's path stop
SETTLE_S = 0.3             # USER 2026-12-10 ("Approved those stuff") [s]: the hold before the weld opens in a recovery that lets go
RELEASE_HOLD_S = 0.6       # USER 2026-12-10 ("Approved those stuff") [s]: the hold after the weld opens (= the hold of tests/sim/test_hpp_recovery_sim._tail)
PART_OF_SKILL = dict(lift="P1", place="P3")        # a step's part: lift -> P1, place -> P3, every other motion step (move, base_move) -> P2 (MODEL: the HPP parts are lift / carry / place)


def assumptions():
    return dict(HOLD_S=dict(value=HOLD_S, tag="USER 2026-12-10"), SETTLE_S=dict(value=SETTLE_S, tag="USER 2026-12-10"), RELEASE_HOLD_S=dict(value=RELEASE_HOLD_S, tag="USER 2026-12-10"),
                a_plan_rule="MODEL a_plan = min(plan a_plan, a_admit / sqrt 2) (runs/hpp_wb_smoke)", base_cmd="USER 2026-12-04 core/base_box.ROUTE_CMD",
                contents="the PRIOR interval unless the weigh probe ran (then the interval it left: its upper bound stays the prior's when the object did not hang free); the rows hold over all of it or the world is refused",
                planning_world="HPP plans on geom_world.point_world(set): the set's widths are not in the HPP clearances (hpp_problem grasp mode takes a sim world)")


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
        if st.get("phase") in ("pre_grasp", "grasp") or st["skill"] in ("grasp",):
            continue
        part = PART_OF_SKILL.get(st["skill"], "P2")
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


def close_grasp(ep, q_hold, run):
    """the weld of an HPP carry, behind the executor's SERVO CHECK (executor.wait_for_grasp; USER 2026-12-14 "yes add the grip check"): reached -> the claws close, ep.set_hold(q_hold), None; missed -> nothing is
    welded, the arms keep their command, returns the refusal text.  run["hpp"]["grasp"] = the arms' error at the weld; true_claw_tab_mm = claw TCP to tab centre read from the sim (a record only,
    never a decision input: it holds the base's parking error and the measuring error too)."""
    from world_model.v2.executor import executor as XE
    from world_model.v2.robots.nero_arm import gripper as G
    ok, e, waited = XE.wait_for_grasp(ep, q_hold)                          # the claws are still open here
    g = run["hpp"]["grasp"] = dict({k: float(e[k]) for k in ("tcp_err_mm", "tcp_err_deg", "q_residual_inf")}, reached=ok, settle_s=round(waited, 3), settle_max_s=XE.GRASP_SETTLE_MAX_S,
                                   tol=dict(mm=XE.GRASP_TOL_MM, deg=XE.GRASP_TOL_DEG, tag="ASSUMED (user-accepted 11-20)"), true_claw_tab_mm=claw_tab_mm(ep))
    if not ok:
        g["refused"] = XE.grasp_missed(e, waited)
        return g["refused"]
    ep.run_phases([("claw", 0.0, None)])                                   # close on the handles (the handle stops the jaws), then attach
    e = ep.tcp_error(q_hold)
    g["closed"] = dict(tcp_err_mm=float(e["tcp_err_mm"]), tcp_err_deg=float(e["tcp_err_deg"]), opening_frac={s: round(float(G.opening_frac(ep.m, ep.d, s)), 4) for s in ("left", "right")}, true_claw_tab_mm=claw_tab_mm(ep))
    ep.set_hold(q_hold)
    return None


def claw_tab_mm(ep):
    """{side: distance [mm] of the claw TCP from the centre of its tab} in the sim (sim truth).  The planned value is nyu_hold.SHIFT_M = 55 mm, not 0."""
    p = lambda n: ep.d.site_xpos[ep.m.site(n).id]
    return {s: round(1e3 * float(np.linalg.norm(p(f"{s}_arm_ee_grasp") - p(f"obj_grasp_{s}"))), 2) for s in ("left", "right")}


def probe_ids(plan_pd):
    """the probe skill ids of a plan dict (v2 / v3 reply forms: ["weigh"] or [{"skill": "weigh"}])."""
    return tuple(q["skill"] if isinstance(q, dict) else q for q in (plan_pd or {}).get("probes", []))


def run_world(task, i, world_truth, gw, cp, *, td, static_log, out_dir=None, timeout_s=None, probe=True, plan_probes=()):
    """see the module doc.  td = core.tasks.task(task); static_log: the list geom_loop reads the admission rows from (every admission dict is appended).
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

    def base_rows(c_lo, c_hi, tag):
        """the base command rows (the MEASURED base card, set world) at the plan's own carry configurations on the contents interval [c_lo, c_hi]; -> the picked command or None; the rows go in run["base_rows"][tag]."""
        best, rows = BE.pick_command_held(task, CS.upper_spec(task, c_lo, c_hi, gw), poses, (cmd,), "measured", world=gw)
        run["base_rows"] = {str(cmd): {k: dataclasses.asdict(r) for k, r in rows[cmd].items()}}          # the latest evaluation (geom_loop._rows_of reads this key); the prior's is kept apart
        if tag == "prior":
            run["base_rows_prior"] = run["base_rows"]
        bad = {k: (r.why if hasattr(r, "why") else "") for k, r in rows[cmd].items() if not r.ok}
        return best, bad

    pj = pathlib.Path(plan.provenance["problem"])
    sol_json = pj.parent / "cache" / f"{(plan.provenance.get('meta') or {}).get('key')}.json"

    def timed_recheck(segs, only=None, skip=(), tag=""):
        """planners/hpp_planner.recheck on the timed parts of `segs` (only = just these parts; skip = not these).  -> {part: summary}; raises core.types.PlanRefused (hpp_timed_clearance | hpp_error)."""
        P_ = json.loads(pj.read_text())
        rows = {n: v for n, v in HP.recheck_rows(segs, P_["mapping"]).items() if (only is None or n in only) and n not in skip}
        rc = HPL.recheck(pj, sol_json, rows, pj.parent / f"recheck_w{i}{tag}.json")
        return {n: dict(ok=v["ok"], n=v["stats"]["n_samples"], min_grown=v["stats"]["min_grown_pair_real_clearance_m"]) for n, v in rc["parts"].items()}

    def recheck_refusal(e):
        code = "hpp_timed_clearance" if e.info.get("reason") == "hpp_timed_clearance" else "hpp_error"
        run["hpp"]["recheck"] = dict(ok=False, reason=e.info.get("reason"), detail=str(e)[:600])
        return code, str(e)[:600]

    def base_refusal(bad, c_lo, c_hi):
        return refusal("base_cmd", f"no base row set passes at the plan's base command {cmd} on the contents [{c_lo:.4g}, {c_hi:.4g}] kg: {json.dumps({k: str(v)[:160] for k, v in bad.items()})}")

    try:
        poses = HS.held_poses(plan.segments)
    except ValueError as e:
        return dict(run, **refusal("hpp_planned_path", str(e)[:400]))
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
        probing = want_probe and (best is None or refused0)
        if refused0 and not probing:
            return dict(run, **refusal("static", f"{st['action']}: u_nom {st['u_nom']}, a_admit {st['a_admit']} on the prior contents [{lo}, {hi}] kg"))
        c_lo, c_hi, pr = float(lo), float(hi), None
        ep = None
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
            ep.hpp_plan = plan
            jg = parts["G2"]["q"][-1]
            for sg in segs0:
                if sg.meta["part"] in ("G0", "G1", "G2"):
                    ep.run_phases(sg.meta["phases"])
                elif sg.meta["part"] == "weld_on":
                    missed = close_grasp(ep, {"left": jg[4:11], "right": jg[11:18]}, run)
                    if missed:
                        return dict(run, **refusal("grasp_not_reached", missed))
                    break
            cal = P.load_calib(P.default_calib(P.PROBE_METHOD), P.PROBE_METHOD)["eps"]
            eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
            e = P.empty_mass(bt)
            rest = HS.rest_envelope(pw, jg, be.R0, P.interval_spec(bt, lo, hi))
            M_true = P.true_mass(ep)
            with P.rest_pose(rest, tag=f"hpp:{task}:{i}:{np.asarray(jg, float).round(9).tobytes().hex()[:16]}"):
                pr = P.make_probe(ep, bt, eps_lo, eps_free, rng=np.random.default_rng(P._seed("e2e", bt, i)), noise=True, adaptive=True)
                why = pr.run(M_stop=e + cm)
            c_lo, c_hi = pr.M_lo - e, pr.M_hi - e
            run["probe"] = dict(method=P.PROBE_METHOD, eps=dict(EPS_LO=eps_lo, EPS_FREE=eps_free, src=str(P.default_calib(P.PROBE_METHOD))), why=why, contents=[round(c_lo, 4), round(c_hi, 4)],
                                Theta=[round(pr.M_lo, 4), round(pr.M_hi, 4)], c_admit_max=cm, M_true=M_true, theta_sound=bool(pr.M_lo - 1e-9 <= M_true <= pr.M_hi + 1e-9),
                                rungs=len(pr.rungs), probe_viol=ep.track["viol"], probe_track=dict(pr.track), probe_time_s=getattr(pr, "probe_time_s", None),
                                note="diagnostic only: M_true / theta_sound read the sim truth, never a decision input")
            print(f"probe: {why}, contents [{c_lo:.3f}, {c_hi:.3f}] kg (true {M_true - e:.3f})", flush=True)
            if c_lo > c_hi:
                _ease_off(ep, pr)
                return dict(run, **refusal("static", f"the probe's contents interval is inconsistent: [{c_lo:.4g}, {c_hi:.4g}] kg"))
            run["hpp"]["probe_contents"] = [float(c_lo), float(c_hi)]
        return dict(ps=ps, be=be, st=st, ep=ep, pr=pr, c_lo=c_lo, c_hi=c_hi)

    with BR.use_backend(None):
        g = truth_part()
    if "refused_by" in g:
        return g
    ps, be, ep, pr, c_lo, c_hi, st = g["ps"], g["be"], g["ep"], g["pr"], g["c_lo"], g["c_hi"], g["st"]
    held = ep is not None                                                  # the crate is welded in `ep` (the probe ran): a refusal from here lets go in place

    def refuse_held(code, why):
        if held:
            with BR.use_backend(None):
                _ease_off(ep, pr)
        return dict(run, **refusal(code, why))

    if held:                                                               # rows on the PROBED contents (the interval the probe left; its upper bound stays the prior's when the object did not hang free)
        best, bad = base_rows(c_lo, c_hi, "probed")
        if best is None:
            return refuse_held("base_cmd", base_refusal(bad, c_lo, c_hi)["refused"])

    def truth_part2():
        nonlocal ep
        if held:
            st = HS.admit(task, pw, c_lo, c_hi, ps, be)
            st["hpp"] = dict(rows_covered=list(HS.ROWS_COVERED), rows_not_covered=list(HS.ROWS_NOT_COVERED), world="geom_world.point_world(set)", contents=[float(c_lo), float(c_hi)], stage="probed")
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
        # 5 execute
        jg = parts["G2"]["q"][-1]
        if ep is None:
            strict_claw()                                              # strict_claw=True on every CarryEpisode
            ep = CR.CarryEpisode(world_truth, base=td.base, goal_support=td.goal_support, start="free", hold_q=tucked_q(), claw_open=1.0)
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
                    missed = close_grasp(ep, q_hold, run)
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
        return truth_part2()


def _crate_xy(segs):
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    return dict(crate_rest_xy=np.asarray(fq["P1"][0][-7:-5], float), crate_end_xy=np.asarray(fq["P3"][-1][-7:-5], float))
