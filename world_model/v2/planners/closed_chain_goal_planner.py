"""planners/closed_chain_goal_planner.py -- ClosedChainPlanner as a core.types.GoalPlanner (design section 5).  SIMULATION ONLY.  The three methods of ClosedChainPlanner delegate here.

plan_goals(ws, goals, sim, theta, opts)       goals -> WaypointPlan (a `holding` target: the grasp is searched over closed_chain_goals.GRASP_SEARCH_ORDER, first accepted wins, plan.provenance["grasp_search"]; USER 2026-12-07, not a VLM choice) (planners/closed_chain_goals.py) -> the planner's own plan(); every Segment gets segment.meta["path"] = PathData (planners/path_data.py)
plan_recovery(ws, plan, branch, goal, sim, theta, opts)
                                              the recovery of `goal` (on / in = set_down, back_to = retrace, hold_still = hold) from `branch` of the plan: backup_phases_for names the phases (the
                                              planner's one source); the Segment (mode "backup") carries them and a geometric PathData (planners/path_data.recovery_path)
opts: task (required), world (the planning world: a sim world or a GeomWorld under its backend), start (StartState; default closed_chain_goals.start_state_for), cmd (base command, required with a
base region), a_plan, lift_extra_m, recoveries (one recovery target per arm move), cmd_pre.
A refusal is a PlanRefused with its reason; there is no fallback.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.core.types import BimanualPlan, BranchPoint, DT, PlanRefused, Segment, SIDES, SkillCall
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.planners import closed_chain_goals as CG
from world_model.v2.planners import path_data as PD


def capabilities():
    return CG.CAPS


def _q14(seg, t=0.0):
    r = seg.q_ref(t)
    return np.r_[np.asarray(r["left"][0], float), np.asarray(r["right"][0], float)]


def attach_paths(plan: BimanualPlan, inp) -> None:
    """set meta["path"] on every segment of a closed_chain plan (in place)."""
    task = inp.task_name
    base = tuple(float(v) for v in BR.default_backend().start_pose(inp.world)) if CCP.is_base_task(task) else (0.0, 0.0, 0.0)
    obj_prev = np.asarray(CCP._obj_static(inp)(0.0), float)
    q_prev = None
    key = inp.key()
    for i, seg in enumerate(plan.segments):
        pk = f"{key}/{i}:{seg.mode}"
        m = seg.meta
        if "piece" in m:
            pd = PD.closed_chain_path(seg, base, 0.0, pk, plan.provenance.get("a_plan"))
            obj_prev, q_prev = pd.obj_pose[-1], pd.q[-1]
        elif "base_ref" in m:
            route = [(k, v) for k, v in m["base_ref"]["route"]]
            pd = PD.closed_chain_base_path(seg, route, base, q_prev if q_prev is not None else _q14(seg), obj_prev, pk)
            base, obj_prev = tuple(float(v) for v in pd.base[-1]), pd.obj_pose[-1]
        elif seg.q_ref is not None and seg.t1 > seg.t0:                    # a grasp leg: the arms move, the object stands
            n = int(round((seg.t1 - seg.t0) / DT)) + 1
            q = np.array([np.r_[np.asarray(seg.q_ref(k * DT)["left"][0], float), np.asarray(seg.q_ref(k * DT)["right"][0], float)] for k in range(n)])
            pd = PD.from_arrays(np.repeat(np.asarray(base)[None], n, 0), np.zeros(n), q, np.repeat(obj_prev[None], n, 0), pk, dict(source="closed_chain grasp leg q_ref", tag="MODEL"))
            q_prev = pd.q[-1]
        else:                                                              # release / hold: constant rows
            pd = PD.hold_path(base, 0.0, q_prev if q_prev is not None else np.zeros(14), obj_prev, max(seg.t1 - seg.t0, 0.0), pk, dict(source="hold", tag="MODEL"))
        m["path"] = pd


def plan_goals(planner, ws, goals, sim, theta, opts) -> BimanualPlan:
    opts = dict(opts or {})
    task = opts.get("task")
    if not task:
        raise ValueError("ClosedChainPlanner.plan_goals: opts['task'] is required")
    world = opts.get("world")
    if world is None:
        ep = getattr(sim, "episode", None)
        world = getattr(ep, "world_run", None) or getattr(ep, "world", None)
    if world is None:
        raise ValueError("ClosedChainPlanner.plan_goals: opts['world'] (or sim.episode.world) is required")
    start = opts.get("start") or CG.start_state_for(task, world)
    wp0 = CG.waypoint_plan(goals, start, cmd=opts.get("cmd"), recoveries=opts.get("recoveries"), lift_extra_m=float(opts.get("lift_extra_m", 0.0)))
    call = SkillCall("carry", dict(task=task, a_plan=opts.get("a_plan"), cmd=opts.get("cmd"), cmd_pre=opts.get("cmd_pre")))
    search, plan, wp, inp = [], None, wp0, None
    if wp0.grasp:                                                            # a holding target: the planner searches the grasp (GRASP_SEARCH_ORDER; not a VLM choice)
        refused = []
        for spec in CG.GRASP_SEARCH_ORDER:
            wp = dataclasses.replace(wp0, grasp=(CG._grasp_tuple(spec),))
            try:
                inp = CCP.inputs_for_world(task, world, wp)
                plan = planner.plan(ws, call, sim=None, theta=theta, a_plan=opts.get("a_plan"), inputs=inp)
            except PlanRefused as e:
                refused.append(dict(grasp=spec.key(), reason=str(e), info={k: str(v) for k, v in (e.info or {}).items()}))
                plan = None
                continue
            search = dict(order=[sp.key() for sp in CG.GRASP_SEARCH_ORDER], used=spec.key(), used_tuple=list(wp.grasp[0]), refused=refused)
            break
        if plan is None:
            raise PlanRefused("closed_chain: every grasp in the search order was refused: " + "; ".join(f"{r['grasp']}: {r['reason']}" for r in refused), reason="no_grasp", grasp_search=refused)
    else:
        inp = CCP.inputs_for_world(task, world, wp)
        plan = planner.plan(ws, call, sim=None, theta=theta, a_plan=opts.get("a_plan"), inputs=inp)
    attach_paths(plan, inp)
    plan.provenance.update(goal_planner="closed_chain", waypoint_plan=wp.key_data(level=True),
                           goals=[dict(kind=g.target.kind, guarantee=g.guarantee, support=g.support_id) for g in goals])
    if search:
        plan.provenance["grasp_search"] = search
    return plan


def plan_recovery(planner, ws, plan: BimanualPlan, branch: BranchPoint, goal, sim, theta, opts) -> BimanualPlan:
    ok, why = CAPS_COVERS(goal)
    if not ok:
        raise PlanRefused(why, reason="capability")
    seg = plan.segments[branch.seg]
    pd = seg.meta.get("path")
    if pd is None:
        raise PlanRefused("closed_chain.plan_recovery: the plan has no PathData (it was not made by plan_goals)", reason="no_path")
    if branch.key not in pd.branch_keys:
        raise PlanRefused(f"closed_chain.plan_recovery: key {branch.key} is not a branch key of segment {branch.seg} {pd.branch_keys[:4]}...", reason="branch_key")
    stop_key = pd.stop_end_keys[pd.branch_keys.index(branch.key)]
    kind = CG.RECOVERY_BACKUP[goal.target.kind]
    if "piece" not in seg.meta:                                              # a base-move segment: its stored backup (stop the base, hold); no joint path to retrace
        phases = seg.meta["backup_phases"]
        rec = PD.recovery_path([pd], branch.key, stop_key, 0.5, f"{pd.plan_key}/rec", "hold")
    else:
        wp = seg.meta["cc"].inp.wp
        name = seg.mode
        j = wp.names.index(name)
        wp2 = dataclasses.replace(wp, backups=wp.backups[:j] + (kind,) + wp.backups[j + 1:])
        try:
            phases = CCP.backup_phases_for(name, wp2)
        except ValueError as e:
            raise PlanRefused(f"closed_chain.plan_recovery: {e}", reason="backup_phases") from e
        by_name = {s.mode: s.meta["path"] for s in plan.segments if "piece" in s.meta}
        if kind == "retrace":
            rec = PD.recovery_path([by_name[name]], branch.key, stop_key, 0.0, f"{pd.plan_key}/rec", "retrace")
        elif kind == "set_down" and not (wp.base and j >= wp.base[0][0]):
            order = [by_name[n] for n in wp.names[:j + 1][::-1]]
            rec = PD.recovery_path(order, branch.key, stop_key, 0.0, f"{pd.plan_key}/rec", "retrace")
        elif kind == "set_down":                                             # after the base move: advance onto the goal support
            order = [by_name[n] for n in wp.names[j:]]
            rec = PD.recovery_path(order, branch.key, stop_key, 0.0, f"{pd.plan_key}/rec", "advance")
        else:                                                               # hold / let_go: stop and stand
            rec = PD.recovery_path([pd], branch.key, stop_key, 1.0, f"{pd.plan_key}/rec", "hold")
    sg = Segment(mode="backup", t0=0.0, t1=float(rec.t[-1]), weld={s: True for s in SIDES}, meta=dict(phases=phases, backup_phases=None, path=rec, recovery_of=dict(seg=int(branch.seg), key=int(branch.key), t=float(branch.t)),
                                                                                                        goal_kind=goal.target.kind))
    return BimanualPlan(segments=[sg], planner="closed_chain", provenance=dict(goal_planner="closed_chain", recovery=goal.target.kind, backup_kind=kind), assumptions=dict(plan.assumptions))


def CAPS_COVERS(goal):
    return CG.CAPS.covers([goal], recovery=True)
