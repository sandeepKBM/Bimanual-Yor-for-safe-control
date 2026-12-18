"""planners/hpp_goal_planner.py -- HPPPlanner as a core.types.GoalPlanner (design section 5).  SIMULATION ONLY.  The three methods of HPPPlanner delegate here.

capabilities()    holding / on / in / released as forward steps (one object move per plan: HPP plans the grasp, the lift, the carry and the place of ONE crate to ONE goal); no recovery targets
                  (plan_recovery refuses until the recovery built on branch tasks-yaml-b3 is merged); the server keeps the carried crate level (problem key crate_level), but CAPS.keep is empty, so a goal that names keep=level is refused; the base is free.
plan_goals        the `on` / `in` goal -> the problem goal (backends/hpp_problem.build_problem(goal=GoalSpec): goal pose region centre, goal support, base region) -> run -> timed Segments
                  (planners/hpp_plan.segments) with segment.meta["path"] = PathData per part (planners/path_data.hpp_part_path, from the same TimedPart the segment was timed from).
plan_recovery     PlanRefused("hpp recovery: built on branch tasks-yaml-b3, not merged").
opts: task (required), world (required; or sim.episode.world), cmd (base command, required), seed, a_plan, out_dir, timeout_s, grasp_plan (dict(base_pose [x, y, yaw] world | None, side, roll_deg): the plan's grasp
choices; they enter the HPP problem, backends/hpp_problem.build_problem(grasp_plan=)).
"""
from __future__ import annotations

import importlib
import os
import pathlib
import tempfile

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core import registry as RG
from world_model.v2.core.config import config
from world_model.v2.core.types import BimanualPlan, Capabilities, PlanRefused

CAPS = Capabilities(planner="hpp", targets=frozenset({"holding", "on", "in", "released"}), recovery_targets=frozenset(), keep=frozenset(), base="free")


def capabilities():
    return CAPS


def _one_goal(goals):
    moves = [g for g in goals if g.target.kind in ("on", "in")]
    if len(moves) != 1:
        raise PlanRefused(f"hpp: needs exactly one on / in goal (one crate to one goal); got {len(moves)}", reason="capability")
    g = moves[0]
    if g.obj_region is None or g.support_top is None:
        raise PlanRefused("hpp: the goal is not grounded (no region / support top)", reason="goal_not_grounded")
    return g


def _crate7(problem):
    p = problem["crate_pose"]                                         # [x, y, z, qx, qy, qz, qw] (pinocchio order)
    return np.array([p[0], p[1], p[2], p[6], p[3], p[4], p[5]], float)


def path_data(sol, base_limits, a_plan, cmd, problem, segs):
    """PathData per timed part of `sol`, set on the matching Segment's meta["path"] (zero-length weld-on / release segments get a one-row hold)."""
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import path_data as PD
    c0 = _crate7(problem)
    key = problem.get("content_key", "hpp")
    last = None
    for sg in segs:
        part = sg.meta.get("part")
        if part in sol and sg.meta.get("phases") and sg.meta["phases"][0][0] == "wb_track":
            tp = HP.time_part(sol[part], part, base_limits, a_plan, cmd)
            pd = PD.hpp_part_path(tp, f"{key}/{part}", c0)
            sg.meta["path"] = pd
            last = pd
        elif last is not None:
            sg.meta["path"] = PD.hold_path(last.base[-1], last.lift[-1], last.q[-1], last.obj_pose[-1], max(sg.t1 - sg.t0, 0.0), f"{key}/{part}", dict(source="hold", tag="MODEL"))
        else:
            raise PlanRefused(f"hpp: segment {part!r} before any timed part", reason="no_path")


def plan_goals(planner, ws, goals, sim, theta, opts) -> BimanualPlan:
    """USER 2026-12-15 ("Sideways grow, card numbers"): the speed LEVEL is chosen by planning.  The levels of the tube's error model (tube_clearance.drive_levels: P2's card levels) at or below opts["cmd"] are tried
    FASTEST FIRST; for each, HPP plans with that level's horizontal drift grow e(level) (tube_clearance.hpp_drift_e; hpp_problem drift_e_m), the tube is attached and the path is timed (TOPP-RA, hpp_plan.segments);
    the first level that passes is admitted (as base_tip admission picks the highest passing level) and recorded in plan.provenance["level"].  When none passes the refusal names every level tried
    (reason of the lowest level's refusal when all agree, else 'no_level_admitted'; info["levels"] = [{level, e_m, reason, message}]).  A task with no base drive plans once at opts["cmd"] with no drift grow."""
    from world_model.v2.core import tasks as TK
    opts = dict(opts or {})
    ok, why = CAPS.covers(list(goals))
    if not ok:
        raise PlanRefused(why, reason="capability")
    _one_goal(goals)
    ep = getattr(sim, "episode", None) if sim is not None else None
    if (opts.get("world") or getattr(ep, "world_run", None) or getattr(ep, "world", None)) is None:
        raise ValueError("HPPPlanner.plan_goals: opts['world'] (or sim.episode.world) is required")
    if opts.get("cmd") is None:
        raise ValueError("HPPPlanner.plan_goals: the base command opts['cmd'] is required (no default command)")
    cmd = float(opts["cmd"])
    if not TK.task(opts["task"]).base:
        return _plan_at_level(planner, ws, goals, sim, theta, opts, cmd, 0.0, None)
    TC = importlib.import_module("world_model.v2.backends.tube_clearance")
    levels = TC.drive_levels(opts["task"], cmd)
    if not levels:
        raise PlanRefused(f"hpp: no speed level at or below the command {cmd:g} m/s in the error model of {opts['task']}", reason="no_level_admitted", levels=[])
    tried = []
    for L in levels:
        e_h, per = TC.hpp_drift_e(opts["task"], L)
        try:
            o_L = dict(opts, cmd=L)
            if opts.get("out_dir") and len(levels) > 1:
                o_L["out_dir"] = os.path.join(str(opts["out_dir"]), f"level_{L:g}")                  # one problem / solution per level (HPP caches by the problem's content)
            plan = _plan_at_level(planner, ws, goals, sim, theta, o_L, L, e_h, per)
        except PlanRefused as ex:
            if ex.info.get("reason") in ("capability", "missing_card"):
                raise
            tried.append(dict(level=L, e_m=e_h, reason=ex.info.get("reason"), message=str(ex)[:600], info={k: v for k, v in ex.info.items() if isinstance(v, (str, int, float, bool))}))
            continue
        plan.provenance["level"] = L
        plan.provenance["levels_tried"] = tried + [dict(level=L, e_m=e_h, reason="admitted")]
        return plan
    reasons = {t["reason"] for t in tried}
    last = tried[-1]
    raise PlanRefused(f"hpp: no speed level admitted ({', '.join(f'{t['level']:g} m/s: {t['reason']}' for t in tried)}); lowest level: {last['message']}",
                      **{**last["info"], "reason": reasons.pop() if len(reasons) == 1 else "no_level_admitted", "levels": tried})


def _plan_at_level(planner, ws, goals, sim, theta, opts, cmd, drift_e, drift_parts) -> BimanualPlan:
    from world_model.v2.robots.nero_arm import travel_pose as TP
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import hpp_planner as HPL
    opts = dict(opts or {})
    ok, why = CAPS.covers(list(goals))
    if not ok:
        raise PlanRefused(why, reason="capability")
    goal = _one_goal(goals)
    ep = getattr(sim, "episode", None) if sim is not None else None
    world = opts.get("world") or getattr(ep, "world_run", None) or getattr(ep, "world", None)
    if world is None:
        raise ValueError("HPPPlanner.plan_goals: opts['world'] (or sim.episode.world) is required")
    KC = importlib.import_module("world_model.v2.backends.base_kino_caps")
    box, kino = KC.plan_box(opts["task"], cmd, opts.get("mass_hi_kg"))      # USER 2026-12-15: the box limited by the measured kinodynamic caps at the UPPER end of the weighed mass interval (never the true mass)
    a_plan = float(opts.get("a_plan") if opts.get("a_plan") is not None else HPL.A_PLAN_DEFAULT)
    BSW = importlib.import_module(RG.HPP_BASE_BACKEND)
    HPR = importlib.import_module(RG.HPP_PROBLEM)
    out_dir = opts.get("out_dir") or tempfile.mkdtemp(prefix="hpp_goals_", dir=os.environ.get("TMPDIR"))
    gplan = opts.get("grasp_plan")                                      # the plan's grasp choices (proposer/compile.build_hpp: base_pose, side, roll_deg); None = HPP picks them all
    seed_arms, guess_src = BSW.hold_guess(world, opts["task"], gplan)    # a starting guess of the grasp solve: no hold pose at the start base is not a refusal, HPP moves the base with the arms
    pj = HPR.build_problem(out_dir, world, BSW, cmd=cmd, seed=int(opts.get("seed", 0)), task=opts["task"], grasp=True, start_arms=TP.TUCKED_Q, seed_arms=seed_arms, goal=goal, grasp_plan=gplan, scene_world=opts.get("clearance_world"), drift_e_m=(dict(drift_parts) if drift_parts else float(drift_e)), drift_grow=str(opts.get("drift_grow") or config().hpp_drift_grow), load_margin_m=float(opts.get("load_margin_m", 0.0)))   # USER 2026-12-15 "Both": the obstacles are the set's GROWN scene (opts["clearance_world"], geom_world.grown_scene_world), grown by CLEARANCE_MIN + e_arm (hpp_problem.drive_margin_m); no map-error scalar
    if HPL.needs_solve(pj) and not pathlib.Path(HPL.HPP_PYTHON).exists():      # a cached solution that fails the part gap check is solved again, so it needs the env too
        raise RuntimeError(f"hpp env unavailable: no interpreter at {HPL.HPP_PYTHON} (a fresh solve needs it) and no cached solution for this problem")
    sol = HPL.run(pj, timeout_s=opts.get("timeout_s"))
    base_limits = (box.v, box.a, box.w, box.alpha)
    from world_model.v2.core import tasks as TK
    if TK.task(opts["task"]).base:          # USER 2026-12-15 (STELA-style): the tube of the base-drive parts G0 / P2 (planned clearance - CLEARANCE_MIN - e_arm) rides in sol; time_part limits the base speed by it
        TC = importlib.import_module("world_model.v2.backends.tube_clearance")
        importlib.import_module("world_model.v2.planners.tube_attach").attach_tubes(sol, BSW, opts.get("clearance_world") or world, opts["task"], box, float(opts.get("load_margin_m", 0.0)))          # the ONE tube attach (tube_clearance.attach_tubes), shared with runs/hpp_wb_smoke
    segs, summ = HP.segments(sol, base_limits, a_plan=a_plan, cmd=cmd)
    import json
    problem = json.loads(pathlib.Path(pj).read_text())
    problem["content_key"] = HPL.content_key(pj)
    path_data(sol, base_limits, a_plan, cmd, problem, segs)
    return BimanualPlan(segments=segs, planner=HPL.NAME,
                        provenance=dict(base_cmd=cmd, box=BX.as_dict(box), kino_caps=kino, a_plan=a_plan, problem=str(pj), meta=sol.get("_meta"), timing=summ, goal_planner="hpp", arm_speed_scale=dict(G1=HP.arm_scale("G1"), other_parts=1.0, tag="USER 12-15 '0.35' (config.arm_scale_g1); MEASURED max 12.91 mm over n = 11 at 0.35 vs the 15.45 mm margin (arm_track_parts_2026-12-15)"), grasp_guess=guess_src, drift=dict(level=cmd, e_m=float(drift_e), per_part=drift_parts, grow=str(opts.get("drift_grow") or config().hpp_drift_grow) if drift_e else None),
                                        goals=[dict(kind=g.target.kind, guarantee=g.guarantee, support=g.support_id) for g in goals]),
                        assumptions=dict(base_cmd=dict(value=cmd, tag="ASSUMED"), a_plan=dict(value=a_plan, tag="ASSUMED" if opts.get("a_plan") is not None else "USER 2026-12-04")))


def plan_recovery(planner, ws, plan, branch, goal, sim, theta, opts):
    raise PlanRefused("hpp recovery: built on branch tasks-yaml-b3, not merged", reason="hpp_recovery_unbuilt")
