"""planners/hpp_goal_planner.py -- HPPPlanner as a core.types.GoalPlanner (design section 5).  SIMULATION ONLY.  The three methods of HPPPlanner delegate here.

capabilities()    holding / on / in / released as forward steps (one object move per plan: HPP plans the grasp, the lift, the carry and the place of ONE crate to ONE goal); no recovery targets
                  (plan_recovery refuses until the recovery built on branch tasks-yaml-b3 is merged); the server keeps the carried crate level (problem key crate_level), but CAPS.keep is empty, so a goal that names keep=level is refused; the base is free.
plan_goals        the `on` / `in` goal -> the problem goal (backends/hpp_problem.build_problem(goal=GoalSpec): goal pose region centre, goal support, base region) -> run -> timed Segments
                  (planners/hpp_plan.segments) with segment.meta["path"] = PathData per part (planners/path_data.hpp_part_path, from the same TimedPart the segment was timed from).
plan_recovery     PlanRefused("hpp recovery: built on branch tasks-yaml-b3, not merged").
opts: task (required), world (required; or sim.episode.world), cmd (base command, required), seed, a_plan, out_dir, timeout_s.
"""
from __future__ import annotations

import importlib
import os
import pathlib
import tempfile

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core import registry as RG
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
    if opts.get("cmd") is None:
        raise ValueError("HPPPlanner.plan_goals: the base command opts['cmd'] is required (no default command)")
    cmd = float(opts["cmd"])
    box = BX.box_of(cmd)
    a_plan = float(opts.get("a_plan") if opts.get("a_plan") is not None else HPL.A_PLAN_DEFAULT)
    BSW = importlib.import_module(RG.HPP_BASE_BACKEND)
    HPR = importlib.import_module(RG.HPP_PROBLEM)
    out_dir = opts.get("out_dir") or tempfile.mkdtemp(prefix="hpp_goals_", dir=os.environ.get("TMPDIR"))
    seed_arms, guess_src = BSW.hold_guess(world, opts["task"])          # a starting guess of the grasp solve: no hold pose at the start base is not a refusal, HPP moves the base with the arms
    pj = HPR.build_problem(out_dir, world, BSW, cmd=cmd, seed=int(opts.get("seed", 0)), task=opts["task"], grasp=True, start_arms=TP.TUCKED_Q, seed_arms=seed_arms, goal=goal)
    cached = (pathlib.Path(pj).parent / "cache" / f"{HPL.content_key(pj)}.json").exists()
    if not cached and not pathlib.Path(HPL.HPP_PYTHON).exists():
        raise RuntimeError(f"hpp env unavailable: no interpreter at {HPL.HPP_PYTHON} (a fresh solve needs it) and no cached solution for this problem")
    sol = HPL.run(pj, timeout_s=opts.get("timeout_s"))
    base_limits = (box.v, box.a, box.w, box.alpha)
    segs, summ = HP.segments(sol, base_limits, a_plan=a_plan, cmd=cmd)
    import json
    problem = json.loads(pathlib.Path(pj).read_text())
    problem["content_key"] = HPL.content_key(pj)
    path_data(sol, base_limits, a_plan, cmd, problem, segs)
    return BimanualPlan(segments=segs, planner=HPL.NAME,
                        provenance=dict(base_cmd=cmd, box=BX.as_dict(box), a_plan=a_plan, problem=str(pj), meta=sol.get("_meta"), timing=summ, goal_planner="hpp", grasp_guess=guess_src,
                                        goals=[dict(kind=g.target.kind, guarantee=g.guarantee, support=g.support_id) for g in goals]),
                        assumptions=dict(base_cmd=dict(value=cmd, tag="ASSUMED"), a_plan=dict(value=a_plan, tag="ASSUMED" if opts.get("a_plan") is not None else "USER 2026-12-04")))


def plan_recovery(planner, ws, plan, branch, goal, sim, theta, opts):
    raise PlanRefused("hpp recovery: built on branch tasks-yaml-b3, not merged", reason="hpp_recovery_unbuilt")
