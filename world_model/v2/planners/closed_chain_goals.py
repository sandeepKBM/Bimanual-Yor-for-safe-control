"""planners/closed_chain_goals.py -- the closed_chain adapter of the target-state design (docs/design/vlm_target_states_2026-12-06.md section 5): GoalSpec list -> WaypointPlan.  SIMULATION ONLY.

The numbers of a WaypointPlan come from the grounded goals, never from the VLM:
  holding(obj)               -> WaypointPlan.grasp = ((side, roll, pitch),): the PLANNER's grasp (contract v2: the VLM does not choose it; waypoint_plan takes `grasp=`, default GraspSpec();
                                closed_chain_goal_planner.plan_goals searches GRASP_SEARCH_ORDER and records it in plan.provenance["grasp_search"])
  on / in (obj, support)     -> lift  (0, 0, zc)       zc = max(goal support top (highest), start support top (highest)) + CLEAR_M[kind] - start top (lowest) + lift_extra_m
                                                        (the same formula as closed_chain.default_waypoint_form; MODEL, CLEAR_M ASSUMED there)
                                base move (when the goal carries a base region): the route from the candidate (provenance["base"]["candidate"]["route"]) or, with none, base_route.continuation_route
                                        from the start pose to the region's centre pose (MODEL); the command `cmd` is the caller's (admission picks it)
                                move (dx, dy, 0) in the arm frame: from the object's position after the base move to the goal region's CENTRE xy, at lift height; dropped when shorter than MIN_MOVE_M
                                place (0, 0, top - (start top + zc))   top = the goal support top (midpoint of its interval)
  released                   -> no arm move
Segment names follow the equivalent v3 step numbering (a grasp is step 0, each `on` expands to lift, [base_move], [move], place), so a plan written as targets names its segments as the compiled
waypoint plan of the same steps does.  Backups: one recovery target per arm move (hold_still -> "hold", back_to -> "retrace", on / in -> "set_down"); the planner's backup_phases_for makes the motion.
Not covered (PlanRefused): a second grasp, a second base move, a pre-grasp base move, an `observed` target, a keep other than "level".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.core import tasks as TK
from world_model.v2.core.types import Capabilities, GoalSpec, GraspSpec, PlanRefused
from world_model.v2.planners import closed_chain as CCP

MIN_MOVE_M = 0.005          # ASSUMED [m]: shortest motion (the compile's value, proposer/compile.py MIN_MOVE_M): a shorter horizontal move is dropped, a shorter lift / place refuses
RECOVERY_BACKUP = {"hold_still": "hold", "back_to": "retrace", "on": "set_down", "in": "set_down"}      # recovery target kind -> backup_phases_for kind
CAPS = Capabilities(planner="closed_chain", targets=frozenset({"holding", "on", "in", "released"}), recovery_targets=frozenset({"on", "in", "hold_still", "back_to"}),
                    keep=frozenset({"level"}), base="held_per_segment")


@dataclass(frozen=True)
class StartState:
    """the start facts the deltas are measured from (all from the measured set's point world / the robot model, as the compile reads them)."""
    obj_xy: tuple            # world xy of the object reference at the start
    base_pose: tuple         # (x, y, yaw) of the base rotation centre at the start
    start_top: tuple         # (lo, hi) of the start support top [m]
    task: str                # task name (TaskDef.kind picks CLEAR_M)


def _cand(g: GoalSpec):
    return (g.provenance or {}).get("candidate") or {}


GRASP_SEARCH_ORDER = tuple(GraspSpec(side, roll, 0.0) for side in ("same", "swap") for roll in (None, 0, 180))
"""The grasps the planner tries for a `holding` target, in this order; the first whose plan the planner accepts (no PlanRefused) is used.  This order is NOT a VLM choice: USER 2026-12-07
"could these tilts and those stuff be calculated from target instead of these choices delete them completely if not to delete explain why" -- the grasp is computed by the planner from the
`holding` target and the rest of the path.  Pitch 0; no new numbers (side x roll are the values of core/types.GraspSpec)."""


def _grasp_tuple(spec: GraspSpec):
    return (spec.side, spec.roll_deg, float(spec.pitch_deg))


def _route(g: GoalSpec, start: StartState):
    """-> route (normalized) for the goal's base region: the grounder's candidate route, else turn-line-turn to the region centre."""
    base = (g.provenance or {}).get("base") or {}
    r = (base.get("candidate") or {}).get("route")
    if r:
        return BR.normalize_route(r)
    reg = g.base_region
    pe = (0.5 * (reg.lo[0] + reg.hi[0]), 0.5 * (reg.lo[1] + reg.hi[1]), 0.5 * (reg.yaw[0] + reg.yaw[1]))
    try:
        return BR.normalize_route(BR.continuation_route(tuple(start.base_pose), pe))
    except ValueError as e:
        raise PlanRefused(f"closed_chain: no base route to the base region centre {pe}: {e}", reason="base_route_form") from e


def waypoint_plan(goals, start: StartState, *, cmd=None, recoveries=None, lift_extra_m: float = 0.0, grasp: GraspSpec | None = None) -> CCP.WaypointPlan:
    """GoalSpec list -> WaypointPlan (module doc).  recoveries: one recovery GoalSpec / Target / kind string per forward arm move, in order (None: "hold" for every move).
    grasp: the GraspSpec a `holding` goal uses (default GraspSpec(): same side, auto roll, pitch 0)."""
    ok, why = CAPS.covers(list(goals))
    if not ok:
        raise PlanRefused(why, reason="capability")
    kind = TK.task(str(start.task)).kind
    t0_lo, t0_hi = (float(v) for v in start.start_top)
    t0 = 0.5 * (t0_lo + t0_hi)
    p0 = tuple(float(v) for v in start.base_pose)
    c0, yaw0 = np.array(p0[:2], float), p0[2]
    pb0 = BR.rot(yaw0).T @ (np.asarray(start.obj_xy, float) - c0)          # object reference in the base frame
    cur, pos = p0, np.zeros(3)                                              # base pose; arm-space offset of the object (base frame, start-aligned)
    names, deltas, bases, grasp_t = [], [], [], ()
    i = 0
    for g in goals:
        k = g.target.kind
        if k == "holding":
            if grasp_t or names:
                raise PlanRefused("closed_chain: a grasp is the plan's first step, one per plan", reason="capability")
            grasp_t = (_grasp_tuple(grasp or GraspSpec()),)
            i += 1
        elif k == "released":
            i += 1
        else:                                                               # on / in
            if g.obj_region is None or g.support_top is None:
                raise PlanRefused(f"closed_chain: {k} goal is not grounded (no region / support top)", reason="goal_not_grounded")
            top_hi = float(_cand(g).get("support_top_m", (g.support_top, g.support_top))[1])
            zc = max(top_hi, t0_hi) + CCP.CLEAR_M[kind] - t0_lo + float(lift_extra_m)
            names.append(f"s{i}_lift")
            deltas.append(tuple(round(float(x), 9) for x in (0.0, 0.0, zc - pos[2])))
            pos = pos + np.array([0.0, 0.0, zc - pos[2]])
            i += 1
            if g.base_region is not None:
                if bases:
                    raise PlanRefused("closed_chain: a second base move (one per plan)", reason="capability")
                route = _route(g, start)
                bases.append((len(names), route, None if cmd is None else float(cmd)))
                cur = BR.route_end(cur, route)
                i += 1
            dyaw = cur[2] - yaw0
            xy_now = np.array(cur[:2], float) + BR.rot(cur[2]) @ (pb0 + pos[:2])
            reg = g.obj_region
            goal_xy = np.array([0.5 * (reg.lo[0] + reg.hi[0]), 0.5 * (reg.lo[1] + reg.hi[1])])
            dw = np.array([*(goal_xy - xy_now), 0.0])
            d = np.array([*(BR.rot(dyaw).T @ dw[:2]), 0.0])
            if np.linalg.norm(d) >= MIN_MOVE_M:
                names.append(f"s{i}_move")
                deltas.append(tuple(round(float(x), 9) for x in d))
                pos = pos + d
                i += 1
            dz = float(g.support_top) - (t0 + pos[2])
            if abs(dz) < MIN_MOVE_M:
                raise PlanRefused(f"closed_chain: nothing to lower: the object underside is {pos[2]:.4f} m above the start support, the goal support top {g.support_top - t0:.4f} m (needs >= {MIN_MOVE_M} m)",
                                  reason="no_descent")
            names.append(f"s{i}_place")
            deltas.append((0.0, 0.0, round(dz, 9)))
            pos = pos + np.array([0.0, 0.0, dz])
            i += 1
    if not names:
        raise PlanRefused("closed_chain: the goals hold no object move (on / in)", reason="capability")
    return CCP.WaypointPlan(tuple(names), tuple(deltas), _backups(recoveries, len(names)), True, tuple(bases), grasp_t, ())


def _backups(recoveries, n):
    if recoveries is None:
        return ("hold",) * n
    recs = list(recoveries)
    if len(recs) != n:
        raise PlanRefused(f"closed_chain: {len(recs)} recovery targets for {n} arm moves (one per move)", reason="capability")
    out = []
    for r in recs:
        k = r if isinstance(r, str) else (r.target.kind if hasattr(r, "target") else r.kind)
        if k not in RECOVERY_BACKUP:
            raise PlanRefused(f"closed_chain: recovery target {k!r} is not planned (have {sorted(RECOVERY_BACKUP)})", reason="capability")
        out.append(RECOVERY_BACKUP[k])
    return tuple(out)



def start_state_for(task: str, world) -> StartState:
    """the StartState of `world` from the ACTIVE geometry backend (base_route.default_backend: the truth backend for a sim world, geom_world under BR.use_backend for a measured set): the object's
    start xy, the base rotation-centre start pose and the start support top interval (the set's bounds; degenerate for the truth backend)."""
    be = BR.default_backend()
    gb = BR.geo_bounds(be, world)["supports"][TK.task(task).start_support]["top"]
    return StartState(obj_xy=tuple(float(v) for v in be.object_box(world)["xy"]), base_pose=tuple(float(v) for v in be.start_pose(world)),
                      start_top=(float(gb[0]), float(gb[1])), task=str(task))
