"""backends/hpp_goal.py -- the HPP problem goal from a GoalSpec (design section 5: "build_problem takes the goal pose, goal support and base region from the GoalSpec").  SIMULATION ONLY.

apply_goal(ge, ex, goal, backend, world, goal_region) -> (ge2, goal_region2)       hook of hpp_problem.build_problem(goal=GoalSpec)
    ge        ex["goal"] of hpp_scene.export_world: crate_pose [x y z qx qy qz qw], goal {goal_xy, heading ...}, base_pose_route_end
    goal      the `on` / `in` GoalSpec: obj_region (the goal pose region of the object centre), support_id, base_region
    -> ge2    crate_pose = the region's centre (xy; z = ge's, the crate origin at rest on the goal support) turned to the region's yaw axis, in the direction nearest the yaw ge's crate has (the start crate turned with the base route); goal.goal_xy = the centre xy; base_pose_route_end / goal.heading = the base pose the region was made around
              (provenance candidate "pose") or its centre; goal_region2 = the base region as offsets (dx_m, dy_m in the frame of that pose, dyaw_deg): the candidate's `region_offsets` when it has them
              (exact), else the largest symmetric rectangle inside the PoseRegion (MODEL).  HPP plans to the region CENTRE (the pose region's width is not used by the planner).
    The goal SUPPORT must be the scene's goal support (hpp_scene.goal_geom_name): HPP's scene holds one; another id raises PlanRefused(reason="goal_support").
goal_spec_of_task(ex, support_geom) -> GoalSpec     the goal the TASK states (the same numbers hpp_scene.export_world computes), as a GoalSpec: degenerate pose region at the goal crate pose, the base
                                                    region around the route-end pose (GOAL_BASE_REGION, USER 2026-11-28).  build_problem(goal=goal_spec_of_task(...)) gives the problem the
                                                    old call path gives (tests/sim/test_hpp_problem_goal.py).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from world_model.v2.backends import grounder as GR
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.core.types import GoalSpec, PlanRefused, PoseRegion, Target


def _yaw(q7):
    return 2.0 * math.atan2(q7[5], q7[6])          # [x y z qx qy qz qw], a rotation about z only


def _axis_yaw(axis, routed):
    """the direction of the support axis `axis` (a yaw modulo pi: the crate and its two tabs look the same turned by 180 deg) nearest `routed`, the yaw the held crate has after the base route."""
    return axis + math.pi * round((routed - axis) / math.pi)


def _offsets(region: PoseRegion, pose):
    """the symmetric offset rectangle (dx, dy in the frame of `pose`, dyaw deg) inscribed in the world AABB `region`; exact for a yaw that is a multiple of 90 degrees with equal half extents."""
    x, y, yaw = (float(v) for v in pose)
    ex, ey = 0.5 * (region.hi[0] - region.lo[0]), 0.5 * (region.hi[1] - region.lo[1])
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    a = min(ex, ey) / (c + s)
    return dict(dx_m=(-a, a), dy_m=(-a, a), dyaw_deg=(math.degrees(region.yaw[0] - yaw), math.degrees(region.yaw[1] - yaw)))


def apply_goal(ge, ex, goal: GoalSpec, backend, world, goal_region):
    if goal.target.kind not in ("on", "in") or goal.obj_region is None:
        raise PlanRefused(f"hpp: the problem goal needs an on / in GoalSpec with a goal region (got {goal.target.kind!r})", reason="goal_not_grounded")
    scene_goal = ex["supports"]["goal"]
    sid = goal.support_id
    if sid is not None and sid != scene_goal:
        geom = None
        geom_of = getattr(backend, "geom_of", None)
        if callable(geom_of):
            try:
                geom = geom_of(world, sid)
            except KeyError:
                geom = None
        if geom != scene_goal:
            raise PlanRefused(f"hpp: goal support {sid!r} is not the scene's goal support {scene_goal!r} (HPP's scene holds one goal support)", reason="goal_support")
    reg = goal.obj_region
    ge2 = copy.deepcopy(ge)
    cp = list(ge2["crate_pose"])
    cp[0], cp[1] = 0.5 * (reg.lo[0] + reg.hi[0]), 0.5 * (reg.lo[1] + reg.hi[1])      # z stays ge's: the crate ORIGIN at rest on the goal support (an on / in goal rests there); the region's z is the object CENTRE
    yc = _axis_yaw(0.5 * (reg.yaw[0] + reg.yaw[1]), _yaw(cp))
    dy = yc - _yaw(cp)
    if dy != 0.0:
        if abs(cp[3]) > 1e-9 or abs(cp[4]) > 1e-9:
            raise PlanRefused("hpp: a goal yaw needs a crate that is level at the goal", reason="goal_yaw")
        cp[5], cp[6] = math.sin(yc / 2), math.cos(yc / 2)
    ge2["crate_pose"] = cp
    ge2["goal"]["goal_xy"] = [cp[0], cp[1]]
    prov_base = ((goal.provenance or {}).get("base") or {}).get("candidate") or {}
    breg = goal.base_region
    region_out = goal_region
    if breg is not None:
        pose = prov_base.get("pose") or [0.5 * (breg.lo[0] + breg.hi[0]), 0.5 * (breg.lo[1] + breg.hi[1]), 0.5 * (breg.yaw[0] + breg.yaw[1])]
        ge2["base_pose_route_end"] = [float(v) for v in pose]
        ge2["goal"]["heading"] = float(pose[2])
        off = prov_base.get("region_offsets") or _offsets(breg, pose)
        region_out = {k: tuple(round(float(v), 9) for v in off[k]) for k in ("dx_m", "dy_m", "dyaw_deg")}
    return ge2, region_out


def goal_spec_of_task(ex, support_geom=None) -> GoalSpec:
    """the goal the task states, from `ex` = hpp_scene.export_world(...) (its goal crate pose, route-end base pose and GOAL_BASE_REGION), as a GoalSpec."""
    ge = ex["goal"]
    cp = ge["crate_pose"]
    yaw = _yaw(cp)
    obj = PoseRegion("world", (cp[0], cp[1], cp[2]), (cp[0], cp[1], cp[2]), (yaw, yaw))
    pose = [float(v) for v in ge["base_pose_route_end"]]
    base = GR._base_region(pose, HPR.GOAL_BASE_REGION)
    off = {k: [float(v) for v in HPR.GOAL_BASE_REGION[k]] for k in ("dx_m", "dy_m", "dyaw_deg")}
    return GoalSpec(Target(kind="on", obj="carried", support="goal_support"), obj_region=obj, support_id=support_geom or ex["supports"]["goal"], support_top=None, base_region=base, guarantee="proof",
                    provenance=dict(query="task_goal", tags=dict(goal="MODEL hpp_scene.goal_crate_pose / base_sweep.required_end_pose", base_region="USER 2026-11-28 hpp_problem GOAL_BASE_REGION"),
                                    base=dict(candidate=dict(pose=pose, region_offsets=off))))
