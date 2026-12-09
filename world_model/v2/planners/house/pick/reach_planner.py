"""pick/reach_planner.py -- `reach_planner(model, data, target)`: the T2 pick planner (planners/pick_grasp.py plan_pick) behind the teleop reach query.  SIMULATION ONLY.

    res = reach_planner(model, data, target)     # target = dict(center, half_extents, yaw, mass_kg, name) in the WORLD frame
    -> GraspPlan | PickRefusal (planners.pick_grasp, frozen contract) or raises PlannerUnavailable.

The pick_grasp module is imported LAZILY: while it is not merged, or while the robot has no NERO arms (joints {left|right}_arm_joint1..7), the
function raises PlannerUnavailable and the answer is UNKNOWN ("pick planner needs NERO arms"), never YES.  `data` is a COPY owned by the caller.
"""
from __future__ import annotations

import importlib

import mujoco

from world_model.v2.core.planner_unavailable import PlannerUnavailable

NERO_JOINTS = tuple(f"{s}_arm_joint{i}" for s in ("left", "right") for i in range(1, 8))
NEEDS_NERO = "pick planner needs NERO arms"


def has_nero_joints(model):
    return all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0 for n in NERO_JOINTS)


def reach_planner(model, data, target):
    if not has_nero_joints(model):
        raise PlannerUnavailable(f"{NEEDS_NERO} (the robot model has no {{left|right}}_arm_joint1..7)")
    try:
        PG = importlib.import_module("world_model.v2.planners.pick_grasp")
    except ImportError as e:
        raise PlannerUnavailable(f"{NEEDS_NERO}: the pick planner module is not available ({e})") from e
    t = PG.PickTarget(center=tuple(float(v) for v in target["center"]), half_extents=tuple(float(v) for v in target["half_extents"]),
                      yaw=float(target["yaw"]), mass_kg=tuple(float(v) for v in target["mass_kg"]), name=str(target.get("name", "")))
    return PG.plan_pick(model, data, t)
