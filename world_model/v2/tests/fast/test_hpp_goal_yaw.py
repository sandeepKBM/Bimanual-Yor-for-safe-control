"""backends/hpp_goal.apply_goal: the goal yaw of the crate.  A placement states the AXIS of the support (the crate stands aligned with it); the crate and its two tabs look the same turned by
180 deg, and the held crate turns with the base.  So the goal yaw is the support axis direction nearest the routed crate yaw (the task goal's: the start crate turned with the base route).
Without that, a route with a 180 deg turn asks for the crate turned against the base: the arms would have to swap sides ."""
import math

import numpy as np
import pytest

from world_model.v2.backends import hpp_goal as HG
from world_model.v2.core.types import GoalSpec, PoseRegion, Target


def _pose(yaw):
    return [-2.2, -0.2, 0.87, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def _apply(routed_deg, support_deg):
    y = math.radians(support_deg)
    ge = dict(crate_pose=_pose(math.radians(routed_deg)), goal=dict(goal_xy=[-2.2, -0.2], heading=0.0), base_pose_route_end=[-1.8, 0.0, 0.0])
    goal = GoalSpec(Target(kind="on", obj="carried", support="goal_support"), obj_region=PoseRegion("world", (-2.21, -0.21, 0.87), (-2.19, -0.19, 0.87), (y, y)),
                    support_id="counter2", support_top=0.8, guarantee="proof")
    ge2, _ = HG.apply_goal(ge, dict(supports=dict(goal="counter2")), goal, None, None, True)
    return math.degrees(HG._yaw(ge2["crate_pose"]))


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


@pytest.mark.parametrize("turn", [0.0, 90.0, 180.0, -90.0, -180.0])
@pytest.mark.parametrize("crate0", [-10.0, 0.0, 10.0])
@pytest.mark.parametrize("support", [-5.0, 0.0, 2.9, 88.0])
def test_goal_yaw_is_the_support_axis_nearest_the_routed_crate(turn, crate0, support):
    routed = turn + crate0
    got = _apply(routed, support)
    assert abs(_wrap(got - routed)) <= 90.0 + 1e-9                                        # never turned against the held crate
    assert min(abs(_wrap(got - support)), abs(_wrap(got - support - 180.0))) < 1e-6      # aligned with the support


def test_a_turned_route_keeps_the_crate_in_front_of_the_base():
    """world 33 of 2026-12-10: crate -8.6 deg, base 0 -> 175.6 deg, support -4.4 deg: the goal is 175.6 deg, not -4.4."""
    assert _wrap(_apply(-8.6 + 175.6, -4.4) - 175.6) == pytest.approx(0.0, abs=1e-6)


def test_the_quaternion_stays_unit_and_level():
    y = math.radians(180.0)
    ge = dict(crate_pose=_pose(y), goal=dict(goal_xy=[0, 0], heading=0.0), base_pose_route_end=[0, 0, 0])
    goal = GoalSpec(Target(kind="on", obj="carried", support="goal_support"), obj_region=PoseRegion("world", (0, 0, 0.8), (0, 0, 0.8), (0.02, 0.02)), support_id="s", support_top=0.8, guarantee="proof")
    q = np.array(HG.apply_goal(ge, dict(supports=dict(goal="s")), goal, None, None, True)[0]["crate_pose"][3:])
    assert np.linalg.norm(q) == pytest.approx(1.0) and np.allclose(q[:2], 0.0)


def test_the_crate_rests_on_the_goal_support():
    """the region's z is the object CENTRE, the crate pose is the object ORIGIN: the goal height stays the rest height of the problem (a 218 mm box was planned 109 mm above the stand)."""
    ge = dict(crate_pose=_pose(0.0), goal=dict(goal_xy=[0, 0], heading=0.0), base_pose_route_end=[0, 0, 0])
    rest = ge["crate_pose"][2]
    goal = GoalSpec(Target(kind="on", obj="carried", support="goal_support"), obj_region=PoseRegion("world", (1.0, 2.0, rest + 0.109), (1.0, 2.0, rest + 0.109), (0.0, 0.0)), support_id="s", support_top=rest, guarantee="proof")
    cp = HG.apply_goal(ge, dict(supports=dict(goal="s")), goal, None, None, True)[0]["crate_pose"]
    assert cp[:3] == pytest.approx([1.0, 2.0, rest])
