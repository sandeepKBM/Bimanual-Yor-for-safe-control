"""planners/closed_chain_goals.py: GoalSpec list -> WaypointPlan, arithmetic on synthetic goals (no planner, no world).  The gate against the compiled oracle plan is tests/sim/test_closed_chain_goals.py."""
import math
import types

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.core.types import GoalSpec, GraspSpec, PlanRefused, PoseRegion, Target
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.planners import closed_chain_goals as CG

START = CG.StartState(obj_xy=(0.4, -0.2), base_pose=(0.0, 0.0, 0.0), start_top=(0.79, 0.79), task="box_bookcase")


def _on(xy=(0.2, -0.2), top=0.79, base=None, prov=None, **kw):
    r = PoseRegion("world", (xy[0], xy[1], 0.0), (xy[0], xy[1], 0.0))
    return GoalSpec(Target(kind="on", obj="carried", support="s", keep=("level",)), obj_region=r, support_id="s", support_top=top, base_region=base, keep=("level",), guarantee="proof",
                    provenance=prov or dict(candidate=dict(support_top_m=[top, top])), **kw)


def _hold():
    return GoalSpec(Target(kind="holding", obj="carried"), guarantee="proof")


def test_on_without_base_is_lift_move_place():
    wp = CG.waypoint_plan([_on()], START)
    zc = CCP.CLEAR_M["box"]                                  # goal top = start top: zc = CLEAR_M
    assert wp.names == ("s0_lift", "s1_move", "s2_place") and wp.backups == ("hold",) * 3
    assert wp.deltas[0] == (0.0, 0.0, zc) and wp.deltas[1] == pytest.approx((-0.2, 0.0, 0.0), abs=1e-9) and wp.deltas[2] == (0.0, 0.0, -zc)
    assert wp.base == () and wp.grasp == () and wp.lands


def test_lift_follows_the_higher_support_and_lift_extra():
    wp = CG.waypoint_plan([_on(top=0.85, prov=dict(candidate=dict(support_top_m=[0.85, 0.86])))], START, lift_extra_m=0.01)
    assert wp.deltas[0][2] == pytest.approx(0.86 + CCP.CLEAR_M["box"] - 0.79 + 0.01) and wp.deltas[2][2] == pytest.approx(0.85 - (0.79 + wp.deltas[0][2]))


def test_holding_first_shifts_step_numbers_and_sets_the_grasp():
    wp = CG.waypoint_plan([_hold(), _on(), GoalSpec(Target(kind="released", obj="carried"))], START, recoveries=["on", "back_to", "hold_still"], grasp=GraspSpec("swap", 180, -10.0))
    assert wp.names == ("s1_lift", "s2_move", "s3_place") and wp.grasp == (("swap", 180, -10.0),) and wp.backups == ("set_down", "retrace", "hold")


def test_base_region_without_a_route_uses_a_continuation_route_to_its_centre():
    reg = PoseRegion("world", (-1.0, 0.0, 0.0), (-0.8, 0.2, 0.0), (math.pi - 0.1, math.pi + 0.1))
    wp = CG.waypoint_plan([_on(base=reg, xy=(-1.5, 0.1))], START, cmd=0.25)
    after, route, cmd = wp.base[0]
    assert after == 1 and cmd == 0.25
    e = BR.route_end((0.0, 0.0, 0.0), route)
    assert e[0] == pytest.approx(-0.9, abs=1e-6) and e[1] == pytest.approx(0.1, abs=1e-6) and abs(abs(e[2]) - math.pi) < 1e-6
    assert wp.names == ("s0_lift", "s2_move", "s3_place")       # the base move is step 1


def test_refusals_say_why():
    with pytest.raises(PlanRefused) as e:
        CG.waypoint_plan([GoalSpec(Target(kind="observed", entity="x"))], START)
    assert e.value.info["reason"] == "capability" and "observed" in str(e.value)
    with pytest.raises(PlanRefused, match="second grasp|first step"):
        CG.waypoint_plan([_hold(), _on(), _hold()], START)
    with pytest.raises(PlanRefused, match="one per move"):
        CG.waypoint_plan([_on()], START, recoveries=["hold_still"])
    with pytest.raises(PlanRefused, match="not planned"):
        CG.waypoint_plan([_on()], START, recoveries=["released"] * 3)
    with pytest.raises(PlanRefused, match="nothing to lower"):
        CG.waypoint_plan([_on(top=0.79 + CCP.CLEAR_M["box"], prov=dict(candidate=dict(support_top_m=[0.79, 0.79])))], START)
    with pytest.raises(PlanRefused, match="not grounded"):
        CG.waypoint_plan([GoalSpec(Target(kind="on", obj="c", support="s"))], START)


def test_grasp_search_order_is_side_by_roll_pitch_zero():
    assert [g.key() for g in CG.GRASP_SEARCH_ORDER] == ["default", "same:0:0", "same:180:0", "swap:auto:0", "swap:0:0", "swap:180:0"]
    assert CG.waypoint_plan([_hold(), _on()], START).grasp == (("same", None, 0.0),)          # default grasp when none is given


class _FakePlanner:
    """accepts a grasp only when `accept(key)`; records the grasps it was asked to plan."""
    def __init__(self, accept):
        self.accept, self.asked = accept, []

    def plan(self, ws, call, sim=None, theta=None, a_plan=None, inputs=None):
        key = GraspSpec(*inputs["grasp"]).key()
        self.asked.append(key)
        if not self.accept(key):
            raise PlanRefused(f"approach_clearance {key}", reason="approach")
        return types.SimpleNamespace(provenance={}, assumptions={})


def _search(monkeypatch, accept):
    from world_model.v2.planners import closed_chain_goal_planner as GP
    monkeypatch.setattr(GP.CCP, "inputs_for_world", lambda task, world, wp: dict(grasp=wp.grasp[0]))
    monkeypatch.setattr(GP, "attach_paths", lambda plan, inp: None)
    pl = _FakePlanner(accept)
    opts = dict(task="box_bookcase", world=object(), start=START)
    return pl, GP.plan_goals(pl, None, [_hold(), _on(), GoalSpec(Target(kind="released", obj="carried"))], None, None, opts)


def test_goal_planner_records_the_grasp_search(monkeypatch):
    pl, plan = _search(monkeypatch, lambda k: k not in ("default", "same:0:0"))
    gs = plan.provenance["grasp_search"]
    assert pl.asked == ["default", "same:0:0", "same:180:0"]                   # the order, stopping at the first accepted
    assert gs["used"] == "same:180:0" and gs["used_tuple"] == ["same", 180, 0.0]
    assert [r["grasp"] for r in gs["refused"]] == ["default", "same:0:0"] and "approach_clearance" in gs["refused"][0]["reason"]
    assert plan.provenance["waypoint_plan"]["grasp"] == [["same", 180, 0.0]]


def test_goal_planner_first_grasp_when_accepted_and_refuses_when_none(monkeypatch):
    pl, plan = _search(monkeypatch, lambda k: True)
    assert plan.provenance["grasp_search"]["used"] == "default" and plan.provenance["grasp_search"]["refused"] == [] and pl.asked == ["default"]
    with pytest.raises(PlanRefused) as e:
        _search(monkeypatch, lambda k: False)
    assert e.value.info["reason"] == "no_grasp" and len(e.value.info["grasp_search"]) == len(CG.GRASP_SEARCH_ORDER)
