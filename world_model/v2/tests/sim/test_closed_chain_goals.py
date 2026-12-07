"""Gate of the closed_chain adapter (planners/closed_chain_goals.py): the box_bookcase oracle plan (mock:geo:oracle, world 2, no pre-move) compiled today by proposer/compile.py gives a WaypointPlan; the same
plan written as TARGETS (holding, on with the goal region = where the compiled plan ends, released; recoveries as targets) through the adapter gives the SAME WaypointPlan.  SIMULATION ONLY.
Truth world (the compile's own); the goal regions are hand-built the way grounder.resolve returns them (the grounder itself is tested in tests/fast/test_grounder.py).  The oracle plan costs ~60 s."""
import json

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.core.types import GoalSpec, GraspSpec, PoseRegion, Target
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.planners import closed_chain_goals as CG
from world_model.v2.proposer import compile as PC, mock as MK, prompt as PRM, schema as PS
from world_model.v2.stack.tests.synthetic_card import synthetic_card

T, WI = "box_bookcase", 2


@pytest.fixture(scope="module")
def today(tmp_path_factory):
    card = tmp_path_factory.mktemp("card") / "card.json"
    card.write_text(json.dumps(synthetic_card()))
    old = BR.END_CARD
    BR.END_CARD = str(card)
    try:
        w = SM.behind_world(T, WI)[1]
        d = MK.oracle_plan(T, WI, "bookcase_l1", premove=None)
        tp = PS.validate(d, T, tuple(PRM.task_spec(T)["supports"]))
        cp = PC.compile_plan(tp, T, world=w, cmd=0.25, build=False)
        yield w, d, cp
    finally:
        BR.END_CARD = old


def _oracle_grasp(d):
    """the oracle plan's own grasp (its step 0 arguments): what the planner's grasp search must reproduce on this world."""
    g = d["steps"][0]["args"]
    return GraspSpec(g["side"], g["roll_deg"], g["pitch_deg"])


def _goals(w, d, cp):
    sup = BSW.supports(w)
    spec = PRM.task_spec(T, w)
    g = d["steps"][0]["args"]
    route = cp.wp.base[0][1]
    ex, ey = cp.goal["end_xy"]
    top = float(sup["bookcase_l1"]["top"])
    region = PoseRegion("world", (ex, ey, 0.0), (ex, ey, 0.0))
    basereg = PoseRegion("world", (0, 0, 0), (0, 0, 0))
    hold = GoalSpec(Target(kind="holding", obj="carried"), guarantee="proof")
    on = GoalSpec(Target(kind="on", obj="carried", support="goal_support", keep=("level",)), obj_region=region, support_id="bookcase_l1", support_top=top, base_region=basereg, keep=("level",),
                  guarantee="proof", provenance=dict(candidate=dict(support_top_m=[top, top]), base=dict(candidate=dict(route=[list(r) for r in route]))))
    rel = GoalSpec(Target(kind="released", obj="carried"), guarantee="proof")
    start = CG.StartState(obj_xy=tuple(spec["start_xy"]), base_pose=tuple(BSW.start_pose(w)), start_top=(float(sup["counter"]["top"]),) * 2, task=T)
    return [hold, on, rel], start


def test_oracle_plan_as_targets_reproduces_the_compiled_waypoint_plan(today):
    w, d, cp = today
    goals, start = _goals(w, d, cp)
    recs = ["on", "back_to", "hold_still"]            # recovery target kinds of the oracle plan (set_down, retrace, hold on lift / move / place)
    wp = CG.waypoint_plan(goals, start, cmd=0.25, recoveries=recs, lift_extra_m=0.02, grasp=_oracle_grasp(d))       # MK.ORACLE_LIFT_EXTRA_M: the oracle's extra lift on the planner's zc
    ref = cp.wp
    assert wp.names == ref.names and wp.backups == ref.backups and wp.lands == ref.lands
    assert wp.grasp == ref.grasp and wp.pre_base == ref.pre_base
    assert wp.base == ref.base                              # route (normalized) and command
    assert len(wp.deltas) == len(ref.deltas)
    for a, b in zip(wp.deltas, ref.deltas):                 # equal to 1e-8 m (the compile rounds to 1e-9 and takes the goal from the oracle reply's own arguments)
        assert a == pytest.approx(b, abs=1e-8), (a, b)


def test_recoveries_as_targets(today):
    w, d, cp = today
    goals, start = _goals(w, d, cp)
    recs = [GoalSpec(Target(kind="on", obj="carried", support="goal_support")), GoalSpec(Target(kind="back_to", step="s1")), GoalSpec(Target(kind="hold_still"))]
    wp = CG.waypoint_plan(goals, start, cmd=0.25, recoveries=recs, lift_extra_m=0.02, grasp=_oracle_grasp(d))
    assert wp.backups == ("set_down", "retrace", "hold")
