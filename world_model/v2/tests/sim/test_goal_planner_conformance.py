"""GoalPlanner conformance on a golden world (box_bookcase world 2, the oracle plan written as targets): closed_chain.plan_goals plans it, every Segment carries a PathData that validates, the
recoveries (on / back_to / hold_still) come from plan_recovery with the phases backup_phases_for names, and a goal the planner does not plan is a PlanRefused with a reason.  hpp has no solve here (the
server is not started): its conformance (PathData per part, refusals) is tests/fast/test_hpp_goal_planner.py.  SIMULATION ONLY.  One closed_chain plan of this world costs a few minutes."""
import dataclasses

import numpy as np
import pytest

from world_model.v2.core.types import BranchPoint, GoalSpec, GoalPlanner, PathData, PlanRefused, Target
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.planners.closed_chain import ClosedChainPlanner
from world_model.v2.tests.sim.test_closed_chain_goals import _goals, today, T   # noqa: F401  (the fixture and the targets of the oracle plan)


@pytest.fixture(scope="module")
def planned(today):
    w, d, cp = today
    goals, start = _goals(w, d, cp)
    goals = [g for g in goals if g.target.kind != "holding"]          # the welded start: world 2's grasp approach is refused by the real planner (approach_clearance), so the grasp leg is not part of this test
    planner = ClosedChainPlanner()
    opts = dict(task=T, world=w, start=start, cmd=0.25, recoveries=["on", "back_to", "hold_still"], lift_extra_m=0.02)
    plan = planner.plan_goals(None, goals, None, None, opts)
    return planner, plan, goals, opts


def test_is_a_goal_planner_and_its_capabilities_cover_the_goals(planned):
    planner, plan, goals, _ = planned
    assert isinstance(planner, GoalPlanner) and planner.capabilities().covers(goals) == (True, "")
    assert plan.planner == "closed_chain" and plan.provenance["goal_planner"] == "closed_chain"


def test_every_segment_has_valid_pathdata(planned):
    _, plan, _, _ = planned
    modes = [s.mode for s in plan.segments]
    assert "release" in modes and modes.count("carry") >= 1          # arm moves, the base-move segment, release
    for s in plan.segments:
        pd = s.meta["path"]
        assert isinstance(pd, PathData)
        pd.validate()
        assert pd.q.shape[1] == 14 and pd.t[-1] <= (s.t1 - s.t0) + 0.011, (s.mode, pd.t[-1], s.t1 - s.t0)      # an arm move's PathData is the motion; the segment adds its trailing hold
    arm = [s for s in plan.segments if "piece" in s.meta]
    assert len(arm) == 3
    for s in arm:
        pd = s.meta["path"]
        assert pd.t[-1] == pytest.approx(s.meta["piece"].n * 0.005) and np.allclose(pd.q[:, :7], s.meta["piece"].q["left"]) and pd.branch_keys[0] == 0 and pd.branch_keys[-1] == len(pd.t) - 1
    base_seg = next(s for s in plan.segments if "base_ref" in s.meta)
    assert "placeholder" in base_seg.meta["path"].limits["timing"]
    assert np.hypot(*(base_seg.meta["path"].base[-1][:2] - base_seg.meta["path"].base[0][:2])) > 0.5       # the route moves the base (net displacement of this route about 0.7 m)


@pytest.mark.parametrize("kind,backup", [("on", "set_down"), ("back_to", "retrace"), ("hold_still", "hold")])
def test_plan_recovery_from_each_arm_move(planned, kind, backup):
    planner, plan, _, _ = planned
    for idx, sg in enumerate(plan.segments):
        if "piece" not in sg.meta:
            continue
        pd = sg.meta["path"]
        br = BranchPoint(idx, pd.branch_keys[1], float(pd.t[pd.branch_keys[1]]))
        rec = planner.plan_recovery(None, plan, br, GoalSpec(Target(kind=kind, obj="carried", support="s", step="s1")), None, None, {})
        s0 = rec.segments[0]
        s0.meta["path"].validate()
        wp = sg.meta["cc"].inp.wp
        j = wp.names.index(sg.mode)
        want = CCP.backup_phases_for(sg.mode, dataclasses.replace(wp, backups=wp.backups[:j] + (backup,) + wp.backups[j + 1:]))
        assert s0.meta["phases"] == want and s0.mode == "backup" and rec.provenance["backup_kind"] == backup
        assert s0.meta["recovery_of"]["key"] == br.key


def test_refusals_are_plan_refused_with_a_reason(planned):
    planner, plan, goals, opts = planned
    with pytest.raises(PlanRefused) as e:
        planner.plan_goals(None, [GoalSpec(Target(kind="observed", entity="e"))], None, None, opts)
    assert e.value.info["reason"] == "capability" and "observed" in str(e.value)
    sg = next(s for s in plan.segments if "piece" in s.meta)
    pd = sg.meta["path"]
    with pytest.raises(PlanRefused, match="not a branch key"):
        planner.plan_recovery(None, plan, BranchPoint(plan.segments.index(sg), 7, 0.0), GoalSpec(Target(kind="hold_still")), None, None, {})
    with pytest.raises(PlanRefused, match="not planned"):
        planner.plan_recovery(None, plan, BranchPoint(plan.segments.index(sg), pd.branch_keys[1], 0.0), GoalSpec(Target(kind="released", obj="c")), None, None, {})
