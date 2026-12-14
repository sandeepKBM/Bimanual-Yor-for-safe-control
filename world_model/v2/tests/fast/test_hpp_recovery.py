"""tests/fast/test_hpp_recovery.py -- planners/hpp_recovery (hpp_recovery_plan_2026-11-30 build step 3, scope USER 2026-12-06), on synthetic parts (no HPP env).

  registry    the module is reachable as core.registry.planner_module("hpp_recovery"); "hpp" stays a planner name (resolve_planner accepts it)
  json        the recovery phase is plain JSON and round-trips (RecoveryGoal.to_json / from_json, executor._tups)
  plan_key    changes when the solution bytes, the timing or the recheck record change
  recovery    retrace to the start support / advance to the goal support follow the part's own spline (pieces = retime_slice, rest to rest); a target off the
              path raises PlanRefused("not covered"); a region the planned end point is not in is refused
"""
import json

import numpy as np
import pytest

from world_model.v2.backends.carry import carry as CR
from world_model.v2.core import registry as RG
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_plan as HP
from world_model.v2.planners import hpp_recovery as HR
from world_model.v2.tests.fast.test_hpp_plan import BASE, _part

A_PLAN, A_REC = 1.0, 0.25            # test values [m/s^2]


def _plan(sol_bytes=b"solution-A", a_plan=A_PLAN, recheck=None):
    sol = {n: _part(n=60, corner=(n == "P2")) for n in HP.CARRY_PARTS}
    parts = {n: HP.time_part(sol[n], n, BASE, a_plan=a_plan) for n in HP.CARRY_PARTS}
    return HR.HppPlan(parts, BASE, 0.25, a_plan, a_recovery=A_REC, start_support="counter", goal_support="shelf",
                      crate_rest_xy=(0.5, 0.0), crate_end_xy=(1.1, 0.4), solution_bytes=sol_bytes, recheck=recheck), sol


def test_registered_module_and_planner_name():
    assert RG.planner_module("hpp_recovery") is HR
    assert "hpp" in RG.PLANNERS and CR.resolve_planner("hpp") == "hpp"
    assert "hpp_recovery" not in RG.PLANNERS                 # a module name, not a carry planner


def test_phase_json_round_trip():
    from world_model.v2.executor import executor as EX
    g = HR.RecoveryGoal("counter", (0.0, -1.0, 2.0, 1.0))
    phases = [("wb_recover", g.to_json()), ("hold", 0.3), ("weld", False)]
    back = EX._tups(json.loads(json.dumps(phases)))
    assert back[0][0] == "wb_recover" and HR.RecoveryGoal.from_json(back[0][1]) == g
    assert back[1:] == [("hold", 0.3), ("weld", False)]
    assert HR.RecoveryGoal.from_json(HR.RecoveryGoal("shelf").to_json()) == HR.RecoveryGoal("shelf")


def test_plan_key_changes_with_the_solution_bytes():
    a, _ = _plan(b"solution-A")
    a2, _ = _plan(b"solution-A")
    b, _ = _plan(b"solution-B")
    assert a.plan_key() == a2.plan_key() and a.plan_key() != b.plan_key()
    assert set(a.plan_key()) == {"hpp_key", "a_plan"}
    assert _plan(recheck=dict(ok=True))[0].plan_key() != a.plan_key()
    assert _plan(a_plan=0.5)[0].plan_key() != a.plan_key()


def test_retrace_to_the_start_support():
    plan, _ = _plan()
    path = plan.plan_recovery(HR.BranchState("P2", 0.5), HR.RecoveryGoal("counter"))
    assert path.end == "start" and [(p.part, p.s0, p.s1) for p in path.pieces] == [("P2", 0.5, 0.0), ("P1", 1.0, 0.0)]
    for pc in path.pieces:
        tp = plan.parts[pc.part]
        y = np.hstack([pc.tp.base, pc.tp.left, pc.tp.right, pc.tp.crate])
        assert np.abs(y - tp.path(np.clip(pc.tp.s_t, 0, 1))).max() < 1e-9          # the part's own spline
        assert np.abs(np.hstack([pc.tp.left_d, pc.tp.right_d])[[0, -1]]).max() < 1e-6    # rest to rest
        assert pc.refs["part"] == pc.part and pc.refs["box"] == plan.box
        assert np.abs(pc.tp.crate_dd).max() <= A_REC / np.sqrt(2.0) * (1 + HP.RATIO_TOL)
    assert path.T == pytest.approx(sum(p.T for p in path.pieces))
    assert json.dumps(path.summary())                                   # the record is JSON


def test_advance_to_the_goal_support():
    plan, _ = _plan()
    path = plan.plan_recovery(HR.BranchState("P1", 0.25), HR.RecoveryGoal("shelf"))
    assert path.end == "goal" and [(p.part, p.s0, p.s1) for p in path.pieces] == [("P1", 0.25, 1.0), ("P2", 0.0, 1.0), ("P3", 0.0, 1.0)]
    assert [(p.part, p.s0) for p in plan.plan_recovery(HR.BranchState("P3", 1.0), HR.RecoveryGoal("shelf")).pieces] == []      # already there


def test_target_off_the_path_is_not_covered():
    plan, _ = _plan()
    for g in (HR.RecoveryGoal("floor"), HR.RecoveryGoal("counter", (5.0, 5.0, 6.0, 6.0))):
        with pytest.raises(PlanRefused) as e:
            plan.plan_recovery(HR.BranchState("P2", 0.5), g)
        assert e.value.info["reason"] == "hpp_recovery_not_covered" and "not covered" in str(e.value)
    assert plan.plan_recovery(HR.BranchState("P2", 0.5), HR.RecoveryGoal("counter", (0.0, -1.0, 1.0, 1.0))).pieces
    with pytest.raises(PlanRefused):
        plan.plan_recovery(HR.BranchState("G2", 0.5), HR.RecoveryGoal("counter"))


def test_segments_carry_the_plan():
    plan, sol = _plan()
    segs, _ = plan.segments(sol, backups={"P2": [("wb_recover", HR.RecoveryGoal("counter").to_json())]}, boundary_hold=True)
    by = {s.meta["part"]: s for s in segs}
    for n in HP.CARRY_PARTS:
        assert by[n].meta["hpp"] is plan and by[n].meta["plan_key"] == plan.plan_key() and by[n].meta["t_end"] == pytest.approx(by[n].t1 - by[n].t0)
    assert by["P2"].meta["backup_phases"][0][0] == "wb_recover"
    assert by["P1"].meta["phases"][-1] == ("hold", HR.BOUNDARY_HOLD_S) and by["P3"].meta["phases"][-1][0] == "wb_track"
    assert by["P1"].meta["phases"][0][1]["part"] == "P1" and by["P1"].meta["phases"][0][1]["s_t"] is not None
