"""planners/select.py (ordered planner selection), the GoalPlanner interface on closed_chain and hpp, and planners/path_data.py.  No physics: fake planners for the walk, the real classes for
the protocol / capabilities / refusals, synthetic arrays for PathData."""
import numpy as np
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.core.types import (BimanualPlan, BranchPoint, Capabilities, GoalPlanner, GoalSpec, PathData, PlanRefused, Segment, Target)
from world_model.v2.planners import path_data as PD
from world_model.v2.planners import select as SEL

ON = GoalSpec(Target(kind="on", obj="carried", support="s"), keep=("level",))
ON_FREE = GoalSpec(Target(kind="on", obj="carried", support="s"))


class Fake:
    def __init__(self, name, covers=("on",), refuse=None, keep=("level",)):
        self.name, self._cov, self._refuse, self._keep = name, covers, refuse, keep
        self.calls = 0

    def capabilities(self):
        return Capabilities(self.name, frozenset(self._cov), frozenset(), frozenset(self._keep), "free")

    def plan_goals(self, ws, goals, sim, theta, opts):
        self.calls += 1
        if self._refuse:
            raise PlanRefused(self._refuse, reason="fake")
        return BimanualPlan([], self.name, provenance=dict(opts=opts))

    def plan_recovery(self, *a, **k):
        raise PlanRefused("no")


def _mk(*fakes):
    d = {f.name: f for f in fakes}
    return lambda n: d[n]


def test_first_covering_planner_plans_and_the_record_names_it():
    a, b = Fake("a"), Fake("b")
    plan, rec = SEL.plan_with("box_bookcase", [ON], planners=["a", "b"], make=_mk(a, b))
    assert plan.planner == "a" and rec["used"] == "a" and rec["refusals"] == [] and rec["order"] == ["a", "b"] and b.calls == 0
    assert plan.provenance["planner_select"] is rec and plan.provenance["opts"]["task"] == "box_bookcase"


def test_uncovered_goal_is_skipped_with_the_reason_then_a_refusal_moves_on():
    a = Fake("a", covers=("holding",))                   # does not plan `on`
    b = Fake("b", refuse="b: no path")
    c = Fake("c")
    plan, rec = SEL.plan_with("box_bookcase", [ON], planners=["a", "b", "c"], make=_mk(a, b, c))
    assert rec["used"] == "c" and [r["planner"] for r in rec["refusals"]] == ["a", "b"]
    assert rec["refusals"][0]["stage"] == "capability" and "'on' not planned" in rec["refusals"][0]["reason"] and a.calls == 0
    assert rec["refusals"][1]["stage"] == "plan" and rec["refusals"][1]["reason"] == "b: no path" and rec["refusals"][1]["info"]["reason"] == "fake"


def test_constraint_not_honoured_skips_the_planner():
    a = Fake("a", keep=())                               # honours no constraint: a keep=level goal is skipped
    b = Fake("b")
    _, rec = SEL.plan_with("box_bookcase", [ON], planners=["a", "b"], make=_mk(a, b))
    assert rec["used"] == "b" and "constraint" in rec["refusals"][0]["reason"]
    _, rec2 = SEL.plan_with("box_bookcase", [ON_FREE], planners=["a", "b"], make=_mk(a, b))
    assert rec2["used"] == "a"


def test_all_refuse_raises_with_every_refusal_never_a_substitute():
    with pytest.raises(PlanRefused) as e:
        SEL.plan_with("box_bookcase", [ON], planners=["a", "b"], make=_mk(Fake("a", refuse="x"), Fake("b", covers=("holding",))))
    assert e.value.info["reason"] == "no_planner" and [r["planner"] for r in e.value.info["refusals"]] == ["a", "b"] and "a (plan): x" in str(e.value)


def test_order_comes_from_the_task_and_a_run_override_wins():
    assert SEL.planner_order("box_bookcase") == ("hpp", "closed_chain") and SEL.planner_order("box_bookcase_v2") == ("hpp", "closed_chain")
    assert SEL.planner_order("box_bookcase", ["closed_chain"]) == ("closed_chain",)
    others = [n for n in TK.TASKS if n not in ("box_bookcase", "box_bookcase_v2") and TK.task(n).backend == "carry"]
    assert others and all(TK.task(n).planners == ("closed_chain",) for n in others)


def test_empty_list_is_an_error_not_a_default(monkeypatch):
    import dataclasses
    td = dataclasses.replace(TK.task("box_bookcase"), planners=())
    monkeypatch.setattr(SEL.TK, "task", lambda n: td)
    with pytest.raises(ValueError, match="no planner list"):
        SEL.planner_order("box_bookcase")


def test_real_planners_implement_the_goal_planner_interface():
    from world_model.v2.core import registry as RG
    for n in ("closed_chain", "hpp"):
        pl = RG.get("planners", n)()
        assert isinstance(pl, GoalPlanner) and pl.capabilities().planner == n
    cc, hpp = RG.get("planners", "closed_chain")().capabilities(), RG.get("planners", "hpp")().capabilities()
    assert cc.targets == frozenset({"holding", "on", "in", "released"}) and cc.recovery_targets == frozenset({"on", "in", "hold_still", "back_to"}) and cc.keep == frozenset({"level"}) and cc.base == "held_per_segment"
    assert hpp.recovery_targets == frozenset() and hpp.keep == frozenset() and hpp.base == "free"
    assert cc.covers([ON])[0] and not hpp.covers([ON])[0] and hpp.covers([ON_FREE])[0]          # keep=level: closed_chain only
    assert not cc.covers([GoalSpec(Target(kind="observed", entity="e"))])[0]


def test_hpp_recovery_refuses_until_the_branch_is_merged():
    from world_model.v2.core import registry as RG
    with pytest.raises(PlanRefused, match=r"hpp recovery: built on branch tasks-yaml-b3, not merged"):
        RG.get("planners", "hpp")().plan_recovery(None, BimanualPlan([], "hpp"), BranchPoint(0, 0, 0.0), GoalSpec(Target(kind="hold_still")), None, None, {})


def test_closed_chain_recovery_refuses_what_it_does_not_plan():
    from world_model.v2.core import registry as RG
    with pytest.raises(PlanRefused, match="not planned"):
        RG.get("planners", "closed_chain")().plan_recovery(None, BimanualPlan([], "cc"), BranchPoint(0, 0, 0.0), GoalSpec(Target(kind="released", obj="c")), None, None, {})


# ----------------------------------------------------------------------------------------------------------------- PathData builders
def _rows(n=121, dz=0.1):
    t = np.arange(n)
    obj = np.zeros((n, 7))
    obj[:, 2] = dz * t / (n - 1)
    obj[:, 3] = 1.0
    q = np.outer(t / (n - 1), np.ones(14))
    return np.zeros((n, 3)), np.zeros(n), q, obj


def test_from_arrays_validates_and_sets_branch_keys():
    pd = PD.from_arrays(*_rows(), "k")
    pd.validate()
    assert pd.dt == 0.005 and pd.s[0] == 0.0 and pd.s[-1] == pytest.approx(1.0) and np.all(np.diff(pd.s) >= 0)
    assert pd.branch_keys[0] == 0 and pd.branch_keys[-1] == 120 and len(pd.branch_keys) == len(pd.stop_end_keys)   # 0.6 s: 0, 0.25, 0.5 s grid + the end
    assert pd.branch_keys == (0, 50, 100, 120)
    assert all(e >= b for b, e in zip(pd.branch_keys, pd.stop_end_keys)) and pd.stop_end_keys[-1] == 120
    assert pd.obj_vel[10, 2] == pytest.approx(0.1 / 0.6)


def test_stop_end_key_is_the_stops_travel_not_its_duration():
    from world_model.v2.core import types as TY
    pd = PD.from_arrays(*_rows(n=401, dz=2.0), "k")           # 2 s, v = 1 m/s: the stop (0.3 s) travels 0.5 v T = 0.15 m = 30 samples at 0.005 m
    assert pd.stop_end_keys[1] - pd.branch_keys[1] == pytest.approx(0.5 * 1.0 * TY.STOP_T_S / 0.005 * 1.0, abs=2)


def test_hold_and_recovery_paths():
    pd = PD.from_arrays(*_rows(), "k")
    h = PD.hold_path(pd.base[-1], 0.0, pd.q[-1], pd.obj_pose[-1], 0.2, "h")
    h.validate()
    assert len(h.t) == 41 and np.allclose(h.obj_pose, pd.obj_pose[-1])
    rh = PD.recovery_path([pd], 50, 80, 0.5, "r", "hold")
    assert rh.obj_pose[0, 2] == pytest.approx(pd.obj_pose[50, 2]) and rh.obj_pose[30, 2] == pytest.approx(pd.obj_pose[80, 2]) and np.allclose(rh.obj_pose[-1], pd.obj_pose[80])
    rr = PD.recovery_path([pd], 50, 80, 0.0, "r", "retrace")
    assert rr.obj_pose[-1, 2] == pytest.approx(0.0) and rr.limits["mode"] == "retrace" and "A_BACKUP" in rr.limits["timing"]
    ra = PD.recovery_path([pd], 50, 80, 0.0, "r", "advance")
    assert ra.obj_pose[-1, 2] == pytest.approx(pd.obj_pose[-1, 2])
    with pytest.raises(ValueError):
        PD.recovery_path([pd], 0, 1, 0.0, "r", "teleport")


def test_hpp_part_path_from_a_timed_part():
    from world_model.v2.planners import hpp_plan as HP
    n = 81
    base = np.column_stack([np.linspace(0, -1, n), np.zeros(n), np.linspace(0, np.pi, n)])
    tp = HP.TimedPart("P2", 0.4, np.arange(n) * 0.005, base, np.zeros((n, 3)), 0.12, np.zeros((n, 7)), np.ones((n, 7)), np.zeros((n, 7)), np.zeros((n, 7)), np.zeros((n, 7)), np.zeros((n, 7)),
                      np.column_stack([np.linspace(0.4, -0.6, n), np.zeros(n), np.full(n, 0.9)]), np.zeros((n, 3)), dict(limits=[1, 2]))
    c0 = np.array([0.4, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0])
    pd = PD.hpp_part_path(tp, "k/P2", c0)
    pd.validate()
    assert pd.q.shape == (n, 14) and np.all(pd.lift == 0.12) and pd.obj_pose[-1, 0] == pytest.approx(-0.6)
    assert 2 * np.arctan2(pd.obj_pose[-1, 6], pd.obj_pose[-1, 3]) == pytest.approx(np.pi, abs=1e-6)       # the welded crate turned with the base
    free = HP.TimedPart("G0", 0.4, tp.t, base, tp.base_d, 0.0, tp.left, tp.right, tp.left_d, tp.right_d, tp.left_dd, tp.right_dd, None, None, {})
    pf = PD.hpp_part_path(free, "k/G0", c0)
    assert np.allclose(pf.obj_pose, c0) and pf.branch_keys[0] == 0
