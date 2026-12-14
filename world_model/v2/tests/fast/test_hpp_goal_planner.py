"""planners/hpp_goal_planner.py: HPPPlanner.plan_goals / plan_recovery / capabilities on a synthetic HPP solution (no HPP env, no server): the problem build and the solve are stubbed,
the timing (hpp_plan.segments) and the PathData per part are real."""
import importlib
import json
import pathlib

import numpy as np
import pytest

from world_model.v2.core import base_box as BX
from world_model.v2.core import registry as RG
from world_model.v2.core.types import GoalSpec, PathData, PlanRefused, PoseRegion, Target
from world_model.v2.planners import hpp_plan as HP
from world_model.v2.tests.fast.test_hpp_plan import _part

_BOX = BX.box_of(0.25)


def _goal(keep=()):
    r = PoseRegion("world", (-2.0, -0.2, 0.9), (-2.0, -0.2, 0.9), (3.0, 3.0))
    return GoalSpec(Target(kind="on", obj="carried", support="goal_support", keep=keep), obj_region=r, support_id="counter2", support_top=0.8, keep=keep, guarantee="proof")


@pytest.fixture
def stub(monkeypatch, tmp_path):
    from world_model.v2.planners import hpp_planner as HPL
    seen = {}
    sol = {n: _part(n=60, corner=False) for n in HP.ORDER}
    pj = tmp_path / "problem.json"
    pj.write_text(json.dumps(dict(crate_pose=[0.4, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0])))
    HPR = importlib.import_module(RG.HPP_PROBLEM)
    BSW = importlib.import_module(RG.HPP_BASE_BACKEND)
    monkeypatch.setattr(HPR, "build_problem", lambda out, world, be, **kw: seen.update(kw) or str(pj))
    monkeypatch.setattr(BSW, "hold_q", lambda w=None, grasp=None: {"left": [0.0] * 7, "right": [0.0] * 7})
    monkeypatch.setattr(HPL, "content_key", lambda p, parts=None: "key0")
    monkeypatch.setattr(HPL, "run", lambda p, timeout_s=None, **k: dict(sol, _meta=dict(key="key0")))
    monkeypatch.setattr(pathlib.Path, "exists", lambda self: True)
    return seen


def test_plan_goals_emits_pathdata_on_every_segment(stub):
    from world_model.v2.planners import hpp_planner as HPL
    plan = HPL.HPPPlanner().plan_goals(None, [_goal()], None, None, dict(world=object(), cmd=0.25, a_plan=1.0, task="box_stand"))
    assert plan.planner == "hpp" and stub["goal"].support_id == "counter2" and stub["grasp"] is True
    assert [s.meta["part"] for s in plan.segments][-1] == "release"
    for s in plan.segments:
        pd = s.meta["path"]
        assert isinstance(pd, PathData)
        pd.validate()
        assert abs(pd.t[-1] - (s.t1 - s.t0)) <= 1e-9 + 0.005 and pd.q.shape[1] == 14
    carry = [s for s in plan.segments if s.meta["part"] in HP.CARRY_PARTS]
    assert carry and all(s.meta["path"].plan_key.startswith("key0/") for s in carry)
    assert np.allclose(plan.segments[0].meta["path"].obj_pose[:, :3], [0.4, 0.0, 0.9])          # the free parts keep the crate at its start pose (problem.json)


@pytest.mark.parametrize("nominal_has_one", [True, False])
def test_no_hold_pose_at_the_start_base_is_a_missing_guess_not_a_refusal(stub, monkeypatch, nominal_has_one):
    """the hold solver keeps the base fixed; HPP moves it.  11 of the 50 box_stand worlds of 2026-12-10 were refused here before HPP was asked."""
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.planners import hpp_planner as HPL
    BSW = importlib.import_module(RG.HPP_BASE_BACKEND)
    run_world, nominal, q = object(), object(), {"left": [0.1] * 7, "right": [0.2] * 7}

    def hold_q(w=None, grasp=None):
        if w is nominal and nominal_has_one:
            return q
        raise NH.GraspUnreachable("no hold pose")
    monkeypatch.setattr(BSW, "hold_q", hold_q)
    monkeypatch.setattr(BSW, "world_default", lambda task: nominal)
    plan = HPL.HPPPlanner().plan_goals(None, [_goal()], None, None, dict(world=run_world, cmd=0.25, a_plan=1.0, task="box_stand"))
    assert stub["seed_arms"] is (q if nominal_has_one else None)
    assert plan.provenance["grasp_guess"].startswith("hold pose of the nominal" if nominal_has_one else "none")


def test_plan_goals_refuses_with_reasons(stub):
    from world_model.v2.planners import hpp_planner as HPL
    pl = HPL.HPPPlanner()
    with pytest.raises(PlanRefused, match="constraint"):
        pl.plan_goals(None, [_goal(keep=("level",))], None, None, dict(world=object(), cmd=0.25))
    with pytest.raises(PlanRefused, match="exactly one on / in goal"):
        pl.plan_goals(None, [_goal(), _goal()], None, None, dict(world=object(), cmd=0.25))
    with pytest.raises(PlanRefused, match="not grounded"):
        pl.plan_goals(None, [GoalSpec(Target(kind="on", obj="c", support="s"))], None, None, dict(world=object(), cmd=0.25))
    with pytest.raises(ValueError, match="base command"):
        pl.plan_goals(None, [_goal()], None, None, dict(world=object()))
