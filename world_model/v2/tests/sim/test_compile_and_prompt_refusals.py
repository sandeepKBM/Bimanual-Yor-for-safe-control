"""a world whose grasp cannot be reached: the compile rejects the plan by name, and the prompt is still built.  SIMULATION ONLY, no network."""
import pytest

from world_model.v2.envs.table_behind import base_episode as SM
from world_model.v2.envs.table_behind import worlds as SMW

TASK = "box_stand"


def test_compile_unreachable_is_planner_rejection(monkeypatch):
    """11-20: a GraspUnreachable that escapes the compile is PlanRejected(stage "planner") with the planner's reason and its evidence; never a raw exception."""
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.proposer import mock as MK
    from world_model.v2.proposer import schema as S
    from world_model.v2.proposer import compile as PC
    w4 = SMW.behind_world(TASK, 4)[1]
    with pytest.raises(NH.GraspUnreachable) as ge:
        NH.hold_pose(w4)
    assert ge.value.evidence
    def boom(*a, **k):
        raise ge.value
    monkeypatch.setattr(PC, "_compile_plan", boom)
    with pytest.raises(S.PlanRejected) as ei:
        PC.compile_plan(S.validate(MK.fixture_plan_v3(TASK), TASK, ("counter", "counter2")), TASK, world=w4, cmd=0.25)
    assert ei.value.stage == "planner" and "reason=grasp_unreachable" in ei.value.reasons and any(r.startswith("evidence=") for r in ei.value.reasons), ei.value.reasons


def test_prompt_needs_no_hold_pose(monkeypatch):
    """11-20 (world 34): the task input of a proposer request is built even when the episode's own hold solve refuses (geometry queries never read the arms)."""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.proposer import prompt as PR
    orig = SM.make_ep

    def make_ep(world, *a, hold_q=None, **k):
        if hold_q is None:
            raise NH.GraspUnreachable("no hold pose (test)", dict(step="ik_joint_limit"))
        return orig(world, *a, hold_q=hold_q, **k)
    monkeypatch.setattr(BSW.SM, "make_ep", make_ep)
    monkeypatch.setattr(BSW, "_EP", {})
    sp = PR.task_spec(TASK, SMW.behind_world(TASK, 34)[1])
    assert sp["goal_xy"] and sp["start_xy"]
