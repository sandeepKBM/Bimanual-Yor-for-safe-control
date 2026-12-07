"""The target-state contract in core/types.py (design docs/design/vlm_target_states_2026-12-06.md §3-5)."""
import numpy as np
import pytest

from world_model.v2.core import types as T


def _pd(n=5, **kw):
    a = dict(dt=0.005, t=np.arange(n) * 0.005, s=np.linspace(0, 1, n), base=np.zeros((n, 3)), lift=np.zeros(n), q=np.zeros((n, 14)),
             obj_pose=np.zeros((n, 7)), obj_vel=np.zeros((n, 6)), limits={}, branch_keys=(1,), stop_end_keys=(3,), plan_key="k")
    a.update(kw)
    return T.PathData(**a)


def test_contract_constants():
    assert T.CONTRACT_VERSION == 2
    assert T.MAX_QUERIES_PER_BATCH == 6
    assert set(T.RECOVERY_KINDS) <= set(T.TARGET_KINDS)
    assert T.FORWARD_KINDS == ("holding", "on", "in", "base_at", "base_facing", "observed", "released")
    assert not {"hold_still", "back_to"} & set(T.FORWARD_KINDS) and set(T.FORWARD_KINDS) | {"hold_still", "back_to"} == set(T.TARGET_KINDS)
    import dataclasses
    assert "grasp" not in {f.name for f in dataclasses.fields(T.Target)} and "grasp_mode" not in {f.name for f in dataclasses.fields(T.GoalSpec)}


def test_target_rejects_unknown_kind_and_constraint():
    with pytest.raises(ValueError):
        T.Target(kind="move")
    with pytest.raises(ValueError):
        T.Target(kind="on", obj="carried", support="goal_support", keep=("fast",))
    T.Target(kind="on", obj="carried", support="goal_support", region="r1", keep=("level",))


def test_capabilities_cover():
    cap = T.Capabilities("cc", frozenset({"holding", "on", "released"}), frozenset({"on", "hold_still"}), frozenset({"level"}),
                         "held_per_segment")
    on = T.GoalSpec(T.Target(kind="on", obj="carried", support="s"), keep=("level",))
    assert cap.covers([on]) == (True, "")
    ok, why = cap.covers([T.GoalSpec(T.Target(kind="observed", entity="e"))])
    assert not ok and "observed" in why
    assert cap.covers([T.GoalSpec(T.Target(kind="hold_still"))], recovery=True)[0]
    fixed = T.Capabilities("f", frozenset({"on"}), frozenset(), frozenset(), "fixed")
    g = T.GoalSpec(T.Target(kind="on", obj="carried", support="s"), base_region=T.PoseRegion("world", (0, 0, 0), (1, 1, 0)))
    assert not fixed.covers([g])[0]


def test_pathdata_validate():
    _pd().validate()
    with pytest.raises(ValueError):
        _pd(q=np.zeros((5, 7))).validate()
    with pytest.raises(ValueError):
        _pd(branch_keys=(9,), stop_end_keys=(3,)).validate()
    with pytest.raises(ValueError):
        _pd(plan_key="").validate()


def test_pose_region_contains():
    r = T.PoseRegion("world", (0, 0, 0), (1, 1, 0.5), yaw=(-0.1, 0.1))
    assert r.contains((0.5, 0.5, 0.2), 0.0)
    assert not r.contains((1.5, 0.5, 0.2))
    assert not r.contains((0.5, 0.5, 0.2), 0.3)
