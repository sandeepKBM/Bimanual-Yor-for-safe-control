"""11-21: the set backend (adapters/geom_world) fails loud on a point world; records-side goal reads use the truth backend even inside BR.use_backend(geom_world).  SIMULATION ONLY, CPU."""
import importlib
from types import SimpleNamespace

import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import outcome_carry as OCM
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends import goal as GL
from world_model.v2.backends import base_route as BR

GW = importlib.import_module("world_model.v2.backends.geom_world")
TASK = "box_behind"


def test_set_backend_rejects_point_world():
    w = SM.behind_world(TASK, 2, nominal=True)[1]
    for f in (GW.goal, GW.object_box, GW.start_pose, GW.supports, GW.start_support, GW.geo_bounds):
        with pytest.raises(TypeError, match="set backend called with a point world BoxWorld"):
            f(w)
    with pytest.raises(TypeError, match="set backend called with a point world"):
        GW.sweep(w, [])


def test_measure_reads_truth_goal_under_set_override(monkeypatch):
    w = SM.behind_world(TASK, 2, nominal=True)[1]
    truth = BSW.goal(w)["goal_xy"]
    seen = {}
    es = SimpleNamespace(now=dict(obj_tilt_deg=0.0, cup_tilt_deg=0.0))
    monkeypatch.setattr(OCM, "from_carry", lambda ep, finished, pre_hold_viol: es)
    monkeypatch.setattr(OCM.GL, "check_goal", lambda goal, s: seen.setdefault("goal", goal) and OCM.Row("goal", True, guarantee="runtime"))
    monkeypatch.setattr(OCM.GL, "derive", lambda goal, now: dict(xy_err=0.0))
    monkeypatch.setattr(OCM.OC, "classify", lambda *a, **k: SimpleNamespace(record=lambda: {}))
    ep = SimpleNamespace(world=w, in_R=lambda: (True, ""))
    with BR.use_backend(GW):
        out = OCM.measure(ep, TASK, True, False)
        assert BR.default_backend() is GW
    assert [seen["goal"].ref["gx"], seen["goal"].ref["gy"]] == pytest.approx(list(truth))
    assert "measured" in out


def test_tilt_measure_episodes_run_on_truth_backend(monkeypatch, tmp_path):
    """the per-plan tilt episodes are true-world records/physics: the set override of run_world must not be active inside them (the guard would raise on their BoxWorld)"""
    from world_model.v2.backends.carry import tilt_measure as TM
    seen = []
    monkeypatch.setattr(TM, "_plan_episode", lambda j: (seen.append(BR.default_backend()) or dict(i=j[5], tilt_max=1.0, tilt_seg={}, stopped_at=None)))
    try:
        TM.measure_plan("box_behind", object(), (1.0, 1.2), 0.5, n=2, procs=1, out_dir=tmp_path)
    except Exception:
        pass                                                                     # the table build after the episodes is not under test
    with BR.use_backend(GW):
        try:
            TM.measure_plan("box_behind", object(), (1.0, 1.2), 0.5, n=2, procs=1, out_dir=tmp_path)
        except Exception:
            pass
        assert BR.default_backend() is GW                                        # restored
    assert len(seen) == 4 and all(b is BSW for b in seen)
