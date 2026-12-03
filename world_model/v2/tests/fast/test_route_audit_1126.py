"""route-1126 audit items: required_end_pose frame, insert_m one source, path_clear = the plan's clearance rule, MIN_LINE_M one binding."""
import math
import types

import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import model_query as MQ
from world_model.v2.core import tasks as TK
from world_model.v2.core.worlds import base_scene as CS


def _patch(monkeypatch, start, goal):
    monkeypatch.setattr(BSW, "start_pose", lambda w: start)
    monkeypatch.setattr(BSW, "goal", lambda w: goal)


def _ce(monkeypatch, start_yaw, off):
    _patch(monkeypatch, (1.0, 2.0, start_yaw), dict(heading=start_yaw + math.pi, pre_xy=(-1.0, 0.5)))
    w = types.SimpleNamespace(obj_xy=(1.3, 2.1))
    return np.array(BSW.required_end_pose(w, off)[:2])


def test_required_end_pose_geom_world_delegates():
    import inspect
    assert "BSW.required_end_pose(" in inspect.getsource(GW.required_end_pose)          # geom_world's copy is a guarded delegate, not a second implementation


def test_required_end_pose_off_xy_world_frame_current(monkeypatch):
    # CURRENT behaviour: off_xy is added to the world-frame obj_xy BEFORE rotating about the start centre (a WORLD-frame offset), whatever the start yaw.
    a = _ce(monkeypatch, 0.0, (0.1, 0.0))
    b = _ce(monkeypatch, 0.0, (0.0, 0.0))
    dl = math.pi
    R = np.array([[math.cos(dl), -math.sin(dl)], [math.sin(dl), math.cos(dl)]])
    assert np.allclose(a - b, -R @ np.array([0.1, 0.0]))
    c = _ce(monkeypatch, math.pi / 2, (0.1, 0.0)) - _ce(monkeypatch, math.pi / 2, (0.0, 0.0))
    assert np.allclose(c, -R @ np.array([0.1, 0.0]))                                         # same world shift at start yaw 90 deg: NOT rotated by the start yaw


@pytest.mark.xfail(strict=True, reason="docstring says 'base-frame offset'; code applies it in the world frame (owner decides; no caller passes a nonzero off_xy)")
def test_required_end_pose_off_xy_base_frame_docstring(monkeypatch):
    yaw = math.pi / 2
    c = _ce(monkeypatch, yaw, (0.1, 0.0)) - _ce(monkeypatch, yaw, (0.0, 0.0))
    R0 = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    R = np.array([[math.cos(math.pi), -math.sin(math.pi)], [math.sin(math.pi), math.cos(math.pi)]])
    assert np.allclose(c, -R @ (R0 @ np.array([0.1, 0.0])))


@pytest.mark.parametrize("name", ["box_bookcase", "box_bookcase_v2"])
def test_insert_m_one_source(name):
    t = TK.task(name)
    kw = dict(t.world_kw)
    w = types.SimpleNamespace(bc_dims=kw.get("bc_dims", ()))
    assert CS.bc_dim(w, "insert_m") == t.insert_m
    assert t.insert_m == (0.05 if name == "box_bookcase" else 0.0)


def test_min_line_m_single_definition():
    import inspect
    assert inspect.getsource(BR).count("\nMIN_LINE_M =") == 1 and BR.MIN_LINE_M == 0.005


class _BE:
    CLEARANCE_MIN = 0.005
    def __init__(self, d): self.d = d
    def object_box(self, w): return dict(xy=(0.0, 0.0))
    def start_pose(self, w): return (0.0, 0.0, 0.0)
    def sweep(self, w, poses, obj_off=None, clearance_min=None, **kw):
        self.thr = clearance_min
        return dict(min_dist=self.d, worst=dict(seg=1, pose=[0, 0, 0], group="base", pair=["a", "b"]), n_poses=len(poses), by_segment={1: self.d})


def test_path_clear_uses_plan_rule(monkeypatch):
    """the plan's rule: sweep min distance >= CLEARANCE_MIN + the card's tracking margin (a stand-in margin: the MPC end-error card is not measured yet)."""
    monkeypatch.setattr(BR, "query_tracking_margin", lambda task, cmds, card_path=None: (0.030, "MEASURED (test stand-in)", "test", 0.25))
    be = _BE(0.020)
    q = dict(skill="path_clear", args=dict(waypoints=[[0, 0, 0], [0.5, 0, 0]], carrying=True))
    a = MQ.answer(q, "box_bookcase", be, "w")
    assert a["status"] == "limit", a                                                           # 20 mm < 5 mm + card margin
    thr, _ = BR.sweep_threshold(be, a["rule"]["tracking_margin_m"])
    assert be.thr == thr == a["clearance_min_m"] and thr > 0.020 and a["rule"]["name"].startswith("base_route.check")
    ok = MQ.answer(q, "box_bookcase", _BE(thr + 1e-4), "w")
    assert ok["status"] == "ok"
