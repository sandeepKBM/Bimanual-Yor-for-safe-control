"""route-1126 audit items: required_end_pose frame, path_clear = the plan's clearance rule, MIN_LINE_M one binding."""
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
    _patch(monkeypatch, (1.0, 2.0, start_yaw), dict(heading=start_yaw + math.pi, goal_xy=(-1.0, 0.5)))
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
    """the plan's base-drive rule (USER 2026-12-15, STELA-style): sweep min distance >= CLEARANCE_MIN only; the card's tracking margin is read for validity and NOT added (drift is handled at run time)."""
    monkeypatch.setattr(BR, "query_tracking_margin", lambda task, cmds, card_path=None: (0.030, "MEASURED (test stand-in)", "test", 0.25))
    be = _BE(0.020)
    q = dict(skill="path_clear", args=dict(waypoints=[[0, 0, 0], [0.5, 0, 0]], carrying=True))
    a = MQ.answer(q, "box_stand", be, "w")
    assert a["status"] == "ok", a                                                              # 20 mm >= 5 mm: the 30 mm card margin is not added
    assert a["rule"]["tracking_margin_m"] == 0.0 and a["rule"]["card_path_dev_m"] == 0.030 and BR.BASE_DRIVE_RULE in a["rule"]["name"]
    thr, _ = BR.base_drive_threshold(be)
    assert be.thr == thr == a["clearance_min_m"] == 0.005
    bad = MQ.answer(q, "box_stand", _BE(0.004), "w")
    assert bad["status"] == "limit", bad                                                       # 4 mm < 5 mm
