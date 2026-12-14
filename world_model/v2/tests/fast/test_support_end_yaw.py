"""The support row of an HPP plan is judged at the crate yaw the plan ENDS in (hpp_goal snaps the goal to a support axis), not at start yaw + base turn."""
import dataclasses
import math
import types

import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_static as HS
from world_model.v2.backends import static_admission as SA
from world_model.v2.core import tasks as TK


class _Stop(Exception):
    pass


def _geo_seen(monkeypatch, end_yaw):
    """the support geometry admit_static hands to checks/admit.admit."""
    got = {}

    def admit(t, spec, path, be, dest):
        got["geo"] = dest[2]
        raise _Stop
    monkeypatch.setattr(SA.AD, "admit", admit)
    w = dataclasses.replace(BSW.world_default("box_stand"), obj_yaw=0.12)
    path = SA.AD.PathSamples({}, {}, {}, np.zeros(3))
    be = types.SimpleNamespace(o_ref=lambda: np.zeros(3))
    with pytest.raises(_Stop):
        SA.admit_static("box_stand", (0.5, 2.0), w, None, path, "hpp", be=be, end_xy=(0.0, 0.0), end_yaw=end_yaw)
    return w, got["geo"]


def test_the_row_uses_the_plans_end_yaw(monkeypatch):
    _, g = _geo_seen(monkeypatch, 3.10)
    assert g["obj_yaw"] == pytest.approx(3.10)


def test_without_an_end_yaw_the_row_is_unchanged(monkeypatch):
    w, g = _geo_seen(monkeypatch, None)
    assert g == SA.support_geo_for(w, TK.task("box_stand").goal_support)


def test_hpp_admission_passes_the_end_pose_yaw_of_the_crate(monkeypatch):
    seen = {}
    monkeypatch.setattr(SA, "admit_static", lambda *a, **k: seen.update(k))
    w = BSW.world_default("box_stand")
    a = -3.05
    be = types.SimpleNamespace(end_yaw=HS.quat_yaw(np.array([0.0, 0.0, math.sin(a / 2), math.cos(a / 2)])))
    HS.admit("box_stand", w, 0.5, 2.0, types.SimpleNamespace(disp=np.zeros(3)), be)
    assert math.remainder(seen["end_yaw"] - a, 2 * math.pi) == pytest.approx(0.0, abs=1e-9)
