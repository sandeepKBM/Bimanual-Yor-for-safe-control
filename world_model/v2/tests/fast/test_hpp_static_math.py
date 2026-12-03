"""tests/fast/test_hpp_static_math.py -- the pure pose math of backends/hpp_static (no arm model): quaternion -> R and yaw, the crate's axes
in the arm model, and the carried end point (a pure translation moves it by the translation; a yaw turn about the crate origin rotates its offset)."""
import numpy as np

from world_model.v2.backends import hpp_static as HS
from world_model.v2.backends.carry import thresholds as TH
from world_model.v2.envs.table_behind.worlds import behind_world


def _q(yaw):
    return np.array([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])


def test_quat_yaw_and_R0():
    for y in (-2.5, -0.3, 0.0, 0.7, 3.0):
        assert abs(HS.quat_yaw(_q(y)) - y) < 1e-12
        assert np.allclose(HS.quat_R(_q(y)), HS.rz(y))
    assert np.allclose(HS.crate_R0(np.r_[0, 0, 0, _q(0.4)], 0.1), HS.rz(0.3))


def test_end_point():
    _, w = behind_world("box_bookcase", 0, nominal=True)
    o = TH.o_ref(w)
    rest = np.r_[0.4, -0.2, 0.8, _q(0.0)]
    assert np.allclose(HS.end_point(w, rest, rest), o)
    moved = np.r_[rest[:3] + [-1.5, 0.2, -0.4], _q(0.0)]
    assert np.allclose(HS.end_point(w, rest, moved), o + [-1.5, 0.2, -0.4])
    turned = np.r_[rest[:3], _q(np.pi)]
    assert np.allclose(HS.end_point(w, rest, turned)[:2] - rest[:2], -(o[:2] - rest[:2]))
