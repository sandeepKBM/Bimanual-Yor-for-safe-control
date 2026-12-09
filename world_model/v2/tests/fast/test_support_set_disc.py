"""checks/support.support_row on a Disc (pot) with set bounds: the row is the minimum over every member (it used to fall back to the midpoint point row)."""
import numpy as np

from world_model.v2.checks import support as SUP
from world_model.v2.core import tasks as TK
from world_model.v2.core.task_types import Disc


class _Cont:
    def pi_vertices(self):
        return np.array([[m, 0.0, 0.0, 0.05 * m] for m in (0.5, 2.0)])


def _geo(centre_hw, yaw_hw=0.0):
    b = dict(sup_centre_hw=centre_hw, sup_yaw_hw=yaw_hw, sup_half_lo=(0.10, 0.10), obj_pos_hw=(0.0, 0.0), obj_yaw_hw=0.0, footprint_lo=(0.2, 0.2))
    return dict(sup_yaw=0.0, sup_centre=(0.5, 0.0), sup_half=(0.15, 0.15), obj_yaw=0.0, footprint=None, bounds=b)


def test_disc_set_row_is_the_minimum_over_the_members():
    t = TK.task("pot")
    assert isinstance(t.shape, Disc)
    sx, sy = (0.35, 0.65), (-0.15, 0.15)                                  # the midpoint support: the COM at x = 0.62 is on it
    dest = (0.62, 0.0)
    point = SUP.support_row(t, dest, sx, sy, 1.0, (0.0, 0.0, 0.05), _Cont(), geo=_geo((0.0, 0.0)))
    wide = SUP.support_row(t, dest, sx, sy, 1.0, (0.0, 0.0, 0.05), _Cont(), geo=_geo((0.05, 0.0)))          # the support centre may sit 5 cm off, its lower half is 0.10
    assert point.ok and not wide.ok and wide.margin < point.margin
    assert abs(wide.margin - (0.5 - 0.05 + 0.10 - 0.62)) < 1e-9          # the +x face of the narrowest, most shifted member: 0.55 - 0.62 = -0.07 m
