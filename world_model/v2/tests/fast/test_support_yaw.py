"""The support row turns the contents COM offset with the object yaw (USER 2026-12-02: "rotate with the content's COM").

The offset (empty COM, contents COM polytope P) is in the object frame, so at object yaw psi the total COM sits at dest + R(psi) off."""
import math

import numpy as np

from world_model.v2.checks import support as SUP
from world_model.v2.core import tasks as TK
from world_model.v2.core.worlds.objects import Contents

SX, SY = (-1.0, 1.0), (-1.0, 1.0)                     # a large support: the object's own faces bind


def _one_point(x, y, m=4.0):
    return Contents(m, m, np.array([[x, y, 0.05]]))


def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_yaw_zero_unchanged():
    c = _one_point(0.05, 0.0)
    r0 = SUP.support_row(TK.task("box"), (0.0, 0.0), SX, SY, 0.0, (0, 0, 0), c)
    r1 = SUP.support_row(TK.task("box"), (0.0, 0.0), SX, SY, 0.0, (0, 0, 0), c,
                         geo=dict(sup_yaw=0.0, obj_yaw=0.0, sup_centre=(0.0, 0.0), sup_half=(1.0, 1.0), footprint=(0.20, 0.30)))
    assert abs(r0.margin - (0.20 / 2 - 0.05)) < 1e-12
    assert abs(r1.margin - r0.margin) < 1e-12


def test_point_row_turns_offset_with_object():
    """object 0.20 x 0.30 turned 90 deg, COM 0.08 m along its own x: 0.10 - 0.08 = 0.02 m from its own face (the unturned offset gave 0.07)."""
    c = _one_point(0.08, 0.0)
    geo = dict(sup_yaw=0.0, obj_yaw=math.pi / 2, sup_centre=(0.0, 0.0), sup_half=(1.0, 1.0), footprint=(0.20, 0.30))
    r = SUP.support_row(TK.task("box"), (0.0, 0.0), SX, SY, 0.0, (0, 0, 0), c, geo=geo)
    assert abs(r.margin - 0.02) < 1e-9, r.margin
    assert r.guarantee == "proof"


def test_point_row_yaw10_hand_value():
    """support edge at x = 0.12 (support [-1, 0.12] x [-1, 1]); object yaw 10 deg; COM 0.10 m along the object x:
    world COM x = 0.10 cos 10 = 0.098481 -> support margin 0.12 - 0.098481 = 0.021519; object face margin 0.10 - 0.10 = 0 binds."""
    c = _one_point(0.10, 0.0)
    a = math.radians(10)
    geo = dict(sup_yaw=0.0, obj_yaw=a, sup_centre=(-0.44, 0.0), sup_half=(0.56, 1.0), footprint=(0.22, 0.30))
    r = SUP.support_row(TK.task("box"), (0.0, 0.0), (-1.0, 0.12), SY, 0.0, (0, 0, 0), c, geo=geo)
    want = min(0.12 - 0.10 * math.cos(a), 0.11 - 0.10)
    assert abs(r.margin - want) < 1e-9, (r.margin, want)


def _member_margin(dest, off, hx, hy, yaw, sup_c, sup_half, sup_yaw):
    planes = SUP._planes(np.asarray(dest, float), hx, hy, yaw, sup_c, sup_half, sup_yaw, None, None)
    return min(SUP._dist(planes, np.asarray(dest, float) + _rot(yaw) @ off))


def test_set_row_is_below_every_sampled_member():
    """2000 random members of the geometry box: the row's margin is never above a member's true margin (the enclosure is conservative)."""
    rng = np.random.default_rng(0)
    c = Contents(1.0, 4.0, np.array([[0.06, 0.03, 0.05], [-0.04, 0.05, 0.05], [0.02, -0.06, 0.05]]))
    em, ec = 0.8, np.array([0.01, -0.01, 0.04])
    b = dict(sup_centre_hw=(0.01, 0.008), sup_yaw_hw=math.radians(3), sup_half_lo=(0.18, 0.16), obj_pos_hw=(0.006, 0.006),
             obj_yaw_hw=math.radians(12), footprint_lo=(0.20, 0.28))
    geo = dict(bounds=b, sup_centre=(0.05, 0.02), sup_yaw=math.radians(20), obj_yaw=math.radians(35), sup_half=(0.18, 0.16))
    dest = np.array([0.04, 0.03])
    r = SUP.support_row(TK.task("box"), dest, (-1, 1), (-1, 1), em, ec, c, geo=geo)
    assert r.guarantee == "proof"
    hx, hy = 0.10, 0.14
    worst = np.inf
    for _ in range(2000):
        sc = np.array(geo["sup_centre"]) + rng.uniform(-1, 1, 2) * b["sup_centre_hw"]
        sy = geo["sup_yaw"] + rng.uniform(-1, 1) * b["sup_yaw_hw"]
        dp = dest + rng.uniform(-1, 1, 2) * b["obj_pos_hw"]
        oy = geo["obj_yaw"] + rng.uniform(-1, 1) * b["obj_yaw_hw"]
        for pi in c.pi_vertices():
            off = (em * ec[:2] + pi[1:3]) / (em + pi[0])
            worst = min(worst, _member_margin(dp, off, hx, hy, oy, sc, b["sup_half_lo"], sy))
    assert r.margin <= worst + 1e-9, (r.margin, worst)
    assert worst - r.margin < 0.02                     # and not far below: the enclosure costs at most the chord terms
