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
    r0 = SUP.support_row(TK.task("box_stand"), (0.0, 0.0), SX, SY, 0.0, (0, 0, 0), c)
    r1 = SUP.support_row(TK.task("box_stand"), (0.0, 0.0), SX, SY, 0.0, (0, 0, 0), c,
                         geo=dict(sup_yaw=0.0, obj_yaw=0.0, sup_centre=(0.0, 0.0), sup_half=(1.0, 1.0), footprint=(0.1805, 0.2378)))
    assert abs(r0.margin - (0.1805 / 2 - 0.05)) < 1e-12
    assert abs(r1.margin - r0.margin) < 1e-12


def test_point_row_turns_offset_with_object():
    """object 0.20 x 0.30 turned 90 deg, COM 0.08 m along its own x: 0.10 - 0.08 = 0.02 m from its own face (the unturned offset gave 0.07)."""
    c = _one_point(0.08, 0.0)
    geo = dict(sup_yaw=0.0, obj_yaw=math.pi / 2, sup_centre=(0.0, 0.0), sup_half=(1.0, 1.0), footprint=(0.20, 0.30))
    r = SUP.support_row(TK.task("box_stand"), (0.0, 0.0), SX, SY, 0.0, (0, 0, 0), c, geo=geo)
    assert abs(r.margin - 0.02) < 1e-9, r.margin
    assert r.guarantee == "proof"


def test_point_row_yaw10_hand_value():
    """support edge at x = 0.12 (support [-1, 0.12] x [-1, 1]); object yaw 10 deg; COM 0.10 m along the object x:
    world COM x = 0.10 cos 10 = 0.098481 -> support margin 0.12 - 0.098481 = 0.021519; object face margin 0.10 - 0.10 = 0 binds."""
    c = _one_point(0.10, 0.0)
    a = math.radians(10)
    geo = dict(sup_yaw=0.0, obj_yaw=a, sup_centre=(-0.44, 0.0), sup_half=(0.56, 1.0), footprint=(0.22, 0.30))
    r = SUP.support_row(TK.task("box_stand"), (0.0, 0.0), (-1.0, 0.12), SY, 0.0, (0, 0, 0), c, geo=geo)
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
    r = SUP.support_row(TK.task("box_stand"), dest, (-1, 1), (-1, 1), em, ec, c, geo=geo)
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


def test_goal_yaw_not_folded_mod_pi():
    """safety-math review 2026-12-03: support_geo folded the object yaw mod pi, so a turned-by-pi crate turned its COM offset by 0.
    box_stand turns the base by pi: the goal yaw is +-pi, and a one-sided COM set lands on the other side."""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.core.worlds import objects as OB
    t = TK.task("box_stand")
    w = BSW.world_default("box_stand")
    g = BSW.support_geo(w, t.goal_support)
    turn = BSW.goal(w)["heading"] - BSW.start_pose(w)[2] + BSW.object_box(w)["yaw"]
    assert abs(math.remainder(g["obj_yaw"] - turn, 2 * math.pi)) < 1e-9
    spec = OB.boxed()
    asym = Contents(0.5, 5.0, np.array([[0.07, 0.0, 0.05]]))
    geo = dict(sup_yaw=0.0, sup_centre=(0.0, 0.0), sup_half=(0.20, 0.15), footprint=(0.20, 0.30), obj_yaw=math.pi)
    r = SUP.support_row(t, np.array([-0.15, 0.0]), (-0.2, 0.2), (-0.15, 0.15), spec.empty_mass, spec.empty_com, asym, geo=geo)
    m = 5.0
    off_x = (spec.empty_mass * spec.empty_com[0] + m * 0.07) / (spec.empty_mass + m)
    assert r.margin < 0 and abs(r.margin - min((-0.15 - off_x) + 0.20, 0.10 - abs(off_x))) < 1e-9, r.margin


def test_carry_cert_support_row_turns_offset():
    """carry_cert.support_row uses the same goal yaw as checks/support (it added the offset unturned)."""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.carry import carry_cert as CC
    from world_model.v2.core.worlds import objects as OB
    w = BSW.world_default("box_stand")
    spec = OB.boxed()
    asym = Contents(0.5, 5.0, np.array([[0.07, 0.0, 0.05]]))
    r = CC.support_row("box_stand", spec, asym, w)
    g = BSW.support_geo(w, TK.task("box_stand").goal_support)
    be_goal = BSW.goal(w)["goal_xy"]
    sup = r["support"]
    hx, hy = w.box_outer[0] / 2, w.box_outer[1] / 2
    want = np.inf
    for pi in asym.pi_vertices():                               # independent recompute: COM turned by the goal yaw
        off = (spec.empty_mass * spec.empty_com[:2] + pi[1:3]) / (spec.empty_mass + pi[0])
        c = np.asarray(be_goal, float) + _rot(g["obj_yaw"]) @ off
        want = min(want, c[0] - sup["x"][0], sup["x"][1] - c[0], c[1] - sup["y"][0], sup["y"][1] - c[1], hx - abs(off[0]), hy - abs(off[1]))
    assert r["margin_m"] == round(float(want), 4), (r["margin_m"], want)


def test_carry_cert_yawed_goal_stand_is_oriented():
    """the goal stand is turned by c2_yaw: carry_cert and the support row use its oriented top, not an axis-aligned box."""
    import dataclasses
    from world_model.v2.backends.carry import carry_cert as CC
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.backends import base_route as BR
    from world_model.v2.backends import base_sweep as BSW
    w = dataclasses.replace(BSW.world_default("box_stand"), c2_yaw=0.15)
    spec = PR.interval_spec("box_stand", *PR.prior_contents("box_stand"), world=w)
    r = CC.support_row("box_stand", spec, spec.contents, w)
    t = TK.task("box_stand")
    be = BR.default_backend()
    sup = be.supports(w)[t.goal_support]
    r2 = SUP.support_row(t, np.array(be.goal(w)["goal_xy"]), sup["x"], sup["y"], spec.empty_mass, spec.empty_com, spec.contents,
                         geo=be.support_geo(w, t.goal_support))
    assert be.support_geo(w, t.goal_support)["sup_yaw"] == 0.15 and abs(r["margin_m"] - round(r2.margin, 4)) < 1e-9, (r["margin_m"], r2.margin)
