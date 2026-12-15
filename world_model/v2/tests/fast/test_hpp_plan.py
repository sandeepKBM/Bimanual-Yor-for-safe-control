"""tests/fast/test_hpp_plan.py -- H4: planners/hpp_plan (HPP part -> timed whole-body piece -> Segments), on synthetic parts (no HPP env).

  limits    every DT sample keeps the arm, base and crate limits within RATIO_TOL (the ramp tightening loop), on a path with a sharp corner
  ends      the timed piece starts and ends on the first and last knot, at rest
  lift      a part whose lift moves is refused (hpp_lift_moved)
  segments  a grasp-mode solution gives approach, pregrasp, grasp, weld-on, lift, carry, place, release, with the weld on exactly the carry parts
"""
import numpy as np
import pytest

from world_model.v2.core import base_box as BX
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_plan as HP

A_PLAN = 1.0                 # test value [m/s^2]
_BOX = BX.box_of(0.25)
BASE = (_BOX.v, _BOX.a, _BOX.w, _BOX.alpha)    # (v, a, w, alpha) of the command-0.25 box, as a caller passes it


def _part(n=200, corner=True, lift_move=0.0, crate=True):
    """a dense polyline: the base drives 0.6 m in x then (corner) 0.4 m in y while turning 0.5 rad; both arms swing 0.8 rad on joint 1."""
    u = np.linspace(0.0, 1.0, n)
    q = np.zeros((n, 18))
    if corner:
        h = n // 2
        q[:h, 0] = np.linspace(0.0, 0.6, h)
        q[h:, 0] = 0.6
        q[h:, 1] = np.linspace(0.0, 0.4, n - h)
    else:
        q[:, 0] = 0.6 * u
    q[:, 2] = 0.5 * u
    q[:, 3] = 0.3 + lift_move * u
    q[:, 4] = 0.8 * u
    q[:, 11] = -0.8 * u
    hq = np.zeros((n, 30))
    if crate:
        hq[:, -7:-4] = np.column_stack([q[:, 0] + 0.5, q[:, 1], np.full(n, 0.9)])
    return dict(q=q, hpp_q=hq)


@pytest.mark.parametrize("name", ["G1", "P2"])
def test_limits_held_at_every_sample(name):
    tp = HP.time_part(_part(), name, BASE, a_plan=A_PLAN)
    vel, acc, _ = HP.limits(BASE, A_PLAN, carry=name in HP.CARRY_PARTS, free=name in HP.FREE_PARTS)
    yd = np.hstack([tp.base_d, tp.left_d, tp.right_d])
    assert np.max(np.abs(yd) / vel[:17]) <= 1.0 + HP.RATIO_TOL
    assert np.max(np.abs(np.hstack([tp.left_dd, tp.right_dd])) / acc[3:17]) <= 1.0 + HP.RATIO_TOL
    if name in HP.CARRY_PARTS:
        assert np.abs(tp.crate_dd).max() <= A_PLAN * (1.0 + HP.RATIO_TOL)
    assert tp.summary["ratio_v_max"] <= 1.0 + HP.RATIO_TOL and tp.summary["ratio_a_max"] <= 1.0 + HP.RATIO_TOL


def test_ends_on_the_knots_at_rest():
    p = _part()
    tp = HP.time_part(p, "P2", BASE, a_plan=A_PLAN)
    q = p["q"]
    for row, k in ((0, 0), (-1, -1)):
        assert np.abs(tp.base[row] - q[k, :3]).max() <= 1e-9
        assert np.abs(tp.left[row] - q[k, 4:11]).max() <= 1e-9 and np.abs(tp.right[row] - q[k, 11:18]).max() <= 1e-9
        assert np.abs(tp.base_d[row]).max() <= 1e-6 and np.abs(tp.left_d[row]).max() <= 1e-6
    assert tp.lift == pytest.approx(0.3)


def test_moving_lift_is_refused():
    with pytest.raises(PlanRefused) as e:
        HP.time_part(_part(lift_move=0.01), "P1", BASE, a_plan=A_PLAN)
    assert e.value.info.get("reason") == "hpp_lift_moved"


def test_still_part():
    p = _part()
    p["q"] = np.repeat(p["q"][:1], 3, axis=0)
    p["hpp_q"] = np.repeat(p["hpp_q"][:1], 3, axis=0)
    tp = HP.time_part(p, "G0", BASE)
    assert tp.T == 0.0 and tp.summary.get("still")


def test_grasp_mode_segments():
    sol = {n: _part(n=60, corner=False) for n in HP.ORDER}
    segs, summ = HP.segments(sol, BASE, a_plan=A_PLAN)
    assert [s.mode for s in segs] == ["approach", "pregrasp", "grasp", "grasp", "lift", "carry", "place", "release"]
    assert [s.meta["part"] for s in segs] == ["G0", "G1", "G2", "weld_on", "P1", "P2", "P3", "release"]
    welded = [all(s.weld.values()) for s in segs]
    assert welded == [False, False, False, True, True, True, True, False]
    for s in segs:
        if s.meta["part"] in HP.ORDER:
            (kind, refs, T), = s.meta["phases"]
            assert kind == "wb_track" and T == pytest.approx(s.t1 - s.t0) and refs["base"].shape[1] == 3 and refs["left"].shape[1] == 7
            q = s.q_ref(T)
            assert set(q) == {"left", "right"} and len(q["left"]) == 3
    assert set(summ) == set(HP.ORDER)


def test_the_claw_is_binary_and_follows_the_plan():
    """USER 2026-12-14: open in the parts that do not hold the object, closed from the weld-on to the release, open again at the release."""
    segs, _ = HP.segments({n: _part(n=60, corner=False) for n in HP.ORDER}, BASE, a_plan=A_PLAN)
    st = {s.meta["part"]: s.meta["claw"] for s in segs}
    assert st == dict(G0="open", G1="open", G2="open", weld_on="closed", P1="closed", P2="closed", P3="closed", release="open")
    ph = {s.meta["part"]: [p[0] for p in s.meta["phases"]] for s in segs}
    assert ph["weld_on"] == ["claw", "weld"] and ph["release"] == ["hold", "weld", "claw", "hold"]       # close before the weld, open after the release
