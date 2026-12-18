"""tests/fast/test_hpp_retime_slice.py -- planners/hpp_plan.retime_slice (hpp_recovery_plan_2026-11-30 build step 2), on a synthetic part (no HPP env).

  same curve   the sliced configurations equal the part's own spline at the same path parameter s (max abs diff < 1e-9), forward and reversed, base / arms / crate / full q
  reversal     a reversed slice starts at s0 and ends at s1: its endpoints are the forward slice's, swapped
  limits       speed and accel ratios <= 1 + RATIO_TOL at every DT sample (arms, base, crate per axis)
  rest         rest to rest
  whole        the forward slice of [0, 1] with the part's own a_plan reproduces the part's duration (same TOPP-RA on the same spline)
"""
import numpy as np
import pytest

from world_model.v2.core import base_box as BX
from world_model.v2.planners import hpp_plan as HP
from world_model.v2.tests.fast.test_hpp_plan import BASE, _part

A_PLAN = 1.0


@pytest.fixture(autouse=True)
def _no_swing(monkeypatch):
    """these tests check the slicing (same curve, reversal, limits, rest) on a synthetic part whose module directions swing far faster than any real plan: the steer-swing limit
    (hpp_plan.STEER_SWING_RATE, tested in test_stela_tube.py) would decide the durations; it is off here."""
    monkeypatch.setattr(HP, "STEER_SWING_RATE", 0.0)


@pytest.fixture(scope="module")
def tp():
    HP.STEER_SWING_RATE, old = 0.0, HP.STEER_SWING_RATE
    try:
        return HP.time_part(_part(), "P2", BASE, a_plan=A_PLAN)
    finally:
        HP.STEER_SWING_RATE = old


def _y(t):
    return np.hstack([t.base, t.left, t.right, t.crate])


@pytest.mark.parametrize("s0,s1", [(0.15, 0.8), (0.8, 0.15), (0.0, 1.0), (1.0, 0.0), (0.5, 0.52)])
def test_same_curve_as_the_original_spline(tp, s0, s1):
    sl = HP.retime_slice(tp, s0, s1, 0.5 * A_PLAN, BASE)
    assert sl.s_t is not None and abs(sl.s_t[0] - s0) < 1e-9 and abs(sl.s_t[-1] - s1) < 1e-9
    assert np.all(np.diff(sl.s_t) * (1 if s1 > s0 else -1) >= -1e-6)           # monotone in the walking direction (the ramp profile overshoots s by ~3e-7 near the ends)
    sc = np.clip(sl.s_t, 0.0, 1.0)                  # the ramp profile overshoots s by ~3e-7 at the ends; the slice path clamps to the spline's interval
    assert np.abs(_y(sl) - tp.path(sc)).max() < 1e-9
    assert np.abs(sl.full_q - tp.hpath(sc)).max() < 1e-9


def test_reversal_swaps_the_endpoints(tp):
    f, r = HP.retime_slice(tp, 0.2, 0.7, 0.5, BASE), HP.retime_slice(tp, 0.7, 0.2, 0.5, BASE)
    assert np.abs(_y(f)[0] - _y(r)[-1]).max() < 1e-9 and np.abs(_y(f)[-1] - _y(r)[0]).max() < 1e-9
    assert not f.summary["slice"]["reversed"] and r.summary["slice"]["reversed"]
    assert abs(f.T - r.T) < 0.05 * f.T                    # same curve, same limits: about the same duration (the knot grid differs by direction)


@pytest.mark.parametrize("s0,s1", [(0.15, 0.8), (0.8, 0.15)])
@pytest.mark.parametrize("a_crate", [0.25, 1.0])
def test_limits_and_rest(tp, s0, s1, a_crate):
    sl = HP.retime_slice(tp, s0, s1, a_crate, BASE)
    vel, acc, _ = HP.limits(BASE, a_crate, carry=True)
    yd = np.hstack([sl.base_d, sl.left_d, sl.right_d])
    assert np.max(np.abs(yd) / vel[:17]) <= 1.0 + HP.RATIO_TOL
    assert np.max(np.abs(np.hstack([sl.left_dd, sl.right_dd])) / acc[3:17]) <= 1.0 + HP.RATIO_TOL
    assert np.abs(sl.crate_dd).max() <= a_crate * (1.0 + HP.RATIO_TOL)
    assert sl.summary["ratio_v_max"] <= 1.0 + HP.RATIO_TOL and sl.summary["ratio_a_max"] <= 1.0 + HP.RATIO_TOL
    assert np.abs(yd[0]).max() <= 1e-6 and np.abs(yd[-1]).max() <= 1e-6                 # rest to rest
    assert np.abs(np.hstack([sl.left_dd, sl.right_dd])[0]).max() <= acc[3] * 1.0         # the ramp starts from zero speed (accel bounded, not a jump)
    refs = HP.wb_refs(sl)
    assert refs["y_d"].shape == (len(sl.t), 20) and refs["lim_a"].shape == (20,)


def test_lower_crate_limit_takes_longer(tp):
    assert HP.retime_slice(tp, 0.1, 0.9, 0.05, BASE).T > HP.retime_slice(tp, 0.1, 0.9, 1.0, BASE).T


def test_whole_part_forward_matches_the_part(tp):
    sl = HP.retime_slice(tp, 0.0, 1.0, A_PLAN, BASE)
    assert abs(sl.T - tp.T) < 1e-6
    assert np.abs(_y(sl) - _y(tp)).max() < 1e-6


def test_still_part_has_no_spline():
    from world_model.v2.core.types import PlanRefused
    p = _part()
    p["q"] = p["q"][:1]
    p["hpp_q"] = p["hpp_q"][:1]
    still = HP.time_part(p, "P2", BASE, a_plan=A_PLAN)
    with pytest.raises(PlanRefused):
        HP.retime_slice(still, 0.0, 1.0, 0.5, BASE)
