"""tests/fast/test_path_clock.py -- controllers/path_clock.clock_step (moved from executor._clock_step, hpp_recovery_plan_2026-11-30 build step 1).

  bit-equal  on random references / states / goals the moved function returns exactly what the old executor function returned (the old body is frozen below,
             verbatim except its dt default), and the executor's `_clock_step` is the same object
  stop       r_goal = 0 from r = 1 keeps |rdot y_d + r^2 y_dd| <= lim_a (1 + RATIO_TOL) at every step and ends at r = 0 or tau = T
"""
import numpy as np

from world_model.v2.controllers import path_clock as PC
from world_model.v2.core.types import DT
from world_model.v2.executor import executor as EX
from world_model.v2.planners import hpp_plan as HP

def _old_clock_step(refs, tau, r, r_goal, T, dt=None):
    """one control step of the wb_track path clock -> (tau', r').  The reference is y(tau) with tau' = tau + r' dt, so its acceleration is
    rdot * y_d(tau) + r^2 * y_dd(tau).  rdot moves r toward r_goal (the base's alignment gate, in [gate_min, 1]) as fast as keeps every
    coordinate within its planned limit |.| <= lim_a (the plan's own TOPP-RA limits, no new number); r <= 1 keeps the speeds within lim_v.
    If no rdot fits (the plan sits at a limit), r is held."""
    dt = DT if dt is None else dt
    yd, ydd, a = refs["y_d"], refs["y_dd"], refs["lim_a"]
    x = min(max(tau / dt, 0.0), len(yd) - 1.0)
    k = min(int(x), len(yd) - 2) if len(yd) > 1 else 0
    w = x - k if len(yd) > 1 else 0.0
    v = (1 - w) * yd[k] + w * yd[min(k + 1, len(yd) - 1)]
    acc = (1 - w) * ydd[k] + w * ydd[min(k + 1, len(yd) - 1)]
    def bounds(rr):
        lo, hi = -np.inf, np.inf
        for vi, ai, li in zip(v, acc, a):
            if abs(vi) < 1e-9:
                continue
            b1, b2 = (-li - rr * rr * ai) / vi, (li - rr * rr * ai) / vi
            lo, hi = max(lo, min(b1, b2)), min(hi, max(b1, b2))
        return lo, hi
    rd, r2 = 0.0, r
    for _ in range(3):                                   # the r^2 term at both ends of the step (r and the new r)
        lo, hi = bounds(r)
        lo2, hi2 = bounds(r2)
        lo, hi = max(lo, lo2), min(hi, hi2)
        rd = 0.0 if lo > hi else float(np.clip((r_goal - r) / dt, lo, hi))
        r2 = float(np.clip(r + rd * dt, 0.0, 1.0))
    return min(tau + r2 * dt, T), r2


def _rand_refs(rng, n=300, m=6):
    y_d = rng.normal(size=(n, m)) * 0.3
    y_dd = rng.normal(size=(n, m)) * 0.4
    y_d[rng.random((n, m)) < 0.1] = 0.0                  # some zero speeds (the |vi| < 1e-9 skip)
    return dict(y_d=y_d, y_dd=y_dd, lim_a=np.abs(rng.normal(size=m)) + 0.8)


def test_executor_uses_the_moved_function():
    assert EX._clock_step is PC.clock_step


def test_bit_equal_to_old_on_random_refs():
    rng = np.random.default_rng(7)
    n_checked = 0
    for _ in range(40):
        refs = _rand_refs(rng)
        T = (len(refs["y_d"]) - 1) * DT
        tau, r = float(rng.uniform(0, T)), float(rng.uniform(0, 1))
        for _ in range(25):
            g = float(rng.uniform(0, 1))
            a, b = PC.clock_step(refs, tau, r, g, T), _old_clock_step(refs, tau, r, g, T)
            assert a == b, (a, b)                         # exact float equality
            c, d = PC.clock_step(refs, tau, r, g, T, dt=0.01), _old_clock_step(refs, tau, r, g, T, dt=0.01)
            assert c == d
            tau, r = a
            n_checked += 1
    assert n_checked == 1000


def _smooth_refs(rng, n=600, m=5):
    """y_i(tau) = A_i sin(w_i tau + p_i): y_d and y_dd consistent and continuous; lim_a = 1.05 x the largest |y_dd| (the plan holds its limits at r = 1)."""
    t = np.arange(n) * DT
    A, w, p = rng.uniform(0.05, 0.4, m), rng.uniform(1.0, 6.0, m), rng.uniform(0, 6.28, m)
    y_d = A * w * np.cos(np.outer(t, w) + p)
    y_dd = -A * w * w * np.sin(np.outer(t, w) + p)
    return dict(y_d=y_d, y_dd=y_dd, lim_a=1.05 * np.abs(y_dd).max(axis=0))


def _at(a, tau):
    """linear interpolation of a sampled series at tau (what the clock does)."""
    x = min(max(tau / DT, 0.0), len(a) - 1.0)
    k = min(int(x), len(a) - 2)
    w = x - k
    return (1 - w) * a[k] + w * a[k + 1]


def test_stop_keeps_limits_and_ends_at_rest_or_T():
    rng = np.random.default_rng(3)
    for case in range(12):
        refs = _smooth_refs(rng)
        T = (len(refs["y_d"]) - 1) * DT
        tau, r = float(rng.uniform(0, 0.5 * T)), 1.0
        worst = 0.0
        for _ in range(4 * len(refs["y_d"])):
            r0, tb = r, tau
            tau, r = PC.clock_step(refs, tau, r, 0.0, T)
            yd, ydd = _at(refs["y_d"], tb), _at(refs["y_dd"], tb)
            for rr in (r0, r):                                  # the clock bounds the r^2 term at both ends of the step
                worst = max(worst, float(np.max(np.abs((r - r0) / DT * yd + rr * rr * ydd) / refs["lim_a"])))
            if r <= 0.0 or tau >= T:
                break
        assert worst <= 1.0 + HP.RATIO_TOL, (case, worst)
        assert r <= 0.0 or tau >= T, (case, tau, r)


def test_stop_never_brakes_harder_than_the_per_sample_level_box():
    """round 5 item 3: refs["lim_a_t"] (n, nd) = the accel limits of the box of the level allowed at each sample: a stop keeps |rdot y_d + r^2 y_dd| <= lim_a_t at the step's sample, which can be far below the
    plan's constant lim_a; the constant-limit clock would break it (so the per-sample array changes the clock).  Without lim_a_t the old behaviour is unchanged (test_bit_equal_to_old_on_random_refs)."""
    rng = np.random.default_rng(5)
    n_broken_by_const = 0
    for case in range(12):
        refs = _smooth_refs(rng)
        lat = np.maximum(0.35 * refs["lim_a"], 1.05 * np.abs(refs["y_dd"]))          # the plan at r = 1 sits inside its level's box everywhere
        T = (len(refs["y_d"]) - 1) * DT
        for with_lat in (True, False):
            rr = dict(refs, lim_a_t=lat) if with_lat else refs
            tau, r, worst = float(rng.uniform(0, 0.5 * T)), 1.0, 0.0
            for _ in range(4 * len(refs["y_d"])):
                r0, tb = r, tau
                tau, r = PC.clock_step(rr, tau, r, 0.0, T)
                yd, ydd, lim = _at(refs["y_d"], tb), _at(refs["y_dd"], tb), _at(lat, tb)
                for q in (r0, r):
                    worst = max(worst, float(np.max(np.abs((r - r0) / DT * yd + q * q * ydd) / lim)))
                if r <= 0.0 or tau >= T:
                    break
            if with_lat:
                assert worst <= 1.0 + HP.RATIO_TOL, (case, worst)
            else:
                n_broken_by_const += worst > 1.0 + HP.RATIO_TOL
    assert n_broken_by_const >= 1
