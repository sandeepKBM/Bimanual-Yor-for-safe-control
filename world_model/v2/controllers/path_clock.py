"""controllers/path_clock.py -- the path clock of a whole-body (wb_track) reference.  Pure numpy, no physics import.  SIMULATION ONLY.

Moved 2026-12-06 from executor/executor.py `_clock_step` (hpp_recovery_plan_2026-11-30 build step 1); this is the ONE implementation.  The executor steps it
online, and any offline stop model (stop_from: backends/rule1_hpp) calls the same function, so the stop that is certified is the stop that runs.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.core.types import DT


def clock_step(refs, tau, r, r_goal, T, dt=None):
    """one control step of the wb_track path clock -> (tau', r').  The reference is y(tau) with tau' = tau + r' dt, so its acceleration is
    rdot * y_d(tau) + r^2 * y_dd(tau).  rdot moves r toward r_goal (the base's alignment gate, in [gate_min, 1]) as fast as keeps every
    coordinate within its planned limit |.| <= lim_a (the plan's own TOPP-RA limits, no new number); r <= 1 keeps the speeds within lim_v.
    If no rdot fits (the plan sits at a limit), r is held."""
    dt = DT if dt is None else dt
    yd, ydd, a = refs["y_d"], refs["y_dd"], refs["lim_a"]
    x = min(max(tau / dt, 0.0), len(yd) - 1.0)
    k = min(int(x), len(yd) - 2) if len(yd) > 1 else 0
    w = x - k if len(yd) > 1 else 0.0
    lat = refs.get("lim_a_t")
    if lat is not None:                                  # path-varying limits (a tube part: the accel limits of the level's box at this sample): the clock never brakes harder than the plan's own box there
        a = (1 - w) * lat[k] + w * lat[min(k + 1, len(lat) - 1)]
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


def reference_ratio(refs, tau, r, r_new, dt=None):
    """max over the coordinates of |rdot * y_d + r^2 * y_dd| / lim_a at tau for the step r -> r_new (rdot = (r_new - r) / dt), taking the larger of the r^2 terms at
    both ends of the step (as clock_step bounds it).  The limit is the one clock_step uses: refs["lim_a_t"] interpolated at tau when the part has path-varying limits
    (a tube part), else refs["lim_a"].  1.0 = the reference sits exactly on its planned limit; the plan itself is within 1 + hpp_plan.RATIO_TOL."""
    dt = DT if dt is None else dt
    yd, ydd, a = refs["y_d"], refs["y_dd"], refs["lim_a"]
    x = min(max(tau / dt, 0.0), len(yd) - 1.0)
    k = min(int(x), len(yd) - 2) if len(yd) > 1 else 0
    w = x - k if len(yd) > 1 else 0.0
    lat = refs.get("lim_a_t")
    if lat is not None:
        a = (1 - w) * lat[k] + w * lat[min(k + 1, len(lat) - 1)]
    v = (1 - w) * yd[k] + w * yd[min(k + 1, len(yd) - 1)]
    acc = (1 - w) * ydd[k] + w * ydd[min(k + 1, len(yd) - 1)]
    rd = (r_new - r) / dt
    a = np.asarray(a, float)
    lim = np.where(a > 0, a, np.inf)
    return float(np.max(np.maximum(np.abs(rd * v + r * r * acc), np.abs(rd * v + r_new * r_new * acc)) / lim))


def stop_from(refs, tau, r, T, dt=None, max_steps=200000, record=False):
    """the offline path-clock STOP from (tau, r): clock_step with r_goal = 0 until r = 0 or tau = T, the loop of the executor's _wb_stop (executor._run_wb with
    until_rest=True) -> dict(tau_end, r_end, finish (tau reached T), steps, ratio_max (reference_ratio over the stop), capped).  Pure; it steps the same clock_step
    the executor runs, so the stop that is checked is the stop that runs.  record=True adds `taus` (the clock time after every control step, the start tau first)."""
    dt = DT if dt is None else dt
    n, ratio = 0, 0.0
    taus = [float(tau)]
    while tau < T - 1e-12 and r > 0.0 and n < max_steps:
        tau2, r2 = clock_step(refs, tau, r, 0.0, T, dt)
        ratio = max(ratio, reference_ratio(refs, tau, r, r2, dt))
        tau, r, n = tau2, r2, n + 1
        if record:
            taus.append(float(tau))
    out = dict(tau_end=float(tau), r_end=float(r), finish=bool(tau >= T - 1e-9), steps=n, ratio_max=float(ratio), capped=bool(n >= max_steps))
    if record:
        out["taus"] = np.asarray(taus, float)
    return out
